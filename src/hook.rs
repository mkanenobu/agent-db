use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use agent_db::{AgentDb, Item};
use serde_json::{Value, json};

const MAX_ITEM_CHARS: usize = 220;
const MAX_STATE_CHARS: usize = 160;
const MAX_QUERIES: usize = 6;
const MAX_RECALL_ITEMS: usize = 5;

const STOPWORDS: &[&str] = &[
    "これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ", "この", "その", "あの",
    "して", "した", "する", "なる", "ある", "いる", "です", "ます", "ました", "ません",
    "から", "まで", "より", "ので", "のに", "けど", "でも", "また", "もう", "まだ",
    "ちょっと", "ください", "教えて", "お願い", "確認", "見て",
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
    "how", "can", "you", "your", "are", "was", "were", "have", "has", "not", "but",
    "into", "about", "please", "help", "make", "need",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookEvent {
    SessionStart,
    PreInvocation,
    Stop,
}

pub fn run_hook(db: &mut AgentDb, event: HookEvent) -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    let _ = std::io::stdin().read_to_string(&mut input);
    let payload: Value = if input.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(&input).unwrap_or_else(|_| json!({}))
    };

    let output = handle_hook(db, event, &payload);
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

pub fn handle_hook(db: &mut AgentDb, event: HookEvent, payload: &Value) -> Value {
    match event {
        HookEvent::SessionStart => handle_session_start(db, payload),
        HookEvent::PreInvocation => handle_pre_invocation(db, payload),
        HookEvent::Stop => handle_stop(payload),
    }
}

fn handle_session_start(db: &AgentDb, payload: &Value) -> Value {
    let project = extract_project_name(payload);
    let mut seen: HashSet<i64> = HashSet::new();
    let mut items: Vec<Item> = Vec::new();

    if let Some(proj) = project.as_deref()
        && let Ok(hits) = db.search_fts(proj, None, MAX_RECALL_ITEMS)
    {
        for item in hits {
            if seen.insert(item.id) {
                items.push(item);
            }
        }
    }

    if let Ok(recent) = db.list_items(None, false, MAX_RECALL_ITEMS, 0) {
        for entry in recent {
            if seen.insert(entry.item.id) {
                items.push(entry.item);
            }
            if items.len() >= MAX_RECALL_ITEMS + 2 {
                break;
            }
        }
    }

    let states = db.list_states(None, 8).unwrap_or_default();

    if items.is_empty() && states.is_empty() {
        return json!({});
    }

    let mut lines = Vec::new();
    lines.push("[agent-db session recall]".to_string());
    if let Some(proj) = project.as_deref() {
        lines.push(format!("project: {proj}"));
    }

    if !items.is_empty() {
        lines.push("Recent / matching memories:".to_string());
        for item in &items {
            lines.push(format_item_line(item));
        }
    }

    if !states.is_empty() {
        lines.push("Current states:".to_string());
        for st in &states {
            let val_str = serde_json::to_string(&st.value).unwrap_or_else(|_| "null".into());
            lines.push(format!(
                "- {}: {}",
                st.key,
                truncate_chars(&val_str, MAX_STATE_CHARS)
            ));
        }
    }

    inject_system_message(&lines.join("\n"))
}

fn handle_pre_invocation(db: &mut AgentDb, payload: &Value) -> Value {
    let invocation_num = payload
        .get("invocationNum")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if invocation_num != 0 {
        return json!({});
    }

    let last_input = payload
        .get("lastUserInput")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if last_input.is_empty() {
        return json!({});
    }

    let conversation_id = payload
        .get("conversationId")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let cwd = payload.get("cwd").and_then(Value::as_str).unwrap_or("");
    let artifact_dir = payload
        .get("artifactDirectoryPath")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if !conversation_id.is_empty() {
        log_user_input_deduped(db, artifact_dir, conversation_id, last_input, cwd);
    }

    let queries = extract_queries(last_input);
    if queries.is_empty() {
        return json!({});
    }

    let mut ranked: HashMap<i64, (usize, Item)> = HashMap::new();
    for q in &queries {
        if let Ok(hits) = db.search_fts(q, None, 4) {
            for item in hits {
                ranked
                    .entry(item.id)
                    .and_modify(|(count, _)| *count += 1)
                    .or_insert((1, item));
            }
        }
    }

    if ranked.is_empty() {
        return json!({});
    }

    let mut results: Vec<(usize, Item)> = ranked.into_values().collect();
    results.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.updated_at.cmp(&a.1.updated_at))
            .then_with(|| b.1.id.cmp(&a.1.id))
    });
    results.truncate(MAX_RECALL_ITEMS);

    let mut lines = Vec::with_capacity(results.len() + 1);
    lines.push("[agent-db relevant memories]".to_string());
    for (_, item) in &results {
        lines.push(format_item_line(item));
    }

    inject_system_message(&lines.join("\n"))
}

fn handle_stop(payload: &Value) -> Value {
    let continuation_active = payload
        .get("continuationActive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let execution_num = payload
        .get("executionNum")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let termination_reason = payload
        .get("terminationReason")
        .and_then(Value::as_str)
        .unwrap_or("");

    if continuation_active || execution_num > 0 || termination_reason != "NO_TOOL_CALL" {
        return json!({});
    }

    let last_input = payload
        .get("lastUserInput")
        .and_then(Value::as_str)
        .unwrap_or("");
    let explicit_memory_request = is_explicit_memory_request(last_input);

    let (substantive_work, wrote_memory) = payload
        .get("transcriptPath")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(inspect_transcript_last_turn)
        .unwrap_or((false, false));

    if (substantive_work || explicit_memory_request) && !wrote_memory {
        return json!({
            "decision": "continue",
            "reason": "[agent-db memory checkpoint] このターンで今後の別セッションや他エージェント（Codex / Claude Code）にも役立つ決定・ユーザーの好み・環境固有の解決策・継続タスクの状態が生まれていれば、`agent-db_agent-db` MCP の `add_item` / `supersede_item` / `set_state` で簡潔に保存してから完了してください（機密情報は除く）。保存すべき長期情報が特になければ、何も書かずにそのまま回答を完了してください。"
        });
    }

    json!({})
}

fn inspect_transcript_last_turn(path: &str) -> (bool, bool) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return (false, false);
    };

    let entries: Vec<Value> = text
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                None
            } else {
                serde_json::from_str::<Value>(trimmed).ok()
            }
        })
        .collect();

    let start_idx = entries
        .iter()
        .rposition(|v| v.get("type").and_then(Value::as_str) == Some("USER_INPUT"))
        .unwrap_or(0);

    let mut substantive_work = false;
    let mut wrote_memory = false;

    for entry in &entries[start_idx..] {
        if entry.get("type").and_then(Value::as_str) != Some("PLANNER_RESPONSE") {
            continue;
        }
        let Some(tool_calls) = entry.get("tool_calls").and_then(Value::as_array) else {
            continue;
        };

        for tc in tool_calls {
            let name = tc.get("name").and_then(Value::as_str).unwrap_or("");
            let args_str = tc.get("args").map(Value::to_string).unwrap_or_default();

            if (name == "call_mcp_tool"
                && args_str.contains("agent-db")
                && ["add_item", "supersede_item", "archive_item", "set_state"]
                    .iter()
                    .any(|op| args_str.contains(op)))
                || (name == "run_command"
                    && args_str.contains("agent-db")
                    && ["item add", "item supersede", "item archive", "state set"]
                        .iter()
                        .any(|op| args_str.contains(op)))
            {
                wrote_memory = true;
            }

            if matches!(
                name,
                "write_file" | "edit_file" | "replace_file_content" | "multi_replace_file_content"
            ) || (name == "run_command" && !is_pure_readonly_agent_db_cmd(&args_str))
            {
                substantive_work = true;
            }
        }
    }

    (substantive_work, wrote_memory)
}

fn is_pure_readonly_agent_db_cmd(args_str: &str) -> bool {
    if !args_str.contains("agent-db") {
        return false;
    }
    if ["&&", ";", "|", ">"].iter().any(|sep| args_str.contains(sep)) {
        return false;
    }
    [
        "agent-db info",
        "agent-db search",
        "agent-db item get",
        "agent-db state get",
        "agent-db state list",
        "agent-db sessions",
        "agent-db message list",
        "agent-db hook",
    ]
    .iter()
    .any(|prefix| args_str.contains(prefix))
}

fn is_explicit_memory_request(input: &str) -> bool {
    let lower = input.to_lowercase();
    [
        "覚えて",
        "記憶",
        "メモして",
        "remember",
        "save to memory",
        "agent-db",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn log_user_input_deduped(
    db: &mut AgentDb,
    artifact_dir: Option<&str>,
    conversation_id: &str,
    last_input: &str,
    cwd: &str,
) {
    let state_path = artifact_dir.map(|dir| {
        PathBuf::from(dir)
            .join("scratch")
            .join(".agent_db_hook_state.json")
    });

    if let Some(path) = state_path.as_ref()
        && let Ok(raw) = std::fs::read_to_string(path)
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
        && val.get("lastLoggedInput").and_then(Value::as_str) == Some(last_input)
    {
        return;
    }

    let meta = json!({
        "source": "antigravity-hook",
        "cwd": cwd,
    });
    if db
        .append_message(conversation_id, "user", last_input, &meta)
        .is_ok()
        && let Some(path) = state_path.as_ref()
    {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let body = json!({ "lastLoggedInput": last_input });
        if let Ok(serialized) = serde_json::to_string(&body) {
            let _ = std::fs::write(path, serialized);
        }
    }
}

fn extract_project_name(payload: &Value) -> Option<String> {
    let candidate = payload
        .get("workspacePaths")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
        .or_else(|| payload.get("cwd").and_then(Value::as_str))?;

    let trimmed = candidate.trim().trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return None;
    }
    Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| s.chars().count() >= 2)
        .map(ToOwned::to_owned)
}

fn extract_queries(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();

    let whole_len = trimmed.chars().count();
    if (2..=40).contains(&whole_len) && !is_stopword(trimmed) && seen.insert(trimmed.to_lowercase())
    {
        out.push(trimmed.to_string());
    }

    for token in trimmed.split(is_query_separator) {
        let t = token.trim();
        let len = t.chars().count();
        if !(2..=64).contains(&len) || is_stopword(t) {
            continue;
        }
        if seen.insert(t.to_lowercase()) {
            out.push(t.to_string());
            if out.len() >= MAX_QUERIES {
                break;
            }
        }
    }

    out
}

fn is_query_separator(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '。' | '、'
                | '！'
                | '？'
                | '（'
                | '）'
                | '「'
                | '」'
                | '『'
                | '』'
                | '・'
                | '.'
                | ','
                | '!'
                | '?'
                | ':'
                | ';'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '/'
                | '"'
                | '\''
                | '`'
        )
}

fn is_stopword(token: &str) -> bool {
    let lower = token.to_lowercase();
    STOPWORDS.contains(&lower.as_str())
}

fn format_item_line(item: &Item) -> String {
    let src = item.source.as_deref().unwrap_or("-");
    format!(
        "- #{} [{}] ({}): {}",
        item.id,
        item.kind,
        src,
        truncate_chars(&item.content.replace('\n', " "), MAX_ITEM_CHARS)
    )
}

fn truncate_chars(s: &str, max: usize) -> String {
    let count = s.chars().count();
    if count <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

fn inject_system_message(text: &str) -> Value {
    json!({
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": text
                }
            }
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!("agent-db-hook-{label}-{nanos}"))
    }

    #[test]
    fn session_start_injects_project_and_recent_memories() {
        let mut db = AgentDb::open_in_memory(4).unwrap();

        // Empty DB produces {}
        let empty = handle_hook(
            &mut db,
            HookEvent::SessionStart,
            &json!({ "workspacePaths": ["/tmp/myproj"] }),
        );
        assert_eq!(empty, json!({}));

        db.add_item(
            "memory",
            Some("myproj"),
            "myproj では SQLite + FTS5 を使う方針",
            &json!({}),
            None,
        )
        .unwrap();
        db.set_state("myproj.phase", &json!("beta")).unwrap();

        let resp = handle_hook(
            &mut db,
            HookEvent::SessionStart,
            &json!({ "workspacePaths": ["/Users/dev/myproj"] }),
        );
        let msg = resp["injectSteps"][0]["systemMessage"]["systemMessage"]
            .as_str()
            .unwrap();
        assert!(msg.contains("[agent-db session recall]"));
        assert!(msg.contains("project: myproj"));
        assert!(msg.contains("SQLite + FTS5"));
        assert!(msg.contains("myproj.phase"));
    }

    #[test]
    fn pre_invocation_recalls_and_logs_only_on_invocation_zero() {
        let mut db = AgentDb::open_in_memory(4).unwrap();
        let artifact_dir = unique_temp_dir("pre");

        db.add_item(
            "memory",
            Some("setup"),
            "リリースビルドは cargo install --path . で反映する",
            &json!({}),
            None,
        )
        .unwrap();

        let payload0 = json!({
            "invocationNum": 0,
            "conversationId": "conv-1",
            "lastUserInput": "cargo install の手順を教えて",
            "cwd": "/tmp/agent-db",
            "artifactDirectoryPath": artifact_dir.display().to_string()
        });

        let resp0 = handle_hook(&mut db, HookEvent::PreInvocation, &payload0);
        let msg = resp0["injectSteps"][0]["systemMessage"]["systemMessage"]
            .as_str()
            .unwrap();
        assert!(msg.contains("[agent-db relevant memories]"));
        assert!(msg.contains("cargo install --path ."));

        // Follow-up invocationNum=1 must return {}
        let mut payload1 = payload0.clone();
        payload1["invocationNum"] = json!(1);
        assert_eq!(
            handle_hook(&mut db, HookEvent::PreInvocation, &payload1),
            json!({})
        );

        // User message logged once
        let msgs = db.recent_messages("conv-1", 10).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "user");

        // Re-running with same lastUserInput doesn't duplicate the log entry
        let _ = handle_hook(&mut db, HookEvent::PreInvocation, &payload0);
        assert_eq!(db.recent_messages("conv-1", 10).unwrap().len(), 1);

        let _ = std::fs::remove_dir_all(&artifact_dir);
    }

    #[test]
    fn stop_triggers_checkpoint_only_when_substantive_and_unwritten() {
        let dir = unique_temp_dir("stop");
        std::fs::create_dir_all(&dir).unwrap();
        let transcript = dir.join("transcript.jsonl");

        // 1. Trivial Q&A -> {}
        std::fs::write(
            &transcript,
            [
                json!({"type": "USER_INPUT", "content": "こんにちは"}).to_string(),
                json!({"type": "PLANNER_RESPONSE", "content": "こんにちは！"}).to_string(),
            ]
            .join("\n"),
        )
        .unwrap();
        let qa = handle_hook(
            &mut AgentDb::open_in_memory(4).unwrap(),
            HookEvent::Stop,
            &json!({
                "continuationActive": false,
                "executionNum": 0,
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": transcript.display().to_string(),
                "lastUserInput": "こんにちは"
            }),
        );
        assert_eq!(qa, json!({}));

        // 2. Substantive edit without agent-db write -> continue
        std::fs::write(
            &transcript,
            [
                json!({"type": "USER_INPUT", "content": "実装して"}).to_string(),
                json!({
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "edit_file", "args": {"Path": "/tmp/a.rs"}}]
                })
                .to_string(),
            ]
            .join("\n"),
        )
        .unwrap();
        let edit_unwritten = handle_hook(
            &mut AgentDb::open_in_memory(4).unwrap(),
            HookEvent::Stop,
            &json!({
                "continuationActive": false,
                "executionNum": 0,
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": transcript.display().to_string(),
                "lastUserInput": "実装して"
            }),
        );
        assert_eq!(edit_unwritten["decision"], "continue");

        // 3. continuationActive: true -> {} (no infinite loop)
        let cont = handle_hook(
            &mut AgentDb::open_in_memory(4).unwrap(),
            HookEvent::Stop,
            &json!({
                "continuationActive": true,
                "executionNum": 1,
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": transcript.display().to_string(),
                "lastUserInput": "実装して"
            }),
        );
        assert_eq!(cont, json!({}));

        // 4. Substantive edit WITH call_mcp_tool add_item -> {}
        std::fs::write(
            &transcript,
            [
                json!({"type": "USER_INPUT", "content": "実装して"}).to_string(),
                json!({
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "edit_file", "args": {"Path": "/tmp/a.rs"}},
                        {"name": "call_mcp_tool", "args": {"ServerName": "\"agent-db_agent-db\"", "ToolName": "\"add_item\""}}
                    ]
                })
                .to_string(),
            ]
            .join("\n"),
        )
        .unwrap();
        let edit_written = handle_hook(
            &mut AgentDb::open_in_memory(4).unwrap(),
            HookEvent::Stop,
            &json!({
                "continuationActive": false,
                "executionNum": 0,
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": transcript.display().to_string(),
                "lastUserInput": "実装して"
            }),
        );
        assert_eq!(edit_written, json!({}));

        // 5. Explicit memory request without write -> continue
        std::fs::write(
            &transcript,
            [
                json!({"type": "USER_INPUT", "content": "この方針を覚えておいて"}).to_string(),
                json!({"type": "PLANNER_RESPONSE", "content": "わかりました"}).to_string(),
            ]
            .join("\n"),
        )
        .unwrap();
        let explicit = handle_hook(
            &mut AgentDb::open_in_memory(4).unwrap(),
            HookEvent::Stop,
            &json!({
                "continuationActive": false,
                "executionNum": 0,
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": transcript.display().to_string(),
                "lastUserInput": "この方針を覚えておいて"
            }),
        );
        assert_eq!(explicit["decision"], "continue");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
