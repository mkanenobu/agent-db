use std::io::{BufRead, Write};

use agent_db::AgentDb;
use serde_json::{Value, json};

const SUPPORTED_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

pub fn run_stdio(db: &mut AgentDb) -> std::io::Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    run_loop(db, stdin.lock(), stdout.lock())
}

pub fn run_loop<R: BufRead, W: Write>(
    db: &mut AgentDb,
    reader: R,
    mut writer: W,
) -> std::io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                write_json(
                    &mut writer,
                    &jsonrpc_error(Value::Null, -32700, format!("Parse error: {err}")),
                )?;
                continue;
            }
        };

        if let Some(resp) = handle_message(db, msg) {
            write_json(&mut writer, &resp)?;
        }
    }
    Ok(())
}

fn write_json<W: Write>(writer: &mut W, value: &Value) -> std::io::Result<()> {
    serde_json::to_writer(&mut *writer, value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    writer.write_all(b"\n")?;
    writer.flush()
}

fn handle_message(db: &mut AgentDb, msg: Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = match msg.get("method").and_then(Value::as_str) {
        Some(m) => m,
        None => {
            // id がある不正リクエストのみエラー返却
            return id.map(|id| jsonrpc_error(id, -32600, "Invalid Request: missing method".into()));
        }
    };
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notification (id がない) は応答を返さない
    let id = id?;

    match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let version = if SUPPORTED_VERSIONS.contains(&requested) {
                requested
            } else {
                DEFAULT_PROTOCOL_VERSION
            };
            Some(jsonrpc_ok(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": {
                            "listChanged": false
                        }
                    },
                    "serverInfo": {
                        "name": "agent-db",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ))
        }
        "ping" => Some(jsonrpc_ok(id, json!({}))),
        "tools/list" => Some(jsonrpc_ok(id, json!({ "tools": tool_definitions(db.embedding_dim()) }))),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(jsonrpc_error(
                    id,
                    -32602,
                    "Invalid params: missing tool 'name'".into(),
                ));
            };
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match call_tool(db, name, &args) {
                Ok(result) => {
                    let text = serde_json::to_string_pretty(&result).unwrap_or_else(|_| "{}".into());
                    Some(jsonrpc_ok(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "isError": false
                        }),
                    ))
                }
                Err(ToolError::UnknownTool(tool)) => Some(jsonrpc_error(
                    id,
                    -32601,
                    format!("Unknown tool: {tool}"),
                )),
                Err(ToolError::Execution(err_msg)) => Some(jsonrpc_ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": err_msg }],
                        "isError": true
                    }),
                )),
            }
        }
        _ => Some(jsonrpc_error(
            id,
            -32601,
            format!("Method not found: {method}"),
        )),
    }
}

enum ToolError {
    UnknownTool(String),
    Execution(String),
}

fn call_tool(db: &mut AgentDb, name: &str, args: &Value) -> Result<Value, ToolError> {
    match name {
        "append_message" => {
            let session_id = req_str(args, "session_id")?;
            let role = req_str(args, "role")?;
            let content = req_str(args, "content")?;
            let meta = args.get("meta").cloned().unwrap_or_else(|| json!({}));
            let id = db
                .append_message(session_id, role, content, &meta)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "id": id }))
        }
        "recent_messages" => {
            let session_id = req_str(args, "session_id")?;
            let limit = opt_usize(args, "limit", 20);
            let messages = db
                .recent_messages(session_id, limit)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "messages": messages }))
        }
        "list_sessions" => {
            let limit = opt_usize(args, "limit", 20);
            let sessions = db
                .list_sessions(limit)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "sessions": sessions }))
        }
        "add_item" => {
            let kind = opt_str(args, "kind").unwrap_or("memory");
            let source = opt_str(args, "source");
            let content = req_str(args, "content")?;
            let meta = args.get("meta").cloned().unwrap_or_else(|| json!({}));
            let embedding = opt_f32_vec(args, "embedding")?;
            let id = db
                .add_item(kind, source, content, &meta, embedding.as_deref())
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "id": id }))
        }
        "get_item" => {
            let id = req_i64(args, "id")?;
            let item = db
                .get_item(id)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "item": item }))
        }
        "supersede_item" => {
            let old_id = req_i64(args, "old_id")?;
            let kind = opt_str(args, "kind").unwrap_or("memory");
            let source = opt_str(args, "source");
            let content = req_str(args, "content")?;
            let meta = args.get("meta").cloned().unwrap_or_else(|| json!({}));
            let embedding = opt_f32_vec(args, "embedding")?;
            let new_id = db
                .supersede_item(old_id, kind, source, content, &meta, embedding.as_deref())
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "old_id": old_id, "new_id": new_id }))
        }
        "archive_item" => {
            let id = req_i64(args, "id")?;
            db.archive_item(id)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "archived": true, "id": id }))
        }
        "search" => {
            let query = opt_str(args, "query");
            let embedding = opt_f32_vec(args, "embedding")?;
            if query.is_none() && embedding.is_none() {
                return Err(ToolError::Execution(
                    "Provide at least one of 'query' or 'embedding'".into(),
                ));
            }
            let kind = opt_str(args, "kind");
            let limit = opt_usize(args, "limit", 10);
            let hits = db
                .search_hybrid(query, embedding.as_deref(), kind, limit)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "hits": hits }))
        }
        "set_state" => {
            let key = req_str(args, "key")?;
            let value = args
                .get("value")
                .ok_or_else(|| ToolError::Execution("Missing required field 'value'".into()))?;
            db.set_state(key, value)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "ok": true, "key": key }))
        }
        "get_state" => {
            let key = req_str(args, "key")?;
            let value: Option<Value> = db
                .get_state(key)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "key": key, "value": value }))
        }
        "delete_state" => {
            let key = req_str(args, "key")?;
            let deleted = db
                .delete_state(key)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "deleted": deleted, "key": key }))
        }
        "list_states" => {
            let prefix = opt_str(args, "prefix");
            let limit = opt_usize(args, "limit", 50);
            let states = db
                .list_states(prefix, limit)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            Ok(json!({ "states": states }))
        }
        other => Err(ToolError::UnknownTool(other.to_string())),
    }
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, ToolError> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ToolError::Execution(format!("Missing or invalid string field '{key}'")))
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn req_i64(args: &Value, key: &str) -> Result<i64, ToolError> {
    args.get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| ToolError::Execution(format!("Missing or invalid integer field '{key}'")))
}

fn opt_usize(args: &Value, key: &str, default: usize) -> usize {
    args.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(default)
}

fn opt_f32_vec(args: &Value, key: &str) -> Result<Option<Vec<f32>>, ToolError> {
    let Some(val) = args.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| ToolError::Execution(format!("Field '{key}' must be an array of numbers")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let num = item
            .as_f64()
            .ok_or_else(|| ToolError::Execution(format!("Field '{key}' must contain only numbers")))?;
        out.push(num as f32);
    }
    Ok(Some(out))
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i32, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn tool_definitions(embedding_dim: usize) -> Value {
    let emb_desc = format!("Optional embedding vector of length {embedding_dim}.");
    json!([
        {
            "name": "append_message",
            "description": "Append a conversation or tool message to a session.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": { "type": "string" },
                    "role": { "type": "string", "description": "user / assistant / tool / system" },
                    "content": { "type": "string" },
                    "meta": { "type": "object", "description": "Arbitrary JSON metadata" }
                },
                "required": ["session_id", "role", "content"]
            }
        },
        {
            "name": "recent_messages",
            "description": "Fetch the most recent messages for a session in chronological order.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "default": 20 }
                },
                "required": ["session_id"]
            }
        },
        {
            "name": "list_sessions",
            "description": "List recent conversation sessions with message counts and timestamps.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "default": 20 }
                }
            }
        },
        {
            "name": "add_item",
            "description": "Store a long-term memory, note, or knowledge chunk with optional embedding.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "default": "memory", "description": "e.g. memory, doc_chunk, note" },
                    "source": { "type": "string", "description": "Origin file path, URL, or session_id" },
                    "content": { "type": "string" },
                    "meta": { "type": "object" },
                    "embedding": { "type": "array", "items": { "type": "number" }, "description": emb_desc }
                },
                "required": ["content"]
            }
        },
        {
            "name": "get_item",
            "description": "Fetch a stored memory/knowledge item by ID.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "integer" }
                },
                "required": ["id"]
            }
        },
        {
            "name": "supersede_item",
            "description": "Replace an existing memory with a newer version while preserving lineage (superseded_by).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "old_id": { "type": "integer" },
                    "kind": { "type": "string", "default": "memory" },
                    "source": { "type": "string" },
                    "content": { "type": "string" },
                    "meta": { "type": "object" },
                    "embedding": { "type": "array", "items": { "type": "number" }, "description": emb_desc }
                },
                "required": ["old_id", "content"]
            }
        },
        {
            "name": "archive_item",
            "description": "Soft-delete an item so it no longer appears in search results.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "integer" }
                },
                "required": ["id"]
            }
        },
        {
            "name": "search",
            "description": "Hybrid search across stored items using Japanese-ready FTS5, sqlite-vec vector search, or both fused with RRF.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Full-text search query" },
                    "embedding": { "type": "array", "items": { "type": "number" }, "description": emb_desc },
                    "kind": { "type": "string", "description": "Optional filter by item kind" },
                    "limit": { "type": "integer", "minimum": 1, "default": 10 }
                }
            }
        },
        {
            "name": "set_state",
            "description": "Set a JSON value by key in the agent key-value state store.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": { "type": "string" },
                    "value": { "description": "Any valid JSON value" }
                },
                "required": ["key", "value"]
            }
        },
        {
            "name": "get_state",
            "description": "Get a JSON value by key from the agent key-value state store.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": { "type": "string" }
                },
                "required": ["key"]
            }
        },
        {
            "name": "delete_state",
            "description": "Delete a key from the agent key-value state store.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": { "type": "string" }
                },
                "required": ["key"]
            }
        },
        {
            "name": "list_states",
            "description": "List stored key-value state entries, optionally filtered by key prefix.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prefix": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "default": 50 }
                }
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn mcp_stdio_end_to_end() {
        let mut db = AgentDb::open_in_memory(4).unwrap();
        let input = [
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"add_item","arguments":{"kind":"memory","content":"RustでMCPサーバーを実装する","embedding":[1.0,0.0,0.0,0.0]}}}),
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"search","arguments":{"query":"MCPサーバー","embedding":[0.9,0.1,0.0,0.0],"limit":5}}}),
            json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"set_state","arguments":{"key":"mode","value":{"active":true}}}}),
            json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"get_state","arguments":{"key":"mode"}}}),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");

        let mut output = Vec::new();
        run_loop(&mut db, Cursor::new(input), &mut output).unwrap();

        let responses: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        // notification は応答しないので計 6 レスポンス
        assert_eq!(responses.len(), 6);
        assert_eq!(responses[0]["result"]["protocolVersion"], "2025-03-26");
        assert!(responses[1]["result"]["tools"].as_array().unwrap().len() >= 10);

        let search_text = responses[3]["result"]["content"][0]["text"].as_str().unwrap();
        let search_json: Value = serde_json::from_str(search_text).unwrap();
        assert_eq!(search_json["hits"].as_array().unwrap().len(), 1);
        assert_eq!(search_json["hits"][0]["fts_rank"], 1);
        assert_eq!(search_json["hits"][0]["vec_rank"], 1);

        let state_text = responses[5]["result"]["content"][0]["text"].as_str().unwrap();
        let state_json: Value = serde_json::from_str(state_text).unwrap();
        assert_eq!(state_json["value"]["active"], true);
    }
}
