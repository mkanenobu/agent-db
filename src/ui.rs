use std::collections::HashMap;
use std::path::Path;
use std::process::{Command, Stdio};

use agent_db::AgentDb;
use serde_json::{Value, json};
use tiny_http::{Header, Response, Server, StatusCode};

const INDEX_HTML: &str = include_str!("ui.html");

pub struct HttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl HttpResponse {
    fn html(status: u16, body: &str) -> Self {
        Self {
            status,
            content_type: "text/html; charset=utf-8",
            body: body.as_bytes().to_vec(),
        }
    }

    fn json(status: u16, value: &Value) -> Self {
        let body = serde_json::to_vec(value)
            .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}").into_bytes());
        Self {
            status,
            content_type: "application/json; charset=utf-8",
            body,
        }
    }

    fn error(status: u16, message: impl Into<String>) -> Self {
        Self::json(status, &json!({ "error": message.into() }))
    }
}

pub fn run_ui(
    db: &AgentDb,
    db_path: &Path,
    host: &str,
    port: u16,
    open_browser: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let addr = format!("{host}:{port}");
    let server = Server::http(&addr)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::AddrInUse, format!("{addr}: {e}")))?;

    let url = browser_url(host, port);
    println!("agent-db debug UI listening on {url}");
    println!(
        "database: {} (embedding_dim: {})",
        db_path.display(),
        db.embedding_dim()
    );

    if open_browser
        && let Err(err) = open_in_browser(&url)
    {
        eprintln!("warning: failed to open browser automatically: {err}");
    }

    for request in server.incoming_requests() {
        let resp = route_request(db, db_path, request.method().as_str(), request.url());
        let mut http_resp =
            Response::from_data(resp.body).with_status_code(StatusCode(resp.status));
        if let Ok(h) = Header::from_bytes(&b"Content-Type"[..], resp.content_type.as_bytes()) {
            http_resp.add_header(h);
        }
        if let Ok(h) = Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]) {
            http_resp.add_header(h);
        }
        let _ = request.respond(http_resp);
    }

    Ok(())
}

fn browser_url(host: &str, port: u16) -> String {
    match host {
        "0.0.0.0" => format!("http://127.0.0.1:{port}"),
        "::" | "[::]" => format!("http://[::1]:{port}"),
        h if h.contains(':') && !h.starts_with('[') => format!("http://[{h}]:{port}"),
        h => format!("http://{h}:{port}"),
    }
}

fn open_in_browser(url: &str) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(url);
        c
    };

    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    };

    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };

    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(())
}

pub fn route_request(db: &AgentDb, db_path: &Path, method: &str, raw_url: &str) -> HttpResponse {
    if method != "GET" {
        return HttpResponse::error(405, "method not allowed (read-only debug UI)");
    }

    let (path, query_str) = match raw_url.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_url, ""),
    };
    let params = parse_query(query_str);

    match path {
        "/" => HttpResponse::html(200, INDEX_HTML),
        "/api/info" => handle_info(db, db_path),
        "/api/items" => handle_items(db, &params),
        "/api/sessions" => handle_sessions(db, &params),
        "/api/messages" => handle_messages(db, &params),
        "/api/states" => handle_states(db, &params),
        _ => {
            if let Some(id_str) = path.strip_prefix("/api/items/") {
                handle_item_detail(db, id_str)
            } else {
                HttpResponse::error(404, "not found")
            }
        }
    }
}

fn handle_info(db: &AgentDb, db_path: &Path) -> HttpResponse {
    let db_size_bytes = std::fs::metadata(db_path).map(|m| m.len()).unwrap_or(0);
    match db.stats() {
        Ok(stats) => HttpResponse::json(
            200,
            &json!({
                "db_path": db_path.display().to_string(),
                "db_size_bytes": db_size_bytes,
                "embedding_dim": db.embedding_dim(),
                "stats": stats,
            }),
        ),
        Err(err) => HttpResponse::error(500, err.to_string()),
    }
}

fn handle_items(db: &AgentDb, params: &HashMap<String, String>) -> HttpResponse {
    let q = params.get("q").map(|s| s.trim()).filter(|s| !s.is_empty());
    let kind = params
        .get("kind")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let include_inactive = parse_bool(params.get("include_inactive").map(String::as_str));
    let limit = parse_usize(params.get("limit").map(String::as_str), 50).clamp(1, 200);
    let offset = parse_usize(params.get("offset").map(String::as_str), 0);

    if let Some(query) = q {
        match db.search_items_debug(query, kind, include_inactive, limit) {
            Ok(items) => HttpResponse::json(
                200,
                &json!({
                    "mode": "search",
                    "query": query,
                    "items": items,
                }),
            ),
            Err(err) => HttpResponse::error(500, err.to_string()),
        }
    } else {
        match db.list_items(kind, include_inactive, limit, offset) {
            Ok(items) => HttpResponse::json(
                200,
                &json!({
                    "mode": "list",
                    "limit": limit,
                    "offset": offset,
                    "items": items,
                }),
            ),
            Err(err) => HttpResponse::error(500, err.to_string()),
        }
    }
}

fn handle_item_detail(db: &AgentDb, id_str: &str) -> HttpResponse {
    let Ok(id) = id_str.parse::<i64>() else {
        return HttpResponse::error(400, "invalid item id");
    };
    match db.get_item_detail(id) {
        Ok(Some(detail)) => match serde_json::to_value(detail) {
            Ok(val) => HttpResponse::json(200, &val),
            Err(err) => HttpResponse::error(500, err.to_string()),
        },
        Ok(None) => HttpResponse::error(404, "item not found"),
        Err(err) => HttpResponse::error(500, err.to_string()),
    }
}

fn handle_sessions(db: &AgentDb, params: &HashMap<String, String>) -> HttpResponse {
    let limit = parse_usize(params.get("limit").map(String::as_str), 50).clamp(1, 200);
    match db.list_sessions(limit) {
        Ok(sessions) => HttpResponse::json(200, &json!({ "sessions": sessions })),
        Err(err) => HttpResponse::error(500, err.to_string()),
    }
}

fn handle_messages(db: &AgentDb, params: &HashMap<String, String>) -> HttpResponse {
    let Some(session_id) = params
        .get("session_id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    else {
        return HttpResponse::error(400, "missing required query parameter 'session_id'");
    };
    let limit = parse_usize(params.get("limit").map(String::as_str), 100).clamp(1, 500);
    match db.recent_messages(session_id, limit) {
        Ok(messages) => HttpResponse::json(
            200,
            &json!({
                "session_id": session_id,
                "messages": messages,
            }),
        ),
        Err(err) => HttpResponse::error(500, err.to_string()),
    }
}

fn handle_states(db: &AgentDb, params: &HashMap<String, String>) -> HttpResponse {
    let prefix = params
        .get("prefix")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let limit = parse_usize(params.get("limit").map(String::as_str), 100).clamp(1, 500);
    match db.list_states(prefix, limit) {
        Ok(states) => HttpResponse::json(200, &json!({ "states": states })),
        Err(err) => HttpResponse::error(500, err.to_string()),
    }
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_bool(raw: Option<&str>) -> bool {
    matches!(raw, Some("1") | Some("true") | Some("TRUE") | Some("yes"))
}

fn parse_usize(raw: Option<&str>, default: usize) -> usize {
    raw.and_then(|s| s.parse::<usize>().ok()).unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_json(resp: &HttpResponse) -> Value {
        serde_json::from_slice(&resp.body).unwrap()
    }

    #[test]
    fn browser_url_normalizes_wildcard_and_ipv6_hosts() {
        assert_eq!(browser_url("127.0.0.1", 7878), "http://127.0.0.1:7878");
        assert_eq!(browser_url("localhost", 8080), "http://localhost:8080");
        assert_eq!(browser_url("0.0.0.0", 7878), "http://127.0.0.1:7878");
        assert_eq!(browser_url("::", 7878), "http://[::1]:7878");
        assert_eq!(browser_url("[::]", 7878), "http://[::1]:7878");
        assert_eq!(browser_url("::1", 7878), "http://[::1]:7878");
    }

    #[test]
    fn percent_decode_handles_utf8_and_plus() {
        assert_eq!(percent_decode("%E9%95%B7%E6%9C%9F%E8%A8%98%E6%86%B6"), "長期記憶");
        assert_eq!(percent_decode("hello+world%21"), "hello world!");
        assert_eq!(percent_decode("100%ZZ"), "100%ZZ");
    }

    #[test]
    fn routes_cover_all_read_only_endpoints() {
        let mut db = AgentDb::open_in_memory(4).unwrap();
        let db_path = Path::new("/tmp/nonexistent-agent-db-test.db");

        db.append_message("sess-1", "user", "テストメッセージ", &json!({"n": 1}))
            .unwrap();
        db.set_state("ui.theme", &json!("dark")).unwrap();
        let id1 = db
            .add_item(
                "memory",
                Some("sess-1"),
                "旧い長期記憶",
                &json!({"v": 1}),
                Some(&[1.0, 0.0, 0.0, 0.0]),
            )
            .unwrap();
        let id2 = db
            .supersede_item(
                id1,
                "memory",
                Some("sess-1"),
                "新しい長期記憶",
                &json!({"v": 2}),
                Some(&[0.9, 0.1, 0.0, 0.0]),
            )
            .unwrap();

        // HTML index
        let index = route_request(&db, db_path, "GET", "/");
        assert_eq!(index.status, 200);
        assert!(index.content_type.starts_with("text/html"));
        assert!(String::from_utf8(index.body).unwrap().contains("agent-db"));

        // Non-GET rejected
        let post = route_request(&db, db_path, "POST", "/api/items");
        assert_eq!(post.status, 405);

        // Info
        let info = route_request(&db, db_path, "GET", "/api/info");
        assert_eq!(info.status, 200);
        let info_json = parse_json(&info);
        assert_eq!(info_json["embedding_dim"], 4);
        assert_eq!(info_json["stats"]["active_items"], 1);
        assert_eq!(info_json["stats"]["archived_items"], 1);
        assert_eq!(info_json["stats"]["sessions"], 1);
        assert_eq!(info_json["stats"]["states"], 1);

        // Items list (active only vs include_inactive)
        let list_active = parse_json(&route_request(&db, db_path, "GET", "/api/items"));
        assert_eq!(list_active["mode"], "list");
        assert_eq!(list_active["items"].as_array().unwrap().len(), 1);
        assert_eq!(list_active["items"][0]["item"]["id"], id2);

        let list_all = parse_json(&route_request(
            &db,
            db_path,
            "GET",
            "/api/items?include_inactive=true",
        ));
        assert_eq!(list_all["items"].as_array().unwrap().len(), 2);

        // Items search with Japanese percent-encoded query ("長期記憶")
        let search_resp = parse_json(&route_request(
            &db,
            db_path,
            "GET",
            "/api/items?q=%E9%95%B7%E6%9C%9F%E8%A8%98%E6%86%B6",
        ));
        assert_eq!(search_resp["mode"], "search");
        assert_eq!(search_resp["query"], "長期記憶");
        assert_eq!(search_resp["items"].as_array().unwrap().len(), 1);
        assert_eq!(search_resp["items"][0]["item"]["id"], id2);

        // Item detail with lineage
        let detail = parse_json(&route_request(
            &db,
            db_path,
            "GET",
            &format!("/api/items/{id2}"),
        ));
        assert_eq!(detail["has_embedding"], true);
        assert_eq!(detail["supersedes"], json!([id1]));

        assert_eq!(route_request(&db, db_path, "GET", "/api/items/999").status, 404);
        assert_eq!(route_request(&db, db_path, "GET", "/api/items/abc").status, 400);

        // Sessions & Messages
        let sessions = parse_json(&route_request(&db, db_path, "GET", "/api/sessions"));
        assert_eq!(sessions["sessions"][0]["session_id"], "sess-1");

        assert_eq!(route_request(&db, db_path, "GET", "/api/messages").status, 400);
        let msgs = parse_json(&route_request(
            &db,
            db_path,
            "GET",
            "/api/messages?session_id=sess-1",
        ));
        assert_eq!(msgs["messages"][0]["content"], "テストメッセージ");

        // States
        let states = parse_json(&route_request(&db, db_path, "GET", "/api/states?prefix=ui."));
        assert_eq!(states["states"][0]["key"], "ui.theme");
        assert_eq!(states["states"][0]["value"], "dark");

        // Unknown path
        assert_eq!(route_request(&db, db_path, "GET", "/api/nope").status, 404);
    }
}
