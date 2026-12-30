# agent-db

An ultra-lightweight, fast local database for AI agents (**Rust CLI tool / MCP server / library**).

Statically bundles **SQLite (bundled) + FTS5 (`trigram` tokenizer for Japanese/CJK support) + `sqlite-vec`** into a single binary, so it runs out of the box with no external server or `.dylib` / `.so` setup.

## Key Features

- **Single shared database by default**: Stores all memories at one fixed path (`~/.local/share/agent-db/agent.db`, or `$XDG_DATA_HOME/agent-db/agent.db` when `$XDG_DATA_HOME` is set). Regardless of which directory you launch the CLI or MCP server from, it reads and writes the same memory store (override anytime with `--db` or `AGENT_DB_PATH`).
- **Zero-config, single file**: No server required—conversation history, long-term memory, vectors, and key-value state live in a single `.db` file (parent directories are created automatically).
- **Hybrid search (RRF)**: Combines Japanese/CJK-ready FTS5 full-text search (with automatic `LIKE` fallback for queries of 2 characters or fewer) and `sqlite-vec` KNN vector search using Reciprocal Rank Fusion.
- **Memory versioning**: `supersede` replaces outdated memories without overwriting them, preserving lineage via `superseded_by`.
- **Tuned defaults applied automatically**: `WAL` journal mode, `synchronous=NORMAL`, `temp_store=MEMORY`, `mmap_size=256MB`, and `busy_timeout=5000`.
- **Dual CLI & MCP interface**: Use the same binary directly from the shell or attach it to any MCP client over stdio.

---

## Build & Install

Prerequisite: Rust toolchain (`cargo`)

```bash
# Build release binary (outputs ./target/release/agent-db)
cargo build --release

# Install into your PATH (~/.cargo/bin)
cargo install --path .
```

Run tests:

```bash
cargo test
```

---

## CLI Usage

All CLI commands print JSON to stdout, making them easy to pipe into tools like `jq`.

### Global Options & Environment Variables

By default, `agent-db` uses the single fixed database at **`~/.local/share/agent-db/agent.db`** (or `$XDG_DATA_HOME/agent-db/agent.db` when `$XDG_DATA_HOME` is set). You do not need to pass `--db` for normal usage.

| Option | Env Var | Default | Description |
|---|---|---|---|
| `--db <PATH>` | `AGENT_DB_PATH` | `~/.local/share/agent-db/agent.db` | Optional override to use a different DB file |
| `--dim <N>` | `AGENT_DB_DIM` | `1536` | Embedding dimension when creating a new DB (auto-detected on existing DBs) |
| `--compact` | — | `false` | Print compact single-line JSON instead of pretty JSON |

Inspect the resolved DB path and configuration:

```bash
agent-db info
```

### 1. Conversation & Tool History (`message` / `sessions`)

```bash
# Append a message (written to the default single DB)
agent-db message add \
  --session sess-1 \
  --role user \
  "Let's decide on the DB architecture for our local AI agent"

# Append with JSON metadata
agent-db message add \
  -s sess-1 \
  -r assistant \
  --meta '{"model":"local-agent","tokens":42}' \
  "SQLite + FTS5 + sqlite-vec is the fastest and simplest option."

# Fetch recent messages for a session (chronological: oldest -> newest)
agent-db message list -s sess-1 --limit 20

# List sessions
agent-db sessions --limit 20
```

### 2. Long-Term Memory & Knowledge (`item`)

```bash
# Save text only (automatically indexed for FTS5 full-text search)
agent-db item add \
  --kind memory \
  --source sess-1 \
  --meta '{"confidence":0.95}' \
  "Primary language is Rust. Prefer self-contained local setups."

# Save with an embedding vector (length must match the DB's embedding dimension)
agent-db item add \
  --kind doc_chunk \
  --source docs/arch.md \
  --embedding '[0.9, 0.1, ...]' \
  "Enabling WAL mode significantly speeds up SQLite reads."

# Get an item by ID
agent-db item get 1

# Replace an existing memory with a new version while keeping lineage
agent-db item supersede 1 \
  --kind memory \
  --source sess-2 \
  "Primary language is Rust. Adopted SQLite + FTS5 + sqlite-vec."

# Soft-delete (keeps history while excluding from search results)
agent-db item archive 2
```

### 3. Search (`search`)

Supports text-only (FTS5 with Japanese/CJK `trigram` tokenizer), vector-only (`sqlite-vec`), or hybrid search (RRF fusion).

```bash
# Full-text search
agent-db search --query "agent" --limit 5

# Filter by kind
agent-db search -q "SQLite" -k memory -l 10

# Hybrid search (FTS5 + vector search fused with RRF)
agent-db search \
  --query "fast" \
  --embedding '[0.85, 0.15, ...]' \
  --limit 5
```

### 4. Key-Value State Store (`state`)

Store arbitrary JSON values by key (e.g., task progress, flags, or settings).

```bash
# Save a value (falls back to a JSON string if the input is not valid JSON)
agent-db state set current_task '{"step":2,"status":"running"}'
agent-db state set last_session sess-1

# Retrieve a value
agent-db state get current_task

# List keys (optionally filtered by prefix)
agent-db state list --prefix current_ --limit 50

# Delete a key
agent-db state delete current_task
```

> To isolate a test or project temporarily, pass `--db ./other.db` or set `AGENT_DB_PATH=./other.db`.

---

## MCP Server Usage

Start the **Model Context Protocol (JSON-RPC 2.0 over stdio)** server with the `mcp` subcommand. It opens the same default single DB, so memories saved from the CLI and memories saved via MCP are automatically unified in one place.

```bash
agent-db mcp
```

### MCP Client Configuration

Add the following to the MCP configuration file for Claude Desktop, Cursor, Antigravity, etc. (no DB path argument needed):

```json
{
  "mcpServers": {
    "agent-db": {
      "command": "/path/to/agent-db/target/release/agent-db",
      "args": ["mcp"]
    }
  }
}
```

> If you installed the binary with `cargo install --path .`, you can use `"command": "agent-db"`.

To explicitly point the MCP server at a custom DB path, pass `--db` or set `AGENT_DB_PATH`:

```json
{
  "mcpServers": {
    "agent-db": {
      "command": "agent-db",
      "args": ["mcp"],
      "env": {
        "AGENT_DB_PATH": "/path/to/custom.db",
        "AGENT_DB_DIM": "1536"
      }
    }
  }
}
```

### Available MCP Tools (12)

| Tool | Arguments | Description |
|---|---|---|
| `append_message` | `session_id`, `role`, `content`, `meta?` | Append a conversation or tool message to a session |
| `recent_messages` | `session_id`, `limit?` | Fetch recent messages for a session in chronological order |
| `list_sessions` | `limit?` | List sessions with message counts and last update timestamps |
| `add_item` | `content`, `kind?`, `source?`, `meta?`, `embedding?` | Store a long-term memory, note, or knowledge chunk |
| `get_item` | `id` | Fetch an item by ID |
| `supersede_item` | `old_id`, `content`, `kind?`, `source?`, `meta?`, `embedding?` | Replace an item with a newer version while preserving lineage |
| `archive_item` | `id` | Soft-delete an item (excluded from search results) |
| `search` | `query?`, `embedding?`, `kind?`, `limit?` | Full-text (FTS5), vector (`sqlite-vec`), or hybrid (RRF) search |
| `set_state` | `key`, `value` | Save an arbitrary JSON value in the key-value store |
| `get_state` | `key` | Retrieve a value from the key-value store |
| `delete_state` | `key` | Delete a key from the key-value store |
| `list_states` | `prefix?`, `limit?` | List stored state entries |

### Manual stdio Smoke Test

Pipe JSON-RPC requests directly from your terminal to verify the server:

```bash
printf '%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  | agent-db --db ./test.db mcp
```

---

## Debug Web UI

Start a local, read-only web UI for browsing and searching stored items, sessions/messages, and key-value state entries. By default, it automatically opens the URL in your OS default browser (`open` on macOS, `xdg-open` on Linux, `start` on Windows):

```bash
agent-db ui
# Default URL: http://127.0.0.1:7878
```

Customize bind address, port, target database, or disable auto-opening:

```bash
agent-db --db /path/to/custom.db ui --host 127.0.0.1 --port 8080 --no-open
```

Features:
- **Items & Search**: Instant Japanese/CJK-ready search (`FTS5 trigram` + short-query `LIKE` fallback), filter by `kind`, toggle archived/superseded items, inspect full content and JSON metadata, and click through `Supersedes` / `Superseded by` lineage links.
- **Sessions & Messages**: Browse sessions and inspect chronological message feeds with role badges and collapsible metadata JSON.
- **State (KV)**: Filter key-value entries by prefix and inspect formatted JSON values.

Read-only JSON endpoints (`GET` only; non-`GET` requests return `405`):
- `GET /` — Embedded single-file web UI (no external assets required)
- `GET /api/info` — Resolved DB path, file size, embedding dimension, and counts
- `GET /api/items?q=&kind=&include_inactive=&limit=&offset=` — Browse or search items
- `GET /api/items/:id` — Item details including `has_embedding` and `supersedes` lineage
- `GET /api/sessions?limit=` — List sessions
- `GET /api/messages?session_id=&limit=` — Fetch chronological messages for a session
- `GET /api/states?prefix=&limit=` — List key-value state entries

---

## Lifecycle Hooks (`hook`)

Built-in fast hook handlers for agent lifecycle automation (reads camelCase JSON from `stdin` and emits strict protojson on `stdout`):

```bash
agent-db hook session-start   # Inject project-matching & recent memories + states
agent-db hook pre-invocation  # On invocationNum == 0: dedup-log prompt & inject relevant memories
agent-db hook stop            # Prompt a one-time memory checkpoint after substantive work with no DB write
```

Example Antigravity plugin `hooks.json`:

```json
{
  "agent-db-memory": {
    "SessionStart": [{ "type": "command", "command": "agent-db hook session-start", "timeout": 5 }],
    "PreInvocation": [{ "type": "command", "command": "agent-db hook pre-invocation", "timeout": 5 }],
    "Stop": [{ "type": "command", "command": "agent-db hook stop", "timeout": 5 }]
  }
}
```

---

## Using as a Rust Library

See [examples/basic.rs](examples/basic.rs) for a complete working example.

```bash
cargo run --example basic
```

```rust
use agent_db::AgentDb;
use serde_json::json;

// Open the default single DB (~/.local/share/agent-db/agent.db)
let mut db = AgentDb::open_default(1536)?;
db.add_item("memory", Some("sess-1"), "SQLite + FTS5 + sqlite-vec", &json!({}), None)?;
let hits = db.search_hybrid(Some("SQLite"), None, Some("memory"), 5)?;
```

---

## Database Schema

See [src/schema.sql](src/schema.sql) for the full schema definition.

- `messages`: Per-session conversation and tool execution history
- `items`: Long-term memories and document chunks (with soft-delete `is_active` and lineage `superseded_by`)
- `items_fts`: FTS5 virtual table (`tokenize='trigram'`) kept in sync with `items.content` via triggers
- `items_vec`: `sqlite-vec` `vec0` virtual table (`float[dim]`)
- `state`: Generic key-value JSON store
