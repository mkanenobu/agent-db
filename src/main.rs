mod hook;
mod mcp;
mod ui;

use std::path::PathBuf;
use std::process::ExitCode;

use agent_db::{AgentDb, default_db_path};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

#[derive(Parser)]
#[command(
    name = "agent-db",
    version,
    about = "Fast local database CLI & MCP server for AI agents (SQLite + FTS5 + sqlite-vec)"
)]
struct Cli {
    /// Override the SQLite database file path (defaults to the single global DB: ~/.local/share/agent-db/agent.db)
    #[arg(long, env = "AGENT_DB_PATH", global = true)]
    db: Option<PathBuf>,

    /// Embedding vector dimension (used when creating a new DB)
    #[arg(long, env = "AGENT_DB_DIM", default_value_t = 1536, global = true)]
    dim: usize,

    /// Emit compact single-line JSON instead of pretty JSON
    #[arg(long, global = true)]
    compact: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start an MCP (Model Context Protocol) server over stdio
    Mcp,

    /// Start a local read-only web UI for browsing and searching stored data
    Ui {
        /// Bind host address
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Bind port
        #[arg(long, default_value_t = 7878)]
        port: u16,

        /// Do not automatically open the URL in the default browser
        #[arg(long)]
        no_open: bool,
    },

    /// Handle lifecycle hook events (reads JSON on stdin, emits protojson on stdout)
    Hook {
        #[command(subcommand)]
        event: HookAction,
    },

    /// Show resolved database path and configuration
    Info,

    /// Manage conversation / tool messages
    Message {
        #[command(subcommand)]
        action: MessageAction,
    },

    /// List conversation sessions
    Sessions {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },

    /// Manage long-term memories & knowledge chunks
    Item {
        #[command(subcommand)]
        action: ItemAction,
    },

    /// Hybrid search (FTS5 full-text + sqlite-vec vector + RRF)
    Search {
        /// Full-text search query
        #[arg(short, long)]
        query: Option<String>,

        /// Query embedding as JSON array of floats, e.g. '[0.1, 0.2, ...]'
        #[arg(short, long)]
        embedding: Option<String>,

        /// Filter by item kind (e.g. memory, doc_chunk)
        #[arg(short, long)]
        kind: Option<String>,

        #[arg(short, long, default_value_t = 10)]
        limit: usize,
    },

    /// Manage key-value JSON state
    State {
        #[command(subcommand)]
        action: StateAction,
    },
}

#[derive(Subcommand)]
enum HookAction {
    /// Inject project/recent memories and states at session startup
    SessionStart,
    /// Log user prompt once and inject relevant memories on invocationNum == 0
    PreInvocation,
    /// Ask for a memory checkpoint once after substantive work without DB writes
    Stop,
}

#[derive(Subcommand)]
enum MessageAction {
    /// Append a message to a session
    Add {
        #[arg(short, long)]
        session: String,
        #[arg(short, long)]
        role: String,
        content: String,
        #[arg(short, long, default_value = "{}")]
        meta: String,
    },
    /// Show recent messages in chronological order
    List {
        #[arg(short, long)]
        session: String,
        #[arg(short, long, default_value_t = 20)]
        limit: usize,
    },
}

#[derive(Subcommand)]
enum ItemAction {
    /// Add a new memory / knowledge item
    Add {
        #[arg(short, long, default_value = "memory")]
        kind: String,
        #[arg(short, long)]
        source: Option<String>,
        content: String,
        #[arg(short, long, default_value = "{}")]
        meta: String,
        #[arg(short, long)]
        embedding: Option<String>,
    },
    /// Get an item by ID
    Get { id: i64 },
    /// Supersede an existing item with a newer version
    Supersede {
        old_id: i64,
        #[arg(short, long, default_value = "memory")]
        kind: String,
        #[arg(short, long)]
        source: Option<String>,
        content: String,
        #[arg(short, long, default_value = "{}")]
        meta: String,
        #[arg(short, long)]
        embedding: Option<String>,
    },
    /// Archive (soft-delete) an item
    Archive { id: i64 },
}

#[derive(Subcommand)]
enum StateAction {
    /// Set a key to a JSON value
    Set { key: String, value: String },
    /// Get a key's JSON value
    Get { key: String },
    /// Delete a key
    Delete { key: String },
    /// List stored state keys
    List {
        #[arg(short, long)]
        prefix: Option<String>,
        #[arg(short, long, default_value_t = 50)]
        limit: usize,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let db_path = cli.db.unwrap_or_else(default_db_path);
    let mut db = AgentDb::open(&db_path, cli.dim)?;

    let output: Option<Value> = match cli.command {
        Commands::Mcp => {
            mcp::run_stdio(&mut db)?;
            None
        }
        Commands::Ui {
            host,
            port,
            no_open,
        } => {
            ui::run_ui(&db, &db_path, &host, port, !no_open)?;
            None
        }
        Commands::Hook { event } => {
            let ev = match event {
                HookAction::SessionStart => hook::HookEvent::SessionStart,
                HookAction::PreInvocation => hook::HookEvent::PreInvocation,
                HookAction::Stop => hook::HookEvent::Stop,
            };
            hook::run_hook(&mut db, ev)?;
            None
        }
        Commands::Info => Some(json!({
            "db_path": db_path.display().to_string(),
            "embedding_dim": db.embedding_dim(),
        })),
        Commands::Message { action } => Some(match action {
            MessageAction::Add {
                session,
                role,
                content,
                meta,
            } => {
                let meta_val: Value = serde_json::from_str(&meta)?;
                let id = db.append_message(&session, &role, &content, &meta_val)?;
                json!({ "id": id })
            }
            MessageAction::List { session, limit } => {
                let messages = db.recent_messages(&session, limit)?;
                json!({ "messages": messages })
            }
        }),
        Commands::Sessions { limit } => {
            let sessions = db.list_sessions(limit)?;
            Some(json!({ "sessions": sessions }))
        }
        Commands::Item { action } => Some(match action {
            ItemAction::Add {
                kind,
                source,
                content,
                meta,
                embedding,
            } => {
                let meta_val: Value = serde_json::from_str(&meta)?;
                let vec = parse_embedding(embedding.as_deref())?;
                let id = db.add_item(&kind, source.as_deref(), &content, &meta_val, vec.as_deref())?;
                json!({ "id": id })
            }
            ItemAction::Get { id } => {
                let item = db.get_item(id)?;
                json!({ "item": item })
            }
            ItemAction::Supersede {
                old_id,
                kind,
                source,
                content,
                meta,
                embedding,
            } => {
                let meta_val: Value = serde_json::from_str(&meta)?;
                let vec = parse_embedding(embedding.as_deref())?;
                let new_id = db.supersede_item(
                    old_id,
                    &kind,
                    source.as_deref(),
                    &content,
                    &meta_val,
                    vec.as_deref(),
                )?;
                json!({ "old_id": old_id, "new_id": new_id })
            }
            ItemAction::Archive { id } => {
                db.archive_item(id)?;
                json!({ "archived": true, "id": id })
            }
        }),
        Commands::Search {
            query,
            embedding,
            kind,
            limit,
        } => {
            let vec = parse_embedding(embedding.as_deref())?;
            if query.is_none() && vec.is_none() {
                return Err("provide at least one of --query or --embedding".into());
            }
            let hits = db.search_hybrid(query.as_deref(), vec.as_deref(), kind.as_deref(), limit)?;
            Some(json!({ "hits": hits }))
        }
        Commands::State { action } => Some(match action {
            StateAction::Set { key, value } => {
                let val: Value = serde_json::from_str(&value)
                    .unwrap_or(Value::String(value));
                db.set_state(&key, &val)?;
                json!({ "ok": true, "key": key })
            }
            StateAction::Get { key } => {
                let value: Option<Value> = db.get_state(&key)?;
                json!({ "key": key, "value": value })
            }
            StateAction::Delete { key } => {
                let deleted = db.delete_state(&key)?;
                json!({ "deleted": deleted, "key": key })
            }
            StateAction::List { prefix, limit } => {
                let states = db.list_states(prefix.as_deref(), limit)?;
                json!({ "states": states })
            }
        }),
    };

    if let Some(val) = output {
        if cli.compact {
            println!("{}", serde_json::to_string(&val)?);
        } else {
            println!("{}", serde_json::to_string_pretty(&val)?);
        }
    }

    Ok(())
}

fn parse_embedding(raw: Option<&str>) -> Result<Option<Vec<f32>>, Box<dyn std::error::Error>> {
    match raw {
        Some(s) => Ok(Some(serde_json::from_str::<Vec<f32>>(s)?)),
        None => Ok(None),
    }
}
