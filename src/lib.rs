use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::ffi::sqlite3_auto_extension;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlite_vec::sqlite3_vec_init;

const SCHEMA_SQL: &str = include_str!("schema.sql");
static REGISTER_VEC: Once = Once::new();

#[derive(Debug, thiserror::Error)]
pub enum AgentDbError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("invalid embedding dimension: must be > 0")]
    InvalidDimension,
}

/// すべての記憶を集約する既定の単一 DB パスを返す。
///
/// 優先順位:
/// 1. `$XDG_DATA_HOME/agent-db/agent.db`
/// 2. `$HOME/.local/share/agent-db/agent.db` (macOS / Linux)
/// 3. `%LOCALAPPDATA%/agent-db/agent.db` (Windows)
/// 4. `./agent.db` (環境変数が一切取れない場合の最終フォールバック)
pub fn default_db_path() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("agent-db").join("agent.db");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("agent-db")
            .join("agent.db");
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(local_app_data)
            .join("agent-db")
            .join("agent.db");
    }
    PathBuf::from("agent.db")
}

pub type Result<T> = std::result::Result<T, AgentDbError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub id: i64,
    pub session_id: String,
    pub role: String,
    pub content: String,
    pub meta: Value,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Item {
    pub id: i64,
    pub kind: String,
    pub source: Option<String>,
    pub content: String,
    pub meta: Value,
    pub is_active: bool,
    pub superseded_by: Option<i64>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub item: Item,
    /// RRF (Reciprocal Rank Fusion) スコア（高いほど関連度が高い）
    pub score: f64,
    pub fts_rank: Option<usize>,
    pub vec_rank: Option<usize>,
    pub vec_distance: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub message_count: i64,
    pub last_message_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateEntry {
    pub key: String,
    pub value: Value,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KindCount {
    pub kind: String,
    pub count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbStats {
    pub active_items: i64,
    pub archived_items: i64,
    pub vec_items: i64,
    pub messages: i64,
    pub sessions: i64,
    pub states: i64,
    pub kinds: Vec<KindCount>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemSummary {
    pub item: Item,
    pub has_embedding: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemDetail {
    pub item: Item,
    pub has_embedding: bool,
    pub supersedes: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugSearchHit {
    pub item: Item,
    pub has_embedding: bool,
    pub score: f64,
    pub fts_rank: Option<usize>,
}

pub struct AgentDb {
    conn: Connection,
    embedding_dim: usize,
}

impl AgentDb {
    /// 既定の単一ローカル DB (`default_db_path()`) を開く
    pub fn open_default(embedding_dim: usize) -> Result<Self> {
        Self::open(default_db_path(), embedding_dim)
    }

    /// 指定パスのローカルファイル DB を開く（親ディレクトリと DB がなければ自動作成）
    pub fn open(path: impl AsRef<Path>, embedding_dim: usize) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        register_sqlite_vec();
        let conn = Connection::open(path)?;
        Self::init(conn, embedding_dim)
    }

    /// テストや一時用途向けのインメモリDBを開く
    pub fn open_in_memory(embedding_dim: usize) -> Result<Self> {
        register_sqlite_vec();
        let conn = Connection::open_in_memory()?;
        Self::init(conn, embedding_dim)
    }

    fn init(conn: Connection, embedding_dim: usize) -> Result<Self> {
        if embedding_dim == 0 {
            return Err(AgentDbError::InvalidDimension);
        }

        // ローカル最速＋同時アクセス安全設定
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA temp_store = MEMORY;
            PRAGMA mmap_size = 268435456;
            PRAGMA busy_timeout = 5000;
            PRAGMA foreign_keys = ON;
            ",
        )?;

        conn.execute_batch(SCHEMA_SQL)?;

        // 既存の items_vec があればその次元数を引き継ぎ、なければ指定次元数で作成
        let effective_dim = match existing_vec_dim(&conn)? {
            Some(dim) => dim,
            None => {
                conn.execute(
                    &format!(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS items_vec USING vec0(
                            item_id INTEGER PRIMARY KEY,
                            embedding float[{embedding_dim}]
                        )"
                    ),
                    [],
                )?;
                embedding_dim
            }
        };

        Ok(Self {
            conn,
            embedding_dim: effective_dim,
        })
    }

    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    // -------------------------------------------------------------------------
    // 1. 会話・ツール履歴 (messages)
    // -------------------------------------------------------------------------

    pub fn append_message(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        meta: &Value,
    ) -> Result<i64> {
        let now = now_millis();
        let meta_json = serde_json::to_string(meta)?;
        self.conn.execute(
            "INSERT INTO messages (session_id, role, content, meta_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![session_id, role, content, meta_json, now],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// 指定セッションの最新 `limit` 件を時系列順（古い→新しい）で取得
    pub fn recent_messages(&self, session_id: &str, limit: usize) -> Result<Vec<Message>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, session_id, role, content, meta_json, created_at
             FROM (
                 SELECT id, session_id, role, content, meta_json, created_at
                 FROM messages
                 WHERE session_id = ?1
                 ORDER BY created_at DESC, id DESC
                 LIMIT ?2
             )
             ORDER BY created_at ASC, id ASC",
        )?;

        let rows = stmt.query_map(params![session_id, limit as i64], |row| {
            let meta_str: String = row.get(4)?;
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                meta_str,
                row.get::<_, i64>(5)?,
            ))
        })?;

        let mut messages = Vec::new();
        for row in rows {
            let (id, session_id, role, content, meta_str, created_at) = row?;
            messages.push(Message {
                id,
                session_id,
                role,
                content,
                meta: serde_json::from_str(&meta_str)?,
                created_at,
            });
        }
        Ok(messages)
    }

    /// セッション一覧を最新更新順で取得
    pub fn list_sessions(&self, limit: usize) -> Result<Vec<SessionSummary>> {
        let mut stmt = self.conn.prepare(
            "SELECT session_id, COUNT(*) AS message_count, MAX(created_at) AS last_message_at
             FROM messages
             GROUP BY session_id
             ORDER BY last_message_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(SessionSummary {
                session_id: row.get(0)?,
                message_count: row.get(1)?,
                last_message_at: row.get(2)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    // -------------------------------------------------------------------------
    // 2. 長期メモリ・ナレッジ (items + FTS5 + sqlite-vec)
    // -------------------------------------------------------------------------

    /// メモリまたはドキュメントチャンクを追加（embedding は任意）
    pub fn add_item(
        &mut self,
        kind: &str,
        source: Option<&str>,
        content: &str,
        meta: &Value,
        embedding: Option<&[f32]>,
    ) -> Result<i64> {
        if let Some(vec) = embedding {
            self.validate_dim(vec)?;
        }

        let now = now_millis();
        let meta_json = serde_json::to_string(meta)?;
        let tx = self.conn.transaction()?;

        tx.execute(
            "INSERT INTO items (kind, source, content, meta_json, is_active, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 1, ?5, ?5)",
            params![kind, source, content, meta_json, now],
        )?;
        let id = tx.last_insert_rowid();

        if let Some(vec) = embedding {
            tx.execute(
                "INSERT INTO items_vec (item_id, embedding) VALUES (?1, ?2)",
                params![id, f32_slice_to_bytes(vec)],
            )?;
        }

        tx.commit()?;
        Ok(id)
    }

    /// 既存の記憶を直接上書きせず、新しい記憶で置き換えて世代リンクを残す
    pub fn supersede_item(
        &mut self,
        old_id: i64,
        kind: &str,
        source: Option<&str>,
        new_content: &str,
        meta: &Value,
        embedding: Option<&[f32]>,
    ) -> Result<i64> {
        if let Some(vec) = embedding {
            self.validate_dim(vec)?;
        }

        let now = now_millis();
        let meta_json = serde_json::to_string(meta)?;
        let tx = self.conn.transaction()?;

        tx.execute(
            "INSERT INTO items (kind, source, content, meta_json, is_active, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 1, ?5, ?5)",
            params![kind, source, new_content, meta_json, now],
        )?;
        let new_id = tx.last_insert_rowid();

        if let Some(vec) = embedding {
            tx.execute(
                "INSERT INTO items_vec (item_id, embedding) VALUES (?1, ?2)",
                params![new_id, f32_slice_to_bytes(vec)],
            )?;
        }

        tx.execute(
            "UPDATE items SET is_active = 0, superseded_by = ?1, updated_at = ?2 WHERE id = ?3",
            params![new_id, now, old_id],
        )?;
        // 非アクティブ化した古いベクトルは検索枠を消費しないよう削除
        tx.execute("DELETE FROM items_vec WHERE item_id = ?1", params![old_id])?;

        tx.commit()?;
        Ok(new_id)
    }

    /// 論理削除（履歴は items に残しつつ、検索対象から外す）
    pub fn archive_item(&mut self, id: i64) -> Result<()> {
        let now = now_millis();
        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE items SET is_active = 0, updated_at = ?1 WHERE id = ?2",
            params![now, id],
        )?;
        tx.execute("DELETE FROM items_vec WHERE item_id = ?1", params![id])?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_item(&self, id: i64) -> Result<Option<Item>> {
        let row = self
            .conn
            .query_row(
                "SELECT id, kind, source, content, meta_json, is_active, superseded_by, created_at, updated_at
                 FROM items WHERE id = ?1",
                params![id],
                parse_item_row,
            )
            .optional()?;
        row.map(finish_item).transpose()
    }

    /// デバッグ UI 向けのアイテム詳細（ベクトル有無・前世代リンク付き）を取得
    pub fn get_item_detail(&self, id: i64) -> Result<Option<ItemDetail>> {
        let row = self
            .conn
            .query_row(
                "SELECT i.id, i.kind, i.source, i.content, i.meta_json, i.is_active, i.superseded_by, i.created_at, i.updated_at,
                        EXISTS(SELECT 1 FROM items_vec v WHERE v.item_id = i.id)
                 FROM items i WHERE i.id = ?1",
                params![id],
                |row| {
                    let raw = parse_item_row(row)?;
                    let has_vec: i64 = row.get(9)?;
                    Ok((raw, has_vec != 0))
                },
            )
            .optional()?;

        let Some((raw, has_embedding)) = row else {
            return Ok(None);
        };
        let item = finish_item(raw)?;

        let mut stmt = self
            .conn
            .prepare("SELECT id FROM items WHERE superseded_by = ?1 ORDER BY id ASC")?;
        let rows = stmt.query_map(params![id], |row| row.get::<_, i64>(0))?;
        let mut supersedes = Vec::new();
        for r in rows {
            supersedes.push(r?);
        }

        Ok(Some(ItemDetail {
            item,
            has_embedding,
            supersedes,
        }))
    }

    /// DB 全体の統計情報（件数・kind 内訳）を取得
    pub fn stats(&self) -> Result<DbStats> {
        let active_items: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM items WHERE is_active = 1", [], |r| {
                    r.get(0)
                })?;
        let archived_items: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM items WHERE is_active = 0", [], |r| {
                    r.get(0)
                })?;
        let vec_items: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM items_vec", [], |r| r.get(0))?;
        let messages: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0))?;
        let sessions: i64 =
            self.conn
                .query_row("SELECT COUNT(DISTINCT session_id) FROM messages", [], |r| {
                    r.get(0)
                })?;
        let states: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM state", [], |r| r.get(0))?;

        let mut stmt = self.conn.prepare(
            "SELECT kind, COUNT(*) AS cnt
             FROM items
             WHERE is_active = 1
             GROUP BY kind
             ORDER BY cnt DESC, kind ASC",
        )?;
        let kind_rows = stmt.query_map([], |row| {
            Ok(KindCount {
                kind: row.get(0)?,
                count: row.get(1)?,
            })
        })?;
        let mut kinds = Vec::new();
        for r in kind_rows {
            kinds.push(r?);
        }

        Ok(DbStats {
            active_items,
            archived_items,
            vec_items,
            messages,
            sessions,
            states,
            kinds,
        })
    }

    /// デバッグ UI 向けのアイテム一覧を取得（更新日時の新しい順）
    pub fn list_items(
        &self,
        kind: Option<&str>,
        include_inactive: bool,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<ItemSummary>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let mut stmt = self.conn.prepare(
            "SELECT i.id, i.kind, i.source, i.content, i.meta_json, i.is_active, i.superseded_by, i.created_at, i.updated_at,
                    EXISTS(SELECT 1 FROM items_vec v WHERE v.item_id = i.id)
             FROM items i
             WHERE (?1 OR i.is_active = 1)
               AND (?2 IS NULL OR i.kind = ?2)
             ORDER BY i.updated_at DESC, i.id DESC
             LIMIT ?3 OFFSET ?4",
        )?;
        let rows = stmt.query_map(
            params![include_inactive, kind, limit as i64, offset as i64],
            |row| {
                let raw = parse_item_row(row)?;
                let has_vec: i64 = row.get(9)?;
                Ok((raw, has_vec != 0))
            },
        )?;

        let mut out = Vec::new();
        for row in rows {
            let (raw, has_embedding) = row?;
            out.push(ItemSummary {
                item: finish_item(raw)?,
                has_embedding,
            });
        }
        Ok(out)
    }

    /// デバッグ UI 向けの全文検索（非アクティブ項目も含めることが可能）
    pub fn search_items_debug(
        &self,
        query: &str,
        kind: Option<&str>,
        include_inactive: bool,
        limit: usize,
    ) -> Result<Vec<DebugSearchHit>> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        const RRF_K: f64 = 60.0;
        let raw_items: Vec<(RawItemRow, bool)> = if trimmed.chars().count() < 3 {
            let escaped = escape_like(trimmed);
            let pattern = format!("%{escaped}%");
            let mut stmt = self.conn.prepare(
                "SELECT i.id, i.kind, i.source, i.content, i.meta_json, i.is_active, i.superseded_by, i.created_at, i.updated_at,
                        EXISTS(SELECT 1 FROM items_vec v WHERE v.item_id = i.id)
                 FROM items i
                 WHERE (?1 OR i.is_active = 1)
                   AND (?2 IS NULL OR i.kind = ?2)
                   AND i.content LIKE ?3 ESCAPE '\\'
                 ORDER BY i.updated_at DESC, i.id DESC
                 LIMIT ?4",
            )?;
            let rows = stmt.query_map(
                params![include_inactive, kind, pattern, limit as i64],
                |row| {
                    let raw = parse_item_row(row)?;
                    let has_vec: i64 = row.get(9)?;
                    Ok((raw, has_vec != 0))
                },
            )?;
            let mut collected = Vec::new();
            for row in rows {
                collected.push(row?);
            }
            collected
        } else {
            let fts_query = format!("\"{}\"", trimmed.replace('"', "\"\""));
            let mut stmt = self.conn.prepare(
                "SELECT i.id, i.kind, i.source, i.content, i.meta_json, i.is_active, i.superseded_by, i.created_at, i.updated_at,
                        EXISTS(SELECT 1 FROM items_vec v WHERE v.item_id = i.id)
                 FROM items_fts f
                 JOIN items i ON i.id = f.rowid
                 WHERE items_fts MATCH ?1
                   AND (?2 OR i.is_active = 1)
                   AND (?3 IS NULL OR i.kind = ?3)
                 ORDER BY bm25(items_fts) ASC
                 LIMIT ?4",
            )?;
            let rows = stmt.query_map(
                params![fts_query, include_inactive, kind, limit as i64],
                |row| {
                    let raw = parse_item_row(row)?;
                    let has_vec: i64 = row.get(9)?;
                    Ok((raw, has_vec != 0))
                },
            )?;
            let mut collected = Vec::new();
            for row in rows {
                collected.push(row?);
            }
            collected
        };

        let mut out = Vec::with_capacity(raw_items.len());
        for (idx, (raw, has_embedding)) in raw_items.into_iter().enumerate() {
            let rank = idx + 1;
            out.push(DebugSearchHit {
                item: finish_item(raw)?,
                has_embedding,
                score: 1.0 / (RRF_K + rank as f64),
                fts_rank: Some(rank),
            });
        }
        Ok(out)
    }

    /// FTS5（日本語 trigram）全文検索。2文字以下の短いクエリは自動で LIKE にフォールバック。
    pub fn search_fts(&self, query: &str, kind: Option<&str>, limit: usize) -> Result<Vec<Item>> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        if trimmed.chars().count() < 3 {
            let escaped = escape_like(trimmed);
            let pattern = format!("%{escaped}%");
            let mut stmt = self.conn.prepare(
                "SELECT id, kind, source, content, meta_json, is_active, superseded_by, created_at, updated_at
                 FROM items
                 WHERE is_active = 1
                   AND (?1 IS NULL OR kind = ?1)
                   AND content LIKE ?2 ESCAPE '\\'
                 ORDER BY updated_at DESC
                 LIMIT ?3",
            )?;
            let rows = stmt.query_map(params![kind, pattern, limit as i64], parse_item_row)?;
            return collect_items(rows);
        }

        // 記号による FTS5 構文エラーを防ぐためフレーズ引用符でエスケープ
        let fts_query = format!("\"{}\"", trimmed.replace('"', "\"\""));
        let mut stmt = self.conn.prepare(
            "SELECT i.id, i.kind, i.source, i.content, i.meta_json, i.is_active, i.superseded_by, i.created_at, i.updated_at
             FROM items_fts f
             JOIN items i ON i.id = f.rowid
             WHERE items_fts MATCH ?1
               AND i.is_active = 1
               AND (?2 IS NULL OR i.kind = ?2)
             ORDER BY bm25(items_fts) ASC
             LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![fts_query, kind, limit as i64], parse_item_row)?;
        collect_items(rows)
    }

    /// sqlite-vec による KNN ベクトル検索（距離が小さい順）
    pub fn search_vector(
        &self,
        query_embedding: &[f32],
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(Item, f64)>> {
        self.validate_dim(query_embedding)?;
        if limit == 0 {
            return Ok(Vec::new());
        }

        // kind フィルタ時は余裕を持って候補を取得する
        let k = if kind.is_some() { limit * 4 } else { limit } as i64;
        let query_bytes = f32_slice_to_bytes(query_embedding);

        let mut stmt = self.conn.prepare(
            "WITH knn AS (
                 SELECT item_id, distance
                 FROM items_vec
                 WHERE embedding MATCH ?1
                   AND k = ?2
             )
             SELECT i.id, i.kind, i.source, i.content, i.meta_json, i.is_active, i.superseded_by, i.created_at, i.updated_at, knn.distance
             FROM knn
             JOIN items i ON i.id = knn.item_id
             WHERE i.is_active = 1
               AND (?3 IS NULL OR i.kind = ?3)
             ORDER BY knn.distance ASC
             LIMIT ?4",
        )?;

        let rows = stmt.query_map(params![query_bytes, k, kind, limit as i64], |row| {
            let raw = parse_item_row(row)?;
            let distance: f64 = row.get(9)?;
            Ok((raw, distance))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (raw, distance) = row?;
            out.push((finish_item(raw)?, distance));
        }
        Ok(out)
    }

    /// FTS5 + ベクトル検索を RRF (Reciprocal Rank Fusion) で統合するハイブリッド検索
    pub fn search_hybrid(
        &self,
        query_text: Option<&str>,
        query_embedding: Option<&[f32]>,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SearchHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        const RRF_K: f64 = 60.0;
        let candidate_limit = (limit * 3).max(20);

        let mut hits: HashMap<i64, SearchHit> = HashMap::new();

        if let Some(text) = query_text {
            for (idx, item) in self.search_fts(text, kind, candidate_limit)?.into_iter().enumerate() {
                let rank = idx + 1;
                let rrf = 1.0 / (RRF_K + rank as f64);
                hits.entry(item.id)
                    .and_modify(|h| {
                        h.score += rrf;
                        h.fts_rank = Some(rank);
                    })
                    .or_insert(SearchHit {
                        item,
                        score: rrf,
                        fts_rank: Some(rank),
                        vec_rank: None,
                        vec_distance: None,
                    });
            }
        }

        if let Some(vec) = query_embedding {
            for (idx, (item, distance)) in self
                .search_vector(vec, kind, candidate_limit)?
                .into_iter()
                .enumerate()
            {
                let rank = idx + 1;
                let rrf = 1.0 / (RRF_K + rank as f64);
                hits.entry(item.id)
                    .and_modify(|h| {
                        h.score += rrf;
                        h.vec_rank = Some(rank);
                        h.vec_distance = Some(distance);
                    })
                    .or_insert(SearchHit {
                        item,
                        score: rrf,
                        fts_rank: None,
                        vec_rank: Some(rank),
                        vec_distance: Some(distance),
                    });
            }
        }

        let mut ranked: Vec<SearchHit> = hits.into_values().collect();
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.item.updated_at.cmp(&a.item.updated_at))
        });
        ranked.truncate(limit);
        Ok(ranked)
    }

    // -------------------------------------------------------------------------
    // 3. エージェント状態・タスク管理 (state)
    // -------------------------------------------------------------------------

    pub fn set_state<T: Serialize>(&self, key: &str, value: &T) -> Result<()> {
        let now = now_millis();
        let value_json = serde_json::to_string(value)?;
        self.conn.execute(
            "INSERT INTO state (key, value_json, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET
                 value_json = excluded.value_json,
                 updated_at = excluded.updated_at",
            params![key, value_json, now],
        )?;
        Ok(())
    }

    pub fn get_state<T: for<'de> Deserialize<'de>>(&self, key: &str) -> Result<Option<T>> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT value_json FROM state WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()?;
        match raw {
            Some(s) => Ok(Some(serde_json::from_str(&s)?)),
            None => Ok(None),
        }
    }

    pub fn delete_state(&self, key: &str) -> Result<bool> {
        let changed = self
            .conn
            .execute("DELETE FROM state WHERE key = ?1", params![key])?;
        Ok(changed > 0)
    }

    pub fn list_states(&self, prefix: Option<&str>, limit: usize) -> Result<Vec<StateEntry>> {
        let mut out = Vec::new();
        if let Some(p) = prefix {
            let pattern = format!("{}%", escape_like(p));
            let mut stmt = self.conn.prepare(
                "SELECT key, value_json, updated_at
                 FROM state
                 WHERE key LIKE ?1 ESCAPE '\\'
                 ORDER BY updated_at DESC
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![pattern, limit as i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })?;
            for row in rows {
                let (key, value_json, updated_at) = row?;
                out.push(StateEntry {
                    key,
                    value: serde_json::from_str(&value_json)?,
                    updated_at,
                });
            }
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT key, value_json, updated_at
                 FROM state
                 ORDER BY updated_at DESC
                 LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![limit as i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })?;
            for row in rows {
                let (key, value_json, updated_at) = row?;
                out.push(StateEntry {
                    key,
                    value: serde_json::from_str(&value_json)?,
                    updated_at,
                });
            }
        }
        Ok(out)
    }

    fn validate_dim(&self, vec: &[f32]) -> Result<()> {
        if vec.len() != self.embedding_dim {
            return Err(AgentDbError::DimensionMismatch {
                expected: self.embedding_dim,
                actual: vec.len(),
            });
        }
        Ok(())
    }
}

fn existing_vec_dim(conn: &Connection) -> Result<Option<usize>> {
    let ddl: Option<String> = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'items_vec'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    let Some(sql) = ddl else {
        return Ok(None);
    };
    let Some(start) = sql.find("float[") else {
        return Ok(None);
    };
    let rest = &sql[start + "float[".len()..];
    let Some(end) = rest.find(']') else {
        return Ok(None);
    };
    Ok(rest[..end].trim().parse::<usize>().ok())
}

fn register_sqlite_vec() {
    REGISTER_VEC.call_once(|| unsafe {
        sqlite3_auto_extension(Some(std::mem::transmute::<
            *const (),
            unsafe extern "C" fn(
                *mut rusqlite::ffi::sqlite3,
                *mut *mut std::ffi::c_char,
                *const rusqlite::ffi::sqlite3_api_routines,
            ) -> std::ffi::c_int,
        >(sqlite3_vec_init as *const ())));
    });
}

fn f32_slice_to_bytes(slice: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(slice));
    for &v in slice {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn escape_like(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

type RawItemRow = (i64, String, Option<String>, String, String, i64, Option<i64>, i64, i64);

fn parse_item_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawItemRow> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
    ))
}

fn finish_item(raw: RawItemRow) -> Result<Item> {
    let (id, kind, source, content, meta_str, is_active, superseded_by, created_at, updated_at) = raw;
    Ok(Item {
        id,
        kind,
        source,
        content,
        meta: serde_json::from_str(&meta_str)?,
        is_active: is_active != 0,
        superseded_by,
        created_at,
        updated_at,
    })
}

fn collect_items<F>(rows: rusqlite::MappedRows<'_, F>) -> Result<Vec<Item>>
where
    F: FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<RawItemRow>,
{
    let mut items = Vec::new();
    for row in rows {
        items.push(finish_item(row?)?);
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn messages_state_and_hybrid_search_work() -> Result<()> {
        let mut db = AgentDb::open_in_memory(4)?;

        // 1. 会話履歴
        db.append_message("sess-1", "user", "RustでDBを作りたい", &json!({}))?;
        db.append_message(
            "sess-1",
            "assistant",
            "SQLite + FTS5 + sqlite-vec が最速です",
            &json!({"tokens": 42}),
        )?;
        let history = db.recent_messages("sess-1", 10)?;
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].role, "user");
        assert_eq!(history[1].meta["tokens"], 42);

        // 2. メモリ追加（日本語 + ベクトル）
        let id1 = db.add_item(
            "memory",
            Some("sess-1"),
            "ユーザーはローカルAIエージェント用にRustとSQLiteを好む",
            &json!({"confidence": 0.95}),
            Some(&[0.9, 0.1, 0.0, 0.0]),
        )?;
        let _id2 = db.add_item(
            "memory",
            Some("sess-1"),
            "明日のランチはラーメンを食べる予定",
            &json!({"confidence": 0.7}),
            Some(&[0.0, 0.0, 0.9, 0.1]),
        )?;

        // 日本語 FTS5 (trigram)
        let fts_hits = db.search_fts("エージェント", Some("memory"), 5)?;
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].id, id1);

        // 2文字以下フォールバック (LIKE)
        let short_hits = db.search_fts("AI", Some("memory"), 5)?;
        assert_eq!(short_hits.len(), 1);
        assert_eq!(short_hits[0].id, id1);

        // ハイブリッド検索 (FTS + sqlite-vec + RRF)
        let hybrid = db.search_hybrid(
            Some("SQLite"),
            Some(&[0.88, 0.12, 0.0, 0.0]),
            Some("memory"),
            5,
        )?;
        assert!(!hybrid.is_empty());
        assert_eq!(hybrid[0].item.id, id1);
        assert_eq!(hybrid[0].fts_rank, Some(1));
        assert_eq!(hybrid[0].vec_rank, Some(1));

        // 3. 世代管理（上書きではなく supersede）
        let id1_v2 = db.supersede_item(
            id1,
            "memory",
            Some("sess-2"),
            "ユーザーはRust + SQLite + sqlite-vec構成を採用した",
            &json!({"confidence": 1.0}),
            Some(&[0.95, 0.05, 0.0, 0.0]),
        )?;
        let old = db.get_item(id1)?.unwrap();
        assert!(!old.is_active);
        assert_eq!(old.superseded_by, Some(id1_v2));

        // 古い記憶はハイブリッド検索に出ない
        let after = db.search_hybrid(
            Some("SQLite"),
            Some(&[0.9, 0.1, 0.0, 0.0]),
            Some("memory"),
            5,
        )?;
        assert_eq!(after[0].item.id, id1_v2);
        assert!(after.iter().all(|h| h.item.id != id1));

        // 4. Key-Value 状態管理
        #[derive(Debug, PartialEq, Serialize, Deserialize)]
        struct AgentTask {
            step: u32,
            status: String,
        }
        let task = AgentTask {
            step: 2,
            status: "running".into(),
        };
        db.set_state("current_task", &task)?;
        let loaded: Option<AgentTask> = db.get_state("current_task")?;
        assert_eq!(loaded, Some(task));

        Ok(())
    }

    #[test]
    fn open_creates_missing_parent_directories() -> Result<()> {
        let unique = format!("agent-db-test-{}", now_millis());
        let dir = std::env::temp_dir().join(unique).join("nested");
        let db_path = dir.join("agent.db");

        let db = AgentDb::open(&db_path, 4)?;
        assert_eq!(db.embedding_dim(), 4);
        assert!(db_path.exists());
        drop(db);

        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        Ok(())
    }

    #[test]
    fn debug_stats_list_search_and_lineage_work() -> Result<()> {
        let mut db = AgentDb::open_in_memory(4)?;

        db.append_message("s-1", "user", "こんにちは", &json!({}))?;
        db.set_state("flag", &json!({"on": true}))?;

        let id1 = db.add_item(
            "memory",
            Some("s-1"),
            "旧バージョンの設計方針",
            &json!({"v": 1}),
            Some(&[1.0, 0.0, 0.0, 0.0]),
        )?;
        let id2 = db.supersede_item(
            id1,
            "memory",
            Some("s-1"),
            "新バージョンの設計方針（SQLite）",
            &json!({"v": 2}),
            Some(&[0.9, 0.1, 0.0, 0.0]),
        )?;
        let id3 = db.add_item("note", None, "テキストのみのメモ", &json!({}), None)?;
        db.archive_item(id3)?;

        let stats = db.stats()?;
        assert_eq!(stats.active_items, 1);
        assert_eq!(stats.archived_items, 2);
        assert_eq!(stats.vec_items, 1);
        assert_eq!(stats.messages, 1);
        assert_eq!(stats.sessions, 1);
        assert_eq!(stats.states, 1);
        assert_eq!(stats.kinds.len(), 1);
        assert_eq!(stats.kinds[0].kind, "memory");
        assert_eq!(stats.kinds[0].count, 1);

        let active_only = db.list_items(None, false, 20, 0)?;
        assert_eq!(active_only.len(), 1);
        assert_eq!(active_only[0].item.id, id2);
        assert!(active_only[0].has_embedding);

        let all_items = db.list_items(None, true, 20, 0)?;
        assert_eq!(all_items.len(), 3);
        let note = all_items.iter().find(|i| i.item.id == id3).unwrap();
        assert!(!note.has_embedding);

        let hits_active = db.search_items_debug("設計方針", None, false, 10)?;
        assert_eq!(hits_active.len(), 1);
        assert_eq!(hits_active[0].item.id, id2);

        let hits_all = db.search_items_debug("設計方針", None, true, 10)?;
        assert_eq!(hits_all.len(), 2);

        let hits_short = db.search_items_debug("メモ", None, true, 10)?;
        assert_eq!(hits_short.len(), 1);
        assert_eq!(hits_short[0].item.id, id3);

        let detail = db.get_item_detail(id2)?.unwrap();
        assert!(detail.has_embedding);
        assert_eq!(detail.supersedes, vec![id1]);
        assert_eq!(detail.item.superseded_by, None);

        let old_detail = db.get_item_detail(id1)?.unwrap();
        assert!(!old_detail.has_embedding);
        assert_eq!(old_detail.item.superseded_by, Some(id2));
        assert!(old_detail.supersedes.is_empty());

        Ok(())
    }
}
