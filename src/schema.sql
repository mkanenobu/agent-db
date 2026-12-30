-- 1. 会話・ツール実行履歴
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,              -- user / assistant / tool / system
    content     TEXT NOT NULL,
    meta_json   TEXT NOT NULL DEFAULT '{}', -- tool名、引数、トークン数など
    created_at  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session
    ON messages(session_id, created_at, id);

-- 2. 長期メモリ・ナレッジ（ハイブリッド検索の対象）
CREATE TABLE IF NOT EXISTS items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    kind          TEXT NOT NULL,              -- memory / doc_chunk / note
    source        TEXT,                       -- 出典ファイルパスやsession_id
    content       TEXT NOT NULL,
    meta_json     TEXT NOT NULL DEFAULT '{}',
    is_active     INTEGER NOT NULL DEFAULT 1, -- 論理削除・世代管理
    superseded_by INTEGER,                    -- 新しい記憶のID（世代リンク）
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_items_active_kind
    ON items(is_active, kind, updated_at DESC);

-- 日本語対応の全文検索（外部辞書不要の trigram）
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
    content,
    content='items',
    content_rowid='id',
    tokenize='trigram'
);

-- items と items_fts の自動同期トリガー
CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON items BEGIN
    INSERT INTO items_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON items BEGIN
    INSERT INTO items_fts(items_fts, rowid, content) VALUES('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS items_au AFTER UPDATE OF content ON items BEGIN
    INSERT INTO items_fts(items_fts, rowid, content) VALUES('delete', old.id, old.content);
    INSERT INTO items_fts(rowid, content) VALUES (new.id, new.content);
END;

-- 3. エージェント状態・タスク管理（Key-Value 汎用ストア）
CREATE TABLE IF NOT EXISTS state (
    key         TEXT PRIMARY KEY,
    value_json  TEXT NOT NULL,
    updated_at  INTEGER NOT NULL
);
