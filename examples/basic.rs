use agent_db::{AgentDb, Result};
use serde_json::json;

fn main() -> Result<()> {
    // ローカルファイル ./agent.db を開く（デモでは4次元ベクトルを使用。実運用は1536等）
    let mut db = AgentDb::open("agent.db", 4)?;

    // 1. 会話履歴の保存
    db.append_message("session-001", "user", "プロジェクトのDB構成を決めたい", &json!({}))?;
    db.append_message(
        "session-001",
        "assistant",
        "SQLite + FTS5 + sqlite-vec を単一バイナリで組み込みましょう",
        &json!({"model": "local-agent"}),
    )?;

    // 2. 長期メモリの保存（テキスト + Embedding）
    db.add_item(
        "memory",
        Some("session-001"),
        "開発言語はRust。最速かつゼロ設定なローカルDBを優先する。",
        &json!({"tag": "preference"}),
        Some(&[0.92, 0.08, 0.0, 0.0]),
    )?;
    db.add_item(
        "doc_chunk",
        Some("docs/architecture.md"),
        "WALモードとmmap_sizeを有効にするとSQLiteの読み込みが非常に高速になる。",
        &json!({"section": "performance"}),
        Some(&[0.75, 0.25, 0.0, 0.0]),
    )?;

    // 3. ハイブリッド検索（日本語全文検索 + ベクトル検索をRRF統合）
    let hits = db.search_hybrid(
        Some("ローカルDB"),
        Some(&[0.90, 0.10, 0.0, 0.0]),
        None,
        5,
    )?;

    println!("=== Hybrid Search Results ===");
    for hit in hits {
        println!(
            "id={} score={:.4} fts={:?} vec={:?} | {}",
            hit.item.id, hit.score, hit.fts_rank, hit.vec_rank, hit.item.content
        );
    }

    // 4. 状態の保存・取得
    db.set_state("last_session", &"session-001")?;
    let last: Option<String> = db.get_state("last_session")?;
    println!("\nlast_session = {last:?}");

    Ok(())
}
