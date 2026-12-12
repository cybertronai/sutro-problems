//! Replay native symbolic verification and canonical coloring over fixed inputs.
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let n = args
        .next()
        .as_deref()
        .unwrap_or("100")
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let mut db = Archive::open()?;
    let ids = args.collect::<Vec<_>>();
    let mut corpus = vec![];
    for id in ids {
        corpus.push(db.fetch(&id)?)
    }
    if corpus.is_empty() {
        for (id, _) in db.leaders(6)? {
            corpus.push(db.fetch(&id)?)
        }
    }
    let t = Instant::now();
    let mut receipts = vec![];
    for i in 0..n {
        let p = Program::parse(&corpus[i % corpus.len()])?;
        let score = p.verify()?;
        let out = p.emit()?;
        let q = Program::parse(&out)?;
        if q != p || q.verify()? != score {
            return Err("coloring changed program".to_string());
        }
        let hash = sha256(&out);
        if i < corpus.len() {
            receipts.push((score, hash))
        }
    }
    let seconds = t.elapsed().as_secs_f64();
    println!(
        "{}",
        serde_json::json!({"trials":n,"seconds":seconds,"hz":n as f64/seconds,"receipts":receipts})
    );
    Ok(())
}
