//! Recompute secondary copy-count bounds without the LP solver.
use std::fs;
use sutro16::Archive;

fn main() -> Result<(), String> {
    let mut db = Archive::open()?;
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("Provide at least one .compact.json file".into());
    }
    for path in args {
        let row: serde_json::Value =
            serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let key = row["ir_sha256"].as_str().ok_or("Missing program key")?;
        println!("{}", sutro_pack::lex::check(&db.fetch(key)?, &row)?);
    }
    Ok(())
}
