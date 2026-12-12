//! Read a single IR from standard input. No database or filesystem access.
use serde_json::json;
use std::io::{self, Read};
use sutro16::{
    attribution::{analyze, UNIT},
    sha256, Program,
};
fn main() -> Result<(), String> {
    let mut text = String::new();
    io::stdin()
        .take(1_000_001)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() > 1_000_000 {
        return Err("program too long".into());
    }
    let p = Program::parse(&text)?;
    let a = analyze(&p)?;
    let addresses = text
        .split([';', '\n'])
        .rev()
        .find(|s| !s.trim().is_empty())
        .ok_or("no output line")?
        .split(',')
        .map(|s| s.trim().parse::<usize>().map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    println!(
        "{}",
        json!({"sha":sha256(&text),"unit":UNIT,"score":p.score(),"totals":a.costs,
       "terms":a.terms,"ticks":a.ticks,"length":p.ops.len(),"addresses":addresses})
    );
    Ok(())
}
