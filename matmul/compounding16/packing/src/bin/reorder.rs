//! Diagnose a relaxed placement. Look for an exact ordering inside
//! progressively wider windows. Optionally move one overlapping value to a
//! different tier to produce a feasible starting point for the SAT search.
use serde_json::{json, Value};
use std::{fs, time::Instant};
use sutro16::{sha256, Archive, Program};
use sutro_pack::serialize::{conflicts, freely_order, read_proposal};

/// Cheapest change of one value that eliminates all capacity conflicts.
fn bridge(p: &Program, i: usize, z: usize) -> Option<(Program, usize)> {
    let mut best = None;
    let k = *p.tiers.iter().max()?;
    for (v, (a, b, w)) in p.lives().into_iter().enumerate() {
        if p.tiers[v] != z || a > i + 1 || b <= i + 1 {
            continue;
        }
        for dest in 1..=k + 1 {
            if dest == z {
                continue;
            }
            let delta = (dest as isize - z as isize) * w as isize;
            if best.as_ref().is_some_and(|(score, _, _)| *score <= delta) {
                break;
            }
            let mut q = p.clone();
            q.tiers[v] = dest;
            if q.addresses().is_ok() {
                best = Some((delta, q, v));
                break;
            }
        }
    }
    best.map(|(_, q, v)| (q, v))
}
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 3
        || !args[3..]
            .iter()
            .all(|x| matches!(x.as_str(), "--bridge" | "--submit"))
    {
        return Err("reorder PARENT RELAXED.json OUTPUT.ir [--bridge] [--submit]".into());
    }
    let mut db = Archive::open()?;
    let key = db.identify(&args[0])?;
    let original = Program::parse(&db.fetch(&key)?)?;
    let p = read_proposal(&args[1])?;
    if original.ops != p.ops || original.outputs != p.outputs {
        return Err("proposal must reuse parent dataflow".into());
    }
    let bad = conflicts(&p);
    let start = Instant::now();
    let &(i, z) = bad.first().ok_or("no conflict to repair")?;
    let mut attempts = Vec::new();
    let mut result = None;
    for radius in [4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 28, 32, 40, 52, 64] {
        let lo = i.saturating_sub(radius);
        let hi = (i + radius).min(p.ops.len());
        let (solution, n) = freely_order(&p, lo, hi, 2_000_000);
        attempts.push((radius, n));
        if let Some(q) = solution {
            if q.addresses().is_err() {
                continue;
            }
            result = Some((
                q,
                format!("Reorder operations and preserve all tiers in [{lo},{hi})"),
            ));
            break;
        }
    }
    if result.is_none() && args[3..].iter().any(|a| a == "--bridge") {
        result = bridge(&p, i, z).map(|(q, v)| {
            let note = format!(
                "Reassign value {v} from tier {z} to {} after trying to reorder the same graph",
                q.tiers[v]
            );
            (q, note)
        });
    }
    let mut report =
        json!({"parent":key,"provisional":p.score(),"conflicts":bad,"attempts":attempts});
    if let Some((q, note)) = result {
        q.verify()?;
        let ir = q.emit()?;
        let proof = db.official(&ir)?;
        if proof["score"] != q.score() || proof["sha256"] != sha256(&ir) {
            return Err("verification".into());
        }
        fs::write(&args[2], &ir).map_err(|e| e.to_string())?;
        if args[3..].iter().any(|x| x == "--submit") {
            let rec = db.submit(
                &ir,
                &key,
                "rust_dag_retime",
                &format!(
                    "{note} to repair a provisional {} at operation {i}.",
                    p.score()
                ),
                start.elapsed().as_secs_f64(),
            )?;
            report["receipt"] = json!(rec.seq);
        }
        report["proof"] = proof;
        report["repair"] = Value::String(note);
    }
    report["seconds"] = json!(start.elapsed().as_secs_f64());
    println!("{report}");
    Ok(())
}
