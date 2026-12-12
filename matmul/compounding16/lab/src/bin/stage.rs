//! Expose a specific intermediate of a projected walk for a separate
//! search. Always replay from the original parent in the archive.
use serde_json::json;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_fragment::walk;
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut db = Archive::open()?;
    let key = db.identify(&args.next().ok_or("parent")?)?;
    let seed = args
        .next()
        .ok_or("seed")?
        .parse::<u64>()
        .map_err(|e| e.to_string())?;
    let steps = args
        .next()
        .ok_or("steps")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let target = args
        .next()
        .ok_or("round")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let phase = args.next().ok_or("phase")?;
    let mut opt = sutro_lab::turns::settings(seed, steps);
    let mut submit = false;
    let mut expected = String::new();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--submit" => submit = true,
            "--plain" => opt.mask &= !(walk::MARGINAL | walk::SHORTLIST),
            "--mask" => {
                opt.mask = args
                    .next()
                    .ok_or("mask")?
                    .parse()
                    .map_err(|_| "invalid mask")?
            }
            "--expected" => expected = args.next().ok_or("expected")?,
            _ => return Err(format!("unrecognized switch {flag}")),
        }
    }
    if steps == 0 || steps > 60 || target == 0 || target > steps {
        return Err("invalid stage".into());
    }
    let p = Program::parse(&db.fetch(&key)?)?;
    let initial = p.verify()?;
    let clock = Instant::now();
    let s = walk::study::inspect(&p, opt, 0)?;
    let v = s.snapshots().collect::<Vec<_>>();
    let i = v
        .iter()
        .position(|f| f.0 == target)
        .ok_or("walk did not reach requested step")?;
    let q = match phase.as_str() {
        "before" => v[i].1,
        "edited" => v[i].2,
        "priced" => v[i].3,
        "after" => v.get(i + 1).map(|p| p.1).unwrap_or(&s.program),
        _ => return Err("select before, edited, priced or after".into()),
    };
    let body = q.emit()?;
    let elapsed = clock.elapsed().as_secs_f64();
    let sha = sha256(&body);
    if !expected.is_empty() && expected != sha {
        return Err(format!("expected {expected}, found {sha}"));
    }
    let proof = db.official(&body)?;
    if proof["sha256"] != sha || proof["score"] != q.verify()? {
        return Err("different official result".into());
    }
    if submit {
        let r = db.submit(
            &body,
            &key,
            "rust_turns_isolate",
            &format!(
                "Recover step {target} of {steps} in the {phase} phase. Seed {seed}, mask {}.",
                opt.mask
            ),
            elapsed,
        )?;
        if r.sha != sha {
            return Err("different archive submission".into());
        }
    }
    println!(
        "{}",
        json!({"parent":key,"cost":initial,"seed":seed,"steps":steps,"pass":target,"phase":phase,"mask":opt.mask,
        "last_probe":s.report["last_probe"],"result":proof,"endpoint":sha256(&s.program.emit()?),"score":s.program.score()})
    );
    Ok(())
}
