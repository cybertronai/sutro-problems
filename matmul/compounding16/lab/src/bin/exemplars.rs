//! Freeze fingerprints of five windows that yielded one point each.
//! Only the summaries are used by later workers. Recreate them from the
//! original verified intermediate programs with --check.
use serde_json::{json, Value};
use sutro16::{home, sha256, Archive, Program};
use sutro_fragment::{
    cache::{motif, profile},
    reserve, timing, Trace, VARIED,
};
fn main() -> Result<(), String> {
    let mut db = Archive::open()?;
    let mut examples = vec![];
    let mode = VARIED
        | reserve::JOINT_BOUND
        | timing::BOUNDARY_COPIES
        | timing::POOL_OUTPUTS
        | timing::sum_relays(1);
    let known = [
        ("b8fe3238", 3909, 12, 61577),
        ("3642bc44", 93, 13, 61576),
        ("3ed6f8b9", 3895, 13, 61575),
        ("7d3239d8", 1068, 13, 61574),
        ("29c2930b", 3849, 10, 61573),
    ];
    for (prefix, start, width, cost) in known {
        let key = db.identify(prefix)?;
        let ir = db.fetch(&key)?;
        let p = Program::parse(&ir)?;
        if p.verify()? != cost || sha256(&ir) != key {
            return Err("different starting program".into());
        }
        let trace = Trace::new(&p)?
            .with_delay(1)
            .with_late_exports(true)
            .with_forks(true)
            .with_alias_slots(6);
        let f = trace
            .extract_with(start, start + width, mode)
            .ok_or("example window missing")?;
        let m = motif(&f);
        let v = profile(&f);
        let mut distances = vec![];
        for j in 0..=4096 - width {
            if let Some(other) = trace.extract_with(j, j + width, mode) {
                let z = profile(&other);
                let d = v
                    .iter()
                    .zip(z)
                    .map(|(&l, r)| l.abs_diff(r) as usize)
                    .sum::<usize>();
                distances.push(d);
            }
        }
        distances.sort_unstable();
        let percentiles = [1, 5, 25, 50, 75, 95].map(|j| distances[j * distances.len() / 100]);
        examples.push(json!({"parent":key,"cost":cost,"start":start,"width":width,
           "ops":[f.lo,f.hi],"reuse":m.reuse,"profile":v.as_slice(),"compared":distances.len(),"percentiles":percentiles}));
    }
    let rows = Value::Array(examples);
    if std::env::args().nth(1).as_deref() == Some("--check") {
        let expected: Value = serde_json::from_slice(
            &std::fs::read(home().join("lab/examples.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if expected != rows {
            return Err("historical window changed".into());
        }
        println!("All five profiles reproduced.");
    } else {
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
    }
    Ok(())
}
