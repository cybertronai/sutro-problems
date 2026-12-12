//! Reconstruct every published solution, including intermediate steps.
//! --audit also solves every unsuccessful and conflict-limited region.
//! Each checker call bypasses the archive's duplicate cache.
use super::{Bounds, Stats, Trace};
use crate::model::Edits;
use serde_json::Value;
use sutro16::{sha256, Archive, Program};
use sutro_copy_search::Mt;

fn usize_at(a: &Value, k: &str) -> Result<usize, String> {
    a[k].as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(format!("bad {k}"))
}
fn options(a: &Value) -> Result<Bounds, String> {
    let flag = |k: &str| a[k].as_bool().unwrap_or(false);
    Ok(Bounds {
        width: usize_at(a, "width")?,
        gap: usize_at(a, "gap")?,
        radius: usize_at(a, "radius")?,
        pad: usize_at(a, "pad")?,
        limit: usize_at(a, "conflicts")? as i32,
        cost: a["cost"].as_i64().ok_or("missing cost")? as i32,
        motion: usize_at(a, "motion")?,
        tiers: usize_at(a, "tiers")?,
        routes: flag("routes"),
        drop: flag("drop"),
        sums: flag("sums"),
        dense: flag("dense"),
        outer: usize_at(a, "outer").unwrap_or(0),
        allowance: a["allowance"].as_i64().unwrap_or(0) as i32,
        require: flag("require"),
        insert: usize_at(a, "insert").unwrap_or(0),
        rent: usize_at(a, "rent").unwrap_or(0),
        credit: usize_at(a, "credit").unwrap_or(0),
        unit: usize_at(a, "unit").unwrap_or(1),
        stream: flag("stream"),
    })
}
fn recipe(row: &Value) -> Result<Edits, String> {
    macro_rules! field {
        ($k:literal) => {
            serde_json::from_value(row[$k].clone()).map_err(|e| e.to_string())?
        };
    }
    Ok(Edits {
        first: field!("first"),
        order: field!("order"),
        delta: field!("delta"),
        tiers: field!("tiers"),
        links: field!("links"),
        erase: field!("erase"),
        place: if row.get("place").is_some() {
            field!("place")
        } else {
            vec![]
        },
    })
}
fn run(db: &mut Archive, batch: &Value, full: bool) -> Result<(), String> {
    let name = batch["name"].as_str().ok_or("missing study name")?;
    let a = &batch["summary"];
    let rows = batch["edits"].as_array().ok_or("no solutions list")?;
    let cfg = options(a)?;
    let parent = a["parent"].as_str().ok_or("no parent")?;
    let mut sha = parent.to_owned();
    let mut trace = Trace::new(Program::parse(&db.fetch(&sha)?)?)?;
    let mut stats = Stats::default();
    let mut best = trace.p.score();
    let count = usize_at(a, "trials")? + usize_at(a, "skipped").unwrap_or(0);
    if best != a["before"]
        || rows.len() != a["solutions"]
        || count
            != rows.len()
                + usize_at(a, "capped")?
                + usize_at(a, "infeasible")?
                + usize_at(a, "skipped").unwrap_or(0)
    {
        return Err(format!("invalid summary {name}"));
    }
    let starts = if full {
        let mut starts = (usize_at(a, "start")?..=trace.p.ops.len() + 1 - cfg.width)
            .step_by(usize_at(a, "stride")?)
            .collect::<Vec<_>>();
        if a["shuffle"] == true {
            Mt::native(usize_at(a, "seed")? as u32).shuffle(&mut starts)
        }
        let skip = usize_at(a, "skip").unwrap_or(0);
        if skip.checked_add(count).is_none_or(|n| n > starts.len()) {
            return Err("region list too short".into());
        }
        starts.drain(..skip);
        starts.truncate(count);
        starts
    } else {
        rows.iter()
            .map(|r| usize_at(r, "first"))
            .collect::<Result<Vec<_>, _>>()?
    };
    trace.prices(&sha, &cfg)?;
    trace.prepare(&cfg, &starts, &mut stats)?;
    let mut j = 0;
    for start in starts {
        let first = start.min(trace.p.ops.len() + 1 - cfg.width);
        let Some(change) = trace.expand(first, &cfg, &mut stats)? else {
            continue;
        };
        let row = rows
            .get(j)
            .ok_or(format!("extra solution in {name} at {first}"))?;
        if row["parent"] != sha || row["before"] != trace.p.score() || recipe(row)? != change {
            return Err(format!("different recipe in {name} at {first}"));
        }
        let q = change.apply(&trace.p)?;
        let ir = if q != trace.p {
            q.emit()?
        } else {
            db.fetch(&sha)?
        };
        let next = sha256(&ir);
        if next != row["sha"]
            || q.verify()? != row["score"]
            || db.official(&ir)?["score"] != row["score"]
        {
            return Err(format!("rebuild differs in {name} at {first}"));
        }
        best = best.min(q.score());
        if a["chain"] == true {
            sha = next;
            trace = Trace::new(q)?;
        }
        j += 1;
    }
    if sha != a["final"] || best != a["best"] || j != rows.len() {
        return Err(format!("incorrect final program in {name}"));
    }
    if full
        && (stats.calls != a["trials"]
            || stats.capped != a["capped"]
            || stats.closed != a["infeasible"]
            || stats.vars != a["variables"]
            || stats.clauses != a["clauses"])
    {
        return Err(format!("search counts disagree in {name}"));
    }
    println!(
        "{name}: replayed {} solves, {} verified programs, best {best}.",
        stats.calls, stats.wins
    );
    Ok(())
}
pub fn check(path: &str, full: bool, filter: Option<&str>) -> Result<(), String> {
    let value: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let mut db = Archive::open()?;
    let mut n = 0;
    for batch in value.as_array().ok_or("expected studies")? {
        if filter.is_some_and(|s| batch["name"] != s) {
            continue;
        }
        run(&mut db, batch, full)?;
        n += 1;
    }
    if n == 0 {
        return Err("no matching study".into());
    }
    Ok(())
}
