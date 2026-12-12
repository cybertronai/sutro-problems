//! Replay selected improvements, including the complete counterfactual
//! trajectories and independent score checks for every distinct control.
//! This is retrospective evidence, not a held-out sample of successful walks.
use serde_json::Value;
use sutro16::{home, sha256, Archive, Program};
use sutro_fragment::{reserve, timing, walk, Config, VARIED};
use sutro_lab::arm;

fn number(x: &Value) -> Result<usize, String> {
    x.as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| "invalid field in repair study".to_string())
}
fn options(row: &Value) -> Result<walk::Options, String> {
    let p = &row["config"];
    let n = |k: &str| number(&p[k]);
    let band = if p["band"].is_null() {
        0
    } else {
        let b = walk::band(number(&p["band"][0])?, number(&p["band"][1])?);
        if b == 0 {
            return Err("invalid product band".into());
        }
        b
    };
    let mode = band
        | walk::sample(n("sample")?)
        | walk::CHAIN
        | VARIED
        | reserve::JOINT_BOUND
        | timing::BOUNDARY_COPIES
        | timing::POOL_OUTPUTS
        | timing::relays(n("relay")?)
        | timing::sum_relays(n("sum_relays")?);
    Ok(walk::Options {
        cfg: Config {
            seed: number(&row["stats"]["seed"])? as u64,
            width: n("beam")?,
            span: n("span")?,
            mode,
            pressure: 30,
            ..Config::default()
        },
        steps: n("steps")?,
        width: n("width")?,
        mask: n("mask")?,
        polish: n("polish")?,
        targets: n("targets")?,
        flow: n("flow")?,
        focus: n("focus")?,
        delay: n("delay")? as u8,
        late: true,
        through: true,
        forks: true,
        ..Default::default()
    })
}
fn verify_program(db: &mut Archive, p: &Program, key: &str, score: usize) -> Result<(), String> {
    let body = p.emit()?;
    if p.verify()? != score || sha256(&body) != key {
        return Err(format!("native check failed for {key}"));
    }
    let v = db.official(&body)?;
    if v["sha256"] != key || v["score"] != score {
        return Err(format!("mismatched reference for {key}"));
    }
    Ok(())
}
fn text(x: &Value) -> Result<&str, String> {
    x.as_str().ok_or_else(|| "missing digest".to_string())
}
fn main() -> Result<(), String> {
    let file = home().join("lab/repairs.json");
    let rows: Vec<Value> = serde_json::from_slice(&std::fs::read(file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if rows.is_empty() {
        return Err("no controls".into());
    }
    let mut db = Archive::open()?;
    let mut count = 0;
    for row in &rows {
        let parent = text(&row["parent"])?;
        let p = Program::parse(&db.fetch(parent)?)?;
        verify_program(&mut db, &p, parent, number(&row["cost"])?)?;
        let c = options(row)?;
        let s = walk::study::inspect(&p, c, 2)?;
        let summary = s.summary();
        let key = text(&row["child"])?;
        let cost = number(&row["summary"]["score"])?;
        verify_program(&mut db, &s.program, key, cost)?;
        if summary != row["summary"]
            || row["stats"]
                .as_object()
                .ok_or("missing stats")?
                .iter()
                .any(|(k, v)| s.report[k] != *v)
            || s.report["last_probe"]["before"] != row["before_last"]
            || s.report["matched"] != row["matched"]
        {
            return Err(format!(
                "changed replay at {} (summary {} vs {})",
                c.cfg.seed, summary["digest"], row["summary"]["digest"]
            ));
        }
        for (hash, q) in &s.controls {
            verify_program(&mut db, q, hash, q.score())?;
        }
        count += s.controls.len();
        println!(
            "Seed {} reached {cost} and reproduced {} comparison programs.",
            c.cfg.seed,
            s.controls.len()
        );
        // The extra sweep on 11 steps, applied to this one specific starting
        // point, can attain the same score before the last mutation.
        if c.cfg.seed == 2252244 {
            let trial = arm::propose("revisit", &p, c.cfg.seed, 0, 220)?;
            if trial.stats["revisit"]["hit"]["precursor"] != row["before_last"]
                || trial.stats["revisit"]["hit"]["products"]
                    != row["summary"]["outcomes"][0]["products"]
                || trial.stats["revisit"]["hit"]["round"] != 11
                || trial.stats["revisit"]["gain"] != 1
            {
                return Err("earlier probe failed".into());
            }
            verify_program(
                &mut db,
                &trial.child,
                "294fc3e7eae581e9db777ee0e13e9bb676f2c12153e036d0709bc8d79e12eb06",
                cost,
            )?;
            println!("The recheck after step 11 matched the step 12 score.");
        }
    }
    println!("Verified {} winners and {count} controls.", rows.len());
    Ok(())
}
