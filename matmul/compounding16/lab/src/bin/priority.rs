//! Replay prioritized repairs against two matched alternatives. All
//! parent choices are frozen before applying the controls. No database
//! rankings or wall-time decisions are used in replay.
use serde_json::{json, Value};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_lab::arm;

const LANE: &str = "rust_priority_controls";
const MODES: [&str; 3] = ["pressure", "flat", "opposite"];
// Bits 0,1,2 turn on projected masks, alias reassignment and marginal
// pricing with overlap filtering. Rotate the first arm between rows.
const FACTORS: [&str; 8] = [
    "hunt_all",
    "plain_project",
    "alias_lines",
    "projected",
    "price_lines",
    "projection_priced",
    "aliases_priced",
    "project_priced",
];
const RAMPS: [&str; 3] = ["project_priced", "smooth", "ramp"];
const BANDS: [&str; 3] = ["hunt_late", "hunt_earlier", "hunt_all"];

const RECHECKS: [&str; 5] = [
    "rescan",
    "rescan_even",
    "rescan_flat",
    "rescan_first",
    "rescan_carry",
];
const TURN_ARMS: [&str; 4] = ["turns", "turns_even", "turns_edits", "turns_edges"];
const END_ARMS: [&str; 4] = ["turns", "turns_random", "turns_edges", "turns_edge_random"];
fn rescan(
    db: &mut Archive,
    parent: &Program,
    task: &Value,
    i: usize,
    submit: bool,
    check: bool,
) -> Result<Value, String> {
    let key = task["parent"].as_str().ok_or("missing parent hash")?;
    let seed = task["seed"].as_u64().ok_or("missing seed")?;
    let ends = task["family"] == "ends";
    let turns = ends || task["family"] == "turns";
    let (steps, variants, lane, cap) = if ends {
        (14, &END_ARMS[..], "rust_ends_matched", 54)
    } else if turns {
        (14, &TURN_ARMS[..], "rust_turns_matched", 54)
    } else {
        (21, &RECHECKS[..], "rust_recheck_controls", 46)
    };
    if task["size"] != steps * 20 {
        return Err("bad step count".into());
    }
    let c = if turns {
        sutro_lab::turns::settings(seed, steps)
    } else {
        sutro_lab::rescan::settings(seed, steps)
    };
    let at = Instant::now();
    let study = sutro_fragment::walk::study::inspect(parent, c, 0)?;
    let shared = if turns {
        Some(sutro_lab::turns::Trajectory::new(parent, &study)?)
    } else {
        None
    };
    let mut arms = vec![Value::Null; variants.len() + 1];
    for j in 0..=variants.len() {
        let now = Instant::now();
        let k = if j == 0 {
            0
        } else {
            (j + i - 1) % variants.len() + 1
        };
        let (name, q, stats, begin) = if k == 0 {
            (
                if turns { "project_priced" } else { "walk" },
                study.program.clone(),
                json!({"passes":study.report["steps"],"focused":study.report["focused"],"carried":study.report["carried"]}),
                at,
            )
        } else {
            let arm = variants[k - 1];
            let (q, report) = if let Some(path) = shared.as_ref() {
                path.run(c, arm)?
            } else {
                sutro_lab::rescan::run(&study, c, arm)?
            };
            (arm, q, report, now)
        };
        let score = q.verify()?;
        let body = q.emit()?;
        let sha = sha256(&body);
        if k != 0
            && (stats["probes"].as_u64().unwrap_or(u64::MAX) > (cap * steps) as u64
                || score > study.program.score())
        {
            return Err("unmatched recheck budget or incorrect retention".into());
        }
        let seconds = begin.elapsed().as_secs_f64();
        if submit {
            let note = format!(
                "Group {}. {} on the same {steps}-step walk at seed {seed}.",
                i + 1,
                name
            );
            let r = db.submit(&body, key, lane, &note, seconds)?;
            if r.sha != sha || r.score != score {
                return Err("receipt mismatch".into());
            }
        } else if check && db.official(&body)?["score"] != score {
            return Err("external check failed".into());
        }
        arms[k] = json!({"arm":name,"score":score,"sha":sha,"stats":stats});
    }
    let mut result = task.clone();
    result["arms"] = json!(arms);
    if check && result != *task {
        return Err(format!("changed recheck {}", i + 1));
    }
    Ok(result)
}
fn one(
    db: &mut Archive,
    task: &Value,
    i: usize,
    submit: bool,
    check: bool,
) -> Result<Value, String> {
    let key = task["parent"].as_str().ok_or("missing parent hash")?;
    let seed = task["seed"].as_u64().ok_or("missing seed")?;
    let moves = task["size"].as_u64().ok_or("missing size")? as usize;
    let body = db.fetch(key)?;
    let parent = Program::parse(&body)?;
    let before = parent.verify()?;
    if task["cost"] != before || sha256(&body) != key {
        return Err("Starting program changed".into());
    }
    if matches!(task["family"].as_str(), Some("rescan" | "turns" | "ends")) {
        return rescan(db, &parent, task, i, submit, check);
    }
    let bands = task["family"] == "bands";
    let ramps = task["family"] == "ramps";
    let factors = task["family"] == "factors" || ramps;
    let modes: &[&str] = if ramps {
        &RAMPS
    } else if factors {
        &FACTORS
    } else if bands {
        &BANDS
    } else {
        &MODES
    };
    let lane = if ramps {
        "rust_ramps_matched"
    } else if factors {
        "rust_project_factors"
    } else if bands {
        "rust_region_controls"
    } else {
        LANE
    };
    let mut arms = vec![Value::Null; modes.len()];
    for j in 0..modes.len() {
        let at = (i + j) % modes.len();
        let name = modes[at];
        let now = Instant::now();
        let trial = arm::propose(name, &parent, seed, 0, moves)?;
        let score = trial.child.verify()?;
        let ir = if trial.child == parent {
            body.clone()
        } else {
            trial.child.emit()?
        };
        let sha = sha256(&ir);
        let seconds = now.elapsed().as_secs_f64();
        if at == 0
            && (check || task.get("expected").is_some())
            && (task["expected"] != sha || task["end"] != score)
        {
            return Err(format!(
                "prioritized run {} changed, got {sha} at {score}",
                i + 1
            ));
        }
        let stats = trial.stats;
        if submit {
            let area = match name {
                "pressure" => "proof region",
                "flat" => "no region bonus",
                "hunt_late" => "last 768 products",
                "hunt_earlier" => "768 earlier products",
                "hunt_all" => "all products",
                _ => "opposite region",
            };
            let note = if factors {
                format!("Trial {}. Compare {name} with the same initial program and seed {seed}. {} steps.",i+1,stats["steps"])
            } else {
                format!(
                    "Run {}. Matched repairs with {area}. {} passes at seed {seed}.",
                    i + 1,
                    stats["steps"]
                )
            };
            let r = db.submit(&ir, key, lane, &note, seconds)?;
            if r.sha != sha || r.score != score {
                return Err("archive receipt mismatch".into());
            }
        } else if check && db.official(&ir)?["score"] != score {
            return Err("external verification mismatch".into());
        }
        if bands || factors {
            if stats["config"]["focus"] != 263
                || stats["config"]["targets"] != 115
                || stats["config"]["flow"] != 6
            {
                return Err("unmatched focus or repair budget".into());
            }
            if score > before {
                return Err("unplanned increase in region test".into());
            }
            arms[at] = json!({"arm":name,"score":score,"sha":sha,"passes":stats["steps"],"windows":stats["focused"],"carried":stats["carried"],"region":stats.get("band").cloned().unwrap_or_else(||json!([0,4096]))});
            if factors {
                let mask = stats["config"]["mask"].as_u64().ok_or("no walk mask")?;
                let base = if ramps { 7 } else { at as u64 };
                let expected = 839151624u64
                    | ((base & 1) << 40)
                    | ((base & 2) << 41)
                    | ((base & 4) * 3 << 41)
                    | if ramps { (at as u64) << 60 } else { 0 };
                if mask != expected
                    || stats["config"]["moves"] != moves / 20
                    || stats["config"]["beam"] != 170
                {
                    return Err(format!(
                        "different options for {name}: {mask} vs {expected}"
                    ));
                }
                arms[at]["mask"] = json!(mask);
                arms[at]["exchanges"] = stats["exchanges"].clone();
                arms[at]["savings"] = stats["savings"].clone();
                arms[at]["accepted"] = stats["accepted"].clone();
            }
            continue;
        }
        let options = stats["options"].as_str().ok_or("missing options")?;
        let change = options.rsplit_once("--band ").ok_or("missing band")?.1;
        arms[at] = json!({"arm":name,"score":score,"sha":sha,"passes":stats["steps"],"windows":stats["windows"],"grouped":stats["bundled"],"region":change});
    }
    let mut result = task.clone();
    result["expected"] = arms[0]["sha"].clone();
    result["end"] = arms[0]["score"].clone();
    result["arms"] = json!(arms);
    if check && result != *task {
        return Err(format!("changed run {}", i + 1));
    }
    Ok(result)
}
fn main() -> Result<(), String> {
    let mut jobs = 1;
    let mut submit = false;
    let mut check = false;
    let mut limit = usize::MAX;
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("provide JSON Lines with starting cases")?;
    while let Some(k) = args.next() {
        match k.as_str() {
            "--check" => check = true,
            "--submit" => submit = true,
            "--jobs" => {
                jobs = args
                    .next()
                    .ok_or("jobs")?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
            }
            "--limit" => {
                limit = args
                    .next()
                    .ok_or("limit")?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if jobs == 0 || check && submit {
        return Err("invalid configuration".into());
    }
    let mut cases = std::fs::read_to_string(path)
        .map_err(|e| e.to_string())?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    cases.sort_by_key(|r| r["seed"].as_u64());
    cases.truncate(limit);
    if cases.is_empty() || cases.windows(2).any(|p| p[0]["seed"] == p[1]["seed"]) {
        return Err("empty or duplicated cases".into());
    }
    let n = cases.len();
    let lane = match cases[0]["family"].as_str() {
        Some("turns") => "rust_turns_matched",
        Some("ends") => "rust_ends_matched",
        Some("rescan") => "rust_recheck_controls",
        Some("ramps") => "rust_ramps_matched",
        Some("factors") => "rust_project_factors",
        Some("bands") => "rust_region_controls",
        _ => LANE,
    };
    let report = submit && cases.iter().all(|r| r["family"] == cases[0]["family"]);
    if report {
        Archive::open()?.brief(
            lane,
            "active",
            &format!("Comparing search variants on {n} preset cases."),
            None,
        )?;
    }
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let work = || -> Result<(), String> {
        let mut db = Archive::open()?;
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let row = one(&mut db, &cases[i], i, submit, check)?;
            let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
            if report && (finished % 4 == 0 || finished == 1) {
                db.brief(lane,"active",&format!("Verified {finished} of {n} comparisons with the same starting program and seed for each variant."),cases[i]["parent"].as_str())?;
            }
            if !check {
                let mut out = std::io::stdout().lock();
                writeln!(out, "{row}").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    };
    let outcome = std::thread::scope(|s| -> Result<(), String> {
        let workers = (0..jobs).map(|_| s.spawn(work)).collect::<Vec<_>>();
        for w in workers {
            w.join().map_err(|_| "worker panic")??;
        }
        Ok(())
    });
    if report {
        let (state, note) = if outcome.is_ok() {
            ("complete", format!("Finished {n} paired comparisons."))
        } else {
            (
                "paused",
                "Paused before finishing the planned comparisons.".into(),
            )
        };
        Archive::open()?.brief(lane, state, &note, None)?;
    }
    outcome?;
    let count = cases
        .iter()
        .map(|r| {
            if r["family"] == "turns" || r["family"] == "ends" {
                5
            } else if r["family"] == "rescan" {
                6
            } else if r["family"] == "factors" {
                8
            } else {
                3
            }
        })
        .sum::<usize>();
    eprintln!("{} matched comparisons, {} program endpoints.", n, count);
    Ok(())
}
