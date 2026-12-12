//! Offline replay against a restored archive. Every pass uses the fixed
//! parent digest and the official checker. No replay submits a candidate.
use super::{parse_from, sha256, trial, Archive, Config, Value};
fn cfg(row: &Value) -> Result<Config, String> {
    let args = row["args"].as_str().ok_or("missing replay arguments")?;
    let mut c = parse_from(args.split_whitespace().map(str::to_owned))?;
    c.seed = row["seed"].as_u64().unwrap() as u32;
    c.steps = row["steps"].as_u64().unwrap() as usize;
    c.parent = row["parent"].as_str().unwrap().to_string();
    c.submit = false;
    c.pool = 0;
    Ok(c)
}
fn verify(v: &Value, row: &Value, keys: &[&str]) -> Result<(), String> {
    for &k in keys {
        if row[k].is_null() || v[k] != row[k] {
            return Err(format!(
                "replay mismatch on {k} expected {} got {}",
                row[k], v[k]
            ));
        }
    }
    Ok(())
}
fn win(db: &mut Archive, row: &Value) -> Result<(), String> {
    let mut c = cfg(row)?;
    c.detail = true;
    let v = trial(db, &c, 0)?;
    verify(
        &v,
        row,
        &[
            "parent",
            "seed",
            "initial",
            "score",
            "sha",
            "scans",
            "stitched",
            "bundled",
            "tables",
            "windows",
            "rotations",
        ],
    )?;
    if v["steps"][0]["proposal"] != row["proposal"] {
        return Err("first packet assignment changed".into());
    }
    let last = v["steps"].as_array().unwrap().last().unwrap();
    if !row["record_sha"].is_null() && row["record_sha"] != row["sha"] {
        if last["proposal"] != row["record_sha"] || last["assigned"] != row["score"] {
            return Err("pre-refinement record changed".into());
        }
        println!("Placement {} reproduced {}", row["score"], last["proposal"]);
    }
    let mut hits = vec![last["repair"]["width"].clone()];
    hits.extend(
        last["repair"]["hits"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|h| h[3].as_i64().unwrap() > 0)
            .cloned(),
    );
    if row["hit"] != Value::Array(hits) {
        return Err("improving repair changed".into());
    }
    println!("Record {} reproduced {}", row["score"], v["sha"]);
    Ok(())
}
fn placement(row: &Value) -> Result<Config, String> {
    let mut reference = row.clone();
    reference["args"] = row["controls"]["placement"]["args"].clone();
    cfg(&reference)
}
fn controls(db: &mut Archive, row: &Value) -> Result<(), String> {
    for (name, expected) in row["controls"].as_object().unwrap() {
        let mut c = cfg(row)?;
        match name.as_str() {
            "none" => {
                c.stitch.radius = 0;
                c.swing.count = 0;
                c.cohort.groups = 0
            }
            "groups" => c.cohort.groups = 0,
            "placement" => c = placement(row)?,
            "deep" => c.deep = false,
            "solo" => c.stitch.radius = 0,
            "pause" => c.cohort.pause = 0,
            "pending" => c.cohort.pending = 1,
            "obstacles" => c.cohort.obstacles = 0,
            "left" => c.cohort.left = 0,
            "flex" => c.cohort.flex = 0,
            "reserve" => c.cohort.reserve = false,
            "tree" => c.cohort.tree = false,
            "internal" => c.cohort.internal = false,
            "ports" => c.cohort.ports = false,
            "debt" => c.cohort.debt = 0,
            "halo" => c.halo = 0,
            "tiles" => c.cohort.tiles = 0,
            "bypass" => c.cohort.bypass = 0,
            "paths" => c.cohort.paths = 0,
            "cluster" => c.cluster = 0,
            "sites" => c.sites.clear(),
            "slide" => c.cohort.slide = 0,
            "capture" => c.cohort.capture = 0,
            "duo" => c.cohort.duo = 0,
            "defer" => c.cohort.defer = false,
            "chain" => c.cohort.chain = false,
            "fork" => c.cohort.fork = 0,
            "shift" => c.cohort.shift = 0,
            "pivot" => c.cohort.pivot = 0,
            "pin-paths" => c.swing.paths = 0,
            "pin-tail" => c.swing.tail = 0,
            "pin-feed" => c.swing.feed = 0,
            "pin-flex" => c.swing.flex = 0,
            "pin" => c.swing.pin = 0,
            "pin-exact" => c.swing.exact = false,
            "swing-pack" => c.swing.pack = false,
            "swing" => c.swing.count = 0,
            "relay" => c.cohort.relay = 0,
            "cross" => c.cohort.cross = 0,
            "bias" => c.cohort.bias = 0,
            "short" => c.cohort.short = false,
            "mix" => c.mix = 0,
            "trim" => c.trim = false,
            "lean" => c.lean = false,
            "pulse" => c.pulse = 1,
            "carry" => c.carry = 0,
            "joint" => c.joint = false,
            "edges" => c.edges = false,
            "timing" => c.timing = 0,
            "partials" => c.partials = 0,
            "sum-relays" => c.sum_relays = 0,
            "raw-relays" => c.raw_relays = 0,
            "pool-outputs" => c.pool_outputs = false,
            "feedback" => c.feedback = 0,
            "compress" => c.compress = 0,
            "contract" => c.contract = 0,
            "probe" => c.probe = 0,
            "focus" => c.focus = 11,
            "pack" => c.cohort.pack = false,
            "across" => c.cohort.across = false,
            "singles" => c.stitch.size = 1,
            "fixed" => c.stitch.retier = false,
            "rotate" => c.rotate = 0,
            "strict" => c.neutral = false,
            "repair" => c.targets = 0,
            "direct" => {
                let mut d = parse_from(
                    expected["args"]
                        .as_str()
                        .unwrap()
                        .split_whitespace()
                        .map(str::to_owned),
                )?;
                d.parent = c.parent;
                d.lines = 0;
                if d.rotate == 0
                    && d.cohort.groups == 0
                    && d.stitch.radius == 0
                    && d.contract == 0
                    && d.swing.count == 0
                {
                    d.seed = c.seed;
                }
                d.submit = false;
                c = d;
            }
            _ => return Err(format!("unknown replay control {name}")),
        }
        let v = trial(db, &c, 0)?;
        verify(&v, expected, &["score", "sha"])?;
        println!("Control {} {name} reproduced {}", row["score"], v["score"]);
    }
    Ok(())
}
fn fresh(db: &mut Archive, row: &Value) -> Result<(), String> {
    let Some(arms) = row["fresh"].as_object() else {
        return Ok(());
    };
    for (arm, expected) in arms {
        let mut c = cfg(row)?;
        if arm == "no" {
            c.swing.count = 0;
            c.cohort.groups = 0;
            c.stitch.radius = 0
        } else if row["arm"] == "no" {
            c = placement(row)?;
        }
        c.seed = expected["seed"].as_u64().unwrap() as u32;
        let mut table = String::new();
        let mut wins_at = vec![];
        let mut windows = 0;
        let count = expected["count"].as_u64().unwrap();
        for i in 0..count {
            let v = trial(db, &c, i as usize)?;
            if v["score"].as_u64() < v["initial"].as_u64() {
                wins_at.push(i);
            }
            windows += v["windows"].as_u64().unwrap();
            let line = [
                "parent",
                "seed",
                "initial",
                "score",
                "sha",
                "scans",
                "stitched",
                "rotations",
                "windows",
            ]
            .map(|k| match &v[k] {
                Value::String(s) => s.clone(),
                x => x.to_string(),
            });
            table.push_str(&line.join("\t"));
            table.push('\n');
        }
        let wins = wins_at.len();
        if expected["wins_at"] != serde_json::json!(wins_at)
            || expected["wins"] != wins
            || expected["windows"] != windows
            || expected["digest"] != sha256(&table)
        {
            return Err(format!("fresh replay changed for {} {arm}", row["score"]));
        }
        println!("Fresh {} {arm} reproduced {wins}/{count}", row["score"]);
    }
    Ok(())
}
/// Re-run the exact final cost-saving action on every prefix. A local
/// solve keeps the recorded rank and beam. A rotation keeps its draw.
/// A placement reuses the draw and the selected mode of the mixed walk.
fn onset(db: &mut Archive, row: &Value) -> Result<(), String> {
    let c = cfg(row)?;
    let args = row["controls"]["direct"]["args"]
        .as_str()
        .ok_or("no direct control")?;
    let mut probe = parse_from(args.split_whitespace().map(str::to_owned))?;
    probe.lines = 0;
    let mut witnesses = vec![];
    let result = super::trial_with(db, &c, 0, |p, k, phase| {
        if p.score() < row["initial"].as_u64().unwrap() as usize {
            return Ok(());
        }
        let q = if probe.cohort.groups > 0
            || probe.stitch.radius > 0
            || probe.swing.count > 0
            || probe.contract > 0
        {
            super::run_steps(p, &probe, probe.seed, |_, _, _| Ok(()), |_, _| Ok(false))?.child
        } else if probe.rotate > 0 {
            let mut q = p.clone();
            super::walk::rotate(&mut q, &probe, probe.seed)?;
            q
        } else {
            super::walk::repair(p, p, &probe, c.seed)?.0
        };
        if q.score() < row["initial"].as_u64().unwrap() as usize {
            q.addresses()?;
            q.verify()?;
            witnesses.push((k, phase, sha256(&q.emit()?)));
        }
        Ok(())
    })?;
    verify(&result, row, &["score", "sha"])?;
    if witnesses.is_empty() {
        return Err("positive patch did not replay".into());
    }
    println!(
        "{}",
        serde_json::json!({"score":row["score"],"prefixes":witnesses})
    );
    Ok(())
}
/// Recreate the neutral ancestry from one stored parent. All later
/// parents in this path come from the preceding in-memory walk.
fn lineage(db: &mut Archive) -> Result<(), String> {
    let rows: Vec<Value> =
        serde_json::from_str(include_str!("../lineage.json")).map_err(|e| e.to_string())?;
    let first = rows[0]["parent"].as_str().ok_or("missing first digest")?;
    let mut parent = super::Program::parse(&db.fetch(first)?)?;
    for row in rows {
        let c = cfg(&row)?;
        let initial = parent.verify()?;
        if row["parent"] != sha256(&parent.emit()?) || row["initial"] != initial {
            return Err("lineage parent changed".into());
        }
        let mut path = Vec::new();
        let run = super::run_steps(
            &parent,
            &c,
            c.seed,
            |q, k, phase| {
                if phase == "placement" && q != &parent && (k == 1 || q.score() < initial) {
                    path.push(q.clone());
                }
                Ok(())
            },
            |_, _| Ok(false),
        )?;
        parent = run.child;
        if path.last() != Some(&parent) {
            path.push(parent.clone());
        }
        let expected = row["receipts"]
            .as_array()
            .ok_or("missing lineage receipt")?;
        if path.len() != expected.len() || row["score"] != parent.score() {
            return Err("lineage length or final score changed".into());
        }
        for (q, receipt) in path.into_iter().zip(expected) {
            let score = super::trace::ordered(&q)?;
            q.addresses()?;
            let ir = q.emit()?;
            let sha = sha256(&ir);
            if sha != receipt["sha"]
                || receipt["score"] != score
                || db.official(&ir)?["score"] != score
            {
                return Err(format!("lineage mismatch at {}", receipt["seq"]));
            }
            println!(
                "Lineage {} reproduced {score} with {} copies {sha}",
                receipt["seq"],
                q.ops.len() - 7936
            );
        }
    }
    Ok(())
}
/// Freeze the prefix of the 61,601 branch just before its last local
/// repairs, then independently search the same region using packet DP.
fn fork(db: &mut Archive) -> Result<(), String> {
    use super::{migrate_with, Program, ADAPTIVE_OPTIONS};
    let row: Value =
        serde_json::from_str(include_str!("../fork.json")).map_err(|e| e.to_string())?;
    let seed = row["seed"].as_u64().unwrap() as u32;
    let parent = Program::parse(&db.fetch(row["parent"].as_str().unwrap())?)?;
    let verify = |db: &mut Archive, p: &Program, key: &Value, score: usize| -> Result<(), String> {
        let ir = p.emit()?;
        if sha256(&ir) != *key || p.verify()? != score || db.official(&ir)?["score"] != score {
            return Err(format!("fork replay disagrees with {key}"));
        }
        Ok(())
    };
    let (first, _) = migrate_with(
        &parent,
        seed,
        1,
        &format!("{ADAPTIVE_OPTIONS} --targets 0 --rotate 0"),
    )?;
    verify(db, &first, &row["first"], 61602)?;
    let (a, _) = migrate_with(
        &parent,
        seed,
        row["steps"].as_u64().unwrap() as usize,
        ADAPTIVE_OPTIONS,
    )?;
    verify(db, &a, &row["prefix"], 61602)?;
    let (b, _) = migrate_with(
        &a,
        row["draw"].as_u64().unwrap() as u32,
        1,
        "--bare --lines 0 --rotate 20",
    )?;
    verify(db, &b, &row["rotation"], 61602)?;
    let (c, _) = migrate_with(&b, seed, 1, row["probe"].as_str().unwrap())?;
    verify(db, &c, &row["repair"], 61601)?;
    println!("Isolated repair reproduced {}", row["repair"]);
    let root = Program::parse(&b.emit()?)?;
    for case in row["tests"].as_array().unwrap() {
        let options = format!(
            "{} {}",
            row["options"].as_str().unwrap(),
            case["args"].as_str().unwrap()
        );
        let (q, k) = migrate_with(
            &root,
            row["packet_seed"].as_u64().unwrap() as u32,
            1,
            &options,
        )?;
        verify(
            db,
            &q,
            &case["sha"],
            case["score"].as_u64().unwrap() as usize,
        )?;
        if case["copies"] != q.ops.len() - 7936
            || case["tables"] != k.tables
            || case["bundled"] != k.bundled
            || k.windows != 0
            || k.rotations != 0
        {
            return Err(format!("unexpected packet counters for {options}"));
        }
        println!(
            "Packet pass reproduced {} over {} states with {}",
            case["score"], k.tables, case["sha"]
        );
    }
    Ok(())
}
fn handoff(db: &mut Archive) -> Result<(), String> {
    let rows: Vec<Value> =
        serde_json::from_str(include_str!("../handoff.json")).map_err(|e| e.to_string())?;
    for row in rows {
        let args = row["args"].as_str().ok_or("missing handoff arguments")?;
        let mut c = parse_from(args.split_whitespace().map(str::to_owned))?;
        c.detail = true;
        c.submit = false;
        let mut first = None;
        let actual = super::trial_with(db, &c, 0, |p, k, phase| {
            if k == 1 && phase == "placement" {
                first = Some(p.emit()?);
            }
            Ok(())
        })?;
        verify(
            &actual,
            &row,
            &[
                "parent",
                "seed",
                "initial",
                "score",
                "sha",
                "tables",
                "bundled",
                "scans",
                "stitched",
                "copies",
                "start_copies",
                "rotations",
                "windows",
            ],
        )?;
        let ir = first.ok_or("no first placement")?;
        if row["proposal"] != sha256(&ir) || row["assigned"] != db.official(&ir)?["score"] {
            return Err(format!("first placement changed for {}", row["tag"]));
        }
        println!(
            "{} matched {} at {} reads, ending at {}",
            row["tag"], row["proposal"], row["assigned"], row["sha"]
        );
    }
    Ok(())
}
fn comparison(db: &mut Archive, kind: &str) -> Result<(), String> {
    let copies = kind != "cohorts";
    let data = if kind == "transit" {
        include_str!("../transit.json")
    } else if kind == "compression" {
        include_str!("../compression.json")
    } else if copies {
        include_str!("../copy_counts.json")
    } else {
        include_str!("../cohorts.json")
    };
    let rows: Vec<Value> = serde_json::from_str(data).map_err(|e| e.to_string())?;
    for row in rows {
        let args = row["args"].as_str().ok_or("missing comparison arguments")?;
        let mut c = parse_from(args.split_whitespace().map(str::to_owned))?;
        c.submit = false;
        if !copies
            && (c.rotate != 0
                || c.targets != 0
                || c.lines != 0
                || c.stitch.radius != 0
                || c.leaps.count != 0
                || c.steps != 1)
        {
            return Err("cohort comparison requires a single placement pass".into());
        }
        let v = trial(db, &c, 0)?;
        verify(
            &v,
            &row,
            &[
                "parent", "seed", "initial", "score", "sha", "tables", "bundled",
            ],
        )?;
        if kind == "transit" {
            let passes = v["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| {
                    let s = &x["swing"];
                    let choice = &s["choice"];
                    [
                        s["tried"].as_u64().unwrap_or(0),
                        s["scheduled"].as_u64().unwrap_or(0),
                        s["feasible"].as_u64().unwrap_or(0),
                        choice["count"]
                            .as_u64()
                            .unwrap_or(u64::from(!choice.is_null())),
                        choice["routed"].as_u64().unwrap_or(0),
                    ]
                })
                .collect::<Vec<_>>();
            if row["passes"] != serde_json::json!(passes) {
                return Err(format!("changed transit counts for {}", row["tag"]));
            }
        }
        if copies {
            verify(
                &v,
                &row,
                &["start_copies", "copies", "rotations", "windows"],
            )?;
            println!(
                "Copies {} -> {} at {} reads reproduced {}",
                row["start_copies"], v["copies"], v["score"], v["sha"]
            );
        } else {
            println!("Cohort {} reproduced {}", row["score"], v["sha"]);
        }
    }
    Ok(())
}
pub fn run(kind: &str, keys: &[u64]) -> Result<(), String> {
    let mut db = Archive::open()?;
    if kind == "handoff" {
        if !keys.is_empty() {
            return Err("handoff uses all selected checks".into());
        }
        return handoff(&mut db);
    }
    if kind == "fork" {
        if !keys.is_empty() {
            return Err("fork uses the frozen 61,601 branch".into());
        }
        return fork(&mut db);
    }
    if kind == "lineage" {
        if !keys.is_empty() {
            return Err("lineage uses all steps".into());
        }
        return lineage(&mut db);
    }
    if matches!(kind, "cohorts" | "copies" | "compression" | "transit") {
        if !keys.is_empty() {
            return Err("comparison uses all seed trials".into());
        }
        return comparison(&mut db, kind);
    }
    if kind == "all" && keys.is_empty() {
        handoff(&mut db)?;
        fork(&mut db)?;
        comparison(&mut db, "cohorts")?;
        comparison(&mut db, "transit")?;
        comparison(&mut db, "copies")?;
        comparison(&mut db, "compression")?;
        lineage(&mut db)?;
    }
    let rows: Value =
        serde_json::from_str(include_str!("../records.json")).map_err(|e| e.to_string())?;
    let mut matched = false;
    for &key in keys {
        if !rows.as_array().unwrap().iter().any(|r| r["score"] == key) {
            return Err(format!("unknown replay score {key}"));
        }
    }
    for row in rows.as_array().unwrap() {
        if !keys.is_empty() && !keys.contains(&row["score"].as_u64().unwrap()) {
            continue;
        }
        if matches!(kind, "onset" | "all") {
            matched = true;
            onset(&mut db, row)?
        }
        if kind.parse::<u64>().ok() == row["score"].as_u64() || matches!(kind, "wins" | "all") {
            matched = true;
            win(&mut db, row)?
        }
        if matches!(kind, "controls" | "all") {
            matched = true;
            controls(&mut db, row)?
        }
        if matches!(kind, "fresh" | "all") {
            matched = true;
            fresh(&mut db, row)?
        }
    }
    if !matched {
        return Err(
            "use --replay wins|controls|fresh|onset|cohorts|copies|compression|transit|fork|handoff|lineage|all|SCORE".into(),
        );
    }
    Ok(())
}
