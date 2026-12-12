#![recursion_limit = "256"]
use sutro_order::meter;
mod model;
mod replay;
use model::{Bounds, Stats, Trace};
use serde_json::json;
use std::time::Instant;
use sutro16::{sha256, work, Archive, Program};
use sutro_copy_search::Mt;
use sutro_order::sat;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut cfg = Bounds::default();
    let (mut seed, mut parent, mut start, mut stride, mut count, mut chain, mut submit) =
        (21863u32, None, 1usize, 1usize, 150usize, false, false);
    let mut lane = "rust_order".to_owned();
    let mut shuffle = false;
    let mut skip = 0usize;
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--replay" | "--audit" => {
                return replay::check(
                    &args.next().ok_or("missing study file")?,
                    k == "--audit",
                    args.next().as_deref(),
                )
            }
            "--seed" => seed = read!(),
            "--width" => cfg.width = read!(),
            "--gap" => cfg.gap = read!(),
            "--radius" => cfg.radius = read!(),
            "--pad" => cfg.pad = read!(),
            "--outer" => cfg.outer = read!(),
            "--rent" => cfg.rent = read!(),
            "--stream" => cfg.stream = true,
            "--credit" => cfg.credit = read!(),
            "--unit" => cfg.unit = read!(),
            "--insert" => {
                cfg.routes = true;
                cfg.drop = true;
                cfg.insert = read!()
            }
            "--require" => cfg.require = true,
            "--allowance" => cfg.allowance = read!(),
            "--conflicts" => cfg.limit = read!(),
            "--cost" => cfg.cost = read!(),
            "--motion" => cfg.motion = read!(),
            "--tiers" => cfg.tiers = read!(),
            "--dense" => cfg.dense = true,
            "--sums" => cfg.sums = true,
            "--routes" => cfg.routes = true,
            "--drop" => {
                cfg.routes = true;
                cfg.drop = true
            }
            "--start" => start = read!(),
            "--stride" => stride = read!(),
            "--count" => count = read!(),
            "--skip" => skip = read!(),
            "--parent" => parent = Some(args.next().ok_or("missing hash")?),
            "--lane" => lane = args.next().ok_or("missing lane")?,
            "--chain" => chain = true,
            "--submit" => submit = true,
            "--shuffle" => shuffle = true,
            _ => return Err(format!("invalid option {k}")),
        }
    }
    if cfg.gap > 64
        || !(2..=128).contains(&cfg.width)
        || cfg.pad > 256
        || cfg.outer > 150
        || cfg.rent > 12000
        || cfg.rent > 0 && (chain || cfg.insert > 0)
        || ![1, 2, 4, 8].contains(&cfg.unit)
        || cfg.credit > 4
        || cfg.insert > 12
        || cfg.require && cfg.insert == 0
        || cfg.outer > 0 && (cfg.radius == 0 || chain)
        || !(-1..=12).contains(&cfg.allowance)
        || cfg.radius > 20
        || cfg.limit < 0
        || !(-128..=128).contains(&cfg.cost)
        || count == 0
        || start == 0
        || stride == 0
        || chain && !submit
        || !lane.starts_with("rust_")
    {
        return Err("invalid experiment parameters".into());
    }
    let mut db = Archive::open()?;
    let mut key = if let Some(h) = parent {
        db.identify(&h)?
    } else {
        db.best()?
    };
    let mut trace = Trace::new(Program::parse(&db.fetch(&key)?)?)?;
    let original = key.clone();
    let before = trace.p.score();
    let mut starts = (start..=trace.p.ops.len() + 1 - cfg.width)
        .step_by(stride)
        .collect::<Vec<_>>();
    if shuffle {
        Mt::native(seed).shuffle(&mut starts);
    }
    if skip >= starts.len() {
        return Err("no regions selected".into());
    }
    starts.drain(..skip);
    starts.truncate(count);
    let begin = Instant::now();
    let mut stats = Stats::default();
    let mut best = before;
    trace.prices(&key, &cfg)?;
    trace.prepare(&cfg, &starts, &mut stats)?;

    if submit {
        std::fs::create_dir_all(work().join("orders")).map_err(|e| e.to_string())?
    }
    for (j, &l) in starts.iter().enumerate() {
        if submit && j % 200 == 0 {
            db.brief(&lane,"active",&format!("Solve order and storage together. Tested {j} of {} regions with {} instructions each.",starts.len(),cfg.width),Some(&key))?
        }
        let l = l.min(trace.p.ops.len() + 1 - cfg.width);
        let tick = Instant::now();
        if let Some(changes) = trace.expand(l, &cfg, &mut stats)? {
            let q = changes.apply(&trace.p)?;
            let changed = trace.p != q;
            let ir = if changed { q.emit()? } else { db.fetch(&key)? };
            let sha = sha256(&ir);
            let seconds = tick.elapsed().as_secs_f64();
            let moved = changes
                .order
                .iter()
                .enumerate()
                .filter(|(i, t)| l + *i != **t)
                .count();
            let mut row = json!({"sha":sha,"score":q.score(),"before":trace.p.score(),"parent":key,"tiers":changes.tiers,
                "place":changes.place,
                "order":changes.order,"links":changes.links,"erase":changes.erase,"moved":moved,"first":l,"delta":changes.delta,"seconds":seconds});
            if submit {
                let note=format!("Reorder {moved} of {} instructions from {l}, reassign {} values and retarget {} reads. Copy count {:+}. Seed {seed}.",changes.order.len(),changes.tiers.len(),changes.links.len(),changes.place.len() as i32-changes.erase.len() as i32);
                let rec = db.submit(&ir, &key, &lane, &note, seconds)?;
                row["seq"] = json!(rec.seq);
                row["status"] = json!(rec.status);
                if changed {
                    std::fs::write(
                        work().join("orders").join(format!("{}.json", rec.seq)),
                        row.to_string(),
                    )
                    .map_err(|e| e.to_string())?;
                }
            } else if db.official(&ir)?["score"] != q.score() {
                return Err("scorer mismatch".into());
            }
            println!("{row}");
            best = best.min(q.score());

            if changed && chain {
                if !submit {
                    return Err("--chain requires --submit".into());
                }
                key = sha;
                trace = Trace::new(q)?;
            }
        }
    }
    let elapsed = begin.elapsed().as_secs_f64();
    let summary = json!({"parent":original,"before":before,"best":best,"width":cfg.width,"radius":cfg.radius,
        "outer":cfg.outer,"allowance":cfg.allowance,"extended":stats.extended,"extra":stats.extra,"paths":stats.paths,
        "rent":cfg.rent,"unit":cfg.unit,"credit":cfg.credit,"stream":cfg.stream,
        "insert":cfg.insert,"require":cfg.require,"slots":stats.slots,"skipped":stats.skipped,
        "gap":cfg.gap,"pad":cfg.pad,"conflicts":cfg.limit,"cost":cfg.cost,"motion":cfg.motion,"tiers":cfg.tiers,"dense":cfg.dense,"routes":cfg.routes,"drop":cfg.drop,"sums":cfg.sums,
        "start":start,"stride":stride,"skip":skip,"seed":seed,"shuffle":shuffle,"chain":chain,"trials":stats.calls,
        "solutions":stats.wins,"infeasible":stats.closed,"capped":stats.capped,"variables":stats.vars,
        "clauses":stats.clauses,"seconds":elapsed,"final":key});
    if submit {
        db.brief(
            &lane,
            "complete",
            &format!(
                "Tested {} regions in {:.2} s. {} solutions, {} conflict limits.",
                stats.calls, elapsed, stats.wins, stats.capped
            ),
            Some(&key),
        )?;
    }
    println!("{summary}");
    Ok(())
}
