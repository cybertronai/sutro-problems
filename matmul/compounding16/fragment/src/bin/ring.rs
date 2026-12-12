#[path = "../cli/mod.rs"]
mod cli;
use cli::{Args, Parent, LANE};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sutro16::sha256;
use sutro_fragment::{
    ring::{self, Counts, Layout, Options},
    Config, Trace,
};
fn main() -> Result<(), String> {
    let Some(opt) = Args::read(true)? else {
        return Ok(());
    };
    let args = &opt.0;
    let has = |key: &str| opt.has(key);
    let get = |key: &str, default: &str| opt.get(key, default);
    let uint = |key: &str, d: usize| opt.uint(key, d);
    let signed = |key: &str, d: i32| opt.signed(key, d);
    let submit = has("--submit");
    let Parent {
        digest,
        p,
        score,
        mut store,
    } = opt.load()?;
    let t0 = Instant::now();
    let delay = uint("--delay", 0)?.min(3) as u8;
    let trace = Trace::new(&p)?
        .with_delay(delay)
        .with_forks(has("--fork"))
        .with_late_exports(has("--late"))
        .with_alias_slots(uint("--alias-slots", 0)?);
    let cfg = opt.config(true)?;
    let jobs = uint("--jobs", 1)?.clamp(1, 4);
    let width = uint("--width", 6)?.clamp(1, 32);
    let delta = uint("--delta", 1)?.clamp(1, 30);
    let start = uint("--first", 1)?;
    let stop = uint("--last", 9)?.min(31);
    let offset = uint("--offset", 0)?;
    let rounds = uint("--rounds", 1)?;
    if has("--walk") {
        use sutro_fragment::walk::{self, Options};
        let c = Options {
            cfg,
            width,
            steps: uint("--walk", 1)?,
            targets: uint("--targets", 92)?,
            focus: uint("--focus", 7)?,
            mask: uint("--mask", 15)? | walk::alias_slots(uint("--alias-slots", 0)?),
            late: has("--late"),
            forks: has("--fork"),
            delay,
            through: has("--through"),
            polish: uint("--polish", 0)?,
            rotate: uint("--rotate", 60)?,
            audit: uint("--audit", 0)?,
            flow: uint("--flow", 0)?,
        };
        let rows = if has("--precursor")
            || has("--study")
            || has("--snapshots")
            || has("--price-study")
            || has("--probe-study")
        {
            if jobs != 1 {
                return Err("walk diagnostics require one worker".into());
            }
            let mut result = walk::study::inspect(&p, c, uint("--study", 0)?)?;
            if has("--study") {
                result.report["study_summary"] = result.summary();
            }
            if has("--price-study") {
                result.price_study(c, uint("--price-study", 0)?)?;
            }
            if has("--probe-study") {
                use sutro_fragment::{reserve, timing, VARIED};
                let range = get("--probe-window", "");
                let (lo, hi) = range
                    .split_once('-')
                    .ok_or("expected --probe-window LO-HI")?;
                let products = [
                    lo.parse().map_err(|_| "invalid probe start")?,
                    hi.parse().map_err(|_| "invalid probe end")?,
                ];
                let mode = cfg.mode
                    & (VARIED
                        | reserve::JOINT_BOUND
                        | timing::BOUNDARY_COPIES
                        | timing::POOL_OUTPUTS
                        | timing::sum_relays(7));
                let probe = Config {
                    width: uint("--probe-beam", 271)?,
                    seed: uint("--probe-seed", cfg.seed as usize)? as u64,
                    jitter: 19,
                    pressure: 90,
                    span: 0,
                    mode,
                    ..cfg
                };
                result.probe_window(
                    c,
                    uint("--probe-study", 0)?,
                    products,
                    probe,
                    uint("--probe-slots", 6)?,
                )?;
            }
            if has("--snapshots") {
                let dir = std::path::PathBuf::from(get("--snapshots", ""));
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                for (i, b, e, p) in result.snapshots() {
                    for (label, q) in [("before", b), ("edited", e), ("priced", p)] {
                        let name = format!("{:04}-{label}.ir", i);
                        std::fs::write(dir.join(name), q.emit()?).map_err(|e| e.to_string())?
                    }
                }
            }
            if has("--precursor") {
                let ir = result.precursor.ok_or("no accepted follow-up")?.emit()?;
                std::fs::write(get("--precursor", ""), ir).map_err(|e| e.to_string())?;
            }
            if has("--check") && (has("--study") || has("--price-study") || has("--probe-study")) {
                for (id, control) in &result.controls {
                    let verdict = store.as_mut().unwrap().official(&control.emit()?)?;
                    if verdict["sha256"] != *id || verdict["score"] != control.score() {
                        return Err("diagnostic verdict mismatch".into());
                    }
                }
                result.report["verified_controls"] = json!(result.controls.len());
            }
            vec![(result.program, result.report)]
        } else {
            std::thread::scope(|s| {
                let pool = (0..jobs)
                    .map(|i| {
                        let p = &p;
                        let cfg = Config {
                            seed: cfg.seed.wrapping_add(i as u64),
                            ..cfg
                        };
                        s.spawn(move || walk::search(p, Options { cfg, ..c }))
                    })
                    .collect::<Vec<_>>();
                pool.into_iter()
                    .map(|j| j.join().unwrap())
                    .collect::<Result<Vec<_>, String>>()
            })?
        };
        let seconds = t0.elapsed().as_secs_f64();
        let mut summaries = vec![];
        let mut best = usize::MAX;
        for (q, mut report) in rows {
            if q.score() < score || q != p && has("--ties") || has("--check") {
                let ir = q.emit()?;
                report["child"] = json!(sha256(&ir));
                if has("--check") {
                    let verdict = store.as_mut().unwrap().official(&ir)?;
                    if verdict["sha256"] != report["child"] || verdict["score"] != report["score"] {
                        return Err("independent score or digest mismatch".into());
                    }
                    report["verified"] = verdict;
                }
                if submit && q != p && (q.score() < score || has("--ties")) {
                    let note=format!("Run {} paired, cyclic and inventory steps. Test {} follow-up fragments. Width {width}, beam {}, seed {}. Cost {score} to {}",report["steps"],report["focused"],cfg.width,report["seed"],q.score());
                    let r = store
                        .as_mut()
                        .unwrap()
                        .submit(&ir, &digest, LANE, &note, seconds)?;
                    report["receipt"] = json!({"status":r.status,"seq":r.seq,"previous":r.previous,"verify_s":r.verify_s});
                }
                if has("--out") && q.score() < best {
                    std::fs::write(get("--out", ""), ir).map_err(|e| e.to_string())?;
                    best = q.score()
                }
            }
            summaries.push(report);
        }
        println!(
            "{}",
            json!({"args":args,"parent":digest,"before":score,"seconds":seconds,"walks":summaries})
        );
        return Ok(());
    }
    if has("--seam") {
        use sutro_fragment::seam::{self, Options};
        let base = Options {
            width,
            offset,
            mask: uint("--mask", 31)?,
            cap: uint("--cap", 3)?.min(31),
            max_gap: delta,
            states: uint("--states", 24)?,
            slack: signed("--slack", 3)?,
            ties: has("--ties"),
            cfg,
        };
        let next = AtomicUsize::new(0);
        let mut results = std::thread::scope(|s| {
            let run = || -> Result<_, String> {
                let mut rows = vec![];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= rounds {
                        break;
                    }
                    let off = (offset + i) % width;
                    let cfg = Config {
                        seed: cfg.seed.wrapping_add(off as u64),
                        ..cfg
                    };
                    let (win, c) = seam::search(
                        &trace,
                        Options {
                            offset: off,
                            cfg,
                            ..base
                        },
                    )?;
                    rows.push((i, off, win, c));
                }
                Ok(rows)
            };
            let pool = (0..jobs).map(|_| s.spawn(run)).collect::<Vec<_>>();
            let mut rows = vec![];
            for h in pool {
                rows.extend(h.join().unwrap()?)
            }
            Ok::<_, String>(rows)
        })?;
        results.sort_by_key(|r| r.0);
        let elapsed = t0.elapsed().as_secs_f64();
        let mut wins = vec![];
        let mut stats = vec![];
        let mut lowest = usize::MAX;
        for (_, off, win, c) in results {
            stats.push(c.json());
            if let Some((q, d)) = win {
                let ir = q.emit()?;
                let after = q.score();
                let mut result =
                    json!({"score":after,"offset":off,"child":sha256(&ir),"details":d});
                if submit {
                    let note=format!("Choose storage tiers and input copies between {} replanned fragments. Width {width}, offset {off}, beam {}, seed {}. Cost {score} to {after}",d["windows"].as_array().unwrap().len(),cfg.width,cfg.seed);
                    let r = store
                        .as_mut()
                        .unwrap()
                        .submit(&ir, &digest, LANE, &note, elapsed)?;
                    result["receipt"] = json!({"status":r.status,"seq":r.seq,"previous":r.previous,"verify_s":r.verify_s});
                }
                if has("--out") && after < lowest {
                    std::fs::write(get("--out", ""), ir).map_err(|e| e.to_string())?;
                    lowest = after
                }
                wins.push(result);
            }
        }
        println!(
            "{}",
            json!({"args":args,"parent":digest,"before":score,"counts":stats,"wins":wins,"seconds":elapsed})
        );
        return Ok(());
    }
    let base = Options {
        low: 1,
        high: 2,
        slack: signed("--slack", 2)?,
        feasible: uint("--feasible", 1)?,
        retries: uint("--retries", 32)?,
        through: has("--through"),
        rotate: uint("--rotate", 0)?,
        flow: uint("--flow", 0)?,
        polish: uint("--polish", 0)?.min(32),
        cfg,
    };
    let mut work = vec![];
    for off in offset..offset + rounds {
        for low in start..stop {
            for high in low + 1..=(low + delta).min(stop) {
                work.push((off % width, low, high));
            }
        }
    }
    let next = AtomicUsize::new(0);
    let mut result = std::thread::scope(|s| {
        let run = || -> Result<_, String> {
            let mut rows = vec![];
            let mut layout = None;
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= work.len() {
                    break;
                }
                let (off, low, high) = work[i];
                let cfg = Config {
                    seed: cfg.seed.wrapping_add(off as u64),
                    ..cfg
                };
                if !matches!(&layout,Some((a,_))if *a==off) {
                    layout = Some((off, Layout::new(&trace, width, off)))
                }
                let l = &layout.as_ref().unwrap().1;
                let (win, c) = ring::search(
                    &trace,
                    l,
                    Options {
                        low,
                        high,
                        cfg,
                        ..base
                    },
                )?;
                rows.push((i, win, c, l.regions()));
            }
            Ok(rows)
        };
        let pool = (0..jobs).map(|_| s.spawn(run)).collect::<Vec<_>>();
        let mut rows = vec![];
        for h in pool {
            rows.extend(h.join().unwrap()?)
        }
        Ok::<_, String>(rows)
    })?;
    result.sort_by_key(|r| r.0);
    let mut counts = Counts::default();
    let mut saved = vec![];
    for (i, win, c, n) in result {
        let (off, low, high) = work[i];
        if has("--detail") {
            println!(
                "{}",
                json!({"index":i,"offset":off,"tiers":[low,high],"regions":n,"counts":c.json(),
                  "win":win.as_ref().map(|(_,d)|d)})
            );
        }
        counts.add(c);
        if let Some((q, d)) = win {
            if has("--ties") || q.score() < score {
                saved.push((q.score(), off, q, d))
            }
        }
    }
    saved.sort_by_key(|r| r.0);
    let elapsed = t0.elapsed().as_secs_f64();
    let mut receipts = vec![];
    for (after, off, q, d) in saved {
        let ir = q.emit()?;
        let mut entry = json!({"score":after,"offset":off,"details":d,"child":sha256(&ir)});
        if submit {
            let note=format!("Replan a cycle through {} fragments across tiers {} and {}. Width {width}, offset {off}, beam {}, seed {}. Cost {score} to {after}",d["windows"].as_array().unwrap().len(),d["tiers"][0],d["tiers"][1],cfg.width,cfg.seed);
            let r = store
                .as_mut()
                .unwrap()
                .submit(&ir, &digest, LANE, &note, elapsed)?;
            entry["receipt"] =
                json!({"status":r.status,"seq":r.seq,"previous":r.previous,"verify_s":r.verify_s});
        }
        if has("--out") && receipts.is_empty() {
            std::fs::write(get("--out", ""), ir).map_err(|e| e.to_string())?
        }
        receipts.push(entry);
    }
    println!(
        "{}",
        json!({"args":args,"parent":digest,"before":score,"networks":work.len(),"counts":counts.json(),
        "wins":receipts,"seconds":elapsed})
    );
    Ok(())
}
