//! Compare new layouts without using an earlier program as their starting point.
//! Split the screening and deeper exploration into separately replayable runs.
use serde_json::{json, Value};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sutro16::{flow, sha256, Archive, Program};
use sutro_lab::{arm, blueprint::Design};

const ROOT: &str = "rust_blueprint";
const REFINE: &str = "rust_blueprint_refine";

struct Run {
    seed: u64,
    jobs: usize,
    submit: bool,
    moves: usize,
    starts: usize,
    items: Vec<(usize, Design)>,
    passes: Vec<String>,
}

fn parts(list: &str) -> Result<Vec<usize>, String> {
    list.split(',')
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| format!("integer list expected, got {list}"))
        })
        .collect()
}
fn catalog(d: &Design, mode: &str) -> Result<Vec<Design>, String> {
    let mut list = vec![];
    match mode {
        "one" => list.push(d.clone()),
        "geometry" => {
            let alternatives = [
                vec![5, 5, 6],
                vec![5, 6, 5],
                vec![6, 5, 5],
                vec![4, 6, 6],
                vec![6, 6, 4],
                vec![4; 4],
                vec![8, 8],
                vec![6, 4, 6],
            ];
            for split in [8, 7, 9, 6, 10] {
                for (i, left) in alternatives.iter().enumerate() {
                    for (j, right) in alternatives.iter().enumerate() {
                        if i == j || i < 3 && j < 3 || i == 0 || j == 2 {
                            list.push(Design {
                                split,
                                left: left.clone(),
                                right: right.clone(),
                                ..d.clone()
                            });
                        }
                    }
                }
            }
        }
        "walks" => {
            for order in 0..=6 {
                for weave in 0..=4 {
                    for relay in 0..=4 {
                        for serial in [false, true] {
                            list.push(Design {
                                order,
                                weave,
                                relay,
                                serial,
                                ..d.clone()
                            })
                        }
                    }
                }
            }
        }
        "chunks" => {
            for inner in [
                vec![2; 8],
                vec![1; 16],
                vec![4; 4],
                vec![3, 3, 3, 3, 3, 1],
                vec![3, 2, 2, 2, 2, 2, 2, 1],
                vec![1, 2, 2, 2, 2, 2, 2, 3],
                vec![2, 3, 3, 3, 3, 2],
                vec![3, 3, 2, 2, 3, 3],
                vec![1, 3, 2, 2, 2, 2, 3, 1],
                vec![1, 2, 2, 2, 2, 2, 2, 2, 1],
            ] {
                for split in [8, 7, 9] {
                    for relay in [0, 2, 4] {
                        for serial in [false, true] {
                            list.push(Design {
                                inner: inner.clone(),
                                split,
                                relay,
                                serial,
                                ..d.clone()
                            })
                        }
                    }
                }
            }
        }
        _ => return Err(format!("unknown design catalog {mode}")),
    }
    Ok(list)
}
fn parse() -> Result<Run, String> {
    let mut d = Design::default();
    let mut run = Run {
        seed: 393872,
        jobs: 1,
        submit: false,
        moves: 2048,
        starts: 820,
        items: vec![],
        passes: vec![],
    };
    let mut mode = "one".to_owned();
    let mut only = None;
    let mut args = std::env::args().skip(1);
    while let Some(k) = args.next() {
        let mut next = || args.next().ok_or_else(|| format!("missing value for {k}"));
        macro_rules! read {
            () => {
                next()?.parse().map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--left" => d.left = parts(&next()?)?,
            "--right" => d.right = parts(&next()?)?,
            "--split" => d.split = read!(),
            "--inner" => d.inner = parts(&next()?)?,
            "--order" => d.order = read!(),
            "--weave" => d.weave = read!(),
            "--relay" => d.relay = read!(),
            "--serial" => d.serial = true,
            "--design-seed" => d.seed = read!(),
            "--passes" => run.passes = next()?.split(',').map(String::from).collect(),
            "--seed" => run.seed = read!(),
            "--jobs" => run.jobs = read!(),
            "--moves" => run.moves = read!(),
            "--starts" => run.starts = read!(),
            "--submit" => run.submit = true,
            "--catalog" => mode = next()?,
            "--only" => only = Some(parts(&next()?)?),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    let designs = catalog(&d, &mode)?;
    let choices = only.unwrap_or_else(|| (0..designs.len()).collect());
    for id in choices {
        run.items.push((
            id,
            designs
                .get(id)
                .ok_or("design number out of bounds")?
                .clone(),
        ))
    }
    if run.items.is_empty() || !(1..=64).contains(&run.jobs) || run.moves == 0 || run.starts == 0 {
        return Err("invalid experiment bounds".into());
    }
    Ok(run)
}
fn save(
    db: &mut Archive,
    p: &Program,
    parent: Option<&str>,
    submit: bool,
    note: &str,
    start: Instant,
) -> Result<Value, String> {
    let ir = p.emit()?;
    let score = p.verify()?;
    let sha = sha256(&ir);
    let elapsed = start.elapsed().as_secs_f64();
    let mut row = json!({"sha":sha,"score":score,"seconds":elapsed,"parent":parent});
    if submit {
        let rec = match parent {
            Some(key) => db.submit(&ir, key, REFINE, note, elapsed)?,
            None => db.submit_design(&ir, ROOT, note, elapsed)?,
        };
        if rec.score != score || rec.sha != sha {
            return Err("disagreement with archive".into());
        }
        row["seq"] = json!(rec.seq);
        row["status"] = json!(rec.status);
    } else if db.official(&ir)?["score"] != score {
        return Err(format!("independent verification failed {sha}"));
    }
    Ok(row)
}
fn one(cfg: &Run, db: &mut Archive, i: usize) -> Result<Value, String> {
    let (id, design) = &cfg.items[i];
    let begin = Instant::now();
    let root = design.construct()?;
    let details = json!({"split":design.split,"left":design.left,"right":design.right,
        "inner":design.inner,"order":design.order,"relay":design.relay,"weave":design.weave,
        "serial":design.serial,"seed":design.seed});
    let note = format!("Build from dimensions. {details}");
    let mut rows = vec![save(db, &root, None, cfg.submit, &note, begin)?];
    let mut p = root.clone();
    for (j, name) in cfg.passes.iter().enumerate() {
        let start = Instant::now();
        // Common random numbers across designs.
        let seed = cfg.seed.wrapping_add(j as u64 * 410083);
        let before = p.score();
        let note = match name.as_str() {
            "flow" | "wide" => {
                let width = if name == "wide" { 4 } else { 1 };
                let s = flow::improve(&mut p, 1, 30, width)?;
                format!(
                    "Reassign storage across up to {width} levels. Saved {}",
                    s.savings
                )
            }
            "small" | "medium" | "large" | "focused" => {
                let (w, budget, focus) = match name.as_str() {
                    "small" => (13, 4000, "uniform"),
                    "medium" => (20, 8500, "uniform"),
                    "large" => (30, 17000, "uniform"),
                    _ => (23, 11000, "shared"),
                };
                let result = arm::repair(&root, &p, focus, seed, w, cfg.starts, budget)?;
                p = result.child;
                result.note
            }
            other => {
                let result = arm::propose(other, &p, seed, 0, cfg.moves)?;
                p = result.child;
                result.note
            }
        };
        if p.score() > before {
            return Err(format!("cost increased during {name}"));
        }
        let parent = rows.last().unwrap()["sha"].as_str().unwrap();
        let note = format!("{note}. Layout pass {name}, seed {seed}.");
        let mut row = save(db, &p, Some(parent), cfg.submit, &note, start)?;
        row["pass"] = json!(name);
        row["seed"] = json!(seed);
        rows.push(row)
    }
    Ok(
        json!({"case":id,"design":details,"moves":cfg.moves,"starts":cfg.starts,
        "before":root.score(),"end":p.score(),"rows":rows}),
    )
}
fn execute(cfg: &Run) -> Result<(), String> {
    let pos = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let jobs = (0..cfg.jobs.min(cfg.items.len()))
            .map(|_| {
                s.spawn(|| -> Result<(), String> {
                    let mut db = Archive::open()?;
                    loop {
                        let i = pos.fetch_add(1, Ordering::Relaxed);
                        if i >= cfg.items.len() {
                            break;
                        }
                        let out = one(cfg, &mut db, i)
                            .map_err(|e| format!("case {} failed {e}", cfg.items[i].0))?;
                        let mut stdout = std::io::stdout().lock();
                        writeln!(stdout, "{out}")
                            .and_then(|_| stdout.flush())
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        let mut status = Ok(());
        for job in jobs {
            if let Err(e) = job
                .join()
                .unwrap_or_else(|_| Err("layout worker failed".into()))
            {
                status = Err(e)
            }
        }
        status
    })
}
fn read_case(case: &Value) -> Result<Run, String> {
    let d = &case["design"];
    macro_rules! field {
        ($key:ident) => {
            serde_json::from_value(d[stringify!($key)].clone()).map_err(|e| e.to_string())?
        };
    }
    let design = Design {
        left: field!(left),
        right: field!(right),
        split: field!(split),
        inner: field!(inner),
        order: field!(order),
        weave: field!(weave),
        relay: field!(relay),
        serial: field!(serial),
        seed: field!(seed),
    };
    let rows = case["rows"].as_array().ok_or("no passes")?;
    let size = |name: &str| {
        case[name]
            .as_u64()
            .map(|n| n as usize)
            .ok_or("invalid size")
    };
    Ok(Run {
        seed: rows
            .get(1)
            .and_then(|r| r["seed"].as_u64())
            .unwrap_or_default(),
        jobs: 1,
        submit: false,
        moves: size("moves")?,
        starts: size("starts")?,
        items: vec![(size("case")?, design)],
        passes: rows
            .iter()
            .skip(1)
            .map(|row| row["pass"].as_str().map(String::from).ok_or("no pass"))
            .collect::<Result<_, _>>()?,
    })
}
fn audit(path: &str, jobs: usize) -> Result<(), String> {
    let mut cases = vec![];
    for line in std::fs::read_to_string(path)
        .map_err(|e| e.to_string())?
        .lines()
    {
        let case: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        cases.push((read_case(&case)?, case));
    }
    if cases.is_empty() || !(1..=64).contains(&jobs) {
        return Err("invalid replay size".into());
    }
    let pos = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let workers=(0..jobs.min(cases.len())).map(|_|s.spawn(||->Result<(),String>{
            let mut db=Archive::open()?;
            loop{
                let i=pos.fetch_add(1,Ordering::Relaxed);
                let Some((cfg,want))=cases.get(i)else{break};
                let mut out=one(cfg,&mut db,0)?;
                for row in out["rows"].as_array_mut().unwrap(){
                    row.as_object_mut().unwrap().remove("seconds");
                    row.as_object_mut().unwrap().remove("parent");
                }
                out["series"]=want["series"].clone();
                if out!=*want{return Err(format!("layout {} case {} failed replay, got {out}",want["series"],want["case"]))}
                println!("{}",json!({"series":out["series"],"case":out["case"],"steps":out["rows"].as_array().unwrap().len(),"score":out["end"]}));
            }
            Ok(())
        })).collect::<Vec<_>>();
        for job in workers {
            job.join().map_err(|_| "worker panic")??
        }
        Ok(())
    })
}
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.first().is_some_and(|k| k == "--check") {
        let path = args.get(1).ok_or("missing replay file")?;
        let jobs = match args.len() {
            2 => 1,
            4 if args[2] == "--jobs" => args[3].parse().map_err(|_| "invalid thread count")?,
            _ => return Err("expected --check file [--jobs N]".into()),
        };
        return audit(path, jobs);
    }
    let cfg = parse()?;
    if cfg.submit {
        Archive::open()?.brief(
            ROOT,
            "active",
            &format!(
                "Construct {} layouts from the matrix dimensions. Apply {} refinement passes each.",
                cfg.items.len(),
                cfg.passes.len()
            ),
            None,
        )?;
    }
    let result = execute(&cfg);
    if cfg.submit {
        let (state, note) = if result.is_ok() {
            (
                "complete",
                format!("Finished {} independent constructions.", cfg.items.len()),
            )
        } else {
            ("paused", "One or more layout trials stopped early.".into())
        };
        Archive::open()?.brief(ROOT, state, &note, None)?;
    }
    result
}
