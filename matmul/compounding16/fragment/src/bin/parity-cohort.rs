//! Replay the parity campaign and counterfactual searches on its fixed
//! historical inputs. Every endpoint goes through the independent checker.
//! A digest over ordered trial results checks the cohort without storing
//! hundreds of complete neutral programs in the repository.
use serde_json::{json, Value};
use std::fmt::Write;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_fragment::{reserve, timing, walk, Config, VARIED};

const ARMS: [&str; 5] = ["mixed", "ordinary", "parity", "first", "strict"];
fn num(x: &Value, k: &str) -> usize {
    x[k].as_u64().unwrap() as usize
}
fn options(m: &Value, index: usize, arm: &str) -> walk::Options {
    let rows = m["settings"].as_array().unwrap();
    let v = &rows[index % rows.len()];
    let seed = num(m, "first_seed") + index * num(m, "stride");
    let mut mask =
        8 | walk::PARITY | walk::SETTLE | walk::BOTH_SIDES | walk::FINAL_FLOW | walk::WIDE_FLOW;
    let mut mode = VARIED
        | reserve::JOINT_BOUND
        | timing::BOUNDARY_COPIES
        | walk::sample(6)
        | timing::sum_relays(1)
        | timing::POOL_OUTPUTS;
    if arm != "strict" {
        mode |= if v["trim"] == true {
            walk::TRIM
        } else {
            walk::CHAIN
        };
    }
    match arm {
        "ordinary" => mask &= !walk::PARITY,
        "parity" => mask &= !8,
        "first" => mode &= !VARIED,
        _ => (),
    }
    walk::Options {
        cfg: Config {
            width: num(v, "beam"),
            span: num(v, "span"),
            seed: seed as u64,
            mode,
            pressure: 30,
            ..Default::default()
        },
        steps: num(m, "steps"),
        width: num(v, "width"),
        targets: num(v, "targets"),
        flow: num(v, "flow"),
        focus: num(v, "focus"),
        mask,
        polish: num(v, "polish"),
        late: true,
        forks: true,
        through: true,
        delay: num(v, "delay") as u8,
        ..Default::default()
    }
}
fn run(
    db: &mut Archive,
    m: &Value,
    arm: &str,
    detail: bool,
    skip: usize,
    take: usize,
) -> Result<(), String> {
    let start = Instant::now();
    let mut index = 0;
    let mut bytes = String::new();
    let mut wins = vec![];
    let mut totals = [0usize; 8];
    let mut trials = 0;
    for block in m["inputs"].as_array().unwrap() {
        let parent = block["parent"].as_str().unwrap();
        let ir = db.fetch(parent)?;
        let p = Program::parse(&ir)?;
        let before = num(block, "score");
        if sha256(&ir) != parent || p.verify()? != before {
            return Err("wrong historical input".into());
        }
        for _ in 0..num(block, "count") {
            let j = index;
            index += 1;
            if j < skip || trials >= take {
                continue;
            }
            let opts = options(m, j, arm);
            let seed = opts.cfg.seed;
            let (q, report) = walk::search(&p, opts)?;
            let child = q.emit()?;
            let score = q.score();
            let hash = sha256(&child);
            let verified = db.official(&child)?;
            if score > before || verified["score"] != score || verified["sha256"] != hash {
                return Err(format!("invalid result at seed {seed}"));
            }
            let count = |name: &str, i: usize| report[name][i].as_u64().unwrap_or(0) as usize;
            let values = [
                num(&report, "steps"),
                num(&report, "focused"),
                num(&report, "exchanges"),
                report["carried"].as_u64().unwrap_or(0) as usize,
                count("proposals", 3),
                count("proposals", 14),
                count("accepted", 3),
                count("accepted", 14),
            ];
            writeln!(bytes, "{seed} {before} {score} {hash} {values:?}").unwrap();
            for (s, v) in totals.iter_mut().zip(values) {
                *s += v
            }
            if score < before {
                wins.push((seed, before, score, hash.clone()))
            }
            if detail || score < before {
                println!(
                    "{}",
                    json!({"arm":arm,"seed":seed,"parent":parent,"before":before,"child":hash,"score":score,"counts":values})
                );
            }
            trials += 1;
        }
    }
    let summary = json!({"trials":trials,"digest":sha256(&bytes),"totals":totals,"wins":wins});
    println!(
        "{}",
        json!({"arm":arm,"summary":summary,"seconds":start.elapsed().as_secs_f64()})
    );
    let expected = &m["arms"][arm];
    if trials == index && !expected.is_null() && summary != *expected {
        return Err(format!("unexpected {arm} cohort digest"));
    }
    Ok(())
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut arm = String::from("mixed");
    let mut detail = false;
    let mut skip = 0;
    let mut take = usize::MAX;
    while let Some(k) = args.next() {
        match k.as_str() {
            "--arm" => arm = args.next().ok_or("missing arm")?,
            "--skip" => {
                skip = args
                    .next()
                    .ok_or("missing offset")?
                    .parse()
                    .map_err(|_| "invalid offset")?
            }
            "--limit" => {
                take = args
                    .next()
                    .ok_or("missing count")?
                    .parse()
                    .map_err(|_| "invalid count")?
            }
            "--detail" => detail = true,
            "--help" | "-h" => {
                println!("parity-cohort [--arm mixed|ordinary|parity|first|strict|all] [--detail] [--skip N] [--limit N]");
                return Ok(());
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    let m: Value =
        serde_json::from_str(include_str!("../../parity.json")).map_err(|e| e.to_string())?;
    if arm != "all" && !ARMS.contains(&arm.as_str()) {
        return Err("unknown comparison".into());
    }
    let mut db = Archive::open()?;
    for a in ARMS {
        if arm == "all" || arm == a {
            run(&mut db, &m, a, detail, skip, take)?
        }
    }
    Ok(())
}
