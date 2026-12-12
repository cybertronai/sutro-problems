//! Search a mixed pool of complete input routes, reductions, and small
//! price edits. The integer problem is restricted to the generated menu.
//! A feasible selection still has to pass three exact program checks.
mod columns;
mod generate;
mod pack;
use serde_json::json;
use std::time::Instant;
use sutro16::{sha256, work, Archive, Program};
use sutro_joint::frame::Frame;

#[derive(Clone, Debug)]
pub struct Config {
    seed: u64,
    samples: usize,
    slack: i32,
    cluster: usize,
    cap: usize,
    breadth: usize,
    prices: usize,
    price_tier: usize,
    seconds: f64,
    neutral: bool,
    presolve: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 62317,
            samples: 1200,
            slack: 3,
            cluster: 1,
            cap: 16,
            breadth: 5,
            prices: 0,
            price_tier: 6,
            seconds: 10.,
            neutral: false,
            presolve: true,
        }
    }
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut cfg = Config::default();
    let mut parent = None;
    let (mut rounds, mut restart) = (1usize, 0usize);
    let mut publish = false;
    let mut brief = false;
    while let Some(k) = args.next() {
        let mut next = || args.next().ok_or_else(|| format!("missing value for {k}"));
        macro_rules! read {
            () => {
                next()?.parse().map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--seed" => cfg.seed = read!(),
            "--parent" => parent = Some(next()?),
            "--samples" => cfg.samples = read!(),
            "--cluster" => cfg.cluster = read!(),
            "--slack" => cfg.slack = read!(),
            "--prices" => cfg.prices = read!(),
            "--tier" => cfg.price_tier = read!(),
            "--cap" => cfg.cap = read!(),
            "--breadth" => cfg.breadth = read!(),
            "--seconds" => cfg.seconds = read!(),
            "--neutral" => cfg.neutral = true,
            "--no-presolve" => cfg.presolve = false,
            "--rounds" => rounds = read!(),
            "--restart" => restart = read!(),
            "--submit" => publish = true,
            "--brief" => brief = true,
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if rounds == 0
        || cfg.breadth == 0
        || cfg.prices > 30
        || cfg.cluster > 128
        || cfg.seconds <= 0.
        || !cfg.seconds.is_finite()
    {
        return Err("invalid packing arguments".into());
    }
    let mut db = Archive::open()?;
    let mut key = if let Some(s) = parent {
        db.identify(&s)?
    } else {
        db.best()?
    };
    let lane = "rust_bundles";
    let dir = work().join("pack");
    if publish {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?
    }
    for i in 0..rounds {
        if i > 0 {
            cfg.seed += 319;
            if restart > 0 && i % restart == 0 {
                key = db.leaders(1)?[0].0.clone()
            }
        }
        let ir = db.fetch(&key)?;
        if publish && brief {
            db.brief(lane,"active",&format!("Select input trees and complete reductions together under every storage limit. Pass {} of {rounds}.",i+1),Some(&key))?;
        }
        let now = Instant::now();
        let mut frame = Frame::new(Program::parse(&ir)?, 1)?;
        let before = frame.price();
        let (pool, stats) = generate::offers(&mut frame, &cfg)?;
        let search = now.elapsed().as_secs_f64();
        let (chosen, info) = pack::solve(&frame.room, &pool, &cfg)?;
        let mut predicted = before;
        let mut actors = Vec::new();
        for &idx in &chosen {
            let col = &pool[idx];
            if actors.contains(&col.group) {
                return Err("incompatible assignments".into());
            }
            actors.push(col.group);
            predicted += col.price;
            col.apply(&mut frame);
        }
        if predicted > before {
            return Err("inconsistent pricing".into());
        }
        let result = if chosen.is_empty() {
            ir
        } else {
            frame.build()?.emit()?
        };
        let score = Program::parse(&result)?.verify()?;
        if predicted != score as i32 {
            return Err("selection disagrees with final cost".into());
        }
        let elapsed = now.elapsed().as_secs_f64();
        let sha = sha256(&result);
        let mut report = json!({"seed":cfg.seed,"options":format!("{cfg:?}"),"parent":key,"before":before,
                "sha":sha,"score":score,"selection":info,"plans":stats,"search":search,"elapsed":elapsed,"groups":actors});
        if publish {
            let note=format!("Choose among {} input and output plans with shared memory limits. Changed {} groups. Seed {}.",pool.len(),actors.len(),cfg.seed);
            let rec = db.submit(&result, &key, lane, &note, elapsed)?;
            report["status"] = json!(rec.status);
            report["seq"] = json!(rec.seq);
            report["verify"] = json!(rec.verify_s);
            std::fs::write(dir.join(format!("{}.json", rec.seq)), report.to_string())
                .map_err(|e| e.to_string())?;
            key = sha;
        } else if db.official(&result)?["score"] != score {
            return Err("full score mismatch".into());
        }
        report.as_object_mut().unwrap().remove("groups");
        println!("{report}");
    }
    if publish && brief {
        db.brief(
            lane,
            "complete",
            &format!("Completed {rounds} rounds of simultaneous plan selection."),
            Some(&key),
        )?
    }
    Ok(())
}
