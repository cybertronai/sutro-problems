//! Run a reproducible round or a chain of externally checked trials.
use serde_json::json;
use std::fs;
use std::time::Instant;
use sutro16::{sha256, work, Archive, Program};
use sutro_joint::{dots::Params, reduce, sweep, Options};

fn main() -> Result<(), String> {
    let mut params = Params::default();
    let mut cfg = Options::default();
    let mut mode = String::from("reduce");
    let mut parent = None;
    let (mut seed, mut neutral, mut count) = (2378u64, 0.0, 256);
    let (mut repeat, mut restart) = (1usize, 0usize);
    let (mut publish, mut live, mut vary) = (false, false, false);
    let mut expected = None::<String>;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut next = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        macro_rules! read {
            () => {
                next()?.parse().map_err(|_| format!("invalid {flag}"))?
            };
        }
        match flag.as_str() {
            "--mode" => mode = next()?,
            "--parent" => parent = Some(next()?),
            "--expected" => expected = Some(next()?),
            "--rounds" => repeat = read!(),
            "--restart" => restart = read!(),
            "--seed" => seed = read!(),
            "--count" => count = read!(),
            "--neutral" => neutral = read!(),
            "--maximum" => params.maximum = read!(),
            "--breadth" => params.breadth = read!(),
            "--choices" => params.choices = read!(),
            "--span" => params.span = read!(),
            "--width" => cfg.width = read!(),
            "--policy" => cfg.policy = read!(),
            "--pref" => cfg.pref = read!(),
            "--limit" => cfg.limit = read!(),
            "--loss" => cfg.loss = read!(),
            "--slack" => cfg.slack = read!(),
            "--direction" => cfg.direction = next()?,
            "--vary" => vary = true,
            "--submit" => publish = true,
            "--brief" => live = true,
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if !(2..=8).contains(&params.maximum)
        || params.breadth == 0
        || params.choices == 0
        || params.span > 500
        || repeat == 0
        || count == 0
        || !(1..=27000).contains(&cfg.width)
        || cfg.limit == 0
        || cfg.loss < 0
        || cfg.slack < 0
        || !(0.0..=1.0).contains(&neutral)
    {
        return Err("invalid search bounds".into());
    }
    let mut db = Archive::open()?;
    let mut key = if let Some(s) = parent {
        db.identify(&s)?
    } else {
        db.best()?
    };
    if mode == "witness" {
        cfg.params = params;
        println!(
            "{}",
            sutro_joint::witness::explain(&mut db, &key, seed, neutral, &cfg, publish)?
        );
        return Ok(());
    }
    let (lane, what) = match mode.as_str() {
        "reduce" => (
            "rust_dots",
            "Rebuild complete addition trees and place the final results",
        ),
        "shift" => (
            "rust_joint",
            "Shift a product and replan both inputs and its complete output",
        ),
        "swap" => (
            "rust_exchange",
            "Exchange two products and replan the four inputs and output",
        ),
        "pair" => (
            "rust_pair",
            "Rebuild one input and all additions for a related output",
        ),
        "trio" => (
            "rust_trio",
            "Replan both inputs and the complete output at fixed product times",
        ),
        _ => return Err(format!("unknown mode {mode}")),
    };
    let dir = work().join("joint");
    if publish {
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?
    }
    let wall = Instant::now();
    for i in 0..repeat {
        if i > 0 && restart > 0 && i % restart == 0 {
            key = db.leaders(1)?[0].0.clone();
        }
        let seed = seed + 231 * i as u64;
        let mut opts = params;
        let mut prob = neutral;
        if vary {
            opts.span = [1, 0, 2, 4, 8, 2][i % 6];
            opts.maximum = 3 + i % 3;
            opts.choices = 2 + (i / 3) % 3;
            prob = [neutral, 0.5, 0.0, 1.0, 0.03][i % 5];
        }
        if publish && live && (i % 10 == 0 || i + 1 == repeat) {
            db.brief(
                lane,
                "active",
                &format!("{what}. Rust pass {} of {repeat}.", i + 1),
                Some(&key),
            )?;
        }
        let body = db.fetch(&key)?;
        let start = Instant::now();
        let p = Program::parse(&body)?;
        let before = p.score();
        cfg.params = opts;
        let (q, stats) = if mode == "reduce" {
            reduce(p, seed, opts, prob, count)?
        } else {
            sweep(p, &mode, seed, &cfg, prob, count)?
        };
        let score = q.verify()?;
        let ir = if stats["gains"] == json!([]) && stats["ties"] == 0 {
            body
        } else {
            q.emit()?
        };
        let elapsed = start.elapsed().as_secs_f64();
        let sha = sha256(&ir);
        if expected.as_ref().is_some_and(|s| !sha.starts_with(s)) {
            return Err(format!("unexpected child {sha}, score {score}, {stats}"));
        }
        let mut report = json!({"mode":mode,"seed":seed,"parent":key,"count":count,"maximum":opts.maximum,"breadth":opts.breadth,
            "span":opts.span,"choices":opts.choices,"neutral":prob,"before":before,"score":score,"search":elapsed,"sha":sha,"stats":stats,
            "width":cfg.width,"policy":cfg.policy,"pref":cfg.pref,"limit":cfg.limit,"slack":cfg.slack,"loss":cfg.loss,"direction":cfg.direction});
        if publish {
            let note = if mode == "reduce" {
                format!("{what}. Cost {before} to {score}. Seed {seed}.")
            } else {
                format!(
                    "{what}. Accepted {} of {} proposals. Seed {seed}.",
                    stats["accepted"], stats["attempts"]
                )
            };
            let rec = db.submit(&ir, &key, lane, &note, elapsed)?;
            assert_eq!(rec.score, score);
            report["status"] = json!(rec.status);
            report["seq"] = json!(rec.seq);
            report["verify"] = json!(rec.verify_s);
            fs::write(dir.join(format!("{}.json", rec.seq)), report.to_string())
                .map_err(|e| e.to_string())?;
            key = sha;
        } else if db.official(&ir)?["score"] != score {
            return Err("external verification disagreed".into());
        }
        if let Some(stats) = report.get_mut("stats").and_then(|v| v.as_object_mut()) {
            stats.remove("events");
        }
        println!("{report}");
    }
    if live && publish {
        db.brief(
            lane,
            "complete",
            &format!(
                "Completed {repeat} Rust passes in {:.1} seconds. {what}.",
                wall.elapsed().as_secs_f64()
            ),
            Some(&key),
        )?;
    }
    Ok(())
}
