//! Matched timings of several Rust builds on fixed parents and seeds.
//! Compare the whole trial (including search counters and hashes) after
//! removing clocks. Each invocation also calls the external IR checkers.
use serde_json::{json, Value};
use std::io::{self, Write};
use std::process::Command;

const CASES: [(&str, &str, u64, u64); 12] = [
    ("7347543d", "turns", 3617105, 160),
    ("30319ac6", "turns_plain", 13460686, 300),
    ("a5d2ea64", "sets_cross", 7532621, 160),
    ("06170491", "project_priced", 1336431, 200),
    ("f24e02ad", "projected", 9271161, 468),
    ("ef617f63", "revisit_wide", 6581567, 200),
    ("96d936dc", "turns_edges", 6451711, 200),
    ("a15dd83b", "hunt_all", 8769121, 220),
    ("5330b63d", "turns", 11107061, 401),
    ("ec6f72ad", "sets_all", 7099151, 220),
    ("1784a97a", "pack_jitter", 21707242, 555),
    ("06170491", "project_priced", 26628577, 581),
];

fn run(path: &str, case: usize) -> Result<(Value, f64, f64), String> {
    let (parent, arm, seed, size) = CASES[case];
    let out = Command::new(path)
        .args([
            "--parent",
            parent,
            "--hold",
            "--arm",
            arm,
            "--seed",
            &seed.to_string(),
            "--moves",
            &size.to_string(),
            "--repair",
            "0",
            "--flow",
            "0",
            "--loss",
            "0",
            "--jobs",
            "1",
            "--rounds",
            "1",
        ])
        .output()
        .map_err(|e| format!("{path} failed to start, {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{} exited with {}, {}",
            path,
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut row: Value = serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    if row["rows"].as_array().is_none_or(|a| a.len() != 1)
        || row["rows"][0]["sha"] != row["child"]
        || row["rows"][0]["score"] != row["end"]
        || row["parent"]
            .as_str()
            .is_none_or(|s| !s.starts_with(parent))
        || row["seed"] != seed
        || row["arm"] != arm
    {
        return Err("unexpected trial metadata".into());
    }
    let sec = row["rows"][0]["seconds"]
        .take()
        .as_f64()
        .ok_or("missing native time")?;
    let elapsed = row["elapsed"]
        .take()
        .as_f64()
        .ok_or("missing end-to-end time")?;
    Ok((row, sec, elapsed))
}

fn main() -> Result<(), String> {
    let mut a = std::env::args().skip(1);
    let repeat = a
        .next()
        .ok_or("speed REPEATS CASES BINARY BINARY ...")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let cases = a
        .next()
        .ok_or("expected number of cases")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let bins = a.collect::<Vec<_>>();
    let n = bins.len();
    if repeat == 0 || cases == 0 || cases > CASES.len() || n < 2 {
        return Err("invalid size or build count".into());
    }
    let mut baseline = vec![None; cases];
    let mut times = vec![0.0; n];
    let mut wall = vec![0.0; n];
    for pass in 0..repeat {
        for (c, expected) in baseline.iter_mut().enumerate() {
            let mut sec = vec![0.; n];
            let mut elapsed = vec![0.; n];
            let order = (0..n)
                .map(|k| (c + pass + if pass % 2 == 0 { k } else { n - 1 - k }) % n)
                .collect::<Vec<_>>();
            for &i in &order {
                let (row, t, w) = run(&bins[i], c)?;
                if let Some(ref r) = *expected {
                    if row != *r {
                        return Err(format!("case {c} differs for {}\n{r}\n{row}", bins[i]));
                    }
                } else {
                    *expected = Some(row);
                }
                sec[i] = t;
                elapsed[i] = w;
                times[i] += t;
                wall[i] += w;
            }
            let r = expected.as_ref().unwrap();
            println!(
                "{}",
                json!({"pass":pass,"case":c,"arm":r["arm"],"parent":r["parent"],"seed":r["seed"],"child":r["child"],
                "cost":r["cost"],"score":r["end"],"order":order,"native":sec,"checked":elapsed})
            );
            io::stdout().flush().map_err(|e| e.to_string())?;
        }
    }
    eprintln!(
        "{}",
        json!({"inputs":cases,"repeats":repeat,"bins":bins,"native":times,"checked":wall})
    );
    Ok(())
}
