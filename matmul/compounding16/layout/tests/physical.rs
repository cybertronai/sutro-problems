//! Reproduce full searches behind the selected plans and controls.
use serde_json::Value;
use std::process::Command;
use std::time::Instant;
use sutro16::sha256;

#[test]
#[ignore = "run separately for serial timing of the standalone seed replay"]
fn physical_seed_timing() {
    let mut samples = Vec::new();
    let mut stages = None;
    for _ in 0..7 {
        let start = Instant::now();
        let trial = Command::new(env!("CARGO_BIN_EXE_seed_path"))
            .arg("--physical")
            .output()
            .unwrap();
        samples.push(start.elapsed());
        assert!(
            trial.status.success(),
            "{}",
            String::from_utf8_lossy(&trial.stderr)
        );
        let ir = String::from_utf8(trial.stdout).unwrap();
        assert_eq!(
            sha256(&ir),
            "81b527171a64492e7b50fcb837c16e684838bfbecc5d5ef542d678db2773fe4e"
        );
        assert_eq!(String::from_utf8_lossy(&trial.stderr).lines().count(), 30);
        if let Some(expected) = &stages {
            assert_eq!(expected, &trial.stderr);
        } else {
            stages = Some(trial.stderr);
        }
    }
    println!("Seven process times {samples:?}");
    samples.sort_unstable();
    println!("Median {:?}", samples[3]);
}

fn run(c: &Value) {
    let name = c["case"].as_str().unwrap();
    let mut args: Vec<String> = serde_json::from_value(c["args"].clone()).unwrap();
    assert!(!args.iter().any(|a| a == "--submit" || a == "--ties"));
    if let Some(key) = c["sha"].as_str() {
        args.extend(["--expect".to_string(), key.to_string()])
    }
    let exe = match c["bin"].as_str().unwrap() {
        "physical" => env!("CARGO_BIN_EXE_physical"),
        "strip" => env!("CARGO_BIN_EXE_strip"),
        _ => panic!("Unknown executable for {name}"),
    };
    let proc = Command::new(exe).args(args).output().unwrap();
    assert!(
        proc.status.success(),
        "{name} {}",
        String::from_utf8_lossy(&proc.stderr)
    );
    let rows = String::from_utf8(proc.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    let mut result = rows[0].clone();
    let summary = rows.last().unwrap();
    if c["bin"] == "strip" {
        assert_eq!(rows.len(), 2, "{name}");
        for k in ["tried", "found", "selected"] {
            assert_eq!(result[k], c[k], "{name} {k}")
        }
        assert_eq!(summary["receipts"], 0);
        result.as_object_mut().unwrap().remove("elapsed");
    } else {
        assert_eq!(rows.len(), 1, "{name}");
        result.as_object_mut().unwrap().remove("seconds");
    }
    assert!(result.get("receipt").is_none());
    for k in ["parent", "before", "best"] {
        assert_eq!(summary[k], c[k], "{name} {k}")
    }
    assert_eq!(result["sha"], c["sha"], "{name} child");
    assert_eq!(
        sha256(&result.to_string()),
        c["sha256"],
        "{name} search result"
    );
    println!("{name} matched {}", summary["best"])
}
fn replay(bin: &str, long: bool) {
    let rows: Vec<Value> = serde_json::from_str(include_str!("../physical_runs.json")).unwrap();
    let mut n = 0;
    for case in rows {
        if case["bin"] == bin && case["long"].as_bool().unwrap_or(false) == long {
            run(&case);
            n += 1
        }
    }
    assert!(n > 0);
    println!("matched {n} searches");
}
#[test]
#[ignore = "uses the restored archive"]
fn physical_examples() {
    replay("physical", false)
}
#[test]
#[ignore = "uses the restored archive and full output surveys"]
fn physical_sweeps() {
    replay("physical", true)
}
#[test]
#[ignore = "uses the restored archive and full interval searches"]
fn physical_intervals() {
    replay("strip", false)
}
