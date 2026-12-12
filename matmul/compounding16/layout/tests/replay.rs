//! End-to-end checks for the preserved archive. Enable all features, restore
//! the shared database, then select the desired replay tests by name.
#![cfg(all(feature = "reprice", feature = "repair"))]

use serde_json::{json, Value};
use std::process::Command;

fn run(args: &[String]) -> (Vec<Value>, Value) {
    assert!(!args.iter().any(|a| a == "--submit" || a == "--brief"));
    let out = Command::new(env!("CARGO_BIN_EXE_sutro-layout"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?} {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut trials = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .collect::<Vec<_>>();
    let summary = trials.pop().expect("missing summary");
    assert_eq!(summary["submitted"], 0);
    (trials, summary)
}

#[test]
#[ignore = "requires the preserved archive and ~45 seconds"]
fn recorded_cases() {
    let records: Vec<Value> = serde_json::from_str(include_str!("../records.json")).unwrap();
    for record in records {
        let name = record["case"].as_str().unwrap();
        let mut args: Vec<String> = serde_json::from_value(record["args"].clone()).unwrap();
        if let Some(digest) = record["result"]["sha"].as_str() {
            args.extend(["--expect".to_string(), digest.to_string()]);
        }
        let (trials, summary) = run(&args);
        for key in [
            "parent", "before", "best", "patterns", "feasible", "distinct", "stats",
        ] {
            if let Some(v) = record.get(key) {
                assert_eq!(&summary[key], v, "{name} summary.{key}");
            }
        }
        if let Some(expected) = record["result"].as_object() {
            let found = trials.iter().find(|t| t["sha"] == expected["sha"]).unwrap();
            for (key, v) in expected {
                assert_eq!(&found[key], v, "{name} {key}");
            }
            if let Some(steps) = record.get("steps") {
                let actual = found["stages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| json!([s["direct"], s["placed"], s["score"]]))
                    .collect::<Vec<_>>();
                assert_eq!(&json!(actual), steps, "{name} stages");
            }
            if let Some(repairs) = record.get("repairs") {
                let mut applied = vec![];
                for (i, s) in found["stages"].as_array().unwrap().iter().enumerate() {
                    for q in s["repairs"].as_array().unwrap() {
                        applied.push(json!([i + 1, q[0], q[1], q[2]]));
                    }
                }
                assert_eq!(&json!(applied), repairs, "{name} repairs");
            }
        }
        println!("{name}: {} to {}", summary["before"], summary["best"]);
    }
}

/// Frozen-parent comparison. These are three independent 180-trial arms,
/// including both matched controls for the selected example.
fn compare(index: usize) {
    let data: Value = serde_json::from_str(include_str!("../cohort.json")).unwrap();
    let arm = &data["arms"][index];
    let args: Vec<String> = serde_json::from_value(arm["args"].clone()).unwrap();
    let (trials, summary) = run(&args);
    assert_eq!(summary["parent"], data["parent"]);
    assert_eq!(summary["before"], data["before"]);
    for key in ["best", "patterns", "feasible", "distinct"] {
        assert_eq!(summary[key], arm[key]);
    }
    let mut impression = String::new();
    let mut wins = Vec::new();
    for (i, t) in trials.iter().enumerate() {
        assert_eq!(t["seed"], 359911 + 17 * i);
        assert_eq!(t["before"], data["before"]);
        assert_eq!(t["parent"], &data["parent"].as_str().unwrap()[..16]);
        impression.push_str(&format!(
            "{} {} {} {}\n",
            t["seed"],
            t["score"],
            t["products"],
            t["sha"].as_str().unwrap()
        ));
        if t["gain"].as_i64().unwrap() > 0 {
            wins.push(json!([t["seed"], t["score"], t["sha"]]));
        }
    }
    assert_eq!(json!(wins), arm["wins"]);
    assert_eq!(
        sutro16::sha256(&impression),
        arm["sha256"].as_str().unwrap()
    );
}

#[test]
#[ignore = "requires the preserved archive and ~6 CPU minutes"]
fn full_cohort_layout() {
    compare(0);
}
#[test]
#[ignore = "requires the preserved archive and ~6 CPU minutes"]
fn full_cohort_aliases() {
    compare(1);
}
#[test]
#[ignore = "requires the preserved archive and ~4 CPU minutes"]
fn full_cohort_no_pairs() {
    compare(2);
}
