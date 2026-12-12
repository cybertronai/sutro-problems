//! Reproduce the retained interval experiments from a restored archive.
//! Stream the larger outputs. Each block contains at most 512 JSON rows.
#![cfg(feature = "repair")]
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use sutro16::sha256;

fn run(case: &Value) {
    let name = case["case"].as_str().unwrap();
    let mut args: Vec<String> = serde_json::from_value(case["args"].clone()).unwrap();
    assert!(!args.iter().any(|a| a == "--submit" || a == "--ties"));
    if let Some(sha) = case["sha"].as_str() {
        args.extend(["--expect".to_string(), sha.to_string()]);
    }
    let exe = match case["bin"].as_str().unwrap() {
        "strip" => env!("CARGO_BIN_EXE_strip"),
        "drift" => env!("CARGO_BIN_EXE_drift"),
        x => panic!("unknown executable {x}"),
    };
    let mut child = Command::new(exe)
        .args(&args)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut block = String::new();
    let mut hashes = String::new();
    let mut summary = None;
    let mut count = 0usize;
    let mut limited = 0usize;
    let mut lagged = 0usize;
    let mut floor = None;
    let mut hist = std::collections::BTreeMap::<i64, usize>::new();
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let mut row: Value = serde_json::from_str(&line.unwrap()).unwrap();
        assert!(summary.is_none(), "{name} has multiple summaries");
        if row.get("args").is_some() {
            summary = Some(row);
            continue;
        }
        let fields = row.as_object_mut().unwrap();
        fields.remove("elapsed");
        assert!(fields.remove("receipt").is_none());
        count += 1;
        if row.get("pieces").is_some() {
            for k in [
                "tried",
                "found",
                "intervals",
                "selected",
                "limited",
                "moved",
                "saved",
                "shorter",
            ] {
                assert_eq!(case[k], row[k], "{name} packed {k}");
            }
        }
        if let Some(cost) = row["score"].as_i64() {
            *hist.entry(cost).or_default() += 1;
        }
        if let Some(x) = row["floor"].as_i64() {
            floor = Some(floor.map_or(x, |f: i64| f.min(x)));
        }
        limited += usize::from(row["discarded"].as_u64().unwrap_or(0) > 0);
        lagged += usize::from(row["lagged"].as_u64().unwrap_or(0) > 0);
        block.push_str(&row.to_string());
        block.push('\n');
        if count.is_multiple_of(512) {
            hashes.push_str(&sha256(&block));
            hashes.push('\n');
            block.clear();
        }
    }
    if !block.is_empty() {
        hashes.push_str(&sha256(&block));
        hashes.push('\n');
    }
    assert!(
        child.wait().unwrap().success(),
        "{name} failed with {args:?}"
    );
    let summary = summary.expect("missing interval summary");
    assert_eq!(summary["receipts"], 0);
    for k in ["before", "best", "parent", "patterns", "wins", "feasible"] {
        assert_eq!(summary[k], case[k], "{name} {k}");
    }
    assert_eq!(summary["patterns"], count);
    assert_eq!(case["costs"], json!(hist), "{name} price distribution");
    assert_eq!(
        case["restricted"],
        json!([limited, lagged]),
        "{name} clipping"
    );
    assert_eq!(case["floor"], json!(floor), "{name} minimum bound");
    assert_eq!(case["sha256"], sha256(&hashes), "{name} trial fingerprint");
    println!(
        "{name} from {} to {} in {count} trials",
        summary["before"], summary["best"]
    );
}
fn replay(short: bool) {
    let rows: Vec<Value> = serde_json::from_str(include_str!("../strip_runs.json")).unwrap();
    let select = std::env::var("STRIP_CASE").unwrap_or_default();
    let mut wanted: std::collections::BTreeSet<_> =
        select.split(',').filter(|s| !s.is_empty()).collect();
    let all = wanted.is_empty();
    for c in rows {
        if c["short"] != short {
            continue;
        }
        if all || wanted.remove(c["case"].as_str().unwrap()) {
            run(&c)
        }
    }
    assert!(wanted.is_empty(), "unknown cases in this group: {wanted:?}");
}
#[test]
#[ignore = "uses the restored archive"]
fn strip_examples() {
    replay(true)
}
#[test]
#[ignore = "uses the restored archive and the full interval sweeps"]
fn strip_sweeps() {
    replay(false)
}
