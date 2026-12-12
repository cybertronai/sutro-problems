//! Replay SAT label assignments without publishing them. Large studies
//! include every trial, including draws equivalent under global renaming.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::process::Command;
use sutro16::sha256;

fn run(c: &Value) {
    let name = c["case"].as_str().unwrap();
    let mut args: Vec<String> = serde_json::from_value(c["args"].clone()).unwrap();
    assert!(!args.iter().any(|a| a == "--submit" || a == "--ties"));
    if let Some(key) = c["child"].as_str() {
        args.extend(["--expect".to_string(), key.to_string()]);
    }
    let output = Command::new(env!("CARGO_BIN_EXE_labels"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{name} {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut statuses = BTreeMap::<String, usize>::new();
    let mut best = c["before"].as_u64().unwrap();
    let mut changed = 0;
    let mut cheaper = 0;
    let mut top = None;
    let mut record = String::new();
    for (i, s) in String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .enumerate()
    {
        let mut row: Value = serde_json::from_str(s).unwrap();
        assert_eq!(row["parent"], c["parent"], "{name}");
        assert_eq!(row["before"], c["before"], "{name}");
        assert_eq!(row["trial"], i, "{name}");
        assert!(row.get("receipt").is_none());
        row.as_object_mut().unwrap().remove("seconds");
        let result = &row["result"];
        *statuses
            .entry(result["state"].as_str().unwrap().into())
            .or_default() += 1;
        if let Some(q) = result.get("child") {
            best = best.min(q["score"].as_u64().unwrap());
            changed += usize::from(q["diff"] != json!([0, 0, 0]));
            if let Some(price) = row.get("price") {
                let value = price["discount"].as_i64().unwrap();
                cheaper += usize::from(value > 0);
                if top.as_ref().is_none_or(|(v, _)| *v < value) {
                    top = Some((value, json!({"price":price,"sha":q["sha"]})));
                }
            }
        }
        record.push_str(&row.to_string());
        record.push('\n');
    }
    assert_eq!(json!(statuses), c["states"], "{name}");
    assert_eq!(changed, c["changed"], "{name}");
    assert_eq!(best, c["best"], "{name}");
    if let Some((_, row)) = top {
        assert_eq!(cheaper, c["cheaper"], "{name}");
        assert_eq!(row, c["top"], "{name}");
    }
    assert_eq!(sha256(&record), c["sha256"], "{name}");
    println!("{name} matched {statuses:?} with lowest score {best}");
}

fn replay(sweeps: bool) {
    let cases: Vec<Value> = serde_json::from_str(include_str!("../label_runs.json")).unwrap();
    for c in cases {
        if c["case"].as_str().unwrap().starts_with("pairs-") == sweeps {
            run(&c)
        }
    }
}

#[test]
#[ignore = "uses the restored archive, Z3 and gzip"]
fn label_examples() {
    replay(false)
}

#[test]
#[ignore = "uses the restored archive, Z3 and gzip for 312 label assignments"]
fn label_sweeps() {
    replay(true)
}
