//! Archive-backed replays. The default tests are independent of prior
//! experiments. Run these explicitly after restoring the common archive.
#![cfg(feature = "repair")]

use serde_json::{json, Value};
use std::process::Command;

fn run(case: &Value) -> (Vec<Value>, Value) {
    let name = case["case"].as_str().unwrap();
    let mut args: Vec<String> = serde_json::from_value(case["args"].clone()).unwrap();
    assert!(!args.iter().any(|a| a == "--submit" || a == "--keep"));
    if let Some(sha) = case["result"]["sha"].as_str() {
        args.extend(["--expect".to_string(), sha.to_string()]);
    }
    let out = Command::new(env!("CARGO_BIN_EXE_weave"))
        .args(&args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{name} {args:?} {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut trials = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .collect::<Vec<_>>();
    let summary = trials.pop().unwrap();
    assert_eq!(summary["receipts"], 0);
    for key in ["parent", "before", "best", "patterns", "feasible"] {
        if let Some(expected) = case.get(key) {
            assert_eq!(&summary[key], expected, "{name} summary.{key}");
        }
    }
    println!(
        "{name} from {} to {} in {} trials",
        summary["before"], summary["best"], summary["patterns"]
    );
    (trials, summary)
}

fn quotes(row: &Value) -> &[Value] {
    for key in ["candidates", "proposals", "quotes"] {
        if let Some(q) = row[key].as_array() {
            return q;
        }
    }
    std::slice::from_ref(row)
}
#[test]
#[ignore = "requires restored search archive"]
fn weave_examples() {
    let records: Vec<Value> = serde_json::from_str(include_str!("../weave_cases.json")).unwrap();
    for case in records {
        let (trials, _) = run(&case);
        let expected = &case["result"];
        let found = trials
            .iter()
            .flat_map(quotes)
            .find(|q| q["sha"] == expected["sha"])
            .unwrap();
        for (k, v) in expected.as_object().unwrap() {
            assert_eq!(&found[k], v, "{} {k}", case["case"]);
        }
        if let Some(control) = case.get("control") {
            assert_eq!(
                &found["bridge"]["control"], control,
                "{} control",
                case["case"]
            );
        }
    }
}

/// Fingerprint the ordered decisions and results of every trial, including
/// failed reconstructions and the proposed cost before any later repair.
/// No wall times, archive receipt numbers or hash-table statistics enter.
fn fingerprint(trials: &[Value]) -> String {
    let mut text = String::new();
    for row in trials {
        let key = [
            "pair", "crossing", "cube", "sites", "crossed", "outputs", "seed",
        ]
        .into_iter()
        .find_map(|k| row.get(k))
        .unwrap();
        let data = quotes(row)
            .iter()
            .map(|q| {
                json!([
                    q["delta"],
                    q["score"],
                    q["sha"],
                    q["products"],
                    q["fees"],
                    q["moved"],
                    q["class"],
                    q["mask"],
                    q["transfers"].as_array().cloned().unwrap_or_default(),
                    q["apart"]["delta"],
                    q["apart"]["feasible"],
                    q["bridge"]["initial"],
                    q["fixed"]["delta"],
                    q["directions"],
                    q["advanced"].as_array().cloned().unwrap_or_default(),
                    q["swapped"].as_array().cloned().unwrap_or_default(),
                    q["reordered"].as_u64().unwrap_or(0),
                    q["quartets"].as_u64().unwrap_or(0)
                ])
            })
            .collect::<Vec<_>>();
        let mut decision = json!([
            key,
            row["moves"],
            row["solver"]["free"],
            row["rank"],
            row["active_rank"],
            row["examined"],
            data
        ]);
        if row.get("discount").is_some() {
            decision.as_array_mut().unwrap().push(json!([
                row["discount"],
                row["shifts"],
                row["order"],
                row["usage"],
                row["redirects"],
                row["removed"],
                row["raw_delta"]
            ]));
        }
        if row.get("pool").is_some() {
            let pool = &row["pool"];
            decision.as_array_mut().unwrap().push(json!([
                pool["tiers"],
                pool["changed"],
                pool["before"],
                pool["delta"],
                row["copies_change"]
            ]));
        }
        if ["capture", "partner", "outside_users"]
            .iter()
            .any(|k| row.get(k).is_some())
        {
            decision.as_array_mut().unwrap().push(json!([
                row["capture"],
                row["partner"],
                row["second_capture"],
                row["outside_users"],
                row["second_outside_users"],
                row["forked"],
                row["forwarded"],
                row["copies_change"],
                row["siblings"],
                row["ranks"],
                row["pressure"],
                row["prices"]
            ]));
        }
        if row.get("fold").is_some() {
            decision
                .as_array_mut()
                .unwrap()
                .push(json!([row["fold"], row["fusion"]]));
        }
        if row.get("residents").is_some() {
            decision
                .as_array_mut()
                .unwrap()
                .push(json!([row["residents"], row["exchanges"]]));
        }
        if let Some(links) = row.get("links") {
            decision.as_array_mut().unwrap().push(links.clone());
        }
        if let Some(division) = row.get("division") {
            decision.as_array_mut().unwrap().push(division.clone());
        }
        if let Some(supplier) = row.get("supplier") {
            decision.as_array_mut().unwrap().push(supplier.clone());
        }
        if let Some(control) = row["bridge"].get("control") {
            decision.as_array_mut().unwrap().push(control.clone());
        }
        if let Some(birth) = row.get("birth") {
            decision.as_array_mut().unwrap().push(birth.clone());
        }
        if row.get("relays").is_some() {
            decision.as_array_mut().unwrap().push(json!([
                row["relays"],
                row["remaining_relays"],
                row["final_relays"]
            ]));
        }
        if row.get("trade").is_some() {
            decision.as_array_mut().unwrap().push(json!([
                row["trade"],
                row["carry"],
                row["aim"],
                row["delivery"]
            ]));
        }
        let trail = row["frames"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|f| f["follow"].get("trail"))
            .collect::<Vec<_>>();
        if !trail.is_empty() {
            decision.as_array_mut().unwrap().push(json!(trail));
        }
        text.push_str(&decision.to_string());
        text.push('\n');
    }
    sutro16::sha256(&text)
}

#[test]
#[ignore = "requires restored search archive and several CPU minutes"]
fn weave_sweeps() {
    let sweeps: Vec<Value> = serde_json::from_str(include_str!("../weave_sweeps.json")).unwrap();
    let selected = std::env::var("WEAVE_CASE").ok();
    let mut ran = 0;
    for case in sweeps {
        let name = case["case"].as_str().unwrap();
        if selected
            .as_ref()
            .is_some_and(|s| !s.split(',').any(|v| v == name))
        {
            continue;
        }
        let (trials, summary) = run(&case);
        let before = summary["before"].as_u64().unwrap();
        let mut wins = 0;
        let mut neutral = 0;
        for q in trials.iter().flat_map(quotes) {
            if let Some(score) = q["score"].as_u64() {
                wins += usize::from(score < before);
                neutral += usize::from(score == before);
            }
        }
        assert_eq!(case["wins"], wins, "{name} wins");
        assert_eq!(case["neutral"], neutral, "{name} neutral");
        assert_eq!(case["sha256"], fingerprint(&trials), "{name} fingerprint");
        ran += 1;
    }
    assert!(ran > 0, "no sweep selected");
}
