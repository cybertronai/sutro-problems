use serde_json::Value;
use std::process::Command;
use sutro_windows::{
    native::{self, Settings},
    pack, repair,
};
use sutro16::Program;

const ORIGINAL: &str = include_str!("../../../seeds/best_62036.ir");
#[test]
fn dense_sweep_respects_sample_size_and_seed() {
    let run = || {
        let out = Command::new(env!("CARGO_BIN_EXE_sutro-windows"))
            .args([
                "sweep", "--kind", "dense", "--jobs", "1", "--count", "127", "--seed", "991",
            ])
            .env_remove("SUTRO_WINDOW_ORIGINAL_BOUND")
            .output()
            .unwrap();
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).unwrap();
        serde_json::from_str::<Value>(text.lines().next().unwrap()).unwrap()
    };
    let first = run();
    let next = run();
    assert_eq!(first["stats"]["tested"], 127);
    assert_eq!(first["stats"], next["stats"]);
    assert_eq!(first["sha"], next["sha"]);
}

#[test]
fn first_sweep_matches_historical_program() {
    let out = Command::new(env!("CARGO_BIN_EXE_sutro-windows"))
        .args(["sweep", "--jobs", "1"])
        .env("SUTRO_WINDOW_ORIGINAL_BOUND", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = String::from_utf8(out.stdout).unwrap();
    let row: Value = serde_json::from_str(line.lines().next().unwrap()).unwrap();
    assert_eq!(row["stats"]["tested"], 10490);
    assert_eq!(row["stats"]["winners"], 199);
    assert_eq!(row["pack"].as_array().unwrap().len(), 41);
    assert_eq!(row["score"], 61995);
    assert_eq!(
        row["sha"],
        "af27abbae1f81604091a1b817df3aa0238a1993b64a11a861f7f8fa04bbda632"
    );
}

#[test]
fn resolve_overlapping_exterior_lifetimes() {
    let p = Program::parse(ORIGINAL).unwrap();
    let cfg = Settings {
        budget: 15000,
        seed: 1218,
        jitter: 1,
        extra: 0,
        policy: "0,1,55,1,15,0,0,0,0,0,0,0,0,8,6,8,1,2,2".to_owned(),
    };
    let intervals = [(604, 624), (624, 644), (656, 676), (680, 700)];
    let (edits, _) = native::search(&p, &intervals, &cfg, 1).unwrap();
    assert_eq!(edits.len(), 4);
    assert!(edits[2].incoming.iter().any(|&(v, _)| v < 512));
    for q in &edits {
        let (candidate, _) = pack::compatible(&p, vec![q]).unwrap();
        assert_eq!(candidate.score as i32, 62036 - q.saved());
    }
    let (candidate, accepted) = pack::compatible(&p, vec![&edits[0], &edits[1]]).unwrap();
    assert_eq!(accepted.len(), 1);
    assert_eq!(accepted[0].lo, 604);
    assert_eq!(candidate.score, 62035);
}

#[test]
fn external_repair_interface() {
    let p = Program::parse(ORIGINAL).unwrap();
    let ranges = [(540, 552), (609, 621), (1497, 1509)];
    let child = repair(&p, &ranges, 6000, 721, 1, "0,0,0,0")
        .unwrap()
        .unwrap();
    assert_eq!(child.verify().unwrap(), 62033);
    let replay = Program::parse(&child.emit().unwrap()).unwrap();
    assert_eq!(child, replay);
    assert!(repair(&p, &[], 6000, 721, 1, "0,0,0,0").unwrap().is_none());
}

#[test]
fn shared_offers_preserve_first_child_and_charge_queue_once() {
    fn invoke(branches: usize) -> Vec<Value> {
        let out = Command::new(env!("CARGO_BIN_EXE_sutro-windows"))
            .args([
                "spread",
                "--jobs",
                "1",
                "--siblings",
                &branches.to_string(),
                "--seed",
                "82791",
                "--width",
                "16",
                "--budget",
                "17000",
                "--stride",
                "3",
                "--count",
                "256",
                "--repair",
                "",
            ])
            .env_remove("SUTRO_WINDOW_ORIGINAL_BOUND")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|s| serde_json::from_str::<Value>(s).unwrap())
            .collect()
    }
    let baseline = invoke(1);
    let family = invoke(5);
    assert_eq!(baseline[0]["sha"], family[0]["sha"]);
    assert_eq!(baseline[0]["stats"], family[0]["stats"]);
    assert_eq!(family.len(), 6);
    assert_eq!(family.last().unwrap()["intervals"], 256);
    let mut distinct = std::collections::BTreeSet::new();
    for (i, row) in family[..5].iter().enumerate() {
        assert_eq!(row["branch"], i);
        assert_eq!(row["reused"], i > 0);
        assert_eq!(row["stats"]["tested"], if i > 0 { 0 } else { 256 });
        assert_eq!(row["parent"], baseline[0]["parent"]);
        assert!(row["score"].as_u64().unwrap() <= 62036);
        distinct.insert(row["sha"].as_str().unwrap());
    }
    assert!(distinct.len() >= 3);
}

#[test]
fn separate_flow_child_restores_an_expensive_assignment() {
    let mut p = Program::parse(ORIGINAL).unwrap();
    let highest = *p.tiers.iter().max().unwrap();
    let value = p.tiers.iter().position(|&k| k == highest).unwrap();
    p.tiers[value] += 1;
    let parent = pack::Candidate::parse(p.emit().unwrap()).unwrap();
    assert!(parent.score > 62036);
    let step =
        sutro_windows::experiment::reprice(&parent, (highest, highest + 1, 1), None).unwrap();
    let child = step.candidate.unwrap();
    assert_eq!(step.row["parent"], parent.sha);
    assert_eq!(child.program.ops, parent.program.ops);
    assert_eq!(child.program.outputs, parent.program.outputs);
    assert_eq!(child.program.verify().unwrap(), child.score);
    assert!(child.score <= 62036);
}

#[test]
fn distant_boundary_policy_changes_a_crossing_raw_tier() {
    let p = Program::parse(ORIGINAL).unwrap();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let mut first = vec![usize::MAX; p.tiers.len()];
    for (i, op) in p.ops.iter().enumerate() {
        for v in [op.a, op.b] {
            first[v] = first[v].min(i + 512);
        }
    }
    let intervals = (512..5800)
        .step_by(9)
        .map(|i| (i, i + 17))
        .collect::<Vec<_>>();
    let cfg = Settings {
        budget: 22000,
        seed: 314159,
        jitter: 2,
        extra: 0,
        policy: "0,2,55,1,13,0,0,0,0,0,0,0,0,9,6,9,1,2,2,0,0,1,24".into(),
    };
    let (offers, _) = native::search(&p, &intervals, &cfg, 1).unwrap();
    let neutral = offers.iter().filter(|q| q.saved() == 0).collect::<Vec<_>>();
    assert!(neutral.len() > 5);
    for q in neutral {
        let changed = |v: usize, k: usize| {
            v < p.tiers.len()
                && tags[v] >> 31 != 0
                && p.tiers[v] != k
                && ((v >= 512 && v + 24 <= q.lo)
                    || first[v].saturating_add(24) <= q.lo
                    || lives[v].1 + 511 >= q.hi + 24)
        };
        assert!(
            q.incoming.iter().any(|&(v, k)| changed(v, k))
                || q.ops
                    .iter()
                    .any(|op| changed(op[0] as usize, op[4] as usize))
        );
    }
}
