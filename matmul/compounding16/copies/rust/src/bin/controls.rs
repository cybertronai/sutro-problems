//! Matched retrospective evaluation against the fixed archive cohort.
//! Each paired trial generates a single shifted parent for both selectors.
#[path = "controls/verify.rs"]
mod verify;
use copy_search::{examples::Example, repair::Repair};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_copy_moves::{sweep, Config};

const SEEDS: [u64; 3] = [19103, 19109, 19121];
const EXAMPLES: [(&str, usize); 5] = [
    ("27c2fd953fbac09c", 8227),
    ("a037d129f4d5f6ec", 9078),
    ("dc345e15c2825056", 10829),
    ("d15d29d4d0689f71", 10951),
    ("76a8bf72753fa0ca", 2396),
];
const POLICY: &str = "0,1,55,1,18,0,0,0,0,0,0,0,0,9,6,9,1,2,2";
const LANE: &str = "rust_copy_controls";

fn read(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&fs::read(path).map_err(|e| format!("{} {e}", path.display()))?)
        .map_err(|e| e.to_string())
}
fn fetch(ar: &mut Option<Archive>, fixtures: &Path, key: &str) -> Result<String, String> {
    let ir = if let Some(ar) = ar {
        ar.fetch(key)?
    } else {
        fs::read_to_string(fixtures.join(format!("{}.ir", &key[..16])))
            .map_err(|e| format!("{key} {e}"))?
    };
    if !sha256(&ir).starts_with(key) {
        return Err("unexpected program digest".into());
    }
    Ok(ir)
}
fn config(seed: u64) -> Config {
    Config {
        seed,
        direction: "end".into(),
        width: 7,
        count: 1360,
        blockers: 1,
        kind: "short".into(),
        neutral: 0.98,
        trials: 2,
        limit: 14,
        pref: -1,
        mode: 0,
        resolver: "cbs".into(),
        ..Default::default()
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut submit = false;
    let mut out = None;
    let mut fixtures = PathBuf::new();
    let mut cohort = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lab/cohort.json");
    let mut shard = 0;
    let mut parts = 1;
    let mut merge = None;
    let mut verify = None;
    let mut colors = None;
    let mut frozen = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../results/programs.xz");
    let mut single = None;
    while let Some(arg) = args.next() {
        let mut next = || args.next().ok_or("missing argument".to_string());
        match arg.as_str() {
            "--submit" => submit = true,
            "--out" => out = Some(PathBuf::from(next()?)),
            "--cohort" => cohort = PathBuf::from(next()?),
            "--fixtures" => fixtures = PathBuf::from(next()?),
            "--merge" => merge = Some(PathBuf::from(next()?)),
            "--verify" => verify = Some(PathBuf::from(next()?)),
            "--replay-colors" => colors = Some(PathBuf::from(next()?)),
            "--frozen" => frozen = PathBuf::from(next()?),
            "--only" => single = Some(next()?.parse::<usize>().map_err(|_| "invalid index")?),
            "--shard" => shard = next()?.parse::<usize>().map_err(|_| "invalid shard")?,
            "--parts" => {
                parts = next()?
                    .parse::<usize>()
                    .map_err(|_| "invalid partition count")?
            }
            "--help" => {
                println!("copy-controls --out DIR [--submit | --fixtures DIR] [--cohort FILE] [--parts N --shard I] [--only INDEX] [--merge FILE | --verify FILE --frozen PROGRAMS.xz]\ncopy-controls --fixtures DIR --replay-colors FILE");
                return Ok(());
            }
            _ => return Err(format!("unknown argument {arg}")),
        }
    }
    if shard >= parts {
        return Err("shard must be smaller than parts".into());
    }
    if let Some(path) = colors {
        if submit || fixtures.as_os_str().is_empty() {
            return Err("color replay requires offline fixtures".into());
        }
        return verify::colors(&path, &fixtures);
    }
    let out = out.ok_or("an output directory is required")?;
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let data = read(&cohort)?;
    let cases = data["cases"].as_array().ok_or("invalid cohort")?;
    if let Some(path) = verify {
        return verify::verify(&path, cases, &frozen, &out);
    }
    if let Some(dest) = merge {
        combine(cases, &out, &dest)?;
        if submit {
            let summary = &read(&dest)?["summary"];
            let note = format!(
                "{} paired trials completed. Additional savings summed across trials were {} with uniform starts and {} with archive examples.",
                cases.len() * SEEDS.len(), summary["uniform"]["saved"], summary["match"]["saved"]
            );
            Archive::open()?.brief(LANE, "complete", &note, None)?;
        }
        return Ok(());
    }
    let mut ar = if fixtures.as_os_str().is_empty() {
        Some(Archive::open()?)
    } else {
        if submit {
            return Err("offline cases cannot be submitted".into());
        }
        None
    };
    let mut solver = Repair {
        width: 35,
        patches: 105,
        budget: 84000,
        policy: POLICY.into(),
        ..Default::default()
    };
    for (key, at) in EXAMPLES {
        let body = fetch(&mut ar, &fixtures, key)?;
        solver
            .examples
            .push(Example::from(&Program::parse(&body)?, at, solver.width)?);
    }
    let total = cases.len() * SEEDS.len();
    for index in 0..total {
        if index % parts != shard || single.is_some_and(|x| x != index) {
            continue;
        }
        let path = out.join(format!("case-{index:03}.json"));
        let case = &cases[index / SEEDS.len()];
        let parent = case["parent"].as_str().ok_or("missing parent")?;
        let seed = SEEDS[index % SEEDS.len()];
        if path.exists() {
            let row = read(&path)?;
            if row["parent"] != parent || row["seed"] != seed || row["submitted"] != submit {
                return Err(format!("existing case {index} from a different run"));
            }
            continue;
        }
        let source = fetch(&mut ar, &fixtures, parent)?;
        let p = Program::parse(&source)?;
        let cost = p.verify()?;
        assert_eq!(case["cost"], cost);
        if submit && (index / parts) % 5 == 0 {
            ar.as_mut().unwrap().brief(LANE,"active",&format!("Paired trial {} of {total}. Compare archive examples with uniform starts on identical product shifts.",index+1),Some(parent))?;
        }
        let start = Instant::now();
        let (candidate, stats) = sweep(p, &config(seed));
        let shifted = candidate.verify()?;
        let text = candidate.emit()?;
        let seconds = start.elapsed().as_secs_f64();
        let sha = sha256(&text);
        if submit {
            let note=format!("Control {index}. Move products before their additions for both window selectors. Seed {seed}.");
            let rec = ar
                .as_mut()
                .unwrap()
                .submit(&text, parent, LANE, &note, seconds)?;
            assert_eq!(rec.sha, sha);
        }
        let mut row = json!({"index":index,"submitted":submit,"parent":parent,"seed":seed,"score":cost,
            "shifted":shifted,"sha":sha,"moves":stats.events.len(),"shift_seconds":seconds});
        let mut previous = HashSet::new();
        let modes = if index % 2 == 0 {
            ["uniform", "match"]
        } else {
            ["match", "uniform"]
        };
        for (i, key) in modes.into_iter().enumerate() {
            let clock = Instant::now();
            solver.focus = key.into();
            let intervals = solver.intervals(&candidate, &candidate, &stats.anchors, seed)?;
            let n = intervals.len();
            let result = solver.run(&candidate, &intervals, seed)?;
            let seconds = clock.elapsed().as_secs_f64();
            let mut item = json!({"tested":n,"score":shifted,"saved":0,"seconds":seconds,
                "nodes":result.counts["nodes"],"truncated":result.counts["truncated"],"winners":result.winners});
            if let Some(q) = result.best {
                let score = q.verify()?;
                assert!(score < shifted);
                let body = q.emit()?;
                let child = sha256(&body);
                item["score"] = json!(score);
                item["saved"] = json!(shifted - score);
                item["sha"] = json!(child);
                if submit {
                    let note=format!("Control {index}. Search {n} windows using {key} selection on the common shifted trace. Seed {seed}.");
                    let rec = ar
                        .as_mut()
                        .unwrap()
                        .submit(&body, &sha, LANE, &note, seconds)?;
                    assert_eq!(rec.sha, child);
                }
            }
            row[key] = item;
            if i == 0 {
                previous.extend(intervals)
            } else {
                assert_eq!(previous.len(), n);
                row["overlap"] =
                    json!(intervals.iter().filter(|iv| previous.contains(*iv)).count());
            }
        }
        fs::write(&path, row.to_string()).map_err(|e| e.to_string())?;
        println!("{row}");
    }
    Ok(())
}

fn combine(cases: &[Value], out: &Path, dest: &Path) -> Result<(), String> {
    let mut rows = Vec::new();
    let mut summary = json!({});
    let mut wins = [0usize; 3];
    let mut parent_wins = [0usize; 3];
    for (j, case) in cases.iter().enumerate() {
        let mut diff = 0i64;
        for (k, seed) in SEEDS.iter().enumerate() {
            let index = j * SEEDS.len() + k;
            let row = read(&out.join(format!("case-{index:03}.json")))?;
            assert_eq!(row["index"], index);
            assert_eq!(row["seed"], *seed);
            assert_eq!(row["parent"], case["parent"]);
            assert_eq!(row["score"], case["cost"]);
            assert_eq!(row["match"]["tested"], row["uniform"]["tested"]);
            let d =
                row["match"]["saved"].as_i64().unwrap() - row["uniform"]["saved"].as_i64().unwrap();
            diff += d;
            wins[(1 + d.signum()) as usize] += 1;
            rows.push(row);
        }
        parent_wins[(1 + diff.signum()) as usize] += 1;
    }
    for key in ["uniform", "match"] {
        let sum = |field: &str| {
            rows.iter()
                .map(|r| r[key][field].as_u64().unwrap())
                .sum::<u64>()
        };
        let hits = rows
            .iter()
            .filter(|r| r[key]["saved"].as_u64().unwrap() > 0)
            .count();
        let seconds = rows
            .iter()
            .map(|r| r[key]["seconds"].as_f64().unwrap())
            .sum::<f64>();
        summary[key] = json!({"tested":sum("tested"),"nodes":sum("nodes"),"hits":hits,"saved":sum("saved"),
            "truncated":sum("truncated"),"seconds":seconds});
    }
    summary["overlap"] = json!(rows
        .iter()
        .map(|r| r["overlap"].as_u64().unwrap())
        .sum::<u64>());
    summary["trials"] = json!({"uniform_better":wins[0],"equal":wins[1],"match_better":wins[2]});
    summary["parents"] = json!({"uniform_better":parent_wins[0],"equal":parent_wins[1],"match_better":parent_wins[2]});
    println!("{summary}");
    let result = json!({"seeds":SEEDS,"width":35,"budget":84000,"limit":105,"policy":POLICY,"examples":EXAMPLES,
        "summary":summary,"trials":rows});
    fs::write(dest, serde_json::to_string_pretty(&result).unwrap() + "\n")
        .map_err(|e| e.to_string())
}
fn main() -> Result<(), String> {
    run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn at_most_two_examples_per_cluster() {
        let mut counts = std::collections::BTreeMap::new();
        for (_, at) in EXAMPLES {
            *counts.entry(at / 256).or_insert(0) += 1;
        }
        assert!(counts.values().all(|&count| count <= 2));
    }
}
