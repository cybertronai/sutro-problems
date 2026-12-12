//! Replay saved Rust record recipes. This never submits a new trial.
//! Starting programs must be present in a live or restored archive.
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use sutro16::{home, sha256, Archive, Program};
use sutro_joint::{dots::Params, Options};
use sutro_lab::arm;
fn data(file: &str) -> Result<Value, String> {
    let frozen = sutro16::work().join("rotation_recipes.json");
    let path = if file == "lab/rotations.json" && frozen.is_file() {
        frozen
    } else {
        home().join(file)
    };
    serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{file} {e}"))?)
        .map_err(|e| e.to_string())
}
fn size(row: &Value, key: &str) -> Result<usize, String> {
    row[key]
        .as_u64()
        .map(|n| n as usize)
        .ok_or_else(|| format!("missing integer {key}"))
}
fn string<'a>(row: &'a Value, key: &str) -> Result<&'a str, String> {
    row[key]
        .as_str()
        .ok_or_else(|| format!("missing text {key}"))
}
fn check(db: &mut Archive, p: &Program, key: &str, cost: usize) -> Result<(), String> {
    let ir = p.emit()?;
    let actual = sha256(&ir);
    if actual != key {
        return Err(format!("wrong digest {actual}, expected {key}"));
    }
    if p.verify()? != cost || db.official(&ir)?["score"] != cost {
        return Err(format!("score mismatch {key}"));
    }
    Ok(())
}
#[derive(Default)]
struct Lineage {
    seeds: HashSet<String>,
    fresh: HashMap<String, String>,
}
fn branch(
    db: &mut Archive,
    recipe: &Value,
    lineage: &mut Option<Lineage>,
) -> Result<usize, String> {
    let mut key = string(recipe, "parent")?;
    let old = match lineage {
        Some(l) => Program::parse(
            l.fresh
                .get(key)
                .ok_or_else(|| format!("parent outside this replay {key}"))?,
        )?,
        None => Program::parse(&db.fetch(key)?)?,
    };
    if old.verify()? != size(recipe, "cost")? {
        return Err("incorrect start".into());
    }
    let mut p = old.clone();
    let mut count = 0;
    for row in recipe["rows"].as_array().ok_or("missing steps")? {
        if row["parent"] != key || row["before"] != p.score() {
            return Err(format!("wrong input {key}"));
        }
        let args = &row["params"];
        let seed = size(args, "seed")? as u64;
        if let Some(name) = args["arm"].as_str() {
            if name == "flow" {
                sutro16::flow::improve(&mut p, 1, 26, size(args, "width")?)?;
            } else {
                p = arm::propose(
                    name,
                    &p,
                    seed,
                    size(args, "loss")? as i32,
                    size(args, "size")?,
                )?
                .child;
            }
        } else {
            p = arm::repair(
                &old,
                &p,
                string(args, "focus")?,
                seed,
                size(args, "width")?,
                size(args, "starts")?,
                size(args, "budget")?,
            )?
            .child;
        }
        key = string(row, "sha")?;
        check(db, &p, key, size(row, "score")?)?;
        if let Some(l) = lineage {
            if l.seeds.contains(key) && !l.fresh.contains_key(key) {
                l.fresh.insert(key.into(), p.emit()?);
            }
        }
        count += 1;
    }
    if key != recipe["child"] || p.score() != recipe["end"] {
        return Err(format!("incorrect leaf {key}"));
    }
    Ok(count)
}
fn params(row: &Value) -> Result<Params, String> {
    Ok(Params {
        span: size(row, "span")?,
        maximum: size(row, "maximum")?,
        breadth: size(row, "breadth")?,
        choices: size(row, "choices")?,
    })
}
fn reductions(db: &mut Archive) -> Result<(), String> {
    let cases = data("joint/cases.json")?;
    for case in cases.as_array().ok_or("missing cases")? {
        let record = &case["receipt"];
        let p = Program::parse(&db.fetch(string(record, "parent")?)?)?;
        let (q, s) = sutro_joint::reduce(
            p,
            size(case, "seed")? as u64,
            params(case)?,
            case["neutral"].as_f64().ok_or("no rate")?,
            size(case, "count")?,
        )?;
        for key in ["states", "generated", "pruned"] {
            if case["stats"][key] != s[key] {
                return Err(format!("mismatched count {key}"));
            }
        }
        check(db, &q, string(record, "sha")?, size(record, "score")?)?;
    }
    println!(
        "Passed {} reduction cases.",
        cases.as_array().unwrap().len()
    );
    Ok(())
}
fn witness(db: &mut Archive) -> Result<(), String> {
    let study = data("joint/witness.json")?;
    let c = &study["repeat"];
    let opt = Options {
        params: params(c)?,
        limit: size(c, "limit")?,
        policy: size(c, "policy")?,
        pref: c["pref"].as_i64().ok_or("missing preference")? as i32,
        ..Default::default()
    };
    let result = sutro_joint::witness::explain(
        db,
        string(&study, "parent")?,
        size(&study, "seed")? as u64,
        study["neutral"].as_f64().ok_or("no rate")?,
        &opt,
        false,
    )?;
    for key in [
        "start",
        "accepted_before",
        "trial",
        "direct",
        "retained",
        "score",
        "chain",
        "subsets",
    ] {
        if study[key] != result[key] {
            return Err(format!("witness mismatch in {key}"));
        }
    }
    println!("Passed four-edit replay and all 16 subsets.");
    Ok(())
}
fn main() -> Result<(), String> {
    let mut db = Archive::open()?;
    let mut files = std::env::args().skip(1).collect::<Vec<_>>();
    // Closed replays load exactly one archived program. Every subsequent
    // starting program must have been reproduced by an earlier trial.
    let mut lineage = if files.first().is_some_and(|s| s == "--lineage") {
        files.remove(0);
        let mut l = Lineage::default();
        for file in &files {
            for recipe in data(file)?.as_array().ok_or("missing trials")? {
                let key = string(recipe, "parent")?;
                if l.seeds.is_empty() {
                    l.fresh.insert(key.into(), db.fetch(key)?);
                }
                l.seeds.insert(key.into());
            }
        }
        if l.seeds.is_empty() {
            return Err("missing lineage".into());
        }
        Some(l)
    } else {
        None
    };
    if files.is_empty() {
        reductions(&mut db)?;
        witness(&mut db)?;
    }
    let defaults = [
        "lab/records.json",
        "lab/focused.json",
        "lab/focus-controls.json",
        "lab/rotations.json",
    ]
    .map(String::from);
    for file in if files.is_empty() {
        &defaults[..]
    } else {
        &files[..]
    } {
        let records = data(file)?;
        let mut count = 0;
        for (i, recipe) in records
            .as_array()
            .ok_or("missing recipe list")?
            .iter()
            .enumerate()
        {
            count += branch(&mut db, recipe, &mut lineage)?;
            if lineage.is_some() && (i + 1) % 25 == 0 {
                eprintln!("Verified {} trials in {file}.", i + 1);
            }
        }
        println!("Passed {count} verified steps for {file}.");
    }
    Ok(())
}
