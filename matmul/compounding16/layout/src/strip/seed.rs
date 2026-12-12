//! Replay the selected intervals from the bundled program. Recompute the
//! schedule and physical assignment at every step. No archive is needed.
use super::{forest::Forest, pack, routing::Readers, trees::Tree, Limits, Program, Window};
use serde_json::{from_value, Value};
use std::str::FromStr;
use sutro16::sha256;

fn readers(v: &Value) -> serde_json::Result<Option<Readers>> {
    type Change = (usize, Option<usize>, Vec<usize>);
    Ok(
        from_value::<Option<Change>>(v.clone())?.map(|(source, other, products)| Readers {
            source,
            other,
            products,
        }),
    )
}

fn plan(v: &Value, pool: bool) -> serde_json::Result<Window> {
    let [first, last] = from_value(v["window"].clone())?;
    let tree = from_value::<Option<_>>(v["tree"].clone())?.map(|arcs| Tree { arcs });
    let forest = if v.get("joins").is_some() {
        Some(Forest {
            joins: from_value(v["joins"].clone())?,
            exits: from_value(v["exits"].clone())?,
        })
    } else {
        None
    };
    Ok(Window {
        first,
        last,
        remove: from_value::<Option<_>>(v["drop"].clone())?.unwrap_or_default(),
        birth: None,
        rotate: from_value(v["rotate"].clone())?,
        outside: Vec::new(),
        readers: readers(&v["readers"])?,
        second: readers(&v["second"])?,
        tree,
        trade: from_value(v["trade"].clone())?,
        forest,
        pool,
        carry: 0,
        require_carry: false,
    })
}

fn option<T: FromStr>(args: &[Value], flag: &str) -> Result<T, String> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .and_then(|pair| pair[1].as_str()?.parse().ok())
        .ok_or_else(|| format!("invalid {flag} in seed replay"))
}

/// Recompute the winning plans at each stage using the recorded search
/// limits. The callback receives the case name, cost and SHA-256 digest.
pub fn rebuild_seed(observe: impl FnMut(&str, usize, &str)) -> Result<String, String> {
    let records: Vec<Value> =
        serde_json::from_str(include_str!("../../strip_runs.json")).map_err(|e| e.to_string())?;
    let path: Vec<Value> =
        serde_json::from_str(include_str!("../../seed_path.json")).map_err(|e| e.to_string())?;
    let ir = include_str!("../../../seeds/best_62036.ir").to_owned();
    replay(ir, &records, &path, observe)
}

/// Add the physical-tree and interval stages to the original replay.
/// The seed program and the selected decisions are the only inputs.
pub fn rebuild_physical(mut observe: impl FnMut(&str, usize, &str)) -> Result<String, String> {
    let ir = rebuild_seed(&mut observe)?;
    let records: Vec<Value> = serde_json::from_str(include_str!("../../physical_runs.json"))
        .map_err(|e| e.to_string())?;
    let path: Vec<Value> = serde_json::from_str(include_str!("../../physical_path.json"))
        .map_err(|e| e.to_string())?;
    replay(ir, &records, &path, observe)
}

fn reduction(p: &Program, v: &Value) -> Result<Program, String> {
    use crate::physical::{dot, paired};
    let read = |field: &str| from_value::<usize>(v[field].clone()).map_err(|e| e.to_string());
    let proposal = if v.get("pair").is_some() {
        let pair = from_value(v["pair"].clone()).map_err(|e| e.to_string())?;
        let mut limits = paired::Limits {
            pair: Some(pair),
            ..Default::default()
        };
        if v.get("retime").is_some() {
            limits.change = paired::Change::Retime(read("retime")?);
            limits.cap = read("cap")?;
            if v.get("switch").is_some() {
                limits.switch = Some(read("switch")?);
            }
            if v.get("input").is_some() {
                limits.input = Some(read("input")?);
                limits.seed = from_value(v["seed"].clone()).map_err(|e| e.to_string())?;
            }
        }
        paired::run(p, limits)?
    } else {
        let owner = read("owner")?;
        dot::run(
            p,
            dot::Limits {
                first: owner,
                last: owner,
                input: Some(read("input")?),
                product: Some(read("value")?),
                gap: Some(read("gap")?),
                branches: Some(read("branches")?),
                ..Default::default()
            },
        )?
    };
    proposal
        .best
        .ok_or_else(|| "Missing selected reduction".into())
}

fn replay(
    mut ir: String,
    records: &[Value],
    path: &[Value],
    mut observe: impl FnMut(&str, usize, &str),
) -> Result<String, String> {
    for step in path {
        let name = step["case"].as_str().ok_or("missing case name")?;
        let record = records
            .iter()
            .find(|entry| entry["case"] == name)
            .ok_or_else(|| format!("missing seed case {name}"))?;
        let p = Program::parse(&ir)?;
        if record["parent"] != sha256(&ir) || record["before"] != p.verify()? {
            return Err(format!("wrong parent for {name}"));
        }
        let q = if let Some(edits) = step["edits"].as_array() {
            crate::physical::replay(p, edits)?
        } else if let Some(moves) = step["moves"].as_array() {
            moves.iter().try_fold(p, |q, m| reduction(&q, m))?
        } else {
            let args = record["args"].as_array().ok_or("missing arguments")?;
            let limits = Limits {
                lag: option(args, "--lag")?,
                levels: option(args, "--levels")?,
                keep: option(args, "--keep")?,
                beam: option(args, "--beam")?,
                budget: option(args, "--budget")?,
                seed: 0,
            };
            let pool = args.iter().any(|a| a == "--pool");
            let edits = step["plans"].as_array().ok_or("missing interval plans")?;
            let windows = edits
                .iter()
                .map(|w| plan(w, pool))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("{name} has an invalid interval {e}"))?;
            let (candidate, report) = pack::search(&p, windows.into_iter(), limits)
                .map_err(|e| format!("{name} failed during scheduling. {e}"))?;
            let q = candidate.ok_or_else(|| format!("failed to reproduce {name}"))?;
            if report["selected"] != edits.len() {
                return Err(format!("Missing intervals for {name}"));
            }
            q
        };
        ir = q.emit()?;
        let cost = q.verify()?;
        let sha = sha256(&ir);
        if record["sha"] != sha || record["best"] != cost {
            return Err(format!(
                "{name} gave an unexpected score or schedule {cost} {sha}"
            ));
        }
        observe(name, cost, &sha);
    }
    Ok(ir)
}

#[test]
fn selected_plans_rebuild_the_complete_seed_path() {
    let mut steps = 0;
    let mut cost = 62_036;
    let ir = rebuild_seed(|_, score, _| {
        assert!(score < cost);
        cost = score;
        steps += 1;
    })
    .unwrap();
    assert_eq!((steps, cost), (15, 61_991));
    assert_eq!(Program::parse(&ir).unwrap().verify().unwrap(), cost);
    assert!(sha256(&ir).starts_with("8bb39c74fe11429c"));
}

#[test]
fn the_extended_path_reaches_61928_from_the_bundled_seed() {
    let mut steps = 0;
    let mut cost = 62_036;
    let ir = rebuild_physical(|_, score, _| {
        assert!(score < cost);
        cost = score;
        steps += 1;
    })
    .unwrap();
    assert_eq!((steps, cost), (30, 61_928));
    let p = Program::parse(&ir).unwrap();
    assert_eq!(p.verify().unwrap(), cost);
    p.addresses().unwrap();
    assert_eq!(
        sha256(&ir),
        "81b527171a64492e7b50fcb837c16e684838bfbecc5d5ef542d678db2773fe4e"
    );
}
