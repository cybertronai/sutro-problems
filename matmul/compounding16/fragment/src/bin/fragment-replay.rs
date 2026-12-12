//! Re-run one recorded walk or its full lineage. Every recreated program
//! must have the recorded bytes, native score and independent verdict.
use serde_json::{json, Value};
use sutro16::{sha256, Archive, Program};
use sutro_fragment::{walk, Config};

fn number(v: &Value, k: &str) -> Result<usize, String> {
    v[k].as_u64()
        .map(|n| n as usize)
        .ok_or_else(|| format!("invalid {k}"))
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut seed = None;
    let mut file = None;
    let mut audit = false;
    let mut cohort = false;
    let mut extended = false;
    let mut study = false;
    while let Some(key) = args.next() {
        match key.as_str() {
            "--seed" => {
                seed = Some(
                    args.next()
                        .ok_or("missing seed")?
                        .parse::<usize>()
                        .map_err(|e| e.to_string())?,
                )
            }
            "--file" => file = Some(args.next().ok_or("missing file")?),
            "--audit" => audit = true,
            "--cohort" => cohort = true,
            "--extended" => extended = true,
            "--study" => study = true,
            "--help" | "-h" => {
                println!("fragment-replay [--cohort | --extended [--study]] [--seed N] [--file PARENT.ir] [--audit]");
                return Ok(());
            }
            _ => return Err(format!("unknown option {key}")),
        }
    }
    if cohort && extended {
        return Err("select one replay set".into());
    }
    if study && !extended {
        return Err("select --extended to replay the matched studies".into());
    }
    let studies: Value =
        serde_json::from_str(include_str!("../../study.json")).map_err(|e| e.to_string())?;
    let results: Value = serde_json::from_str(if extended {
        include_str!("../../extended.json")
    } else if cohort {
        include_str!("../../cohort.json")
    } else {
        include_str!("../../records.json")
    })
    .map_err(|e| e.to_string())?;
    let records = results.as_array().ok_or("expected record list")?;
    let mut db = Archive::open()?;
    let mut previous = None;
    let anchor = file
        .map(std::fs::read_to_string)
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut count = 0;
    for row in records {
        let d = &row["config"];
        let id = number(d, "seed")?;
        if seed.is_some_and(|s| s != id) {
            continue;
        }
        let expected = studies.as_array().unwrap().iter().find(|r| r["seed"] == id);
        if study && expected.is_none() {
            continue;
        }
        let parent = row["parent"].as_str().ok_or("missing parent hash")?;
        let source = match previous.take() {
            Some((digest, ir)) if digest == parent => ir,
            _ => {
                if let Some(ir) = anchor.as_ref().filter(|v| sha256(v) == parent) {
                    ir.clone()
                } else if count == 0 && anchor.is_some() {
                    return Err("wrong parent file".into());
                } else {
                    db.fetch(parent)?
                }
            }
        };
        let p = Program::parse(&source)?;
        if sha256(&source) != parent || p.verify()? != number(row, "before")? {
            return Err(format!("unexpected parent of seed {id}"));
        }
        let cfg = Config {
            width: number(d, "beam")?,
            span: d["span"].as_u64().unwrap_or(6) as usize,
            mode: d["mode"].as_u64().unwrap_or(0) as usize,
            pressure: 30,
            seed: id as u64,
            ..Config::default()
        };
        let repeats = if audit {
            row["audit"]["uniform"].as_array().map_or(0, Vec::len)
        } else {
            0
        };
        let opts = walk::Options {
            cfg,
            delay: number(d, "delay")? as u8,
            width: number(d, "width")?,
            mask: number(d, "mask")?,
            targets: number(d, "targets")?,
            focus: d["focus"].as_u64().unwrap_or(7) as usize,
            flow: number(d, "flow")?,
            through: d["through"] == true,
            late: d["late"] == true,
            forks: d["forks"] == true,
            steps: number(d, "steps")?,
            polish: d["polish"].as_u64().unwrap_or(0) as usize,
            rotate: 60,
            audit: repeats,
        };
        let (q, report, isolated) = walk::search_with_isolated(&p, opts)?;
        let mut verified_parts = vec![];
        for (i, part) in isolated.iter().enumerate() {
            let check = db.official(&part.emit()?)?;
            let expected = &report["direct"][i];
            if expected["isolated"] != check["sha256"] || expected["score"] != check["score"] {
                return Err(format!("isolated edit mismatch on seed {id}"));
            }
            verified_parts.push(check);
        }
        let ir = q.emit()?;
        let hash = sha256(&ir);
        let verdict = db.official(&ir)?;
        if row["child"] != hash
            || verdict["sha256"] != hash
            || verdict["score"] != row["score"]
            || report["steps"] != d["steps"]
            || report["score"] != row["score"]
            || (row["verified"].is_object() && verdict != row["verified"])
            || (row["proposals"].is_array() && report["proposals"] != row["proposals"])
            || (row["carried"].is_number() && report["carried"] != row["carried"])
            || ["accepted", "focused", "repairs", "exchanges"]
                .iter()
                .any(|k| report[*k] != row[*k])
            || (repeats > 0 && report["audit"] != row["audit"])
            || (row["savings"].is_object() && report["savings"] != row["savings"])
            || (row["direct"].is_array() && report["direct"] != row["direct"])
        {
            return Err(format!(
                "replay mismatch on seed {id}, got {hash} and {report}"
            ));
        }
        if audit {
            for variant in row["variants"].as_array().into_iter().flatten() {
                let mode = number(variant, "mode")?;
                let (alt, stats) = walk::search(
                    &p,
                    walk::Options {
                        cfg: Config { mode, ..opts.cfg },
                        mask: variant["mask"].as_u64().map_or(opts.mask, |m| m as usize),
                        flow: variant["flow"].as_u64().map_or(opts.flow, |m| m as usize),
                        steps: variant["steps"].as_u64().map_or(opts.steps, |m| m as usize),
                        audit: 0,
                        ..opts
                    },
                )?;
                let alt_verdict = db.official(&alt.emit()?)?;
                if alt_verdict != variant["verified"]
                    || stats["accepted"] != variant["accepted"]
                    || stats["focused"] != variant["focused"]
                    || (variant["carried"].is_number() && stats["carried"] != variant["carried"])
                {
                    return Err(format!("variant mismatch on seed {id}, mode {mode}"));
                }
            }
        }
        if audit && row["without_fork"].is_object() {
            let (alt, _) = walk::search(
                &p,
                walk::Options {
                    forks: false,
                    audit: 0,
                    ..opts
                },
            )?;
            let alt_verdict = db.official(&alt.emit()?)?;
            if row["without_fork"] != alt_verdict {
                return Err(format!("relay comparison mismatch on seed {id}"));
            }
        }
        let mut result = json!({"seed":id,"audit_repeats":repeats,"parent":parent,"verified":verdict,"savings":report["savings"],"direct":report["direct"],"verified_parts":verified_parts});
        if study {
            let measured = walk::study::inspect(&p, walk::Options { audit: 0, ..opts }, 4)?;
            let summary = measured.summary();
            if q != measured.program || Some(&summary) != expected {
                return Err(format!(
                    "matched-control mismatch on seed {id}, got {summary}"
                ));
            }
            for (hash, child) in &measured.controls {
                let check = db.official(&child.emit()?)?;
                if check["sha256"] != *hash || check["score"] != child.score() {
                    return Err(format!("matched-control verdict mismatch on seed {id}"));
                }
            }
            result["study"] = summary;
        }
        println!("{result}");
        count += 1;
        previous = Some((hash, ir))
    }
    if count == 0 {
        return Err("no matching run".into());
    }
    Ok(())
}
