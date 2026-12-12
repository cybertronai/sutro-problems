//! Frozen fixed-schedule duals keep these examples independent of live
//! certificate generation and the current leader.
use crate::{parse, run, Archive, Prices, Program};
use flate2::read::GzDecoder;
use serde_json::{json, Value};
use std::io::Read;
use sutro16::{sha256, work};

pub fn load(p: &Program, key: &str, file: Option<&str>) -> Result<Prices, String> {
    let frozen: Option<(&[u8], &str)> = match &key[..8] {
        "57f02c9c" => Some((
            include_bytes!("../fixtures/57f02c9c.json.gz"),
            "2d22b5024488eefa794b6a260341549f4178e96fc45be52a3370cf8283030f2a",
        )),
        "43cb9b9b" => Some((
            include_bytes!("../fixtures/43cb9b9b.json.gz"),
            "234dc9ecfa8713806512dafa765378ad190f8d4d6525b5e67c1c9f78ff83b253",
        )),
        "252f1c23" => Some((
            include_bytes!("../fixtures/252f1c23.json.gz"),
            "c79841a49625480e6cb496ad3dbdfef4172b239bd5eec37cdc28c9d58be416a6",
        )),
        "6397a401" => Some((
            include_bytes!("../fixtures/6397a401.json.gz"),
            "f756c36017b9ce62c5a6398c19c4a85e0091ade85043f05a69771b8d98cf8318",
        )),
        _ => None,
    };
    let body = if let (None, Some((bytes, expected))) = (file, frozen) {
        let mut out = String::new();
        GzDecoder::new(bytes)
            .read_to_string(&mut out)
            .map_err(|e| e.to_string())?;
        if sha256(&out) != expected {
            return Err("frozen price hash mismatch".into());
        }
        out
    } else {
        let path = file.map(std::path::PathBuf::from).unwrap_or_else(|| {
            work()
                .join("certs")
                .join(format!("{}.certificate.json", &key[..16]))
        });
        std::fs::read_to_string(&path).map_err(|e| format!("{} {e}", path.display()))?
    };
    let r = Prices::parse(p, key, &body)?;
    r.check(p)?;
    Ok(r)
}

pub fn replay(db: &mut Archive) -> Result<(), String> {
    let rows: Vec<Value> =
        serde_json::from_str(include_str!("../receipts.json")).map_err(|e| e.to_string())?;
    for (n, row) in rows.iter().enumerate() {
        let key = row["parent"].as_str().ok_or("missing replay parent")?;
        let args = row["args"].as_str().ok_or("missing replay arguments")?;
        let c = parse(
            ["--parent", key]
                .into_iter()
                .chain(args.split_whitespace())
                .map(str::to_string),
        )?;
        if c.submit || c.keep || c.walk == 0 && c.probes.len() != 1 || c.rounds != 1 {
            return Err("unsafe replay".into());
        }
        let p = Program::parse(&db.fetch(key)?)?;
        let r = load(&p, key, None)?;
        let result = if c.walk > 0 {
            crate::walk::run(&c, db, &p, &r, c.seed)?
        } else {
            run(&c, db, &p, &r, &c.probes[0])?
        };
        if result["score"] != row["score"]
            || result["sha"] != row["sha"]
            || result["stats"]["flips"] != row["flips"]
            || !row["rebound"].is_null() && result["stats"]["rebound"] != row["rebound"]
        {
            return Err(format!("replay {} mismatch {result}", n + 1));
        }
        println!(
            "{}",
            json!({"replay":n+1,"score":result["score"],"sha":result["sha"]})
        );
    }
    Ok(())
}
