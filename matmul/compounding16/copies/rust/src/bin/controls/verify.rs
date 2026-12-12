//! Offline verification of score and hash claims from frozen Sutro IR bodies.
use super::{read, EXAMPLES, POLICY, SEEDS};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use sutro16::{sha256, Program};
use sutro_copy_moves::{sweep, Config};

const SELECTED: [&str; 3] = ["490451358445a124", "ac5d46ff72c97ccf", "548283085d62e89d"];

pub fn colors(path: &Path, fixtures: &Path) -> Result<(), String> {
    let doc = read(path)?;
    let rows = doc.as_array().ok_or("missing color controls")?;
    let mut seen = std::collections::BTreeSet::new();
    let mut totals: BTreeMap<_, [usize; 3]> = BTreeMap::new();
    for row in rows {
        let parent = row["parent"].as_str().ok_or("missing parent")?;
        let body = super::fetch(&mut None, fixtures, parent)?;
        let p = Program::parse(&body)?;
        let before = p.verify()?;
        assert_eq!(row["before"], before);
        let kind = row["kind"].as_str().ok_or("missing kind")?;
        let resolver = row["resolver"].as_str().ok_or("missing resolver")?;
        let seed = row["seed"].as_u64().ok_or("missing seed")?;
        assert!(matches!(seed, 5711 | 8123 | 9337));
        assert!(matches!(before, 62036 | 61703 | 61685));
        assert!(matches!(
            (kind, resolver),
            ("band", "color" | "cbs") | ("short", "color")
        ));
        assert!(seen.insert((before, seed, kind, resolver)));
        let cfg = Config {
            seed,
            resolver: resolver.into(),
            kind: kind.into(),
            direction: "end".into(),
            blockers: 4,
            width: 7,
            count: 1360,
            neutral: 0.98,
            limit: 14,
            mode: 2,
            ..Default::default()
        };
        let (q, s) = sweep(p, &cfg);
        let score = q.verify()?;
        assert_eq!(row["score"], score);
        assert_eq!(row["sha"], sha256(&q.emit()?));
        assert_eq!(row["moves"], s.events.len());
        assert_eq!(row["tested"], s.tested);
        assert_eq!(row["placements"], s.placements);
        assert_eq!(row["solves"], s.solves);
        assert_eq!(row["capped"], s.capped);
        let group = totals.entry((kind, resolver)).or_default();
        group[0] += s.tested;
        group[1] += s.events.len();
        group[2] += before - score;
    }
    assert_eq!(seen.len(), 27);
    for ((kind, resolver), [tested, moved, saved]) in totals {
        println!("{kind} {resolver} tested {tested}, moved {moved}, saved {saved}.");
    }
    Ok(())
}

fn add(items: &mut BTreeMap<String, Option<usize>>, key: &str, score: Option<usize>) {
    let id = key[..16].to_owned();
    if let Some(old) = items.insert(id, score) {
        if let (Some(a), Some(b)) = (old, score) {
            assert_eq!(a, b)
        }
    }
}

pub fn verify(path: &Path, cases: &[Value], archive: &Path, out: &Path) -> Result<(), String> {
    let doc = read(path)?;
    assert_eq!(doc["seeds"], json!(SEEDS));
    assert_eq!(doc["examples"], json!(EXAMPLES));
    assert_eq!(doc["policy"], POLICY);
    assert_eq!(doc["width"], 35);
    assert_eq!(doc["budget"], 84000);
    assert_eq!(doc["limit"], 105);
    let mut keys = BTreeMap::new();
    for (key, _) in EXAMPLES {
        add(&mut keys, key, None)
    }
    for (key, score) in SELECTED.into_iter().zip([61686, 61686, 61685]) {
        add(&mut keys, key, Some(score))
    }
    let rows = doc["trials"].as_array().ok_or("missing paired panel")?;
    assert_eq!(rows.len(), cases.len() * SEEDS.len());
    let mut wins = [0usize; 3];
    let mut block = [0usize; 3];
    let mut delta = 0i64;
    let mut digests = HashMap::new();
    for (i, row) in rows.iter().enumerate() {
        let case = &cases[i / SEEDS.len()];
        assert_eq!(row["index"], i);
        assert_eq!(row["seed"], SEEDS[i % SEEDS.len()]);
        assert_eq!(row["parent"], case["parent"]);
        assert_eq!(row["score"], case["cost"]);
        assert_eq!(row["match"]["tested"], row["uniform"]["tested"]);
        assert!(row["overlap"].as_u64().unwrap() <= row["match"]["tested"].as_u64().unwrap());
        let shifted = row["shifted"].as_u64().unwrap() as usize;
        assert!(shifted <= row["score"].as_u64().unwrap() as usize);
        let mut bind = |key: &Value, score: usize| {
            let name = key.as_str().unwrap();
            assert_eq!(name.len(), 64);
            add(&mut keys, name, Some(score));
            digests.insert(name[..16].to_string(), name.to_string());
        };
        bind(&row["parent"], case["cost"].as_u64().unwrap() as usize);
        bind(&row["sha"], shifted);
        for name in ["uniform", "match"] {
            let item = &row[name];
            let score = item["score"].as_u64().unwrap() as usize;
            let saved = item["saved"].as_u64().unwrap() as usize;
            assert_eq!(shifted, score + saved);
            assert!(item["tested"].as_u64().unwrap() <= 105);
            for win in item["winners"].as_array().unwrap() {
                assert_eq!(win[1].as_u64().unwrap() - win[0].as_u64().unwrap(), 35);
            }
            assert_eq!(
                item["winners"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|w| w[2].as_u64().unwrap() as usize)
                    .sum::<usize>(),
                saved
            );
            if saved > 0 {
                bind(&item["sha"], score)
            }
        }
        let d = row["match"]["saved"].as_i64().unwrap() - row["uniform"]["saved"].as_i64().unwrap();
        wins[(1 + d.signum()) as usize] += 1;
        delta += d;
        if (i + 1) % SEEDS.len() == 0 {
            block[(1 + delta.signum()) as usize] += 1;
            delta = 0;
        }
    }
    let summary = &doc["summary"];
    assert_eq!(
        summary["overlap"],
        rows.iter()
            .map(|r| r["overlap"].as_u64().unwrap())
            .sum::<u64>()
    );
    for (key, a) in [("trials", wins), ("parents", block)] {
        assert_eq!(
            summary[key],
            json!({"uniform_better":a[0],"equal":a[1],"match_better":a[2]})
        );
    }
    for key in ["uniform", "match"] {
        for field in ["tested", "saved", "nodes", "truncated"] {
            let total = rows
                .iter()
                .map(|r| r[key][field].as_u64().unwrap())
                .sum::<u64>();
            assert_eq!(summary[key][field], total);
        }
        assert_eq!(
            summary[key]["hits"],
            rows.iter()
                .filter(|r| r[key]["saved"].as_u64().unwrap() > 0)
                .count()
        );
    }
    let expected = keys.len();
    let mut child = Command::new("xz")
        .args(["-dc", "--"])
        .arg(archive)
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut data = BufReader::new(child.stdout.take().unwrap());
    let mut header = String::new();
    loop {
        header.clear();
        if data.read_line(&mut header).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let (key, length) = header.trim().split_once(' ').ok_or("bad archive header")?;
        let n = length
            .parse::<usize>()
            .map_err(|_| "invalid program length")?;
        if n > 1_000_000 || key.len() != 64 {
            return Err("invalid IR record".into());
        }
        let mut bytes = vec![0u8; n];
        data.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let short = &key[..16];
        if let Some(score) = keys.remove(short) {
            let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
            assert_eq!(sha256(text), key);
            if let Some(full) = digests.get(short) {
                assert_eq!(full, key)
            }
            let actual = Program::parse(text)?.verify()?;
            if let Some(expected) = score {
                assert_eq!(actual, expected)
            }
            std::fs::write(out.join(format!("{short}.ir")), bytes).map_err(|e| e.to_string())?;
        }
    }
    if !child.wait().map_err(|e| e.to_string())?.success() {
        return Err("xz decompression failed".into());
    }
    if !keys.is_empty() {
        return Err(format!(
            "archive missing {} inputs including {:?}",
            keys.len(),
            keys.keys().next()
        ));
    }
    println!(
        "Verified {expected} IR bodies and {} pairs across {} parents.",
        rows.len(),
        cases.len()
    );
    Ok(())
}
