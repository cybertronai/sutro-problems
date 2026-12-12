//! Select parents from a frozen cost level. A window is a sequence
//! of four consecutive mathematical products, independent of tier, address,
//! input orientation, and intervening copies or reductions.
//!
//! The inverted index permits exact greedy set coverage. Each incidence is
//! visited once when its window is first covered. The first archived
//! program at the score anchors every panel. The seed affects the uniform
//! sample only. In greedy ties take the most recently accepted program.
use rusqlite::{params, Connection, OpenFlags};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use sutro16::{sha256, work, Archive, Code, Program};
use sutro_copy_search::Mt;

const WIDTH: usize = 4;
const LEN: usize = 4096;
const COUNT: usize = LEN + 1 - WIDTH;
struct Item {
    sha: String,
    copies: usize,
    words: Box<[u32]>,
    tiers: Box<[u32]>,
}
#[derive(Default)]
struct Index {
    words: HashMap<u64, u32>,
    contains: Vec<Vec<u16>>,
    rows: Vec<Item>,
}
impl Index {
    fn push(&mut self, sha: String, p: &Program, score: usize) -> Result<(), String> {
        let id = u16::try_from(self.rows.len()).map_err(|_| "Too many candidates")?;
        let tags = p.tags()?;
        if p.score() != score {
            return Err("Wrong score".into());
        }
        let mut words = Vec::with_capacity(COUNT);
        let mut tiers = Vec::with_capacity(LEN);
        let mut word = 0u64;
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Mul {
                continue;
            }
            let r = tags[i + 512];
            let term = (r >> 16) * 16 + r.trailing_zeros();
            if term >= 4096 {
                return Err("Invalid product number".into());
            }
            let (a, b) = if tags[op.a] < tags[op.b] {
                (op.a, op.b)
            } else {
                (op.b, op.a)
            };
            let (x, y) = (p.tiers[a], p.tiers[b]);
            if x >= 256 || y >= 256 {
                return Err("Unsupported tier".into());
            }
            tiers.push((term << 16) | ((x as u32) << 8) | y as u32);
            word = ((word << 12) | (term as u64)) & ((1u64 << (12 * WIDTH)) - 1);
            if tiers.len() >= WIDTH {
                let next = self.contains.len() as u32;
                let key = *self.words.entry(word).or_insert(next);
                if key == next {
                    self.contains.push(vec![]);
                }
                let list = &mut self.contains[key as usize];
                if list.last() == Some(&id) {
                    return Err("Duplicate product window".into());
                }
                list.push(id);
                words.push(key);
            }
        }
        if words.len() != COUNT || tiers.len() != LEN {
            return Err("Different product count".into());
        }
        self.rows.push(Item {
            sha,
            copies: p.ops.len() - 7936,
            words: words.into_boxed_slice(),
            tiers: tiers.into_boxed_slice(),
        });
        Ok(())
    }
    fn greedy(&self, n: usize) -> Vec<usize> {
        let mut covered = vec![false; self.contains.len()];
        let mut free = vec![COUNT as i32; self.rows.len()];
        let mut chosen = Vec::new();
        let mut i = 0;
        for _ in 0..n {
            chosen.push(i);
            let mut used = 0;
            for &k in self.rows[i].words.iter() {
                let key = k as usize;
                if !std::mem::replace(&mut covered[key], true) {
                    used += 1;
                    for &other in &self.contains[key] {
                        free[other as usize] -= 1;
                    }
                }
            }
            debug_assert_eq!(free[i], 0);
            debug_assert!(used <= COUNT);
            free[i] = -1;
            i = free.iter().enumerate().max_by_key(|(_, x)| **x).unwrap().0;
        }
        chosen
    }
    fn panel(&self, name: &str, picks: &[usize]) -> Value {
        let mut orders = HashSet::new();
        let mut patterns = HashSet::new();
        let mut charges = HashSet::new();
        let mut rows = Vec::new();
        for &i in picks {
            let row = &self.rows[i];
            orders.insert(&row.words);
            let a = patterns.len();
            let b = charges.len();
            patterns.extend(row.words.iter().copied());
            charges.extend(row.tiers.iter().copied());
            rows.push(json!({"sha":row.sha,"copies":row.copies,"new_windows":patterns.len()-a,"new_tiers":charges.len()-b}));
        }
        json!({"method":name,"orders":orders.len(),"windows":patterns.len(),"tiers":charges.len(),"parents":rows})
    }
    fn select(&self, n: usize, seed: u64) -> Result<Vec<Value>, String> {
        let count = self.rows.len();
        if count < n || n < 2 {
            return Err("Not enough parents".into());
        }
        let recent = std::iter::once(0)
            .chain((1..count).rev().take(n - 1))
            .collect::<Vec<_>>();
        let mut rng = Mt::python(seed);
        let mut random = (0..count).collect::<Vec<_>>();
        for i in 1..n {
            let j = i + rng.below(count - i);
            random.swap(i, j);
        }
        let mut short = (0..count).collect::<Vec<_>>();
        short[1..].sort_unstable_by_key(|&i| (self.rows[i].copies, i));
        let greedy = self.greedy(n);
        Ok(vec![
            self.panel("recent", &recent),
            self.panel("random", &random[..n]),
            self.panel("short", &short[..n]),
            self.panel("coverage", &greedy),
        ])
    }
}
fn pool(score: usize, end: usize) -> Result<Vec<String>, String> {
    let db = Connection::open_with_flags(
        work().join("archive.sqlite3"),
        OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .map_err(|e| e.to_string())?;
    db.busy_timeout(std::time::Duration::from_secs(30))
        .map_err(|e| e.to_string())?;
    let mut statement = db
        .prepare("SELECT sha FROM programs WHERE score=?1 AND seq<=?2 ORDER BY seq LIMIT 65537")
        .map_err(|e| e.to_string())?;
    let list = statement
        .query_map(params![score, end], |r| r.get(0))
        .map_err(|e| e.to_string())?
        .collect::<Result<Vec<String>, _>>()
        .map_err(|e| e.to_string())?;
    if list.len() > 65536 {
        return Err("Requested pool exceeds 65,536 programs".into());
    }
    Ok(list)
}
fn number(s: &str) -> Result<usize, String> {
    s.parse().map_err(|_| format!("Invalid integer {s}"))
}

fn build(score: usize, end: usize, n: usize, seed: u64) -> Result<Value, String> {
    let keys = pool(score, end)?;
    let population = sha256(&keys.join("\n"));
    let mut db = Archive::read_only()?;
    let mut index = Index::default();
    for (i, k) in keys.into_iter().enumerate() {
        let p = Program::parse(&db.fetch(&k)?)?;
        index.push(k, &p, score)?;
        if (i + 1) % 1000 == 0 {
            eprintln!("Read {} programs at {score}", i + 1);
        }
    }
    let panels = index.select(n, seed)?;
    let orders = index
        .rows
        .iter()
        .map(|r| &r.words)
        .collect::<HashSet<_>>()
        .len();
    Ok(
        json!({"score":score,"through":end,"digest":population,"programs":index.rows.len(),"orders":orders,
        "distinct_windows":index.words.len(),"width":WIDTH,"size":n,"seed":seed,"panels":panels}),
    )
}

// The portable snapshot contains the panels. The complete live archive
// also supports checking the global greedy choices and the population hash.
fn verify(file: &Path, full: bool) -> Result<(), String> {
    let row: Value = serde_json::from_slice(&std::fs::read(file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let int = |key: &str| {
        row[key]
            .as_u64()
            .map(|x| x as usize)
            .ok_or_else(|| format!("Invalid {key}"))
    };
    let score = int("score")?;
    let n = int("size")?;
    if full {
        if row != build(score, int("through")?, n, int("seed")? as u64)? {
            return Err("Different full selection".into());
        }
        return Ok(());
    }
    if int("width")? != WIDTH
        || int("orders")? > int("programs")?
        || n > int("programs")?
        || n < 2
        || row["panels"].as_array().is_none_or(|a| a.len() != 4)
    {
        return Err("Invalid panel structure".into());
    }
    let mut db = Archive::read_only()?;
    for (j, m) in ["recent", "random", "short", "coverage"]
        .into_iter()
        .enumerate()
    {
        let panel = &row["panels"][j];
        let mut index = Index::default();
        let mut seen = HashSet::new();
        for r in panel["parents"].as_array().ok_or("Missing parents")? {
            let k = r["sha"].as_str().ok_or("Missing digest")?;
            if !seen.insert(k) || k.len() != 64 {
                return Err("Duplicate or incomplete key".into());
            }
            let p = Program::parse(&db.fetch(k)?)?;
            index.push(k.to_string(), &p, score)?;
        }
        if index.rows.len() != n
            || panel["parents"][0] != row["panels"][0]["parents"][0]
            || index.panel(m, &(0..n).collect::<Vec<_>>()) != *panel
        {
            return Err(format!("Invalid {m} panel"));
        }
    }
    Ok(())
}

// Apply the same four seeds at each score. A shared parent/seed has
// exactly one outcome even when several selection policies use it.
// Report the outcome under every policy that requested it.
const TRIAL_SEEDS: [u64; 4] = [717217147, 502216549, 810347093, 121090439];
fn expand(source: &Path, reference: Option<&Path>) -> Result<(), String> {
    use std::{collections::BTreeMap, io::Write, time::Instant};
    verify(source, false)?;
    let row: Value = serde_json::from_slice(&std::fs::read(source).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let score = row["score"].as_u64().ok_or("Missing cost")? as usize;
    let lane = format!("rust_parents_{score}");
    let mut keys = BTreeMap::<String, Vec<usize>>::new();
    for (j, panel) in row["panels"].as_array().unwrap().iter().enumerate() {
        for item in panel["parents"].as_array().unwrap() {
            keys.entry(item["sha"].as_str().unwrap().into())
                .or_default()
                .push(j);
        }
    }
    let submitting = reference.is_none();
    let mut db = if submitting {
        Archive::open()?
    } else {
        Archive::read_only()?
    };
    let compare = if let Some(file) = reference {
        std::fs::read_to_string(file).map_err(|e| e.to_string())?
    } else {
        String::new()
    };
    let mut lines = compare.lines();
    let total = keys.len() * TRIAL_SEEDS.len();
    let mut count = 0;
    let mut winners = [0; 4];
    for seed in TRIAL_SEEDS {
        for (k, groups) in &keys {
            if submitting && count % 10 == 0 {
                db.brief(&lane,"active",&format!("Comparing four parent selection rules at {score}. {count} of {total} runs checked."),Some(k))?;
            }
            let p = Program::parse(&db.fetch(k)?)?;
            let start = Instant::now();
            let out = sutro_lab::arm::propose("turns_plain", &p, seed, 0, 320)?;
            let child = out.child.verify()?;
            if child > score {
                return Err("Unrecovered cost".into());
            }
            let body = out.child.emit()?;
            let digest = sha256(&body);
            let seconds = start.elapsed().as_secs_f64();
            let mut item = json!({"score":score,"seed":seed,"parent":k,"panels":groups,"sha":digest,"end":child,
                "arm":"turns_plain","moves":320,"steps":out.stats["steps"]});
            if submitting {
                let note = format!(
                    "Run turns_plain for 16 steps from a score-{score} panel. Seed {seed}."
                );
                let r = db.submit(&body, k, &lane, &note, seconds)?;
                if r.sha != digest || r.score != child {
                    return Err("Panel receipt mismatch".into());
                }
                item["seq"] = json!(r.seq);
                println!("{item}");
                std::io::stdout().flush().map_err(|e| e.to_string())?;
            } else {
                let mut expected: Value =
                    serde_json::from_str(lines.next().ok_or("Missing panel result")?)
                        .map_err(|e| e.to_string())?;
                if !expected["seq"].is_u64() {
                    return Err("Missing receipt".into());
                }
                expected.as_object_mut().unwrap().remove("seq");
                if expected != item || db.official(&body)?["score"] != child {
                    return Err(format!("Different replay for {k} seed {seed}"));
                }
            }
            if child < score {
                for &group in groups {
                    winners[group] += 1;
                }
            }
            count += 1;
        }
    }
    if lines.next().is_some() {
        return Err("Extra panel result".into());
    }
    if submitting {
        db.brief(
            &lane,
            "complete",
            &format!("Compared four parent selection rules in {count} distinct runs."),
            None,
        )?;
    }
    eprintln!("Verified {count} runs at {score}. Wins {winners:?}");
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [mode, filename, reference] = args.as_slice() {
        if mode == "--replay" {
            return expand(Path::new(filename), Some(Path::new(reference)));
        }
    }
    if let [mode, filename] = args.as_slice() {
        if mode == "--submit" {
            return expand(Path::new(filename), None);
        }
        if matches!(mode.as_str(), "--check" | "--full") {
            verify(Path::new(filename), mode == "--full")?;
            eprintln!("Verified {filename}");
            return Ok(());
        }
    }
    let [score, end, size, seed] = args.as_slice() else {
        return Err(
            "Use diversity SCORE THROUGH SIZE SEED or diversity --check FILE or --full FILE".into(),
        );
    };
    println!(
        "{}",
        build(
            number(score)?,
            number(end)?,
            number(size)?,
            number(seed)? as u64
        )?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_marginals() {
        let ir = include_str!("../../../seeds/best_62036.ir");
        let p = Program::parse(ir).unwrap();
        let mut d = Index::default();
        for i in 0..4 {
            d.push(format!("{i}"), &p, 62036).unwrap();
        }
        assert_eq!(d.words.len(), COUNT);
        let picks = d.greedy(4);
        assert_eq!(picks, [0, 3, 2, 1]);
        let result = d.panel("example", &picks);
        assert_eq!(result["orders"], 1);
        assert_eq!(result["tiers"], LEN);
        assert_eq!(result["windows"], COUNT);
        assert_eq!(result["parents"][1]["new_windows"], 0);
        assert!(d.select(5, 1234).is_err());
    }
}
