//! Reconstruct the short-lived winning schedules, isolate one edit and
//! report its changes without attributing the entire walk to the edit.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;
use sutro16::{home, sha256, Archive, Code, Program};
use sutro_fragment::{apply, reserve, solve, timing, walk, Config, Trace, VARIED};
use sutro_lab::turns;
const CASES: [(&str, u64, usize, bool, &str); 3] = [
    (
        "30319ac63e4e65be",
        13460686,
        16,
        true,
        "ec6f72ad823295debe09444e48e033842663665f1981d308e38d8b7284f79503",
    ),
    (
        "06170491731faa31",
        26628577,
        14,
        false,
        "bc485682a33c2b7cad74d2716feb1e1541b2078ea396f377ab7fb0ffb74f08dd",
    ),
    (
        "f24e02ade4f39ee0",
        9271161,
        14,
        true,
        "6d188927ec7ffde7e70b7143c9b0a593ea3356b50d160c352ce00a5f5a7cb636",
    ),
];
fn describe(t: u32) -> String {
    if t & (1 << 31) != 0 {
        let r = (t as usize) & 511;
        format!(
            "{}[{},{}]",
            if r < 256 { "A" } else { "B" },
            (r / 16) % 16,
            r % 16
        )
    } else {
        format!("C[{},{}]/{:04x}", t >> 20, (t >> 16) & 15, t & 65535)
    }
}
fn trace(p: &Program, start: usize, end: usize) -> Result<Vec<Value>, String> {
    let tags = p.tags()?;
    Ok(p.ops
        .iter()
        .enumerate()
        .take(end)
        .skip(start)
        .map(|(i, op)| {
            let term = if op.code == Code::Copy {
                "copy"
            } else if op.code == Code::Add {
                "add"
            } else {
                "mul"
            };
            let get = |v: usize| json!([describe(tags[v]), p.tiers[v]]);
            json!([
                term,
                get(i + 512),
                get(op.a),
                if op.code == Code::Copy {
                    Value::Null
                } else {
                    get(op.b)
                }
            ])
        })
        .collect())
}
struct Audit {
    db: Archive,
    records: BTreeMap<String, Value>,
    submit: bool,
}
impl Audit {
    fn record(&mut self, p: &Program) -> Result<String, String> {
        let ir = p.emit()?;
        let key = sha256(&ir);
        let score = p.verify()?;
        if !self.records.contains_key(&key) {
            let mut proof = self.db.official(&ir)?;
            if proof["sha256"] != key || proof["score"] != score {
                return Err("official mismatch".into());
            }
            proof.as_object_mut().unwrap().remove("sha256");
            self.records.insert(key.clone(), proof);
        }
        Ok(key)
    }
    fn replay(&mut self, case: (&str, u64, usize, bool, &str)) -> Result<Value, String> {
        let clock = Instant::now();
        let (prefix, seed, steps, plain, target) = case;
        let parent = self.db.identify(prefix)?;
        let p = Program::parse(&self.db.fetch(&parent)?)?;
        if self.record(&p)? != parent {
            return Err("non-canonical parent".into());
        }
        let mut c = turns::settings(seed, steps);
        let arm = if plain {
            c.mask &= !(walk::MARGINAL | walk::SHORTLIST);
            "turns_plain"
        } else {
            "turns"
        };
        let s = walk::study::inspect(&p, c, 0)?;
        let (q, v) = turns::Trajectory::new(&p, &s)?.run(c, arm)?;
        let end = self.record(&s.program)?;
        let child = self.record(&q)?;
        if child != target || q.score() + 1 != s.program.score() || s.program.score() != p.score() {
            return Err(format!("changed trial {seed} -> {child}"));
        }
        let win = &v["hit"];
        let item = |k: &str| win[k].as_u64().unwrap() as usize;
        let number = item("pass");
        let (n, before, edited, priced) = s
            .snapshots()
            .find(|f| f.0 == number)
            .ok_or("missing frame")?;
        let prec = match win["phase"].as_str() {
            Some("edited") => edited,
            Some("priced") => priced,
            _ => return Err("unexpected phase".into()),
        };
        let panel = [
            self.record(before)?,
            self.record(edited)?,
            self.record(priced)?,
        ];
        let precursor = self.record(prec)?;
        if win["precursor"] != precursor {
            return Err("lost precursor".into());
        }
        let mode = VARIED
            | reserve::JOINT_BOUND
            | timing::BOUNDARY_COPIES
            | timing::POOL_OUTPUTS
            | timing::sum_relays(1);
        let a = item("start");
        let b = a + item("width");
        let probe = item("probe") as u64;
        let t = Trace::new(prec)?
            .with_delay(c.delay)
            .with_forks(true)
            .with_late_exports(true)
            .with_alias_slots(6);
        let f = t.extract_with(a, b, mode).ok_or("missing window")?;
        let cfg = Config {
            seed: probe,
            mode,
            extra: -1,
            span: 0,
            width: 271,
            jitter: 19,
            pressure: 90,
            ..c.cfg
        };
        let (patch, stats) = solve(&f, cfg)?;
        let e = patch.ok_or("could not recover window")?;
        let out = apply(prec, vec![&e])?;
        if self.record(&out)? != target
            || f.lo != e.lo
            || f.hi != e.hi
            || win["limited"] != stats.limited
            || e.gain != 1
        {
            return Err("isolated patch diverged".into());
        }
        let finish = out.ops.len() - (prec.ops.len() - f.hi);
        if self.submit {
            let r = self.db.submit(
                &prec.emit()?,
                &parent,
                "rust_turns_isolate",
                &format!(
                    "Recover step {n}, {} before further repairs. Seed {seed}.",
                    win["phase"].as_str().unwrap()
                ),
                clock.elapsed().as_secs_f64(),
            )?;
            if r.sha != precursor {
                return Err("archive mismatch".into());
            }
            eprintln!("Verified {} at {} from {}", r.sha, r.score, seed);
        }
        Ok(
            json!({"parent":parent,"seed":seed,"steps":steps,"arm":arm,"pass":n,"states":panel,
            "baseline":end,"child":child,"precursor":precursor,"recheck":v,"start":f.lo,
            "before":trace(prec,f.lo,f.hi)?,"after":trace(&out,f.lo,finish)?}),
        )
    }
}
fn main() -> Result<(), String> {
    let command = std::env::args().nth(1).unwrap_or_default();
    if !matches!(command.as_str(), "" | "--submit" | "--check") {
        return Err("after-edit [--submit | --check]".into());
    }
    let mut audit = Audit {
        db: Archive::open()?,
        records: BTreeMap::new(),
        submit: command == "--submit",
    };
    let rows = CASES
        .into_iter()
        .map(|case| audit.replay(case))
        .collect::<Result<Vec<_>, _>>()?;
    let result = json!({"trials":rows,"programs":audit.records});
    if command == "--check" {
        let expected: Value = serde_json::from_slice(
            &std::fs::read(home().join("lab/after-edit.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if result != expected {
            return Err("after-edit replay changed".into());
        }
        println!(
            "{} early improvements and {} exact programs verified.",
            rows.len(),
            audit.records.len()
        )
    } else {
        println!("{result}")
    }
    Ok(())
}
