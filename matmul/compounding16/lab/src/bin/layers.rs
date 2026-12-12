//! Replay a post-repair discovery on exactly the same program, on each
//! previous step, and on the subsequent unmodified walk. Search limits
//! describe tested beam searches, not lower bounds on attainable costs.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use sutro16::{home, sha256, Archive, Code, Program};
use sutro_fragment::{apply, solve, walk, Config, Trace};

const PARENT: &str = "88117159808d18e7b67e9a398d129524533fe3b697206446aea0d01dc8ad6dc5";
const HIT: &str = "ef617f63041784c7e2b57bb40016329ffcf37175a2359830ad83d350073a0c66";
const SEED: u64 = 2806774;
const PROBE: u64 = 526259025;
const BEFORE: &str = "b8fe3238ab63a0cff76f69a6b771f6241dec29c052c6fffb43c7177fc9947153";
const FINAL: &str = "24c4364b2420059bd7a20715c6a7dc0a4751e05c3153c2797983c96edd929f44";

fn bill(p: &Program) -> [usize; 4] {
    let mut res = [0; 4];
    for o in &p.ops {
        let k = match o.code {
            Code::Copy => 0,
            Code::Mul => 1,
            Code::Add => 2,
        };
        res[k] += p.tiers[o.a] + if k == 0 { 0 } else { p.tiers[o.b] };
    }
    res[3] = p.outputs.iter().map(|&v| p.tiers[v]).sum();
    res
}
struct Audit {
    db: Archive,
    checked: BTreeMap<String, usize>,
}
impl Audit {
    fn record(&mut self, p: &Program) -> Result<String, String> {
        let ir = p.emit()?;
        let key = sha256(&ir);
        let score = p.verify()?;
        if score != bill(p).iter().sum::<usize>() {
            return Err("billing mismatch".into());
        }
        if let Some(&v) = self.checked.get(&key) {
            if v != score {
                return Err("repeated program mismatch".into());
            }
        } else {
            let refval = self.db.official(&ir)?;
            if refval["sha256"] != key || refval["score"] != score {
                return Err("official mismatch".into());
            }
            self.checked.insert(key.clone(), score);
        }
        Ok(key)
    }
    fn explore(
        &mut self,
        p: &Program,
        c: walk::Options,
        pass: usize,
        phase: &str,
        beam: usize,
        max_width: usize,
    ) -> Result<Value, String> {
        let hash = self.record(p)?;
        let t = Trace::new(p)?
            .with_delay(c.delay)
            .with_forks(true)
            .with_late_exports(true);
        let settings = Config {
            extra: -1,
            span: 0,
            width: beam,
            pressure: 90,
            jitter: 19,
            seed: PROBE,
            ..c.cfg
        };
        let mut widths = vec![];
        for width in 5..=max_width {
            let mut tested = 0;
            let mut limited = 0;
            let mut gains = vec![];
            let mut expanded = 0;
            for lo in 3910 - width..3921 {
                let Some(f) = t.extract_with(lo, lo + width, c.cfg.mode) else {
                    continue;
                };
                let (edit, stats) = solve(&f, settings)?;
                tested += 1;
                limited += usize::from(stats.limited > 0);
                expanded += stats.expanded;
                if let Some(hit) = edit {
                    let q = apply(p, vec![&hit])?;
                    if hit.gain < 1 || p.score() != q.score() + hit.gain as usize {
                        return Err("wrong saving".into());
                    }
                    let child = self.record(&q)?;
                    if pass == 11
                        && phase == "after"
                        && lo == 3909
                        && width == 12
                        && beam == 220
                        && (child != HIT || f.lo != 10016 || f.hi != 10041)
                    {
                        return Err("winning edit changed".into());
                    }
                    gains.push(json!({"start":lo,"region":[f.lo,f.hi],"child":child,"gain":hit.gain,"limited":stats.limited,"after":bill(&q)}));
                }
            }
            widths.push(json!({"width":width,"tested":tested,"limited":limited,"expanded":expanded,"hits":gains}));
        }
        Ok(
            json!({"pass":pass,"phase":phase,"sha":hash,"before":bill(p),"score":p.score(),"beam":beam,"widths":widths}),
        )
    }
}
fn main() -> Result<(), String> {
    let check = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--check") => true,
        _ => return Err("layers [--check]".into()),
    };
    let mut audit = Audit {
        db: Archive::open()?,
        checked: BTreeMap::new(),
    };
    let p = Program::parse(&audit.db.fetch(PARENT)?)?;
    let c = sutro_lab::rescan::settings(SEED, 21);
    let s = walk::study::inspect(&p, c, 0)?;
    let fr = s.snapshots().collect::<Vec<_>>();
    if audit.record(&s.program)? != FINAL {
        return Err("walk endpoint changed".into());
    }
    let mut rows = vec![audit.explore(&p, c, 0, "start", 220, 16)?];
    let mut deep = vec![audit.explore(&p, c, 0, "start", 16384, 12)?];
    for (i, &(n, _, _, priced)) in fr.iter().enumerate() {
        let after = fr.get(i + 1).map(|p| p.1).unwrap_or(&s.program);
        if n == 11 && audit.record(after)? != BEFORE {
            return Err("intermediate program changed".into());
        }
        for (phase, q) in [("priced", priced), ("after", after)] {
            let v = audit.explore(q, c, n, phase, 220, 16)?;
            let hits: usize = v["widths"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x["hits"].as_array().unwrap().len())
                .sum();
            eprintln!("Step {n} {phase}, {hits} improvements");
            rows.push(v);
            if [10, 11, 12, 21].contains(&n) {
                deep.push(audit.explore(q, c, n, phase, 16384, 12)?);
            }
        }
    }
    if !rows.iter().any(|r| {
        r["pass"] == 11
            && r["phase"] == "after"
            && r["widths"][7]["hits"]
                .as_array()
                .unwrap()
                .iter()
                .any(|hit| hit["child"] == HIT && hit["start"] == 3909)
    }) {
        return Err("missing winning edit".into());
    }
    let report = json!({"seed":SEED,"probe":PROBE,"parent":PARENT,"child":HIT,"intermediate":BEFORE,"endpoint":FINAL,"products":[3909,3921],"rows":rows,"deep":deep,"programs":audit.checked});
    if check {
        let expected: Value = serde_json::from_slice(
            &std::fs::read(home().join("lab/layers.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if report != expected {
            return Err("layer evidence changed".into());
        }
        println!(
            "Passed {} states plus {} wider probes and {} distinct programs.",
            rows.len(),
            deep.len(),
            audit.checked.len()
        )
    } else {
        println!("{report}")
    }
    Ok(())
}
