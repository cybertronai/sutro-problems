//! Reproducible, single-worker searches over complete output geometries.
mod args;
mod bridges;
#[cfg(feature = "repair")]
mod burst;
use sutro_layout::{duplex, phase};
#[cfg(feature = "reprice")]
mod prices;
#[cfg(feature = "reprice")]
mod tiles;

use args::{Args, Mode};
use phase::Axis;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_copy_search::Mt;
const LANE: &str = "rust_layout";

/// Centralize archive policy so all modes share the same verification,
/// deduplication and parent semantics.
struct Run<'a> {
    cfg: &'a Args,
    db: Archive,
    initial: String,
    parent: String,
    base: Program,
    before: usize,
    best: usize,
    seen: BTreeSet<String>,
    matched: bool,
    patterns: usize,
    feasible: usize,
    kept: usize,
    submitted: usize,
    clock: Instant,
}
impl<'a> Run<'a> {
    fn open(cfg: &'a Args) -> Result<Self, String> {
        let mut db = Archive::open()?;
        let key = cfg.text("parent", "best");
        let parent = if key == "best" {
            db.best()?
        } else {
            db.identify(key)?
        };
        let base = Program::parse(&db.fetch(&parent)?)?;
        let before = base.verify()?;
        Ok(Self {
            cfg,
            db,
            initial: parent.clone(),
            parent,
            base,
            before,
            best: before,
            seen: BTreeSet::new(),
            matched: false,
            patterns: 0,
            feasible: 0,
            kept: 0,
            submitted: 0,
            clock: Instant::now(),
        })
    }
    fn record(
        &mut self,
        candidate: Option<Program>,
        mut info: Value,
        note: String,
        start: Instant,
    ) -> Result<bool, String> {
        self.patterns += 1;
        info["parent"] = json!(&self.parent[..16]);
        info["before"] = json!(self.base.score());
        let Some(p) = candidate else {
            if self.cfg.has("ties") || info.get("status").is_some() {
                println!("{info}")
            }
            return Ok(false);
        };
        let score = p.verify()?;
        let body = p.emit()?;
        let sha = sha256(&body);
        let changed = p != self.base;
        let gain = self.base.score() as i32 - score as i32;
        let elapsed = start.elapsed().as_secs_f64();
        self.best = self.best.min(score);
        self.feasible += 1;
        info["sha"] = json!(sha);
        info["score"] = json!(score);
        info["gain"] = json!(gain);
        info["elapsed"] = json!(elapsed);
        let expected = self.cfg.text("expect", "");
        self.matched |= sha[..expected.len()].eq_ignore_ascii_case(expected);
        let unique = changed && self.seen.insert(sha.clone());
        let save = gain > 0 || gain == 0 && self.kept < self.cfg.keep;
        if unique && save && self.cfg.has("submit") {
            let receipt = self.db.submit(&body, &self.parent, LANE, &note, elapsed)?;
            if receipt.sha != sha || receipt.score != score {
                return Err("archive receipt mismatch".into());
            }
            self.submitted += 1;
            self.kept += usize::from(gain == 0);
            info["receipt"] = json!({"seq":receipt.seq,"status":receipt.status});
        }
        println!("{info}");
        if self.cfg.chain && gain > 0 {
            self.parent = sha;
            self.base = p;
            return Ok(true);
        }
        Ok(false)
    }
    fn finish(&self, stats: Value) -> Result<(), String> {
        println!(
            "{}",
            json!({"args":self.cfg.argv,"parent":self.initial,"last":self.parent,"before":self.before,"best":self.best,
            "elapsed":self.clock.elapsed().as_secs_f64(),"patterns":self.patterns,"feasible":self.feasible,
            "distinct":self.seen.len(),"submitted":self.submitted,"stats":stats})
        );
        if self.patterns == 0 {
            return Err("no matching search patterns".into());
        }
        if self.cfg.has("expect") && !self.matched {
            return Err("expected digest was not reproduced".into());
        }
        Ok(())
    }
}
fn pairs(a: &Args, axis: Axis, rng: &mut Mt) -> Vec<[usize; 2]> {
    let mut list = if a.has("wide") && (axis == Axis::Row || a.mode == Mode::Bridges) {
        (0..15)
            .flat_map(|i| (i + 1..16).map(move |j| [i, j]))
            .collect::<Vec<_>>()
    } else {
        phase::shuffled(axis, rng)
    };
    if let Some(p) = a.pair {
        list.retain(|&v| p == v)
    }
    list
}
fn settings(a: &Args) -> duplex::Settings {
    duplex::Settings {
        slots: a.number("slots", 0),
        extra: a.number("extra", 0),
        control: a.has("control"),
    }
}
fn duplex_search(run: &mut Run) -> Result<Value, String> {
    let a = run.cfg;
    let mut rng = Mt::native(a.seed);
    let mut sets = Vec::new();
    for axis in [Axis::Row, Axis::Column] {
        if !a.allows(axis) {
            continue;
        }
        if a.mode == Mode::Cross {
            let opposite = if axis == Axis::Row {
                Axis::Column
            } else {
                Axis::Row
            };
            for pair in phase::pairs(axis) {
                if a.pair.is_some_and(|p| p != pair) {
                    continue;
                }
                for other in phase::pairs(opposite) {
                    if a.other.is_none_or(|p| p == other) {
                        sets.push((axis, pair, Some(other)))
                    }
                }
            }
        } else {
            sets.extend(
                pairs(a, axis, &mut rng)
                    .into_iter()
                    .map(|p| (axis, p, None)),
            )
        }
    }
    if a.mode == Mode::Cross {
        rng.shuffle(&mut sets)
    }
    let mut trace = duplex::Trace::new(run.base.clone())?;
    let mut ties = 0;
    let mut changed = 0;
    let mut conflicts = 0;
    for (axis, pair, other) in sets.into_iter().skip(a.start).take(a.count) {
        let start = Instant::now();
        let (p, info, note) = if let Some(other) = other {
            let (q, info) = duplex::cross(&trace, axis, pair, other, settings(a))?;
            let note=format!("Reassign dots across intersecting strips {} {pair:?} and {other:?}, changing {} products.",axis.name(),info["products"]);
            (q, info, note)
        } else {
            let (q, info) = duplex::search(&trace, axis, pair, settings(a))?;
            ties += info["ties"].as_u64().unwrap_or(0);
            changed += usize::from(info["mask"] != 0);
            let note=format!("Reassign dots between {} labels {pair:?} with output mask {} and replan their input trees.",axis.name(),info["mask"]);
            (Some(q), info, note)
        };
        conflicts += usize::from(info.get("conflict").is_some());
        if run.record(p, info, note, start)? {
            trace = duplex::Trace::new(run.base.clone())?
        }
    }
    Ok(json!({"equal_cost_masks":ties,"changed_masks":changed,"capacity_conflicts":conflicts}))
}
fn bridges_search(run: &mut Run) -> Result<Value, String> {
    let a = run.cfg;
    let mut rng = Mt::native(a.seed);
    let mut b = bridges::Builder::new(run.base.clone())?;
    let cfg = bridges::Settings {
        nodes: a.number("nodes", 12),
        slack: a.number("loss", 0) as i32,
        pref: a.value("pref", 1)?,
        mode: a.number("mode", 2),
        tries: a.number("tries", 1),
    };
    let level = if a.has("control") {
        0
    } else {
        a.number("level", 1)
    };
    let mut skipped = 0;
    for axis in [Axis::Row, Axis::Column] {
        if !a.allows(axis) {
            continue;
        }
        let mut masks = if a.has("mask") {
            vec![a.number("mask", 0) as u16]
        } else {
            bridges::masks(axis, level)
        };
        for pair in pairs(a, axis, &mut rng) {
            rng.shuffle(&mut masks);
            for &mask in &masks {
                if skipped < a.start {
                    skipped += 1;
                    continue;
                }
                if run.patterns >= a.count {
                    break;
                }
                let start = Instant::now();
                let mut candidate = b.pattern(axis, pair, mask, cfg, &mut rng, a.has("all"))?;
                let mut info = json!({"axis":axis.name(),"pair":pair,"mask":mask});
                if let Some(ref mut q) = candidate {
                    info["direct"] = json!(q.score());
                    let width = a.number("flow", 0);
                    if width > 0 {
                        sutro16::flow::improve(q, 1, 29, width)?;
                    }
                }
                let note=format!("Transpose {} labels {} and {} for output mask {mask:#06x} and rematch 32 operand trees.",axis.name(),pair[0],pair[1]);
                if run.record(candidate, info, note, start)? {
                    let counts = b.counts;
                    b = bridges::Builder::new(run.base.clone())?;
                    b.counts = counts;
                }
            }
        }
    }
    let s = &b.counts;
    Ok(
        json!({"pairs":s.pairs,"positive":s.positive,"ties":s.neutral,"costly":s.costly,
        "complete":s.complete,"conflicts":s.clashes,"solves":s.solves,"states":s.visits,"capped":s.capped}),
    )
}
fn sums_search(run: &mut Run) -> Result<Value, String> {
    let a = run.cfg;
    let mut m = phase::Model::new(run.base.clone())?;
    let mut trace = duplex::Trace::new(run.base.clone())?;
    let mut rng = Mt::native(a.seed);
    let mut sets = Vec::new();
    for axis in [Axis::Row, Axis::Column] {
        if !a.allows(axis) {
            continue;
        }
        for pair in pairs(a, axis, &mut rng) {
            for other in 0..16 {
                if !a.has("out") || a.number("out", 0) == other {
                    sets.push((axis, pair, other))
                }
            }
        }
    }
    let opts = phase::Options {
        slots: a.number("slots", 1),
        beam: a.number("beam", 48),
        choices: a.number("choices", 3),
        allowance: a.number("loss", 0) as i32,
    };
    let mut negatives = 0;
    let mut solved = 0;
    for (axis, pair, other) in sets.into_iter().skip(a.start).take(a.count) {
        let start = Instant::now();
        let Some(q) = m.explore(axis, pair, other, opts, a.has("control").then_some(0)) else {
            run.patterns += 1;
            continue;
        };
        solved += 1;
        if q.delta >= 0 {
            run.patterns += 1;
            continue;
        }
        negatives += 1;
        let (candidate, info) = m.reconcile(&trace, axis, pair, other, q, opts)?;
        let note=format!("Replan complete {} dot pairs {pair:?} around line {other} with contraction mask {} and line mask {}.",axis.name(),info["mask"],info["selected"]);
        if run.record(candidate, info, note, start)? {
            m = phase::Model::new(run.base.clone())?;
            trace = duplex::Trace::new(run.base.clone())?;
        }
    }
    Ok(json!({"solved":solved,"negative_reduction_costs":negatives}))
}
#[cfg(feature = "repair")]
fn burst_search(run: &mut Run) -> Result<Value, String> {
    let a = run.cfg;
    let opts = burst::Settings {
        fragment: a.number("fragment", 0),
        neutral: a.has("neutral"),
        forks: a.has("forks"),
        delay: a.number("delay", 0) as u8,
        beam: a.number("beam", 160),
        pairs: a.number("burst", 8),
        width: a.number("width", 19),
        count: a.number("windows", 120),
        budget: a.number("budget", 7000),
        flow: a.number("flow", 0),
        rotate: a.number("rotate", 0),
        cfg: settings(a),
    };
    let rounds = a.number("rounds", 1);
    for i in a.start..a.start.saturating_add(a.count) {
        let start = Instant::now();
        let trial = a.seed.wrapping_add((i as u32).wrapping_mul(17)) & 0x7fff_ffff;
        let (q, info) = burst::walk(&run.base, opts, trial, rounds)?;
        let note = format!(
            "Replan {} pairs, rotating {} product identities and testing {} windows. Seed {trial}.",
            opts.pairs * rounds,
            info["products"],
            info["windows"]
        );
        run.record(Some(q), info, note, start)?;
    }
    Ok(json!({"rounds":rounds}))
}
#[cfg(feature = "reprice")]
fn tiles_search(run: &mut Run) -> Result<Value, String> {
    let a = run.cfg;
    let source = run.initial.clone();
    let side = if source.starts_with("f975e0d3") {
        sutro16::home().join("seeds/best_62036.certificate.json")
    } else {
        let file = format!("{}.certificate.json", &source[..16]);
        let proof = sutro16::home().join("packing/proofs").join(&file);
        if proof.is_file() {
            proof
        } else {
            sutro16::work().join("certs").join(file)
        }
    };
    let prices = prices::Prices::from_file(&side, &source, &run.base)?;
    let mut trace = tiles::Trace::new(run.base.clone(), prices, a.number("horizon", 0))?;
    let seconds = a.value("seconds", 3.0f64)?;
    let slack = a.value("slack", 0.5f64)?;
    let cutoff = a.value("cutoff", 500.0f64)?;
    if !seconds.is_finite()
        || seconds <= 0.
        || !slack.is_finite()
        || slack < 0.
        || !cutoff.is_finite()
    {
        return Err("invalid tile limits".into());
    }
    let opts = tiles::Settings {
        seed: a.seed as usize,
        min_tier: a.number("min-tier", 1),
        age: a.number("age", 0),
        choices: a.number("choices", 3),
        support: a.number("support", 0),
        slack: (slack * prices::SCALE as f64) as i32,
        routes: a.number("routes", 2),
        cutoff: (cutoff * prices::SCALE as f64) as i32,
        extra: a.number("extra", 0),
        control: a.has("control"),
        seconds,
        lp: a.has("lp"),
        neutral: a.has("neutral"),
        strict: a.has("strict"),
    };
    let mut sets = if let Some(labels) = &a.labels {
        vec![labels.clone()]
    } else {
        (0..65536u32)
            .filter(|x| x.count_ones() as usize == a.number("width", 4))
            .map(|x| (0..16).filter(|i| x >> i & 1 != 0).collect())
            .collect()
    };
    Mt::native(a.seed).shuffle(&mut sets);
    for labels in sets.into_iter().skip(a.start).take(a.count) {
        let start = Instant::now();
        let (p, info) = tiles::search(&trace, &labels, &opts)?;
        let note=format!("Reassign {labels:?} over all six tiles with three pair and two triple matchings, redirecting {} ports and changing {} products.",info["redirects"],info["products"]);
        if run.record(p, info, note, start)? {
            let prices = prices::Prices::from_file(&side, &source, &run.base)?;
            trace = tiles::Trace::new(run.base.clone(), prices, a.number("horizon", 0))?;
        }
    }
    Ok(json!({"reference":source}))
}
fn main() -> Result<(), String> {
    let argv = std::env::args().skip(1).collect::<Vec<_>>();
    if argv.iter().any(|a| a == "--help" || a == "-h") {
        println!("{}", args::HELP);
        return Ok(());
    }
    let cfg = Args::parse(argv)?;
    let mut run = Run::open(&cfg)?;
    let stats = match cfg.mode {
        Mode::Duplex => duplex_search(&mut run)?,
        Mode::Cross => duplex_search(&mut run)?,
        Mode::Bridges => bridges_search(&mut run)?,
        Mode::Sums => sums_search(&mut run)?,
        Mode::Burst => {
            #[cfg(feature = "repair")]
            {
                burst_search(&mut run)?
            }
            #[cfg(not(feature = "repair"))]
            return Err("--burst requires --features repair".into());
        }
        Mode::Tiles => {
            #[cfg(feature = "reprice")]
            {
                tiles_search(&mut run)?
            }
            #[cfg(not(feature = "reprice"))]
            return Err("--tiles requires --features reprice".into());
        }
        Mode::Brief => {
            return run.db.brief(
                LANE,
                cfg.text("status", "active"),
                cfg.text("brief", ""),
                Some(&run.parent),
            )
        }
    };
    run.finish(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_invalid_search_inputs() {
        for line in [
            "--pair 1,1",
            "--axis columns",
            "--sums --cross",
            "--pair 3,16",
            "--tiles --labels 1,1,2",
            "--cross --control",
            "--slots 3",
            "--beam 0",
            "--seed",
            "--unknown",
            "--expect short",
            "--burst 4 --neutral",
            "--burst 3 --axis row",
            "--burst 6 --fragment 25",
            "--tiles --pair 1,3",
            "--bridges --control --mask 127",
            "--duplex --flow 1",
        ] {
            let args = line.split_whitespace().map(str::to_owned).collect();
            assert!(Args::parse(args).is_err(), "{line}");
        }
    }

    #[test]
    fn enumerate_pairs_and_canonical_bridge_masks() {
        for (axis, n, masks) in [
            (Axis::Row, 35, vec![255]),
            (Axis::Column, 56, vec![31, 992, 1023]),
        ] {
            let pairs = phase::pairs(axis);
            assert_eq!(pairs.len(), n);
            assert_eq!(pairs.iter().collect::<BTreeSet<_>>().len(), n);
            assert_eq!(bridges::masks(axis, 0), [0]);
            assert_eq!(bridges::masks(axis, 1), masks);
            assert_eq!(bridges::masks(axis, 2).len(), 16);
            for level in 0..=6 {
                let ms = bridges::masks(axis, level);
                assert!(ms.windows(2).all(|m| m[0] < m[1]));
                assert!(ms.iter().all(|&m| m <= !m));
            }
        }
    }

    #[test]
    fn two_reductions_can_improve_without_an_input_swap() {
        let seed = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let mut model = phase::Model::new(seed.clone()).unwrap();
        let trace = duplex::Trace::new(seed).unwrap();
        let cfg = phase::Options {
            slots: 1,
            beam: 240,
            choices: 4,
            allowance: 0,
        };
        let focus = model.explore(Axis::Row, [3, 4], 7, cfg, Some(0)).unwrap();
        assert_eq!(focus.delta, -1);
        let (p, details) = model
            .reconcile(&trace, Axis::Row, [3, 4], 7, focus, cfg)
            .unwrap();
        let q = p.unwrap();
        assert_eq!(q.verify().unwrap(), 62034);
        assert_eq!(details["selected"], (1 << 7) | (1 << 8));
        assert!(sha256(&q.emit().unwrap()).starts_with("8405c53022a4368d"));
    }

    #[cfg(feature = "repair")]
    #[test]
    fn burst_replays_and_keeps_every_stage_feasible() {
        let seed = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let cfg = burst::Settings {
            fragment: 7,
            neutral: true,
            forks: true,
            delay: 2,
            beam: 48,
            pairs: 2,
            width: 19,
            count: 6,
            budget: 50,
            flow: 0,
            rotate: 3,
            cfg: duplex::Settings::default(),
        };
        let (p, details) = burst::walk(&seed, cfg, 1031, 2).unwrap();
        assert_eq!(burst::walk(&seed, cfg, 1031, 2).unwrap().1, details);
        assert!(p.verify().unwrap() <= 62036);
        assert_eq!(details["stages"][1]["seed"], 1031 + 65537);
        p.addresses().unwrap();
    }
}
