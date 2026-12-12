//! Optimize an intentionally infeasible local packet order first. Find
//! an allocation for that graph by moving unrelated exterior intervals,
//! using the parent certificate as a necessary cost filter.
use super::{walk, Archive, Config, Index, Instant, Log, Program, Value, LANE};
use crate::{json, rates::Rates, sha256, Z};
use std::collections::{BTreeMap, BTreeSet};
#[path = "calendar.rs"]
mod calendar;
#[path = "clock.rs"]
mod clock;
#[path = "intake.rs"]
mod intake;
#[path = "join.rs"]
mod join;
#[path = "panels.rs"]
mod panels;
#[path = "raw.rs"]
mod raw;
#[path = "regroup.rs"]
mod regroup;
#[path = "settle.rs"]
mod settle;

pub(super) fn run(
    p: &Program,
    parent: &str,
    c: &Config,
    db: &mut Archive,
    start: Instant,
) -> Result<Value, String> {
    let mut t = Index::new(p)?;
    let rates = Rates::load(&t, parent, &c.inverse)?;
    if c.panels > 0 {
        return panels::run(&t, parent, c, db, start, rates);
    }
    if !c.calendar.is_empty() || c.swap.is_some() {
        return calendar::run(&t, parent, c, db, start, rates);
    }
    if !c.relaxed.is_empty() {
        return intake::run(&t, parent, c, db, start, rates);
    }
    t.pricing = Some(&rates);
    let initial = p.score();
    let mut pool = join::Pool::new(c);
    let mut best = None;
    let mut grade = (initial, usize::MAX, 0);
    let mut log = Log::default();
    let mut winner = Value::Null;
    let mut seen = BTreeSet::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut bound_counts = BTreeMap::<i32, usize>::new();
    let mut order = 0;
    let mut tightened = 0;
    let mut priced = 0;
    let mut promising = 0;
    let mut solved = 0;
    let mut records = vec![];
    let mut leads = Vec::<(i32, Value)>::new();
    walk(&t, c, c.seed, &mut log, |m, x, stats| {
        if x.moved == 0 && x.saved == 0 && x.gain == 0 || c.mode & 268435456 != 0 && x.gain <= 0 {
            return Ok(());
        }
        let (q, map) = x.mapped(p, &m)?;
        if q.ops == p.ops && q.outputs == p.outputs {
            return Ok(());
        }
        let (lo, hi) = (m.lo, m.hi);
        let id = (
            lo,
            hi,
            q.ops.len(),
            q.score(),
            q.ops[lo..hi + q.ops.len() - p.ops.len()]
                .iter()
                .map(|o| (o.code as u8, o.a, o.b))
                .collect::<Vec<_>>(),
        );
        if !seen.insert(id) {
            return Ok(());
        }
        order += 1;
        let lives = q.lives();
        let mut clock = clock::Clock::new(&rates, lo, hi, q.ops.len() + 1, c.pad);
        let target = initial - usize::from(!c.keep);
        let prior = clock.bound(&lives);
        let mut bound = prior;
        let mut detail = settle::Detail::default();
        let mut selected = false;
        let screen = if c.join > 0 {
            initial + c.slack
        } else {
            target
        };
        if c.regroup == 0 && c.carriers == 0 && c.roster.is_empty() && prior > screen as f64 + 1e-5
        {
            detail.outcome = "exterior".into();
        } else {
            priced += 1;
            if c.mode & 33554432 == 0 && clock.tighten(&lives)? {
                bound = clock.bound(&lives);
                if bound + 1e-4 < prior {
                    return Err(format!("invalid local price lift {prior} to {bound}"));
                }
                tightened += usize::from(bound > prior + 1e-4);
            }
            let skip = c.mode & 67108864 != 0 || c.join > 0 && c.mode & 536870912 != 0;
            let (lower, child) = detail.run(&q, &lives, c, &clock, target, skip)?;
            bound = lower;
            if bound <= target as f64 + 1e-5 {
                promising += 1;
                if let Some(child) = child {
                    solved += 1;
                    let g = (
                        child.score(),
                        child.ops.len(),
                        if c.mode & 134217728 == 0 {
                            0
                        } else {
                            usize::MAX - detail.changed - detail.rewired
                        },
                    );
                    if g < grade && child != *p {
                        grade = g;
                        selected = true;
                        winner = x.report(&m);
                        winner["assignment"] = detail.json();
                        winner["stats"] = stats.json();
                        winner["lower"] = json!(bound);
                        winner["tiers"] = json!(detail.edits);
                        best = Some(child);
                    }
                }
            }
        }
        let delta = (initial as f64 - bound + 1e-6).floor() as i32;
        if c.join > 0 && delta >= -(c.slack as i32) {
            pool.record(&t, &m, &q, &map, &clock, delta)
        }
        *counts.entry(detail.outcome.clone()).or_default() += 1;
        *bound_counts.entry(delta).or_default() += 1;
        let line = json!({"cuts":[lo,hi],"gain":x.gain,"moved":x.moved,"saved":x.saved,"names":m.names,
            "upper":delta,"prior":prior,"lower":bound,"lp":detail.json()});
        if c.detail || selected {
            records.push(line.clone())
        }
        if leads.len() < 10 || delta > leads.last().unwrap().0 {
            leads.push((delta, line));
            leads.sort_by_key(|r| std::cmp::Reverse(r.0));
            leads.truncate(10);
        }
        Ok(())
    })?;
    let mut joined = Value::Null;
    if c.join > 0 {
        let (candidate, report) = pool.run(&t, c, &rates)?;
        joined = report;
        if let Some((q, entry)) = candidate {
            if (q.score(), q.ops.len()) <= (grade.0, grade.1) {
                best = Some(q);
                winner = entry
            }
        }
    }
    let q = best.as_ref().unwrap_or(p);
    let score = q.verify()?;
    q.addresses()?;
    let text = q.emit()?;
    let key = sha256(&text);
    if !c.expected.is_empty() && c.expected != key {
        return Err(format!("wrong endpoint {key}"));
    }
    if db.official(&text)?["score"] != score || Program::parse(&text)?.verify()? != score {
        return Err("inverse endpoint failed verification".into());
    }
    let mut row = log.json();
    row["parent"] = json!(parent);
    row["initial"] = json!(initial);
    row["score"] = json!(score);
    row["sha"] = json!(key);
    row["copies"] = json!(q.ops.len() - 7936);
    row["winner"] = winner;
    row["inverse"] = json!({"certificate":rates.digest,"bank":c.bank,"charge":c.charge,"slope":c.slope,"regroup":c.regroup,"carriers":c.carriers,"roster":c.roster,"fanout":c.fanout,"gaps":c.gaps,"extend":c.extend,"surround":c.surround,"spill":c.spill,"pulse":c.pulse,"pad":c.pad,"horizon":c.horizon,
    "orders":order,"joined":joined,"priced":priced,"tightened":tightened,"promising":promising,"recovered":solved,
    "upper":bound_counts,"outcomes":counts,"leaders":leads,"detail":records});
    if c.submit && (score < initial || c.keep && score == initial && key != parent) {
        let note=format!("Reallocate exterior lifetimes to repay borrowed slots on tiers {:?} after {} packet and input timing proposals.",c.bank,order);
        let rec = db.submit(&text, parent, LANE, &note, start.elapsed().as_secs_f64())?;
        if rec.sha != key || rec.score != score {
            return Err("inverse submission mismatch".into());
        }
        row["receipt"] = json!([rec.seq, rec.status]);
    }
    if !c.output.is_empty() {
        std::fs::write(&c.output, text).map_err(|e| e.to_string())?
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model::Index, sha256};
    #[test]
    fn exact_seed_allocation_undoes_two_fictitious_slots() {
        let text = include_str!("../../../../../seeds/best_62036.ir");
        let p = Program::parse(text).unwrap();
        let base = Index::new(&p).unwrap();
        let data = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../seeds/best_62036.certificate.json"
        );
        let r = Rates::load(&base, &sha256(text), data).unwrap();
        let mut q = p.clone();
        q.tiers[49] = 1;
        q.tiers[520] = 3;
        assert_eq!(q.verify().unwrap(), 62035);
        assert!(q.addresses().is_err());
        let c = Config {
            horizon: 8,
            ceiling: 4,
            ..Default::default()
        };
        let mut prices = clock::Clock::new(&r, 0, 12, q.ops.len() + 1, 3);
        assert!((prices.bound(&base.lives) - 62036.).abs() < 1e-5);
        prices.tighten(&base.lives).unwrap();
        assert!((prices.bound(&base.lives) - 62036.).abs() < 1e-5);
        let mut d = settle::Detail::default();
        let out = settle::restore(&q, &base.lives, &c, &prices, 62036, 0., &mut d)
            .unwrap()
            .unwrap();
        assert_eq!(out.verify().unwrap(), 62036);
        out.addresses().unwrap();
        assert!(d.changed >= 2);
    }
    #[test]
    fn optional_gap_recovers_a_missing_six_read_input_alias() {
        let text = include_str!("../../../../../seeds/best_62036.ir");
        let p = Program::parse(text).unwrap();
        let base = Index::new(&p).unwrap();
        let data = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../seeds/best_62036.certificate.json"
        );
        let r = Rates::load(&base, &sha256(text), data).unwrap();
        let idx = 21;
        let mut q = p.clone();
        let source = q.ops.remove(idx);
        assert!(source.code == crate::Code::Copy && source.a == 257);
        let id = crate::N + idx;
        q.tiers.remove(id);
        let map = |v: usize| {
            if v == id {
                source.a
            } else {
                v - usize::from(v > id)
            }
        };
        for op in &mut q.ops {
            op.a = map(op.a);
            op.b = if op.code == crate::Code::Copy {
                op.a
            } else {
                map(op.b)
            };
        }
        for v in &mut q.outputs {
            *v = map(*v)
        }
        assert_eq!(q.verify().unwrap(), 62060);
        let c = Config {
            horizon: 8,
            ceiling: 2,
            roster: vec![257],
            gaps: 1,
            tiers: 2,
            nodes: 100,
            ..Default::default()
        };
        let clock = clock::Clock::new(&r, idx, idx + 1, q.ops.len() + 1, 3);
        let mut detail = settle::Detail::default();
        let (bound, child) = detail
            .run(&q, &q.lives(), &c, &clock, 62036, false)
            .unwrap();
        assert!(bound <= 62036.0001);
        let child = child.unwrap();
        child.addresses().unwrap();
        assert!(child.verify().unwrap() <= 62036);
        assert!(!detail.entered.is_empty());
        assert_eq!(
            child.ops.len() + detail.raw.erased,
            q.ops.len() + detail.entered.len()
        );
        let mut no = settle::Detail::default();
        let (_, control) = no
            .run(
                &q,
                &q.lives(),
                &Config { gaps: 0, ..c },
                &clock,
                62036,
                false,
            )
            .unwrap();
        assert!(control.is_none());
    }
    #[test]
    fn local_prefix_prices_never_exceed_known_feasible_costs() {
        let text = include_str!("../../../../../seeds/best_62036.ir");
        let p = Program::parse(text).unwrap();
        let base = Index::new(&p).unwrap();
        let data = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../seeds/best_62036.certificate.json"
        );
        let r = Rates::load(&base, &sha256(text), data).unwrap();
        let mut solved = 0;
        for i in (0..4095).step_by(241) {
            let mut q = p.clone();
            let at = base.products[i];
            let src = q.ops[at].a;
            let z = (1..Z).find(|&z| base.free[at][z] > 0).unwrap();
            q.ops[at].a = crate::N + at;
            for x in &mut q.ops[at + 1..] {
                x.a += usize::from(x.a >= crate::N + at);
                x.b += usize::from(x.b >= crate::N + at);
            }
            q.ops.insert(
                at,
                crate::Op {
                    code: crate::Code::Copy,
                    a: src,
                    b: src,
                },
            );
            q.tiers.insert(crate::N + at, z);
            for x in &mut q.outputs {
                *x += usize::from(*x >= crate::N + at)
            }
            let score = q.verify().unwrap() as f64;
            if q.addresses().is_err() {
                continue;
            }
            let lives = q.lives();
            let mut prices = clock::Clock::new(&r, at, at + 1, q.ops.len() + 1, 5);
            let before = prices.bound(&lives);
            prices.tighten(&lives).unwrap();
            let after = prices.bound(&lives);
            assert!(after + 1e-5 >= before && after <= score + 1e-5);
            solved += 1;
        }
        assert!(solved >= 12);
    }
}
