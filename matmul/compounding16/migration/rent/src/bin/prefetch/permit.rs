//! An integer preconditioner over all selected tiers. Relax short bands
//! of distinct tiers, keep all graph edges and all read weights,
//! then repair the resulting temporary storage excess in real time.
use super::{json, scramble, Config, Index, Overlap, Prices, Proposal, Z};
use crate::rates::Rates;
use highs::{Col, HighsSolutionStatus, RowProblem, Sense};
#[derive(Clone, Copy)]
struct Change {
    value: usize,
    target: usize,
    x: Col,
    price: f64,
}
#[derive(Clone, Copy)]
struct Entry {
    at: usize,
    x: Col,
    sign: f64,
}
#[derive(Clone, Copy)]
struct Permit {
    from: usize,
    to: usize,
    tier: usize,
    x: Col,
}
fn interval(events: &mut Vec<Entry>, from: usize, to: usize, x: Col, sign: f64) {
    events.push(Entry { at: from, x, sign });
    events.push(Entry {
        at: to,
        x,
        sign: -sign,
    });
}
fn random(seed: u64, id: usize, z: usize) -> f64 {
    (scramble(seed ^ ((id as u64) << 32) ^ (z as u64)) % 65536) as f64 / 65536.
}

pub(super) fn collect(t: &Index<'_>, key: &str, c: &Config) -> Result<Prices, String> {
    let rates = Rates::load(t, key, &c.permit)?;
    let mut out = Prices::default();
    let mut db = RowProblem::new();
    let n = t.p.ops.len() + 1;
    let mut offered = vec![];
    let mut permits = vec![];
    let mut events = vec![vec![]; Z];
    let mut objective = vec![];
    let mut tier_min = vec![Vec::<(Col, f64)>::new(); Z];
    let required = if c.neutral { 0 } else { c.gain };
    let minimum = c.broad & 4 == 0;
    for (i, &(s, e, r)) in t.lives.iter().enumerate() {
        let old = t.p.tiers[i];
        if r == 0
            || c.horizon > 0
                && c.zone.is_some_and(|[a, b]| {
                    e <= a.saturating_sub(c.horizon) || s >= b.saturating_add(c.horizon)
                })
            || !(c.floor..=c.ceiling).contains(&old)
            || e - s < c.outer && !(c.broad & 1 != 0 && r > 1)
        {
            continue;
        }
        let base = rates.total(s, e, old) + (r * old) as f64;
        let mut one = vec![];
        for z in c.floor..=c.ceiling {
            if z == old || c.project > 0 && z.abs_diff(old) > c.project {
                continue;
            }
            let price = rates.total(s, e, z) + (r * z) as f64 - base;
            if price > c.slack as f64 + 1e-6 {
                continue;
            }
            let cost = (z as f64 - old as f64) * r as f64;
            let tie = 1. + random(c.seed, i, z) * if c.broad & 8 == 0 { 1e-4 } else { 1. };
            let weight = if minimum { tie } else { cost + tie * 1e-4 };
            let x = db.add_column_with_integrality(weight, 0..=1, true);
            offered.push(Change {
                value: i,
                target: z,
                x,
                price: price.max(0.),
            });
            objective.push((x, cost));
            one.push((x, 1.));
            if price > 1e-6 {
                tier_min[old].push((x, price));
            }
            interval(&mut events[old], s, e, x, -1.);
            interval(&mut events[z], s, e, x, 1.);
        }
        if one.len() > 1 {
            db.add_row(..=1, one);
        }
    }
    if offered.is_empty() {
        return Ok(out);
    }
    db.add_row(..=-(required as i32), objective);
    let mut permit_choices = vec![];
    let mut dual = tier_min.into_iter().flatten().collect::<Vec<_>>();
    let mut rows = 0;
    let mut pinned = None;
    for (z, line) in events
        .iter_mut()
        .enumerate()
        .take(c.ceiling + 1)
        .skip(c.floor)
    {
        if line.is_empty() {
            continue;
        }
        let mut start = vec![false; n + 1];
        for e in line.iter().filter(|e| e.sign > 0.) {
            start[e.at] = true;
        }
        for (i, s) in start.iter_mut().enumerate().take(n).skip(1) {
            if t.free[i - 1][z] > 0 && t.free[i][z] == 0 {
                *s = true;
            }
        }
        let mut loans = vec![None; n];
        let mut loan_tier = vec![];
        for i in (0..n).step_by(c.stride) {
            if !start[i] || t.free[i][z] != 0 || c.zone.is_some_and(|[a, b]| i < a || i >= b) {
                continue;
            }
            let rank = t.products.partition_point(|&v| v < i);
            if rank < c.start || rank >= c.stop && c.stop < t.products.len() {
                continue;
            }
            let b = (i + c.handoff).min(n);
            let budget = rates.total(i, b, z);
            if c.loans == 1 && budget + 1e-6 < required as f64 {
                continue;
            }
            let x = db.add_column_with_integrality(random(!c.seed, i, z) * 0.01, 0..=1, true);
            permits.push(Permit {
                from: i,
                to: b,
                tier: z,
                x,
            });
            permit_choices.push((x, 1.));
            if c.pin == Some([i, z]) {
                pinned = Some(x)
            }
            loan_tier.push((x, 1.));
            loans[i] = Some(x);
            dual.push((x, -budget));
            interval(line, i, b, x, -1.);
        }
        if c.loans > 1 && loan_tier.len() > 1 {
            db.add_row(..=1, loan_tier);
        }
        line.sort_unstable_by_key(|e| (e.at, e.x.index()));
        let mut i = 0;
        let mut last = 0i32;
        let mut prev = None;
        while i < line.len() && line[i].at < n {
            let from = line[i].at;
            let mut terms = vec![];
            if let Some(q) = prev {
                terms.push((q, -1.))
            }
            while i < line.len() && line[i].at == from {
                terms.push((line[i].x, line[i].sign));
                i += 1;
            }
            let to = line.get(i).map_or(n, |e| e.at);
            let bound = t.free[from..to]
                .iter()
                .map(|f| i32::from(f[z]))
                .min()
                .unwrap();
            let slack = db.add_column(0., 0..);
            terms.push((slack, 1.));
            let rhs = bound - last;
            db.add_row(rhs..=rhs, terms);
            if let Some(x) = loans[from] {
                // At the first cut of a chosen loan the original tier
                // was full. The new extra slot must actually be used.
                let m = (2 * z) as f64;
                db.add_row(..=m, [(slack, 1.), (x, m)]);
            }
            let price = rates.total(from, to, z);
            if price > 1e-6 {
                dual.push((slack, price));
            }
            prev = Some(slack);
            last = bound;
            rows += 1;
        }
    }
    out.windows = permits.len();
    out.pairs = offered.len();
    if permits.len() < c.loans || c.pin.is_some() && pinned.is_none() {
        out.permit = json!({"certificate":rates.digest,"offered":offered.len(),"loans":permits.len(),"flow_rows":rows,"runs":[],"insufficient_choices":true});
        return Ok(out);
    }
    if let Some(x) = pinned {
        db.add_row(1..=1, [(x, 1.)]);
    }
    db.add_row(c.loans as i32..=c.loans as i32, permit_choices);
    if c.broad & 2 == 0 {
        db.add_row(..=-(required as f64) + 1e-6, dual);
    }
    let mut status = vec![];
    let mut h = db
        .try_optimise(Sense::Minimise)
        .map_err(|e| format!("permit model {e:?}"))?;
    h.make_quiet();
    h.set_option("threads", 1);
    h.set_option("random_seed", (c.seed % 2_000_000_000) as i32);
    h.set_option("mip_max_nodes", c.nodes as i32);
    h.set_option("mip_rel_gap", 0.);
    h.set_option("mip_abs_gap", 0.);
    if c.broad & 16 != 0 {
        h.set_option("mip_max_improving_sols", 1);
    }
    let limit = if c.trials == 0 { 16 } else { c.trials };
    for _ in 0..limit {
        let r = h.try_solve().map_err(|e| format!("permit solve {e:?}"))?;
        let mut report = json!({"status":format!("{:?}",r.status())});
        if r.primal_solution_status() != HighsSolutionStatus::Feasible {
            status.push(report);
            break;
        }
        let x = r.get_solution();
        let active = |q: Col| x.columns()[q.index()] > 0.5;
        let mut selected = permits
            .iter()
            .copied()
            .filter(|p| active(p.x))
            .collect::<Vec<_>>();
        if selected.len() != c.loans {
            return Err("permit count mismatch".into());
        }
        selected.sort_unstable_by_key(|p| (p.from, p.tier));
        let chosen = selected[0];
        let last = selected.iter().map(|p| p.to).max().unwrap();
        let mut edits = vec![];
        let mut gain = 0isize;
        let mut extra = 0.;
        let mut extent = 0;
        let mut q = t.p.clone();
        let mut active_cols = vec![];
        for a in offered.iter().filter(|a| active(a.x)) {
            let v = a.value;
            let z = t.p.tiers[v];
            let w = a.target;
            let (s, e, r) = t.lives[v];
            gain += (z as isize - w as isize) * r as isize;
            extra += a.price;
            extent = extent
                .max(chosen.from.saturating_sub(s))
                .max(e.saturating_sub(last));
            q.tiers[v] = w;
            edits.push((v, w));
            active_cols.push((a.x, 1.));
        }
        if gain < required as isize || edits.is_empty() || q.score() + gain as usize != t.p.score()
        {
            return Err("price constraint mismatch".into());
        }
        let bad = super::deficits(&Index::inspect(&q)?);
        if bad.iter().any(|&[i, z, k]| {
            k != 1
                || !selected
                    .iter()
                    .any(|p| p.tier == z && i >= p.from && i < p.to)
        }) || selected.iter().any(|p| !bad.contains(&[p.from, p.tier, 1]))
        {
            return Err("unexplained or unused permit".into());
        }
        let burden = bad.len();
        let stop = bad.last().unwrap()[0] + 1;
        let mut ids = edits.iter().map(|&(i, _)| i).collect::<Vec<_>>();
        ids.sort_unstable_by_key(|&i| {
            t.lives[i]
                .0
                .abs_diff(chosen.from)
                .min(t.lives[i].1.abs_diff(chosen.from))
        });
        let anchor = Overlap {
            old: ids[0],
            new: ids[1.min(ids.len() - 1)],
            start: chosen.from,
            stop,
        };
        out.changes += edits.len();
        out.better += usize::from(gain > 0);
        report["permit"] = json!([chosen.from, chosen.to, chosen.tier]);
        report["permits"] = json!(selected
            .iter()
            .map(|p| [p.from, p.to, p.tier])
            .collect::<Vec<_>>());
        report["gain"] = json!(gain);
        report["extra"] = json!(extra);
        report["burden"] = json!(burden);
        report["edits"] = json!(edits.len());
        status.push(report);
        out.proposals.push(Proposal {
            anchor,
            changes: edits,
            gain: gain as usize,
            extent,
            burden,
            salt: scramble(c.seed ^ chosen.from as u64),
        });
        h = r.into();
        if c.alternatives {
            h.try_add_row(..=(active_cols.len() - 1) as i32, active_cols)
                .map_err(|e| format!("permit exclusion {e:?}"))?;
        } else if c.loans > 1 && c.broad & 32 == 0 {
            h.try_add_row(..=(c.loans - 1) as i32, selected.iter().map(|p| (p.x, 1.)))
                .map_err(|e| format!("loan exclusion {e:?}"))?;
        } else {
            for p in &permits {
                if c.pin != Some([p.from, p.tier])
                    && selected.iter().any(|a| {
                        p.from == a.from && p.tier == a.tier
                            || c.broad & 32 != 0 && p.from < a.to && p.to > a.from
                    })
                {
                    h.change_column_bounds(p.x, 0..=0);
                }
            }
            if c.loans == 1 && c.pin.is_some() {
                break;
            }
        }
    }
    out.permit = json!({"certificate":rates.digest,"offered":offered.len(),"loans":permits.len(),"flow_rows":rows,"runs":status});
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_and_two_loan_models_produce_declared_capacity_conflicts() {
        let text = include_str!("../../../../../seeds/best_62036.ir");
        let p = sutro16::Program::parse(text).unwrap();
        let t = Index::new(&p).unwrap();
        for loans in 1..=2 {
            let c = Config {
                permit: concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../seeds/best_62036.certificate.json"
                )
                .into(),
                handoff: 3,
                loans,
                zone: Some([0, 20]),
                horizon: 12,
                floor: 1,
                ceiling: 3,
                project: 1,
                outer: 1,
                trials: 1,
                stride: 1,
                seed: 20,
                pin: (loans == 2).then_some([0, 1]),
                ..Default::default()
            };
            let inputs = collect(&t, &sutro16::sha256(text), &c).unwrap();
            assert_eq!(inputs.proposals.len(), 1);
            let h = &inputs.proposals[0];
            let q = h.project(&t).unwrap();
            assert_eq!(q.verify().unwrap() + h.gain, p.score());
            assert!(q.addresses().is_err());
            let bad = super::super::deficits(&Index::inspect(&q).unwrap());
            assert_eq!(bad.len(), h.burden);
            assert_eq!(
                inputs.permit["runs"][0]["permits"]
                    .as_array()
                    .unwrap()
                    .len(),
                loans
            );
            if loans == 2 {
                assert!(bad.contains(&[0, 1, 1]))
            }
        }
    }
}
