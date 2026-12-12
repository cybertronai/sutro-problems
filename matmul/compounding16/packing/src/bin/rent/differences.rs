//! An equivalent formulation for long lifetimes. Warm rows are
//! W_i x + s_i + e_i = cap_i. Within each tier replace every row after
//! the first by its difference from its predecessor. Replace a separated
//! inequality by the difference from the preceding warm equality, too.
//!
//! The signed change for an interval is now visible only at its endpoints
//! and on cuts between each endpoint and its next warm row. Slacks s_i
//! and stabilization variables e_i participate in the same differences.
//! Recover ordinary dual prices with the transpose of that transformation.
use super::*;
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Differences {
    anchors: Vec<BTreeMap<usize, usize>>,
    rows: Vec<Row>,
    parent: Vec<Option<usize>>,
    slack: Vec<Col>,
}
impl Differences {
    fn slack_terms(&self, i: usize) -> Vec<(Row, f64)> {
        let mut out = vec![(self.rows[i], 1.)];
        if self.parent.get(i + 1) == Some(&Some(i)) {
            out.push((self.rows[i + 1], -1.));
        }
        out
    }
    fn anchor(&self, z: usize, t: usize) -> Option<usize> {
        self.anchors[z].range(..=t).next_back().map(|(_, i)| *i)
    }
    // Warm prices are sorted by (tier, time). Every parent precedes
    // all its children. Accumulate children after using each raw price.
    fn transpose(&self, v: &mut [f64]) {
        assert_eq!(v.len(), self.parent.len());
        for (i, &before) in self.parent.iter().enumerate() {
            if let Some(j) = before {
                assert!(j < i);
                v[j] -= v[i];
            }
        }
    }
}
impl Prices {
    pub(super) fn bind_slacks(&mut self, model: &mut Model) {
        let Some(flow) = &mut self.differences else {
            return;
        };
        flow.anchors = vec![BTreeMap::new(); self.k + 1];
        for (i, &(z, t)) in self.nodes.iter().enumerate() {
            let row = self.active[z].remove(&t).expect("warm cut");
            flow.rows.push(row);
            flow.parent
                .push(flow.anchors[z].last_key_value().map(|(_, &j)| j));
            flow.anchors[z].insert(t, i);
        }
        for (i, &cost) in self.start.iter().enumerate() {
            let col = model.add_col(-cost, 0.., flow.slack_terms(i));
            assert_eq!(col.index(), i);
            flow.slack.push(col);
        }
    }
    pub(super) fn slack_terms(&self, i: usize) -> Vec<(Row, f64)> {
        if let Some(flow) = &self.differences {
            return flow.slack_terms(i);
        }
        let (z, t) = self.nodes[i];
        vec![(self.active[z][&t], 1.)]
    }
    pub(super) fn recover_rents(&self, v: &mut [f64]) {
        if let Some(flow) = &self.differences {
            flow.transpose(v);
        }
    }
    pub(super) fn add_interval(
        &self,
        terms: &mut Vec<(Row, f64)>,
        z: usize,
        a: usize,
        b: usize,
        d: f64,
    ) {
        if a >= b {
            return;
        }
        let active = &self.active[z];
        if let Some(flow) = &self.differences {
            let warm = &flow.anchors[z];
            if let Some((&p, &j)) = warm.range(a..b).next() {
                terms.extend(active.range(a..p).map(|(_, &r)| (r, d)));
                terms.push((flow.rows[j], d));
                let stop = if let Some((&q, &k)) = warm.range(b..).next() {
                    terms.push((flow.rows[k], -d));
                    q
                } else {
                    self.horizon
                };
                terms.extend(active.range(b..stop).map(|(_, &r)| (r, -d)));
                return;
            }
        }
        terms.extend(active.range(a..b).map(|(_, &r)| (r, d)));
    }
    /// Neighboring intervals can change the same endpoint. Emit only
    /// one coefficient per row, retaining deterministic encounter order.
    pub(super) fn merge(&self, terms: &mut Vec<(Row, f64)>, start: usize) {
        if self.differences.is_none() {
            return;
        }
        let mut slots = HashMap::<Row, usize>::with_capacity(terms.len() - start);
        let mut used = start;
        for i in start..terms.len() {
            let (r, x) = terms[i];
            if let Some(&j) = slots.get(&r) {
                terms[j].1 += x;
            } else {
                slots.insert(r, used);
                terms[used] = (r, x);
                used += 1;
            }
        }
        terms.truncate(used);
        terms.retain(|&(_, v)| v != 0.);
    }
    pub(super) fn delta_cut(
        &mut self,
        lp: &mut Model,
        z: usize,
        t: usize,
        edges: &[(Col, usize, usize, f64)],
    ) {
        let flow = self.differences.as_mut().expect("delta formulation");
        let anchor = flow.anchor(z, t);
        let mut rhs = self.space[z][t];
        let mut terms = vec![];
        let h = if let Some(i) = anchor {
            let h = self.nodes[i].1;
            rhs -= self.space[z][h];
            terms.push((flow.slack[i], -1.));
            if let Some(&elastic) = self.elastic.get(i) {
                terms.push((elastic, -1.));
            }
            Some(h)
        } else {
            None
        };
        flow.parent.push(anchor);
        // by_tier is sorted by column, so repeated terms are adjacent.
        for &(col, a, b, d) in edges {
            let now = a <= t && t < b;
            let earlier = h.is_some_and(|p| a <= p && p < b);
            if now == earlier {
                continue;
            }
            let x = if now { d } else { -d };
            if let Some((old, v)) = terms.last_mut() {
                if old.index() == col.index() {
                    *v += x;
                    continue;
                }
                debug_assert!(old.index() < col.index());
            }
            terms.push((col, x));
        }
        terms.retain(|&(_, v)| v != 0.);
        let row = lp.add_row(..=rhs, terms);
        self.add(z, t, row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn trial(mut seed: u64, delta: bool, elastic: f64) -> f64 {
        let mut pick = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as usize) % n
        };
        let mut p = Program {
            tiers: vec![2],
            ops: vec![],
            outputs: vec![],
        };
        let n = 24;
        p.ops.resize(
            n - 1,
            sutro16::Op {
                code: Code::Copy,
                a: 0,
                b: 0,
            },
        );
        let mut prices = Prices::new(&p, &[(0, n, 1)]).unwrap();
        prices.all = true;
        if delta {
            prices.differences = Some(Default::default());
        }
        let mut model = ColProblem::new();
        let mut later = vec![];
        for z in 1..=prices.k {
            let mut last = 0;
            for t in 0..n {
                let b = pick(2 * z) as i32;
                prices.space[z][t] = b;
                if pick(4) == 0 {
                    let cap = if delta { b - last } else { b };
                    let row = model.add_row(cap..=cap);
                    let cost = pick(10) as f64 * 0.25;
                    if !delta {
                        model.add_column(-cost, 0.., [(row, 1.)]);
                    }
                    prices.add(z, t, row);
                    prices.start.push(cost);
                    last = b;
                } else {
                    later.push((z, t));
                }
            }
        }
        let mut lp = model.optimise(Sense::Maximise);
        lp.make_quiet();
        lp.set_option("threads", 1);
        prices.bind_slacks(&mut lp);
        prices.stabilize(&mut lp, elastic);
        let mut by = vec![vec![]; prices.k + 1];
        // Add columns before, during and after cut separation.
        for batch in 0..4 {
            for _ in 0..31 {
                let mut terms = vec![];
                let mut edges = vec![];
                for z in 1..=prices.k {
                    let mut a = pick(7);
                    while a < n {
                        let b = (a + 1 + pick(10)).min(n);
                        let d = if pick(4) > 0 { 1. } else { -1. };
                        prices.add_interval(&mut terms, z, a, b, d);
                        edges.push((z, a, b, d));
                        a = b + pick(5);
                    }
                }
                prices.merge(&mut terms, 0);
                assert_eq!(
                    terms
                        .iter()
                        .map(|t| t.0)
                        .collect::<std::collections::HashSet<_>>()
                        .len(),
                    terms.len()
                );
                let x = lp.add_col(pick(17) as f64, 0..=1, terms);
                for (z, a, b, d) in edges {
                    by[z].push((x, a, b, d));
                }
            }
            if batch == 3 {
                break;
            }
            let amount = later.len().div_ceil(3 - batch);
            for _ in 0..amount {
                let (z, t) = later.swap_remove(pick(later.len()));
                if delta {
                    prices.delta_cut(&mut lp, z, t, &by[z]);
                } else {
                    let row = lp.add_row(
                        ..=prices.space[z][t],
                        by[z]
                            .iter()
                            .filter_map(|&(col, a, b, w)| (a <= t && t < b).then_some((col, w))),
                    );
                    prices.add(z, t, row);
                }
            }
        }
        let result = lp.solve();
        assert_eq!(result.status(), HighsModelStatus::Optimal);
        let mut dual = result.get_solution().dual_rows().to_vec();
        prices.recover_rents(&mut dual);
        for (i, &v) in dual.iter().enumerate() {
            assert!(v + prices.start.get(i).copied().unwrap_or(0.) >= -1e-7);
        }
        result.objective_value()
    }
    #[test]
    fn differences_and_dense_rows_agree() {
        for seed in 0..40 {
            let sigma = if seed % 2 == 0 { 0. } else { 0.02 };
            let direct = trial(seed, false, sigma);
            let sparse = trial(seed, true, sigma);
            assert!(
                (direct - sparse).abs() < 1e-6,
                "{seed}: {direct} vs {sparse}"
            );
        }
    }
}
