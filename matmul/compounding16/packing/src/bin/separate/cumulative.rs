//! An occupancy run [a,b) contributes just P(b)-P(a) to the cost.
//! P(t) is cumulative rent through the last saturated cut before t.
//! Add P columns lazily, bracketing each new value between its neighbours.
//! Warm starts are penalized by sum |p-p0| over the individual rents p.
//! Up to a constant this is P(end) + 2 sum max(p0-p,0).
use super::{BTreeMap, Col, Instance, Model, Row, EPS, UNIT};

pub(super) struct Cumulative {
    at: Vec<Vec<usize>>,
    points: Vec<BTreeMap<usize, Col>>,
    horizon: usize,
}

impl Cumulative {
    pub fn new(model: &mut Model, inst: &Instance, warm: &[Vec<f64>]) -> Self {
        let n = inst.horizon;
        let mut at = vec![vec![0; n + 1]; inst.k + 2];
        let mut points = vec![BTreeMap::new(); inst.k + 2];
        for z in 1..=inst.k {
            for t in 0..n {
                at[z][t + 1] = if inst.full[z][t] { t + 1 } else { at[z][t] };
            }
            if at[z][n] > 0 {
                points[z].insert(at[z][n], model.add_col(1., 0.., []));
            }
        }
        let mut s = Self {
            at,
            points,
            horizon: n,
        };
        for (z, row) in warm.iter().enumerate().take(inst.k + 1).skip(1) {
            for (t, w) in row.windows(2).enumerate() {
                let desired = w[1] - w[0];
                if desired > 0. {
                    let before = s.point(model, z, t);
                    let after = s
                        .point(model, z, t + 1)
                        .expect("positive rent on a full cut");
                    let slack = model.add_col(2., 0.., []);
                    let mut terms = vec![(after, 1.), (slack, 1.)];
                    if let Some(col) = before {
                        terms.push((col, -1.));
                    }
                    model.add_row(desired.., terms);
                }
            }
        }
        s
    }
    fn point(&mut self, model: &mut Model, z: usize, t: usize) -> Option<Col> {
        let id = self.at[z][t];
        if id == 0 {
            return None;
        }
        let group = &mut self.points[z];
        if let Some(&v) = group.get(&id) {
            return Some(v);
        }
        let hi = *group.range(id..).next().unwrap().1;
        let value = model.add_col(0., 0.., []);
        model.add_row(0.., [(hi, 1.), (value, -1.)]);
        if let Some((_, &lo)) = group.range(..id).next_back() {
            model.add_row(0.., [(value, 1.), (lo, -1.)]);
        }
        group.insert(id, value);
        Some(value)
    }
    pub fn impose(&mut self, model: &mut Model, row: &Row, loss: Col) {
        let mut expr = BTreeMap::new();
        for &(z, a, b, d) in &row.cells {
            for (t, mult) in [(a, -d), (b, d)] {
                if let Some(v) = self.point(model, z, t) {
                    expr.entry(v.index()).or_insert((v, 0)).1 += mult;
                }
            }
        }
        let terms = expr
            .into_values()
            .filter(|x| x.1 != 0)
            .map(|(v, d)| (v, d as f64))
            .chain([(loss, 1.)]);
        model.add_row(row.saving.., terms);
    }
    pub fn size(&self) -> usize {
        self.points.iter().map(|p| p.len()).sum()
    }
    pub fn table(&self, values: &[f64]) -> Vec<Vec<i64>> {
        let mut prefix = vec![vec![0; self.horizon + 1]; self.points.len()];
        for (z, group) in self.points.iter().enumerate() {
            let mut last = 0;
            let mut value = 0.0f64;
            for (&t, col) in group {
                prefix[z][last..t].fill((value * UNIT as f64).round() as i64);
                last = t;
                let x = values[col.index()];
                assert!(x >= value - EPS && x < 1e6, "nonmonotone rents");
                value = value.max(x);
            }
            prefix[z][last..].fill((value * UNIT as f64).round() as i64);
        }
        prefix
    }
}
