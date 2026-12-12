//! An operation has one bit per cut indicating whether it has finished.
//! Monotonicity and the prefix cardinality imply a permutation. A child
//! must wait for the preceding cut of each parent. Local lifetimes use
//! these bits and one global tier choice for all their occupied cuts.
use crate::model::Event;
use crate::{Bounds, Config, Life, Prices, N};
use highs::{Col, RowProblem};
use sutro16::{Code, Program};

pub struct Order {
    lo: usize,
    hi: usize,
    done: Vec<Vec<Col>>,
    readers: Vec<Vec<usize>>,
}
impl Order {
    pub fn new(
        db: &mut RowProblem,
        p: &Program,
        (lo, hi): Bounds,
        c: &Config,
    ) -> Result<Self, String> {
        let n = hi.saturating_sub(lo);
        if !(2..=32).contains(&n) || hi > p.ops.len() {
            return Err("order region must span 2–32 instructions".into());
        }
        let mut readers = vec![vec![]; N + hi];
        let mut before = vec![0u32; n];
        let mut after = vec![0u32; n];
        let mut deps = vec![];
        for (i, op) in p.ops[lo..hi].iter().enumerate() {
            for (k, v) in [op.a, op.b].into_iter().enumerate() {
                if k == 1 && op.code == Code::Copy {
                    break;
                }
                readers[v].push(i);
                if v >= lo + N {
                    let j = v - lo - N;
                    deps.push((j, i));
                    before[i] |= before[j] | 1 << j;
                }
            }
        }
        for &(j, i) in deps.iter().rev() {
            after[j] |= after[i] | 1 << i;
        }
        let mut done = Vec::new();
        for i in 0..n {
            let first = (before[i].count_ones() as usize + 1).max((i + 1).saturating_sub(c.span));
            let last = (n - after[i].count_ones() as usize).min(i + 1 + c.span);
            let mut row = vec![];
            for cut in 0..=n {
                let a = i32::from(cut >= last);
                let b = i32::from(cut >= first);
                let tie = if cut <= i { c.tie * 0.1 } else { -c.tie * 0.1 };
                let col = db.add_column_with_integrality(tie, a..=b, c.integer && a != b);
                if cut != 0 {
                    db.add_row(0.., [(col, 1.), (row[cut - 1], -1.)]);
                }
                row.push(col);
            }
            done.push(row);
        }
        for t in 1..n {
            db.add_row(t as i32..=t as i32, done.iter().map(|r| (r[t], 1.)));
        }
        for (j, i) in deps {
            for t in 1..=n {
                db.add_row(..=0, [(done[i][t], 1.), (done[j][t - 1], -1.)]);
            }
        }
        Ok(Self {
            lo,
            hi,
            readers,
            done,
        })
    }

    pub fn touches((lo, hi): Bounds, (a, b, _): Life) -> bool {
        (lo < a && a <= hi) || (lo < b && b <= hi)
    }

    pub fn occupancy(
        &self,
        db: &mut RowProblem,
        events: &mut [Vec<Event>],
        charges: Option<&Prices>,
        (v, (a, b, _), old): (usize, Life, usize),
        menu: &[(usize, Col)],
    ) {
        let n = self.hi - self.lo;
        for t in 1..n {
            let at = self.lo + t;
            let birth = (a > self.lo).then(|| self.done[a - 1 - self.lo][t]);
            let mut active = Vec::new();
            for (tier, choice) in
                std::iter::once((old, None)).chain(menu.iter().map(|&(z, k)| (z, Some(k))))
            {
                let rent = charges.map_or(0., |r| r.total((at, at + 1), tier));
                let y = db.add_column(rent, 0..=1);
                events[tier].push(Event {
                    t: at,
                    col: y,
                    delta: 1.,
                });
                events[tier].push(Event {
                    t: at + 1,
                    col: y,
                    delta: -1.,
                });
                if let Some(col) = choice {
                    db.add_row(..=0, [(y, 1.), (col, -1.)]);
                } else if !menu.is_empty() {
                    db.add_row(
                        ..=1,
                        std::iter::once((y, 1.)).chain(menu.iter().map(|&(_, x)| (x, 1.))),
                    );
                }
                active.push((y, 1.));
            }
            let mut diff = active.clone();
            if let Some(x) = birth {
                diff.push((x, -1.));
            }
            let rhs = i32::from(birth.is_none());
            if b > self.hi {
                db.add_row(rhs..=rhs, diff);
            } else if self.readers[v].len() == 1 {
                diff.push((self.done[self.readers[v][0]][t], 1.));
                db.add_row(rhs..=rhs, diff);
            } else {
                // A value remains live until every reader has issued.
                db.add_row(..=rhs, &diff);
                for &j in &self.readers[v] {
                    db.add_row(rhs.., diff.iter().copied().chain([(self.done[j][t], 1.)]));
                    active.push((self.done[j][t], 1.));
                }
                db.add_row(..=self.readers[v].len() as i32, active);
            }
        }
    }
    pub fn decode(&self, values: &[f64]) -> Option<Vec<usize>> {
        let mut order = vec![usize::MAX; self.hi - self.lo];
        for (i, row) in self.done.iter().enumerate() {
            if row
                .iter()
                .map(|x| values[x.index()])
                .any(|x| (x - x.round()).abs() > 1e-6)
            {
                return None;
            }
            let step = row.iter().position(|x| values[x.index()] > 0.5)?;
            order[step - 1] = self.lo + i;
        }
        (!order.contains(&usize::MAX)).then_some(order)
    }
    pub fn apply((lo, hi): Bounds, p: &mut Program, order: &[usize]) {
        let mut ids = (0..p.tiers.len()).collect::<Vec<_>>();
        let mut ops = vec![];
        let mut tiers = vec![];
        for (i, &j) in order.iter().enumerate() {
            ids[j + N] = lo + i + N;
            ops.push(p.ops[j]);
            tiers.push(p.tiers[j + N]);
        }
        p.ops[lo..hi].copy_from_slice(&ops);
        p.tiers[N + lo..N + hi].copy_from_slice(&tiers);
        for op in &mut p.ops[lo..] {
            op.a = ids[op.a];
            op.b = ids[op.b];
        }
        for v in &mut p.outputs {
            *v = ids[*v];
        }
    }
}
