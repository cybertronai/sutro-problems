//! An allocation inside a window is a path cover. A value may reuse the
//! slot of an older value when its producer follows every read of the
//! older value, including the last read by that producer itself. We need
//! only a total order and the matching between old slots and new births.
//!
//! If the assignment and total order are integral, matching variables
//! may be continuous. The incoming and outgoing endpoints at each tier
//! form a bipartite graph. Its maximum matching is integral, so a feasible
//! fractional cover always admits a physical colouring with the same cap.
use crate::bindings::Bindings;
use crate::model::Event;
use crate::{Bounds, Config, Life, N, Z};
use highs::{Col, RowProblem};
use sutro16::{Code, Program};

struct Node {
    v: usize,
    birth: Option<usize>,
    readers: Option<u32>,
    tiers: Vec<(usize, Col)>,
}
pub struct Paths {
    pub bindings: Bindings,
    lo: usize,
    hi: usize,
    reads: Vec<u32>,
    precedes: Vec<u32>,
    earlier: Vec<Vec<Col>>,
    nodes: Vec<Node>,
}
impl Paths {
    pub fn new(
        db: &mut RowProblem,
        p: &Program,
        (lo, hi): Bounds,
        c: &Config,
        roles: &crate::roles::Roles,
    ) -> Result<Self, String> {
        let n = hi.saturating_sub(lo);
        if !(2..=32).contains(&n) || hi > p.ops.len() {
            return Err("order region must span 2–32 instructions".into());
        }
        let bindings = Bindings::new(db, p, (lo, hi), c, roles)?;
        let mut reads = vec![0u32; N + hi];
        let mut precedes = vec![0u32; n];
        for (i, op) in p.ops[lo..hi].iter().enumerate() {
            // Don't invert a pair of instructions originally separated by
            // more than span. This implies displacement at most span.
            for j in 0..i.saturating_sub(c.span) {
                precedes[i] |= 1 << j;
            }
            for (k, v) in [op.a, op.b].into_iter().enumerate() {
                if k == 1 && op.code == Code::Copy {
                    break;
                }
                if bindings.affected[i][k] {
                    continue;
                }
                reads[v] |= 1 << i;
                if v >= lo + N {
                    let j = v - lo - N;
                    precedes[i] |= precedes[j] | 1 << j;
                }
            }
        }
        let mut earlier = vec![Vec::new(); n];
        for i in 0..n {
            for j in 0..n {
                let forced = precedes[j] >> i & 1 != 0;
                let forbidden = i == j || precedes[i] >> j & 1 != 0;
                let cost = if j < i { c.tie * 0.1 } else { 0. };
                let x = db.add_column_with_integrality(
                    cost,
                    i32::from(forced)..=i32::from(!forbidden),
                    c.integer && i < j && !forced,
                );
                earlier[i].push(x);
                if j < i {
                    db.add_row(1..=1, [(x, 1.), (earlier[j][i], 1.)]);
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                for k in 0..j {
                    // Forbid both directed triangles in one row.
                    db.add_row(
                        1..=2,
                        [
                            (earlier[i][j], 1.),
                            (earlier[j][k], 1.),
                            (earlier[k][i], 1.),
                        ],
                    );
                }
            }
        }
        bindings.precede(db, &earlier, lo);
        Ok(Self {
            bindings,
            lo,
            hi,
            reads,
            precedes,
            earlier,
            nodes: vec![],
        })
    }
    pub fn add(
        &mut self,
        db: &mut RowProblem,
        v: usize,
        (a, b, _): Life,
        old: usize,
        menu: &[(usize, Col)],
    ) {
        let keep = db.add_column(0., 0..=1);
        let mut tiers = vec![(old, keep)];
        tiers.extend_from_slice(menu);
        db.add_row(1..=1, tiers.iter().map(|&(_, col)| (col, 1.)));
        self.conditional(v, a, b, tiers);
    }
    pub fn conditional(&mut self, v: usize, a: usize, b: usize, tiers: Vec<(usize, Col)>) {
        self.nodes.push(Node {
            v,
            birth: (a > self.lo).then(|| a - 1 - self.lo),
            readers: (b <= self.hi).then_some(self.reads[v]),
            tiers,
        });
    }
    pub fn cover(&self, db: &mut RowProblem, events: &mut [Vec<Event>]) -> usize {
        // The global model still enforces the two exterior boundary cuts.
        // On every interior cut, reserve one slot per local path.
        let mut columns = 0;
        let mut contribute = |z: usize, col: Col, delta: f64| {
            events[z].push(Event {
                t: self.lo + 1,
                col,
                delta,
            });
            events[z].push(Event {
                t: self.hi,
                col,
                delta: -delta,
            });
        };
        let mut inbound = vec![vec![vec![]; Z]; self.nodes.len()];
        let mut outbound = inbound.clone();
        for (i, node) in self.nodes.iter().enumerate() {
            for &(z, col) in &node.tiers {
                contribute(z, col, 1.);
            }
            let Some(readers) = node.readers else {
                continue;
            };
            for (j, target) in self.nodes.iter().enumerate() {
                let Some(birth) = target.birth else { continue };
                if i == j {
                    continue;
                }
                let mut needed = readers & !(1 << birth) & !self.precedes[birth];
                if (0..self.earlier.len())
                    .any(|k| needed >> k & 1 != 0 && self.precedes[k] >> birth & 1 != 0)
                {
                    continue;
                }
                let mut group = vec![];
                for &(z, _) in &node.tiers {
                    if !target.tiers.iter().any(|&(t, _)| t == z) {
                        continue;
                    }
                    let reuse = db.add_column(0., 0..=1);
                    contribute(z, reuse, -1.);
                    inbound[j][z].push((reuse, 1.));
                    outbound[i][z].push((reuse, 1.));
                    group.push((reuse, 1.));
                    columns += 1;
                }
                if !group.is_empty() {
                    for &(reader, edge) in &self.bindings.optional[node.v] {
                        if reader != birth && self.precedes[birth] >> reader & 1 == 0 {
                            db.add_row(
                                ..=1,
                                group
                                    .iter()
                                    .copied()
                                    .chain([(edge, 1.), (self.earlier[reader][birth], -1.)]),
                            );
                        }
                    }
                }
                while needed != 0 && !group.is_empty() {
                    let k = needed.trailing_zeros() as usize;
                    needed &= needed - 1;
                    db.add_row(
                        ..=0,
                        group.iter().copied().chain([(self.earlier[k][birth], -1.)]),
                    );
                }
            }
        }
        for (i, node) in self.nodes.iter().enumerate() {
            for &(z, col) in &node.tiers {
                for arcs in [&mut inbound[i][z], &mut outbound[i][z]] {
                    if !arcs.is_empty() {
                        arcs.push((col, -1.));
                        db.add_row(..=0, arcs.as_slice());
                    }
                }
            }
        }
        columns
    }
    pub fn decode(&self, values: &[f64]) -> Option<Vec<usize>> {
        let mut order = vec![usize::MAX; self.hi - self.lo];
        for (i, row) in self.earlier.iter().enumerate() {
            let mut count = 0;
            for c in row {
                let x = values[c.index()];
                if (x - x.round()).abs() > 1e-6 {
                    return None;
                }
                count += usize::from(x > 0.5);
            }
            order[self.hi - self.lo - 1 - count] = self.lo + i;
        }
        (!order.contains(&usize::MAX)).then_some(order)
    }
}
