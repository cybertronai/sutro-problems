//! Force one interval to change tier. Closing its residual arc with
//! a shortest return path gives its minimum possible price increment.
//! Among ties, minimize the number of changed variables. A simple
//! residual cycle uses each slack arc at most once.
use super::{mix, Trace};
use crate::parity::marginal::Prices;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const SLACK: usize = usize::MAX;
type Length = (usize, usize, u64);

#[derive(Clone, Copy, Debug)]
struct Arc {
    to: usize,
    id: usize,
    reduced: usize,
    jitter: u64,
}
pub(super) struct Graph {
    rows: Vec<Vec<Arc>>,
    origin: Vec<Option<(usize, Arc)>>,
    dist: Vec<Length>,
    previous: Vec<(usize, usize)>,
    queue: BinaryHeap<Reverse<(Length, usize)>>,
}
impl Graph {
    pub fn new(t: &Trace<'_>, [z, w]: [usize; 2], seed: u64) -> Result<Option<Self>, String> {
        let mut dual = Prices::new(t.p, z, w)?;
        if dual.gap != 0 {
            dual = Prices::smooth_span(t.p, z, w)?;
            if dual.gap != 0 {
                return Ok(None);
            }
        }
        let mut cuts = vec![];
        for (u, &k) in t.p.tiers.iter().enumerate() {
            if k == z || k == w {
                let (s, e, _) = t.live[u];
                cuts.extend([s, e]);
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        let n = cuts.len();
        let mut index = vec![SLACK; t.p.ops.len() + 2];
        for (j, &k) in cuts.iter().enumerate() {
            index[k] = j
        }
        let mut rows = vec![vec![]; n];
        let mut origin = vec![None; t.live.len()];
        let height = |i: usize| dual.low[i] - dual.high[i];
        let mut valid = true;
        let mut add = |a: usize, b: usize, cost: i32, id: usize| {
            let reduced = cost + height(a) - height(b);
            if reduced < 0 {
                valid = false;
                return;
            }
            let edge = Arc {
                to: index[b],
                id,
                reduced: reduced as usize,
                jitter: if seed == 0 {
                    0
                } else {
                    mix(seed ^ (a as u64) << 32 ^ b as u64 ^ id as u64) & 65535
                },
            };
            rows[index[a]].push(edge);
            if id != SLACK {
                origin[id] = Some((index[a], edge))
            }
        };
        for (v, &k) in t.p.tiers.iter().enumerate() {
            if k != z && k != w {
                continue;
            }
            let (s, e, reads) = t.live[v];
            let charge = ((w - z) * reads) as i32;
            if k == z {
                add(s, e, charge, v)
            } else {
                add(e, s, -charge, v)
            }
        }
        for ww in cuts.windows(2) {
            let (a, b) = (ww[0], ww[1]);
            if t.free[a][z] > 0 {
                add(a, b, 0, SLACK)
            }
            if t.free[a][w] > 0 {
                add(b, a, 0, SLACK)
            }
        }
        if !valid {
            return Ok(None);
        }
        Ok(Some(Self {
            rows,
            origin,
            dist: vec![(0, 0, 0); n],
            previous: vec![(0, 0); n],
            queue: BinaryHeap::new(),
        }))
    }

    pub fn force(
        &mut self,
        v: usize,
        debt: usize,
        skip: Option<usize>,
    ) -> Option<(usize, Vec<usize>)> {
        let (target, first) = self.origin[v]?;
        if first.reduced > debt {
            return None;
        }
        self.queue.clear();
        self.dist.fill((usize::MAX, 0, 0));
        self.dist[first.to] = (first.reduced, 1, 0);
        self.queue.push(Reverse((self.dist[first.to], first.to)));
        while let Some(Reverse((d, current))) = self.queue.pop() {
            if self.dist[current] != d {
                continue;
            }
            if current == target {
                let mut found = vec![v];
                let mut at = target;
                while at != first.to {
                    let (prev, id) = self.previous[at];
                    if id != SLACK {
                        found.push(id)
                    }
                    at = prev;
                }
                found.sort_unstable();
                return Some((d.0, found));
            }
            for edge in &self.rows[current] {
                if skip == Some(edge.id) {
                    continue;
                }
                let k = (
                    d.0 + edge.reduced,
                    d.1 + usize::from(edge.id != SLACK),
                    d.2 + edge.jitter,
                );
                if k.0 <= debt && k < self.dist[edge.to] {
                    self.dist[edge.to] = k;
                    self.previous[edge.to] = (current, edge.id);
                    self.queue.push(Reverse((k, edge.to)));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn return_paths_observe_budget_size_and_forbidden_companions() {
        let arc = |to, id, reduced| Arc {
            to,
            id,
            reduced,
            jitter: 0,
        };
        let first = arc(1, 0, 1);
        let mut g = Graph {
            rows: vec![
                vec![first],
                vec![arc(0, 1, 1), arc(2, 2, 0), arc(3, 3, 0)],
                vec![arc(0, 4, 0)],
                vec![arc(0, SLACK, 0)],
            ],
            origin: vec![Some((0, first))],
            dist: vec![(0, 0, 0); 4],
            previous: vec![(0, 0); 4],
            queue: BinaryHeap::new(),
        };
        assert_eq!(g.force(0, 0, None), None);
        // A path through 3 costs one and moves only two variables.
        assert_eq!(g.force(0, 2, None), Some((1, vec![0, 3])));
        // Avoiding that companion needs a longer exchange at the same price.
        assert_eq!(g.force(0, 1, Some(3)), Some((1, vec![0, 2, 4])));
        g.rows[2].clear();
        assert_eq!(g.force(0, 1, Some(3)), None);
        assert_eq!(g.force(0, 2, Some(3)), Some((2, vec![0, 1])));
    }
}
