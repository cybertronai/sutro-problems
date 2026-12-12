//! Retier a provisional graph whose incumbent assignment is infeasible.
//! Each unit of forward flow is one address in the cheap tier. An
//! occupied interval earns its read count. A gap edge may carry only
//! the number of unoccupied addresses across both tiers combined, so
//! each solution also respects the expensive tier's finite capacity.
use crate::{Trace, NIL, T};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

#[derive(Clone, Copy)]
struct Arc {
    to: usize,
    reverse: usize,
    cost: i64,
    cap: usize,
}
pub(super) struct Network {
    edges: Vec<Vec<Arc>>,
}
impl Network {
    pub(super) fn new(n: usize) -> Self {
        Self {
            edges: vec![vec![]; n],
        }
    }
    pub(super) fn full(&self, (u, j): (usize, usize)) -> bool {
        self.edges[u][j].cap == 0
    }
    pub(super) fn connect(&mut self, a: usize, b: usize, cost: i64, cap: usize) -> usize {
        let i = self.edges[a].len();
        let j = self.edges[b].len();
        self.edges[a].push(Arc {
            to: b,
            reverse: j,
            cost,
            cap,
        });
        self.edges[b].push(Arc {
            to: a,
            reverse: i,
            cost: -cost,
            cap: 0,
        });
        i
    }
    pub(super) fn fill(&mut self, mut amount: usize) -> bool {
        let n = self.edges.len();
        if n < 2 {
            return false;
        }
        let mut potential = vec![0i64; n];
        // Forward edges form a DAG before the first augmentation.
        for u in 0..n {
            for e in &self.edges[u] {
                if e.cap > 0 {
                    potential[e.to] = potential[e.to].min(potential[u] + e.cost)
                }
            }
        }
        let mut dist = vec![i64::MAX; n];
        let mut prior = vec![(NIL, NIL); n];
        let mut heap = BinaryHeap::new();
        while amount > 0 {
            dist.fill(i64::MAX);
            dist[0] = 0;
            heap.push(Reverse((0, 0usize)));
            while let Some(Reverse((d, u))) = heap.pop() {
                if d != dist[u] {
                    continue;
                }
                for (j, e) in self.edges[u].iter().enumerate() {
                    if e.cap == 0 {
                        continue;
                    }
                    let price = e.cost + potential[u] - potential[e.to];
                    debug_assert!(price >= 0);
                    let h = d + price;
                    if h < dist[e.to] {
                        dist[e.to] = h;
                        prior[e.to] = (u, j);
                        heap.push(Reverse((h, e.to)));
                    }
                }
            }
            if dist[n - 1] == i64::MAX {
                return false;
            }
            for (p, &d) in potential.iter_mut().zip(&dist) {
                if d != i64::MAX {
                    *p += d
                }
            }
            let mut k = amount;
            let mut v = n - 1;
            while v != 0 {
                let (u, j) = prior[v];
                k = k.min(self.edges[u][j].cap);
                v = u;
            }
            amount -= k;
            v = n - 1;
            while v != 0 {
                let (u, j) = prior[v];
                let rev = self.edges[u][j].reverse;
                self.edges[u][j].cap -= k;
                self.edges[v][rev].cap += k;
                v = u;
            }
        }
        true
    }
}
pub struct Fix {
    pub pair: (usize, usize),
    pub edits: Vec<(usize, usize)>,
    pub savings: i32,
}
fn fit(variables: &[(usize, usize, usize, usize, usize)], a: usize, b: usize) -> Option<Fix> {
    fit_scored(variables, a, b, |_, _| 0)
}
/// Minimize the integer read bill on a pair of tiers. Among its global
/// minima maximize the sum of preferences in the cheaper tier. Give
/// one signed weight per SSA value, or pass an empty slice to maximize
/// the number of values reassigned relative to the incumbent.
pub fn ranked(t: &Trace<'_>, a: usize, b: usize, weights: &[i16]) -> Option<Fix> {
    if a == 0 || a >= b || b >= T || (!weights.is_empty() && weights.len() != t.live.len()) {
        return None;
    }
    let variables = t
        .live
        .iter()
        .enumerate()
        .filter_map(|(id, &(s, e, w))| {
            let z = t.p.tiers[id];
            (z == a || z == b).then_some((id, s, e, w, z))
        })
        .collect::<Vec<_>>();
    fit_scored(&variables, a, b, |id, z| {
        if weights.is_empty() {
            if z == a {
                -1
            } else {
                1
            }
        } else {
            weights[id] as i64
        }
    })
}
fn fit_scored(
    variables: &[(usize, usize, usize, usize, usize)],
    a: usize,
    b: usize,
    weight: impl Fn(usize, usize) -> i64,
) -> Option<Fix> {
    // No change in secondary preference can outweigh one read.
    let unit = 1 + variables
        .iter()
        .map(|&(id, _, _, _, z)| weight(id, z).abs())
        .sum::<i64>();
    let mut time = vec![];
    for &(_, x, y, _, _) in variables {
        time.extend([x, y])
    }
    time.sort_unstable();
    time.dedup();
    if time.len() < 2 {
        return None;
    }
    let mut graph = Network {
        edges: vec![vec![]; time.len()],
    };
    let mut demand = vec![0i32; time.len()];
    let mut selected = vec![];
    for &(id, x, y, w, z) in variables {
        let l = time.binary_search(&x).unwrap();
        let r = time.binary_search(&y).unwrap();
        demand[l] += 1;
        demand[r] -= 1;
        let edge = graph.connect(l, r, -(w as i64) * unit - weight(id, z), 1);
        selected.push((l, edge, id, w, z));
    }
    let mut slots = (2 * a + 2 * b - 2) as i32;
    for (i, &n) in demand[..time.len() - 1].iter().enumerate() {
        slots -= n;
        if slots < 0 {
            return None;
        }
        if slots > 0 {
            graph.connect(i, i + 1, 0, slots as usize);
        }
    }
    if !graph.fill(2 * a - 1) {
        return None;
    }
    let mut edits = vec![];
    let mut savings = 0;
    for (u, j, id, w, old) in selected {
        let z = if graph.edges[u][j].cap == 0 { a } else { b };
        if z != old {
            savings += (old as i32 - z as i32) * w as i32;
            edits.push((id, z));
        }
    }
    Some(Fix {
        pair: (a, b),
        edits,
        savings,
    })
}
type Excess = (usize, usize, usize);
pub(super) fn best(
    t: &Trace<'_>,
    bad: &[Excess],
    width: usize,
    consider: &[super::Switch],
    tests: &mut usize,
    mask: usize,
) -> Option<super::aliases::Plan> {
    let &(_, _, z) = bad.iter().max_by_key(|&&(a, b, _)| b - a)?;
    let mut peers = (z.saturating_sub(width).max(1)..=z.saturating_add(width).min(T - 1))
        .collect::<BTreeSet<_>>();
    for &(a, b, w) in bad {
        for s in consider {
            if let Some((l, r, u, y)) = s.impact {
                if u == z && w == z && b > l && a < r {
                    peers.insert(y);
                }
            }
        }
    }
    let mut best = None;
    let mut priority = None;
    for y in peers {
        if y == z
            || bad.iter().any(|&(a, b, u)| {
                (u == z || u == y) && t.free[a..b].iter().any(|f| f[z] + f[y] < 0)
            })
        {
            continue;
        }
        let (lo, hi) = (z.min(y), z.max(y));
        *tests += 1;
        let candidate = if mask & super::ALIASES != 0 {
            super::aliases::ranked(t, lo, hi, &[], 0)
        } else if mask & super::DOTS != 0 {
            super::dots::ranked(t, lo, hi, &[], 0).map(Into::into)
        } else {
            let variables = t
                .live
                .iter()
                .enumerate()
                .filter_map(|(id, &(s, e, w))| {
                    let tier = t.p.tiers[id];
                    (tier == lo || tier == hi).then_some((id, s, e, w, tier))
                })
                .collect::<Vec<_>>();
            fit(&variables, lo, hi).map(|p| {
                super::aliases::Plan::from(super::dots::Plan {
                    pair: p.pair,
                    edits: p.edits,
                    savings: p.savings,
                    reads: vec![],
                })
            })
        };
        if let Some(v) = candidate {
            let rank = (
                v.savings,
                bad.iter().filter(|v| v.2 == y).count(),
                Reverse(v.edits.len()),
            );
            if priority.is_none_or(|p| rank > p) {
                priority = Some(rank);
                best = Some(v)
            }
        }
    }
    best
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_bounds_match_exhaustive_enumeration() {
        let mut rng = 30586u64;
        for i in 0..200 {
            let lo = i % 2 + 1;
            let hi = lo + 1;
            let v = (0..9)
                .map(|id| {
                    rng = super::super::search::mix(rng);
                    let a = rng as usize % 8;
                    let b = a + 1 + (rng >> 4) as usize % 6;
                    let w = 1 + (rng >> 13) as usize % 10;
                    let z = lo + (rng >> 26) as usize % 2;
                    (id, a, b, w, z)
                })
                .collect::<Vec<_>>();
            let optimum = (0usize..1 << v.len())
                .filter_map(|mask| {
                    let mut slots = [[2 * lo - 1, 2 * hi - 1]; 16];
                    let mut gain = 0;
                    let mut secondary = 0;
                    for &(id, a, b, w, z) in &v {
                        let j = mask >> id & 1;
                        for row in &mut slots[a..b] {
                            row[j] = row[j].checked_sub(1)?;
                        }
                        gain += (z as i32 - (lo + j) as i32) * w as i32;
                        if j == 0 {
                            secondary += (id as i64 - 4) * 12_345
                        }
                    }
                    Some((gain, secondary))
                })
                .max();
            assert_eq!(fit(&v, lo, hi).map(|x| x.savings), optimum.map(|x| x.0));
            let weighted = fit_scored(&v, lo, hi, |id, _| (id as i64 - 4) * 12_345).map(|x| {
                let mut secondary = 0;
                for &(id, _, _, _, z) in &v {
                    if x.edits.iter().find(|e| e.0 == id).map_or(z, |e| e.1) == lo {
                        secondary += (id as i64 - 4) * 12_345
                    }
                }
                (x.savings, secondary)
            });
            assert_eq!(weighted, optimum);
        }
    }
}
