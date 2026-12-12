//! Insert one or two currently unavailable time arcs. Every strictly
//! improving cycle must include at least one arc with negative reduced
//! cost. Enumerate these anchors. Distances from the end of the anchor
//! and into its start then price every second insertion, possibly far
//! away. A simple cycle can overdraw only the inserted time intervals.
use super::{Graph, Trace, NIL};
use crate::routes::unlock::{Counts, Cycle, Options};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
pub(super) mod relief;

#[derive(Clone, Copy)]
struct Link {
    start: usize,
    stop: usize,
    credit: i32,
    bad: (usize, usize, usize),
}
struct Search {
    heap: BinaryHeap<Reverse<(i32, usize)>>,
    dist: Vec<i32>,
    prev: Vec<usize>,
    touched: Vec<usize>,
    closed: Vec<usize>,
}
impl Search {
    fn new(n: usize) -> Self {
        Self {
            heap: BinaryHeap::new(),
            dist: vec![i32::MAX; n],
            prev: vec![NIL; n],
            touched: vec![],
            closed: vec![],
        }
    }
    fn from<const BACK: bool>(&mut self, g: &Graph, start: usize, budget: usize, cap: i32) {
        self.heap.clear();
        self.closed.clear();
        for v in self.touched.drain(..) {
            self.dist[v] = i32::MAX
        }
        self.dist[start] = 0;
        self.prev[start] = NIL;
        self.heap.push(Reverse((0, start)));
        self.touched.push(start);
        while let Some(Reverse((d, v))) = self.heap.pop() {
            if self.dist[v] != d {
                continue;
            }
            self.closed.push(v);
            if self.closed.len() >= budget {
                break;
            }
            let edges = if BACK { &g.incoming[v] } else { &g.outgoing[v] };
            for &j in edges {
                let edge = g.arcs[j];
                let w = if BACK { edge.u } else { edge.v };
                let p = d + edge.reduced;
                if p > cap || p >= self.dist[w] {
                    continue;
                }
                if self.dist[w] == i32::MAX {
                    self.touched.push(w)
                }
                self.dist[w] = p;
                self.prev[w] = j;
                self.heap.push(Reverse((p, w)));
            }
        }
    }
    fn append<const BACK: bool>(
        &self,
        g: &Graph,
        mut v: usize,
        flips: &mut Vec<usize>,
        seen: &mut [usize],
        mark: usize,
    ) -> bool {
        loop {
            if seen[v] == mark {
                return false;
            }
            seen[v] = mark;
            if self.prev[v] == NIL {
                return true;
            }
            let a = g.arcs[self.prev[v]];
            if a.id != NIL {
                flips.push(a.id)
            }
            v = if BACK { a.v } else { a.u };
        }
    }
}

impl Graph {
    // A skip across several consecutive time arcs can use some free
    // capacity or return via an arc in the opposite direction. Trim
    // each nominal interval to the first and last actual overload.
    fn excess(&self, t: &Trace<'_>, ids: &[usize], edge: Link) -> Option<(usize, usize, usize)> {
        let (start, end, z) = edge.bad;
        let bad = |cut: usize| {
            let mut available = t.free[cut][z] as i32;
            for &id in ids {
                let (s, e, _) = t.live[id];
                if s <= cut && cut < e {
                    available += if t.p.tiers[id] == z { 1 } else { -1 };
                }
            }
            available < 0
        };
        let a = (start..end).find(|&v| bad(v))?;
        let b = (a..end).rev().find(|&v| bad(v))?;
        Some((a, b + 1, z))
    }

    pub(in crate::routes) fn unlock(
        &self,
        t: &Trace<'_>,
        c: Options,
        counts: &mut Counts,
        res: &mut Vec<Cycle>,
    ) {
        let n = self.time.len();
        let mut anchors = vec![];
        let mut by_start = vec![vec![]; n];
        let mut best = 0;
        // Never allow an overdraw at cut zero or the final output read.
        for i in 1..n - 1 {
            let from = self.time[i];
            for j in i + 1..=i.saturating_add(c.hops).min(n - 1) {
                let to = self.time[j];
                if to > t.p.ops.len() || to - from > c.length {
                    break;
                }
                for (tier, u, v) in [(self.lo, i, j), (self.hi, j, i)] {
                    if t.free[from][tier] != 0 || t.free[to - 1][tier] != 0 {
                        continue;
                    }
                    let credit = self.d[v] - self.d[u];
                    let link = Link {
                        start: u,
                        stop: v,
                        credit,
                        bad: (from, to, tier),
                    };
                    by_start[u].push(link);
                    if credit > 0 {
                        anchors.push(link);
                        best = best.max(credit)
                    }
                }
            }
        }
        let mut left = Search::new(n);
        let mut right = Search::new(n);
        let mut stamp = 0;
        let mut mark = vec![0; n];
        for a in anchors {
            let cap = a.credit - 1 + if c.mask & 2 != 0 { best } else { 0 };
            counts.anchors += 1;
            left.from::<false>(self, a.stop, c.budget, cap);
            counts.visited += left.closed.len();
            if c.mask & 1 != 0 && left.dist[a.start] < a.credit {
                let mut ids = vec![];
                stamp += 1;
                if left.append::<false>(self, a.start, &mut ids, &mut mark, stamp)
                    && ids.len() >= c.min_flips
                {
                    ids.sort_unstable();
                    if let Some(bad) = self.excess(t, &ids, a) {
                        res.push(Cycle {
                            lo: self.lo,
                            hi: self.hi,
                            ids,
                            gain: a.credit - left.dist[a.start],
                            bad: vec![bad],
                        });
                    }
                }
            }
            if c.mask & 2 == 0 {
                continue;
            }
            right.from::<true>(self, a.start, c.budget, cap);
            counts.visited += right.closed.len();
            for &s in &left.closed {
                for &b in &by_start[s] {
                    // Either anchor may qualify as the second link.
                    if (a.bad.0 < b.bad.1 && b.bad.0 < a.bad.1)
                        || b.bad.0.abs_diff(a.bad.0) < c.separation
                    {
                        continue;
                    }
                    let mid = a.credit + b.credit - left.dist[s];
                    if right.dist[b.stop] >= mid {
                        continue;
                    }
                    let mut ids = Vec::new();
                    stamp += 1;
                    if !left.append::<false>(self, b.start, &mut ids, &mut mark, stamp)
                        || !right.append::<true>(self, b.stop, &mut ids, &mut mark, stamp)
                        || ids.len() < c.min_flips
                    {
                        continue;
                    }
                    let Some(x) = self.excess(t, &ids, a) else {
                        continue;
                    };
                    let Some(y) = self.excess(t, &ids, b) else {
                        continue;
                    };
                    let mut bad = vec![x, y];
                    bad.sort_unstable();
                    ids.sort_unstable();
                    res.push(Cycle {
                        lo: self.lo,
                        hi: self.hi,
                        ids,
                        gain: mid - right.dist[b.stop],
                        bad,
                    });
                }
            }
        }
    }
}
