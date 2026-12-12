//! A two-tier residual path whose ends lie inside one mutable window.
//! Every arc strictly between its ends lies outside the window. Keep
//! separate shortest paths for the different first and last arcs. This
//! distinguishes the entering operand or exiting value from a change
//! in the available slots that lasts for the whole window.
use super::{Counts, Options, Profile};
use crate::{Trace, NIL};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
pub(super) mod carriers;
mod unlock;
pub(super) use unlock::relief::Relief;

#[derive(Clone, Copy)]
struct Arc {
    u: usize,
    v: usize,
    reduced: i32,
    id: usize,
}

pub(super) struct Graph {
    lo: usize,
    hi: usize,
    time: Vec<usize>,
    arcs: Vec<Arc>,
    incoming: Vec<Vec<usize>>,
    outgoing: Vec<Vec<usize>>,
    d: Vec<i32>,
}
impl Graph {
    fn link(&mut self, u: usize, v: usize, cost: i32, id: usize) {
        let i = self.arcs.len();
        self.incoming[v].push(i);
        self.outgoing[u].push(i);
        self.arcs.push(Arc {
            u,
            v,
            reduced: cost,
            id,
        });
    }
    pub(super) fn build(t: &Trace<'_>, lo: usize, hi: usize, ids: &[usize]) -> Option<Self> {
        let mut time = vec![0, t.p.ops.len() + 1];
        for &v in ids {
            let (s, e, _) = t.live[v];
            time.extend([s, e]);
        }
        time.sort_unstable();
        time.dedup();
        let n = time.len();
        let mut rank = vec![0; t.p.ops.len() + 2];
        for (i, &tm) in time.iter().enumerate() {
            rank[tm] = i
        }
        let mut g = Self {
            lo,
            hi,
            time,
            arcs: Vec::new(),
            incoming: vec![vec![]; n],
            outgoing: vec![vec![]; n],
            d: vec![0; n],
        };
        for &v in ids {
            let (s, e, w) = t.live[v];
            let cost = ((hi - lo) * w) as i32;
            if t.p.tiers[v] == lo {
                g.link(rank[s], rank[e], cost, v)
            } else {
                debug_assert_eq!(t.p.tiers[v], hi);
                g.link(rank[e], rank[s], -cost, v)
            }
        }
        for i in 0..n - 1 {
            let spare = t.free[g.time[i]];
            if spare[lo] > 0 {
                g.link(i, i + 1, 0, NIL)
            }
            if spare[hi] > 0 {
                g.link(i + 1, i, 0, NIL)
            }
        }
        // An optimal pair admits potentials with non-negative reduced
        // costs. Skip pairs already improvable on this fixed graph.
        let mut queue: VecDeque<usize> = (0..n).rev().collect();
        let mut inside = vec![true; n];
        let mut len = vec![0; n];
        while let Some(u) = queue.pop_front() {
            inside[u] = false;
            for &j in &g.outgoing[u] {
                let a = g.arcs[j];
                let price = g.d[u] + a.reduced;
                if price >= g.d[a.v] {
                    continue;
                }
                g.d[a.v] = price;
                len[a.v] = len[u] + 1;
                if len[a.v] >= n {
                    return None;
                }
                if !inside[a.v] {
                    inside[a.v] = true;
                    if queue.front().is_some_and(|&v| g.d[v] > price) {
                        queue.push_front(a.v)
                    } else {
                        queue.push_back(a.v)
                    }
                }
            }
        }
        for a in &mut g.arcs {
            a.reduced += g.d[a.u] - g.d[a.v];
            debug_assert!(a.reduced >= 0);
        }
        Some(g)
    }
}

/// Scratch memory is shared by all windows and tier pairs on a worker.
pub(super) struct Router {
    starts: Vec<Arc>,
    stops: Vec<Arc>,
    reached: Vec<usize>,
    dist: Vec<i32>,
    prev: Vec<usize>,
    queue: BinaryHeap<Reverse<(i32, usize)>>,
}
impl Router {
    pub(super) fn new(n: usize) -> Self {
        Self {
            starts: vec![],
            stops: vec![],
            reached: vec![],
            dist: vec![i32::MAX; n],
            prev: vec![NIL; n],
            queue: BinaryHeap::new(),
        }
    }
    pub(super) fn collect(
        &mut self,
        g: &Graph,
        window: (usize, usize),
        c: Options,
        counts: &mut Counts,
        out: &mut Vec<Profile>,
    ) {
        // An operation at position k writes at cut k+1. A value last
        // read by that operation also retires there.
        let l = g.time.partition_point(|&v| v <= window.0);
        let r = g.time.partition_point(|&v| v <= window.1);
        if l == r {
            return;
        }
        let inside = l..r;
        self.starts.clear();
        self.stops.clear();
        for v in inside.clone() {
            for &j in &g.outgoing[v] {
                let a = g.arcs[j];
                if !inside.contains(&a.v) {
                    self.starts.push(a)
                }
            }
            for &j in &g.incoming[v] {
                let a = g.arcs[j];
                if !inside.contains(&a.u) {
                    self.stops.push(a)
                }
            }
        }
        let Some(lower) = self.stops.iter().map(|a| g.d[a.v] + a.reduced).min() else {
            return;
        };
        for src in self.starts.iter().copied() {
            let cap = c.slack + g.d[src.u] - lower;
            if src.reduced > cap {
                continue;
            }
            self.queue.clear();
            for v in self.reached.drain(..) {
                self.dist[v] = i32::MAX
            }
            self.queue.push(Reverse((src.reduced, src.v)));
            self.reached.push(src.v);
            self.dist[src.v] = src.reduced;
            counts.searches += 1;
            let mut visits = 0;
            let mut remaining = self.stops.len();
            while let Some(Reverse((du, u))) = self.queue.pop() {
                if self.dist[u] != du {
                    continue;
                }
                if visits == c.budget {
                    counts.limited += 1;
                    break;
                }
                visits += 1;
                for stop in self.stops.iter().filter(|a| a.u == u) {
                    remaining -= 1;
                    let gain = g.d[src.u] - du - g.d[stop.v] - stop.reduced;
                    if gain < -c.slack {
                        continue;
                    }
                    let mut ids = Vec::new();
                    if src.id != NIL {
                        ids.push(src.id)
                    }
                    if stop.id != NIL {
                        ids.push(stop.id)
                    }
                    let mut v = u;
                    while v != src.v {
                        let edge = g.arcs[self.prev[v]];
                        if edge.id != NIL {
                            ids.push(edge.id)
                        }
                        v = edge.u;
                    }
                    if ids.is_empty() || ids.len() < c.min_flips {
                        continue;
                    }
                    ids.sort_unstable();
                    debug_assert!(!ids.windows(2).any(|p| p[0] == p[1]));
                    let key = ids.iter().fold(c.cfg.seed, |key, &id| {
                        (key ^ id as u64).wrapping_mul(0x9e3779b97f4a7c15)
                    });
                    out.push(Profile {
                        lo: g.lo,
                        hi: g.hi,
                        enter: g.time[src.u],
                        leave: g.time[stop.v],
                        gain,
                        ids,
                        key: key ^ (key >> 32),
                    });
                }
                if remaining == 0 {
                    break;
                }
                for &j in &g.outgoing[u] {
                    let a = g.arcs[j];
                    if inside.contains(&a.v) {
                        continue;
                    }
                    let d = du + a.reduced;
                    if d > cap || d >= self.dist[a.v] {
                        continue;
                    }
                    if self.dist[a.v] == i32::MAX {
                        self.reached.push(a.v)
                    }
                    self.dist[a.v] = d;
                    self.prev[a.v] = j;
                    self.queue.push(Reverse((d, a.v)));
                }
            }
            counts.visited += visits;
        }
    }
}
