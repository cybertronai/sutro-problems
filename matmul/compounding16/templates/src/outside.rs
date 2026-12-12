//! Price a changed endpoint over a suffix with a two-tier residual path.
//! Route around either side of the edited interval. A crossing lifetime
//! changes the interior capacity. In-window operands remain local.
//! Every interval selected by the path is protected from later edits.
pub(crate) mod gaps;
use crate::trace::{Tile, Trace};
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
/// A two-tier price may displace only values whose tier can be
/// reassigned by the caller. A full replacement has stricter conditions
/// than a sparse update, which retains part of the old instruction stream.
pub(crate) trait Cut {
    fn bounds(&self) -> (usize, usize);
    fn allows(&self, tr: &Trace<'_>, v: usize) -> bool;
    fn slack(&self) -> bool {
        false
    }
}
impl Cut for Tile {
    fn bounds(&self) -> (usize, usize) {
        (self.lo, self.hi)
    }
    fn allows(&self, tr: &Trace<'_>, v: usize) -> bool {
        let (a, b, _) = tr.live[v];
        !(a <= self.hi
            && b > self.lo
            && (a > self.lo || b <= self.hi || self.raw.iter().any(|r| r.origin == v)))
    }
}
const NONE: usize = usize::MAX;
const INF: i32 = 1000000000;
struct Edge {
    to: usize,
    next: usize,
    fee: i32,
    v: usize,
}
struct Net {
    head: Vec<usize>,
    edges: Vec<Edge>,
    potential: Vec<i32>,
}
impl Net {
    fn connect(&mut self, from: usize, to: usize, fee: i32, v: usize) {
        let next = std::mem::replace(&mut self.head[from], self.edges.len());
        self.edges.push(Edge { to, next, fee, v })
    }
    fn build(tr: &Trace<'_>, low: usize, high: usize) -> Option<Self> {
        let n = tr.p.ops.len() + 2;
        let mut net = Net {
            head: vec![NONE; n],
            edges: vec![],
            potential: vec![0; n],
        };
        for t in 0..n - 1 {
            if tr.room[t][low] > 0 {
                net.connect(t, t + 1, 0, NONE)
            }
            if tr.room[t][high] > 0 {
                net.connect(t + 1, t, 0, NONE)
            }
        }
        for (v, &(a, b, w)) in tr.live.iter().enumerate() {
            if tr.p.tiers[v] == low {
                net.connect(a, b, w as i32, v)
            }
            if tr.p.tiers[v] == high {
                net.connect(b, a, -(w as i32), v)
            }
        }
        let mut queue = (0..n).rev().collect::<VecDeque<_>>();
        let mut enqueued = vec![true; n];
        let mut work = 0;
        while let Some(u) = queue.pop_front() {
            enqueued[u] = false;
            work += 1;
            // A nonoptimal parent can have a negative cycle. Direct options
            // are still available if the potential fails to converge.
            if work > n * 48 {
                return None;
            }
            let mut at = net.head[u];
            while at != NONE {
                let e = &net.edges[at];
                at = e.next;
                let next = net.potential[u] + e.fee;
                if next < net.potential[e.to] {
                    net.potential[e.to] = next;
                    if !enqueued[e.to] {
                        queue.push_back(e.to);
                        enqueued[e.to] = true
                    }
                }
            }
        }
        Some(net)
    }
}
#[derive(Default)]
struct Dijkstra {
    touched: Vec<usize>,
    dist: Vec<i32>,
    prev: Vec<(usize, usize)>,
    heap: BinaryHeap<Reverse<(i32, usize)>>,
    expanded: usize,
    limited: usize,
}
impl Dijkstra {
    fn path(
        &mut self,
        net: &Net,
        tr: &Trace<'_>,
        tile: &impl Cut,
        prior: bool,
        (source, goal): (usize, usize),
        budget: usize,
    ) -> Option<(i32, Vec<usize>)> {
        let (lo, hi) = tile.bounds();
        self.dist.resize(net.head.len(), INF);
        self.prev.resize(net.head.len(), (NONE, NONE));
        for j in self.touched.drain(..) {
            self.dist[j] = INF
        }
        self.heap.clear();
        self.touched.push(source);
        self.dist[source] = 0;
        self.heap.push(Reverse((0, source)));
        let mut seen = 0;
        while let Some(Reverse((d, v))) = self.heap.pop() {
            if d != self.dist[v] {
                continue;
            }
            if v == goal {
                let mut changes = vec![];
                let mut pos = v;
                while pos != source {
                    let (parent, edge) = self.prev[pos];
                    let value = net.edges[edge].v;
                    if value != NONE {
                        changes.push(value)
                    }
                    pos = parent;
                }
                return Some((d + net.potential[goal] - net.potential[source], changes));
            }
            if seen >= budget {
                self.limited += 1;
                return None;
            }
            seen += 1;
            self.expanded += 1;
            let mut k = net.head[v];
            while k != NONE {
                let j = k;
                let e = &net.edges[k];
                k = e.next;
                if prior {
                    if e.v == NONE {
                        if !tile.slack() && (lo..hi).contains(&v.min(e.to)) {
                            continue;
                        }
                    } else if !tile.allows(tr, e.v) {
                        continue;
                    }
                } else if e.to < hi || e.v != NONE && tr.live[e.v].0 <= hi {
                    continue;
                }
                let next = d + e.fee + net.potential[v] - net.potential[e.to];
                debug_assert!(next >= d);
                if next < self.dist[e.to] {
                    if self.dist[e.to] == INF {
                        self.touched.push(e.to)
                    }
                    self.dist[e.to] = next;
                    self.prev[e.to] = (v, j);
                    self.heap.push(Reverse((next, e.to)))
                }
            }
        }
        None
    }
}
#[derive(Default)]
pub struct Router {
    nets: BTreeMap<(usize, usize), Option<Net>>,
    scratch: Dijkstra,
    asked: usize,
    found: usize,
    pub budget: usize,
    pub prior: bool,
}
#[derive(Default)]
pub struct Price {
    pub gain: i32,
    pub moves: Vec<(usize, usize)>,
    pub guard: usize,
}
impl Router {
    pub fn new(budget: usize, prior: bool) -> Self {
        Self {
            budget,
            prior,
            ..Self::default()
        }
    }
    pub fn data(&self) -> Value {
        json!({"networks":self.nets.len(),"skipped":self.nets.iter().filter(|(_,n)|n.is_none()).map(|(k,_)|k).collect::<Vec<_>>(),"asked":self.asked,"priced":self.found,"expanded":self.scratch.expanded,"limited":self.scratch.limited})
    }
    pub fn price(
        &mut self,
        tr: &Trace<'_>,
        tile: &impl Cut,
        range: (usize, usize),
        tiers: (usize, usize),
        free: bool,
    ) -> Option<Price> {
        let (lo, hi) = tile.bounds();
        let (a, b) = range;
        let (old, new) = tiers;
        let direct = free.then(Price::default);
        if self.budget == 0
            || a >= b
            || old == new
            || old.abs_diff(new) > 2
            || new.max(old) > 16
            || !self.prior && a == hi && tr.room[a][new] == 0
        {
            return direct;
        }
        let levels = (old.min(new), old.max(new));
        let entry = self
            .nets
            .entry(levels)
            .or_insert_with(|| Net::build(tr, levels.0, levels.1));
        let Some(net) = entry else { return direct };
        // Interior slack belongs to the scheduler. Route around either side
        // of a single endpoint, even if its omitted lifetime ends at lo.
        let crossing = self.prior && (a == hi || b == lo);
        let a = if crossing && a == hi { lo } else { a };
        let b = if crossing && b == lo { hi } else { b };
        let (from, to) = if old > new { (a, b) } else { (b, a) };
        if free && !crossing && net.potential[to] >= net.potential[from] {
            return direct;
        }
        self.asked += 1;
        let Some((fee, path)) =
            self.scratch
                .path(net, tr, tile, self.prior, (from, to), self.budget)
        else {
            return direct;
        };
        if free && !crossing && fee >= 0 {
            return direct;
        }
        let gain = -fee * old.abs_diff(new) as i32;
        let mut moves = vec![];
        let mut guard = 0;
        let mut value = 0;
        for id in path {
            let z = tr.p.tiers[id];
            let next = old + new - z;
            guard = guard.max(tr.live[id].1);
            value += (z as i32 - next as i32) * tr.live[id].2 as i32;
            moves.push((id, next))
        }
        assert_eq!(gain, value);
        self.found += 1;
        Some(Price { gain, moves, guard })
    }
}
