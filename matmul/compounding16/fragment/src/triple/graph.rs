//! A pair of tiers on a clock that includes endpoints from a third tier.
//! Keeping those extra cuts allows another pair's residual cycle to be
//! reflected here by local arc insertions and deletions.
use super::{Counts, Options};
use crate::{Trace, NIL};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
#[derive(Clone, Copy, Debug)]
pub(super) struct Arc {
    pub u: usize,
    pub v: usize,
    pub id: usize,
    pub cost: i32,
    next: usize,
}
#[derive(Default)]
pub(super) struct Graph {
    pub edges: Vec<Arc>,
    head: Vec<usize>,
    pi: Vec<i32>,
    queue: VecDeque<usize>,
    busy: Vec<bool>,
    via: Vec<usize>,
    mark: Vec<usize>,
    blocked: Vec<bool>,
    removed: Vec<usize>,
    nvars: usize,
    pub lo: usize,
    pub hi: usize,
}
impl Graph {
    fn insert(&mut self, mut a: Arc) {
        a.next = std::mem::replace(&mut self.head[a.u], self.edges.len());
        self.edges.push(a)
    }
    fn raw(&self, id: usize, z: usize, a: usize, b: usize, w: usize) -> Arc {
        let (u, v, sign) = if self.lo == z { (a, b, 1) } else { (b, a, -1) };
        Arc {
            u,
            v,
            id,
            cost: sign * (self.hi - self.lo) as i32 * w as i32,
            next: NIL,
        }
    }
    fn slack(&self, z: usize, i: usize) -> Arc {
        let (u, v) = if z == self.lo { (i, i + 1) } else { (i + 1, i) };
        let id = self.nvars + 2 * i + usize::from(u > v);
        Arc {
            u,
            v,
            id,
            cost: 0,
            next: NIL,
        }
    }
    pub fn variable(&self, a: Arc) -> bool {
        a.id < self.nvars
    }
    fn cycle(&mut self) -> bool {
        self.mark.fill(NIL);
        for root in 0..self.head.len() {
            let mut j = root;
            while self.mark[j] == NIL && self.via[j] != NIL {
                self.mark[j] = root;
                j = self.edges[self.via[j]].u;
            }
            if self.mark[j] == root {
                return true;
            }
        }
        false
    }
    // A negative cycle already present in either pair is better
    // handled by the ordinary pair optimizer.
    pub fn build(&mut self, data: &Clock<'_>, pair: [usize; 2]) -> bool {
        self.lo = pair[0].min(pair[1]);
        self.hi = pair[0].max(pair[1]);
        self.nvars = data.t.p.tiers.len();
        self.edges.clear();
        let n = data.time.len();
        self.head.clear();
        self.head.resize(n, NIL);
        for z in [self.lo, self.hi] {
            for &id in &data.bins[z] {
                let (s, e, w) = data.t.live[id];
                let a = self.raw(id, z, data.rank[s], data.rank[e], w);
                self.insert(a);
            }
            for (i, &time) in data.time[..n - 1].iter().enumerate() {
                if data.t.free[time][z] > 0 {
                    let a = self.slack(z, i);
                    self.insert(a)
                }
            }
        }
        self.pi.clear();
        self.pi.resize(n, 0);
        self.via.clear();
        self.via.resize(n, NIL);
        self.mark.resize(n, NIL);
        self.busy.clear();
        self.busy.resize(n, true);
        self.queue.clear();
        self.queue.extend((0..n).rev());
        let mut ticks = n;
        while let Some(u) = self.queue.pop_front() {
            self.busy[u] = false;
            let mut i = self.head[u];
            while i != NIL {
                let a = self.edges[i];
                let d = self.pi[u] + a.cost;
                if d < self.pi[a.v] {
                    self.pi[a.v] = d;
                    self.via[a.v] = i;
                    if !self.busy[a.v] {
                        self.busy[a.v] = true;
                        if self.queue.front().is_some_and(|&v| self.pi[v] > d) {
                            self.queue.push_front(a.v)
                        } else {
                            self.queue.push_back(a.v)
                        }
                    }
                    ticks -= 1;
                    if ticks == 0 {
                        if self.cycle() {
                            return false;
                        }
                        ticks = n
                    }
                }
                i = a.next;
            }
        }
        self.blocked.resize(self.nvars + n * 2, false);
        for a in &mut self.edges {
            a.cost += self.pi[a.u] - self.pi[a.v];
            debug_assert!(a.cost >= 0);
        }
        true
    }
    /// Apply one arc of the first cycle conceptually. An interval
    /// entering B creates a B-C interval arc. A vacancy in B creates a
    /// B-C time arc. The reverse changes remove the corresponding arcs.
    pub fn reflect(&self, data: &Clock<'_>, src: &Graph, a: Arc, b: usize) -> Option<(bool, Arc)> {
        let (added, mut edge) = if src.variable(a) {
            let z = data.t.p.tiers[a.id];
            let u = a.u.min(a.v);
            let v = a.u.max(a.v);
            (z != b, self.raw(a.id, b, u, v, data.t.live[a.id].2))
        } else {
            let i = a.u.min(a.v);
            let released = if a.u < a.v { src.hi } else { src.lo };
            let added = released == b;
            let spare = data.t.free[data.time[i]][b];
            if added && spare != 0 || !added && spare != 1 {
                return None;
            }
            (added, self.slack(b, i))
        };
        edge.cost += self.pi[edge.u] - self.pi[edge.v];
        Some((added, edge))
    }
    pub fn install(&mut self, added: bool, edge: Arc) {
        if added {
            self.insert(edge)
        } else {
            self.blocked[edge.id] = true;
            self.removed.push(edge.id)
        }
    }
    pub fn rollback(&mut self, length: usize) {
        for id in self.removed.drain(..) {
            self.blocked[id] = false
        }
        while self.edges.len() > length {
            let edge = self.edges.pop().unwrap();
            self.head[edge.u] = edge.next;
        }
    }
}
pub(super) struct Clock<'a> {
    t: &'a Trace<'a>,
    bins: Vec<Vec<usize>>,
    pub time: Vec<usize>,
    rank: Vec<usize>,
}
impl<'a> Clock<'a> {
    pub fn new(t: &'a Trace<'a>) -> Self {
        let mut bins = vec![vec![]; crate::T];
        for (u, &z) in t.p.tiers.iter().enumerate() {
            bins[z].push(u)
        }
        Self {
            t,
            bins,
            time: vec![],
            rank: vec![0; t.p.ops.len() + 2],
        }
    }
    pub fn setup(&mut self, tiers: [usize; 3]) -> bool {
        self.time.clear();
        for z in tiers {
            if self.bins[z].is_empty() {
                return false;
            }
            for &id in &self.bins[z] {
                let (s, e, _) = self.t.live[id];
                self.time.extend([s, e]);
            }
        }
        self.time.sort_unstable();
        self.time.dedup();
        for (i, &cut) in self.time.iter().enumerate() {
            self.rank[cut] = i
        }
        true
    }
}
#[derive(Default)]
pub(super) struct Finder {
    d: Vec<i32>,
    via: Vec<usize>,
    touched: Vec<usize>,
    heap: BinaryHeap<Reverse<(i32, usize, usize)>>,
    queue: VecDeque<usize>,
    pub path: Vec<usize>,
}
impl Finder {
    fn reset(&mut self, n: usize, start: usize) {
        for v in self.touched.drain(..) {
            self.d[v] = i32::MAX
        }
        if n > self.d.len() {
            self.d.resize(n, i32::MAX);
            self.via.resize(n, NIL);
        }
        self.path.clear();
        self.touched.push(start);
        self.d[start] = 0;
    }
    pub fn cycle(
        &mut self,
        g: &Graph,
        id: usize,
        limit: i32,
        c: Options,
        n: &mut Counts,
    ) -> Option<i32> {
        let a = g.edges[id];
        let (s, e) = (a.v, a.u);
        self.reset(g.head.len(), s);
        let budget = limit - a.cost;
        let mut visited = 0;
        if budget == 0 {
            self.queue.clear();
            self.queue.push_back(s);
            'search: while let Some(u) = self.queue.pop_front() {
                visited += 1;
                if visited > c.budget {
                    n.limited += 1;
                    break;
                }
                let mut i = g.head[u];
                while i != NIL {
                    let x = g.edges[i];
                    if x.cost == 0 && self.d[x.v] == i32::MAX && !g.blocked[x.id] {
                        self.d[x.v] = 0;
                        self.via[x.v] = i;
                        self.touched.push(x.v);
                        if x.v == e {
                            break 'search;
                        }
                        self.queue.push_back(x.v);
                    }
                    i = x.next;
                }
            }
        } else {
            self.heap.clear();
            self.heap.push(Reverse((0, 0, s)));
            while let Some(Reverse((d, _, u))) = self.heap.pop() {
                if d != self.d[u] {
                    continue;
                }
                if u == e {
                    break;
                }
                visited += 1;
                if visited > c.budget {
                    n.limited += 1;
                    break;
                }
                let mut i = g.head[u];
                while i != NIL {
                    let x = g.edges[i];
                    let cost = d + x.cost;
                    if x.cost >= 0 && cost <= budget && cost < self.d[x.v] && !g.blocked[x.id] {
                        self.d[x.v] = cost;
                        self.via[x.v] = i;
                        self.touched.push(x.v);
                        self.heap.push(Reverse((cost, x.v.abs_diff(e), x.v)));
                    }
                    i = x.next;
                }
            }
        }
        n.visited += visited;
        if self.d[e] > budget {
            return None;
        }
        self.path.push(id);
        let mut here = e;
        while here != s {
            let idx = self.via[here];
            self.path.push(idx);
            here = g.edges[idx].u;
        }
        Some(self.d[e] + a.cost)
    }
}
