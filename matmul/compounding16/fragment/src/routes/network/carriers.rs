//! Retier a matrix operand that is live both before and after the
//! mutable window. Its opposite edge must also span the entire window.
//! Join them with two shortest paths, one wholly before the window
//! and one wholly after it. The resulting circulation is feasible
//! regardless of the local rescheduling, which leaves both values live.
use super::{Counts, Graph, Options, Profile, NIL};
use crate::Fragment;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

pub(in crate::routes) struct Index<'a> {
    values: Vec<Vec<(&'a Graph, usize)>>,
}
impl<'a> Index<'a> {
    pub(in crate::routes) fn new(graphs: &'a [Graph], n: usize) -> Self {
        let mut values = vec![vec![]; n];
        for g in graphs {
            for (j, a) in g.arcs.iter().enumerate() {
                if a.id != NIL {
                    values[a.id].push((g, j))
                }
            }
        }
        Self { values }
    }
}
struct Tree {
    dist: Vec<i32>,
    via: Vec<usize>,
    touched: Vec<usize>,
    closed: Vec<usize>,
    queue: BinaryHeap<Reverse<(i32, usize, usize)>>,
}
impl Tree {
    fn new(n: usize) -> Self {
        Self {
            dist: vec![i32::MAX; n],
            via: vec![NIL; n],
            touched: vec![],
            closed: vec![],
            queue: BinaryHeap::new(),
        }
    }
    fn from<const REVERSE: bool>(
        &mut self,
        g: &Graph,
        start: usize,
        window: (usize, usize),
        limit: i32,
        budget: usize,
        n: &mut Counts,
    ) {
        for u in self.touched.drain(..) {
            self.dist[u] = i32::MAX
        }
        self.queue.clear();
        self.closed.clear();
        self.dist[start] = 0;
        self.via[start] = NIL;
        self.touched.push(start);
        self.queue.push(Reverse((0, 0, start)));
        let prefix = g.time[start] <= window.0;
        n.searches += 1;
        while let Some(Reverse((d, _, u))) = self.queue.pop() {
            if d != self.dist[u] {
                continue;
            }
            if self.closed.len() >= budget {
                n.limited += 1;
                break;
            }
            n.visited += 1;
            self.closed.push(u);
            let edges = if REVERSE {
                &g.incoming[u]
            } else {
                &g.outgoing[u]
            };
            for &i in edges {
                let edge = g.arcs[i];
                let v = if REVERSE { edge.u } else { edge.v };
                if if prefix {
                    g.time[v] > window.0
                } else {
                    g.time[v] <= window.1
                } {
                    continue;
                }
                let next = d + edge.reduced;
                if next > limit || next >= self.dist[v] {
                    continue;
                }
                if self.dist[v] == i32::MAX {
                    self.touched.push(v)
                }
                self.dist[v] = next;
                self.via[v] = i;
                self.queue.push(Reverse((next, start.abs_diff(v), v)));
            }
        }
    }
    fn trace<const REVERSE: bool>(&self, g: &Graph, mut u: usize, ids: &mut Vec<usize>) {
        while self.via[u] != NIL {
            let edge = g.arcs[self.via[u]];
            if edge.id != NIL {
                ids.push(edge.id)
            }
            u = if REVERSE { edge.v } else { edge.u };
        }
    }
}
pub(in crate::routes) struct Finder {
    head: Tree,
    tail: Tree,
}
impl Finder {
    pub(in crate::routes) fn new(n: usize) -> Self {
        Self {
            head: Tree::new(n),
            tail: Tree::new(n),
        }
    }
    pub(in crate::routes) fn collect(
        &mut self,
        index: &Index<'_>,
        f: &Fragment,
        c: Options,
        n: &mut Counts,
        out: &mut Vec<Profile>,
    ) {
        let mut candidates = BTreeMap::new();
        let fixed = |id| f.raw.iter().any(|r| r.origin == id && r.fixed != 0);
        let window = (f.lo, f.hi);
        for r in &f.raw {
            if r.fixed == 0 || r.jobs == 0 {
                continue;
            }
            for &(g, i) in &index.values[r.origin] {
                let a = g.arcs[i];
                let extra = c.slack - a.reduced;
                if extra < 0 {
                    continue;
                }
                self.head.from::<false>(g, a.v, window, extra, c.budget, n);
                self.tail.from::<true>(g, a.u, window, extra, c.budget, n);
                for &u in &self.head.closed {
                    for &j in &g.outgoing[u] {
                        let b = g.arcs[j];
                        let rest = self.tail.dist[b.v];
                        if b.id == NIL || rest == i32::MAX {
                            continue;
                        }
                        let cost = a.reduced + self.head.dist[u] + b.reduced + rest;
                        if cost > c.slack {
                            continue;
                        }
                        let mut ids = vec![a.id, b.id];
                        self.head.trace::<false>(g, u, &mut ids);
                        self.tail.trace::<true>(g, b.v, &mut ids);
                        if ids.len() < c.min_flips {
                            continue;
                        }
                        ids.sort_unstable();
                        let key = ids.iter().fold(c.cfg.seed, |v, &id| {
                            v.rotate_left(11) ^ ((id as u64).wrapping_mul(0x9e3779b97f4a7c15))
                        });
                        let candidate = Profile {
                            lo: g.lo,
                            hi: g.hi,
                            enter: a.id,
                            leave: b.id,
                            gain: -cost,
                            ids,
                            key,
                        };
                        // Different exterior paths with the same pair of
                        // local prices induce the same interior problem.
                        let local = if fixed(b.id) { b.id } else { NIL };
                        let signature = if a.u < a.v {
                            (g.lo, g.hi, a.id, local)
                        } else {
                            (g.lo, g.hi, local, a.id)
                        };
                        let order = |p: &Profile| (Reverse(p.gain), p.ids.len(), p.key);
                        let old = candidates.entry(signature).or_insert_with(|| None);
                        if old.as_ref().is_none_or(|p| order(p) > order(&candidate)) {
                            *old = Some(candidate)
                        }
                    }
                }
            }
        }
        out.extend(candidates.into_values().flatten());
    }
}
