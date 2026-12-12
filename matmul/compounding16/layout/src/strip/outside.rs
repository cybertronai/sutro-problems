//! Boundary assignments from a capacitated interval network. Each path
//! leaves the strip, traverses only outside cuts, and re-enters it.
//! Keep a cheapest path for *each* pair of crossing edges reached by
//! Dijkstra, so an attractive path that cannot be closed locally does
//! not prevent attempts with different entrance or exit values.
use super::N;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, VecDeque};
use sutro16::Program;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Change {
    pub cost: i32,
    pub pair: [usize; 2],
    pub flips: Vec<usize>,
}
impl Change {
    pub(super) fn apply(&self, p: &mut Program) -> Result<(), String> {
        let [a, b] = self.pair;
        for &v in &self.flips {
            let z = p.tiers.get_mut(v).ok_or("invalid crossing value")?;
            if ![a, b].contains(z) || a == 0 || b <= a || b >= 32 {
                return Err("invalid crossing tiers".into());
            }
            *z = a + b - *z;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Consider 1 <= a < b <= highest and b - a <= gap.
    pub highest: usize,
    pub gap: usize,
    /// Maximum exterior fee (negative requires a saving).
    pub margin: i32,
    /// Number of exterior nodes settled per opening, zero for all.
    pub visits: usize,
    /// Combine two changes affecting disjoint tier pairs.
    pub couple: bool,
    /// Restrict to at most this many changes per interval, zero for all.
    pub limit: usize,
}

const EDGE: usize = usize::MAX;
const INF: i32 = i32::MAX / 2;
#[derive(Clone, Copy, Debug)]
struct Arc {
    to: usize,
    cost: i32,
    value: usize,
}
struct Network {
    time: Vec<usize>,
    arcs: Vec<Vec<Arc>>,
    price: Vec<i32>,
    pair: [usize; 2],
}
type Life = (usize, usize, usize);
impl Network {
    fn build(p: &Program, lives: &[Life], pair: [usize; 2]) -> Result<Self, String> {
        let values = p
            .tiers
            .iter()
            .enumerate()
            .filter_map(|(v, z)| (pair.contains(z) && lives[v].2 != 0).then_some(v))
            .collect::<Vec<_>>();
        let mut time = Vec::new();
        for &v in &values {
            let (s, e, _) = lives[v];
            time.extend([s, e]);
        }
        time.sort_unstable();
        time.dedup();
        let n = time.len();
        let mut rank = vec![0; p.ops.len() + 2];
        for (i, &t) in time.iter().enumerate() {
            rank[t] = i;
        }
        let mut arcs = vec![Vec::new(); n];
        let mut delta = vec![[0, 0]; n];
        let [lo, hi] = pair;
        for v in values {
            let (s, e, r) = lives[v];
            let (s, e) = (rank[s], rank[e]);
            let i = usize::from(p.tiers[v] == hi);
            delta[s][i] += 1;
            delta[e][i] -= 1;
            // A cheap value trades its tier for a fee on s -> e.
            // A dear value earns that fee on e -> s.
            let (u, to, cost) = if i == 0 {
                (s, e, r as i32)
            } else {
                (e, s, -(r as i32))
            };
            arcs[u].push(Arc { to, cost, value: v });
        }
        let limits = [(2 * lo - 1) as i32, (2 * hi - 1) as i32];
        let mut occupancy = [0, 0];
        for t in 0..n.saturating_sub(1) {
            for j in 0..2 {
                occupancy[j] += delta[t][j];
                if !(0..=limits[j]).contains(&occupancy[j]) {
                    return Err("infeasible exterior parent".into());
                }
                if occupancy[j] < limits[j] {
                    arcs[t + j].push(Arc {
                        to: t + 1 - j,
                        cost: 0,
                        value: EDGE,
                    });
                }
            }
        }
        Ok(Self {
            time,
            arcs,
            price: vec![0; n],
            pair,
        })
    }
    // A negative cycle means this parent's pair can already be improved
    // without reordering. Leave those pairs to the fixed-order solver.
    fn prices(&mut self) -> bool {
        let n = self.time.len();
        let mut queue = (0..n).collect::<VecDeque<_>>();
        let mut queued = vec![true; n];
        let mut depth = vec![0usize; n];
        while let Some(u) = queue.pop_front() {
            queued[u] = false;
            for &a in &self.arcs[u] {
                let v = a.to;
                let candidate = self.price[u] + a.cost;
                if candidate >= self.price[v] {
                    continue;
                }
                self.price[v] = candidate;
                depth[v] = depth[u] + 1;
                if depth[v] >= n {
                    return false;
                }
                if !queued[v] {
                    queued[v] = true;
                    queue.push_back(v);
                }
            }
        }
        true
    }
}
struct Routes<'a> {
    net: &'a Network,
    cfg: Options,
    dist: Vec<i32>,
    pred: Vec<(usize, usize)>,
    changed: Vec<usize>,
    heap: BinaryHeap<Reverse<(i32, usize)>>,
}
impl<'a> Routes<'a> {
    fn new(net: &'a Network, cfg: Options) -> Self {
        Self {
            net,
            cfg,
            dist: vec![INF; net.time.len()],
            pred: vec![(EDGE, EDGE); net.time.len()],
            changed: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }
    fn visit(&mut self, bounds: [usize; 2], out: &mut Vec<Change>) {
        let [l, r] = bounds;
        let net = self.net;
        let a = net.time.partition_point(|&t| t <= l - N);
        let b = net.time.partition_point(|&t| t <= r + 1 - N);
        if a == b {
            return;
        }
        let inside = a..b;
        let min = net.price[a..b].iter().min().copied().unwrap();
        let difference = (net.pair[1] - net.pair[0]) as i32;
        let margin = self.cfg.margin.div_euclid(difference);
        let mut seen = BTreeSet::new();
        for u in inside.clone() {
            for &first in &net.arcs[u] {
                let root = first.to;
                if inside.contains(&root) {
                    continue;
                }
                let base = first.cost - net.price[root];
                if base + min > margin {
                    continue;
                }
                for v in self.changed.drain(..) {
                    self.dist[v] = INF;
                }
                self.dist[root] = 0;
                self.changed.push(root);
                self.heap.clear();
                self.heap.push(Reverse((0, root)));
                let mut pops = 0;
                while let Some(Reverse((d, v))) = self.heap.pop() {
                    if self.dist[v] != d {
                        continue;
                    }
                    if d + base + min > margin || (self.cfg.visits > 0 && pops >= self.cfg.visits) {
                        break;
                    }
                    pops += 1;
                    for &step in &net.arcs[v] {
                        let w = step.to;
                        let next = d + step.cost + net.price[v] - net.price[w];
                        debug_assert!(next >= d);
                        if !inside.contains(&w) {
                            if next < self.dist[w] && next + base + min <= margin {
                                if self.dist[w] == INF {
                                    self.changed.push(w);
                                }
                                self.dist[w] = next;
                                self.pred[w] = (v, step.value);
                                self.heap.push(Reverse((next, w)));
                            }
                            continue;
                        }
                        let cost = (next + base + net.price[w]) * difference;
                        if cost > self.cfg.margin {
                            continue;
                        }
                        let mut flips = Vec::new();
                        if first.value != EDGE {
                            flips.push(first.value);
                        }
                        if step.value != EDGE {
                            flips.push(step.value);
                        }
                        let mut cur = v;
                        while cur != root {
                            let (previous, value) = self.pred[cur];
                            if value != EDGE {
                                flips.push(value);
                            }
                            cur = previous;
                        }
                        if flips.is_empty() {
                            continue;
                        }
                        flips.sort_unstable();
                        if seen.insert(flips.clone()) {
                            out.push(Change {
                                pair: net.pair,
                                cost,
                                flips,
                            });
                        }
                    }
                }
            }
        }
    }
}

pub fn collect(
    p: &Program,
    windows: &[[usize; 2]],
    cfg: Options,
) -> Result<Vec<Vec<Vec<Change>>>, String> {
    if !(2..=31).contains(&cfg.highest)
        || cfg.gap == 0
        || !(-64..=64).contains(&cfg.margin)
        || windows
            .iter()
            .any(|&[a, b]| a < N || b < a || b >= p.tiers.len())
    {
        return Err("invalid exterior settings".into());
    }
    let lives = p.lives();
    let mut changes = vec![Vec::new(); windows.len()];
    for hi in 2..=cfg.highest {
        for lo in hi.saturating_sub(cfg.gap).max(1)..hi {
            let mut net = Network::build(p, &lives, [lo, hi])?;
            if !net.prices() {
                continue;
            }
            let mut search = Routes::new(&net, cfg);
            for (&bounds, row) in windows.iter().zip(&mut changes) {
                search.visit(bounds, row);
            }
        }
    }
    Ok(changes
        .into_iter()
        .map(|mut row| {
            row.sort_unstable();
            let mut keys = Vec::new();
            if cfg.couple {
                for (i, a) in row.iter().enumerate() {
                    for b in &row[..i] {
                        if a.pair.iter().any(|x| b.pair.contains(x)) || a.cost + b.cost > cfg.margin
                        {
                            continue;
                        }
                        keys.push(vec![b.clone(), a.clone()]);
                    }
                }
                keys.sort_unstable_by_key(|x| (x[0].cost + x[1].cost, x[0].pair, x[1].pair));
            } else {
                keys.extend(row.into_iter().map(|x| vec![x]));
            }
            if cfg.limit > 0 {
                keys.truncate(cfg.limit)
            }
            keys
        })
        .collect())
}
