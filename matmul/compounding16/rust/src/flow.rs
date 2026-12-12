//! Exact reassignment between two price tiers for a fixed operation graph.
//!
//! An interval in the cheaper tier carries one unit on a backwards arc
//! from end to start at cost -reads. Forward time arcs count cheap-tier
//! occupants. Their upper bound is the cheap capacity. Their lower bound
//! is total occupancy minus the expensive capacity, clipped at zero.
//! The incumbent is an integral feasible circulation, so any improvement
//! contains a negative residual cycle. Its interval edges specify exactly
//! which tiers to switch. We can repeat without calling an LP solver.
use crate::Program;
pub mod exterior;
pub mod pooled;
pub mod retime;
use std::collections::VecDeque;
const NONE: usize = usize::MAX;

#[derive(Default, Debug)]
pub struct FlowStats {
    pub pairs: usize,
    pub cycles: usize,
    pub scanned: usize,
    pub relaxed: usize,
    pub edits: Vec<(usize, usize, usize, usize)>,
    pub savings: usize,
}
#[derive(Clone, Copy, Debug)]
struct Arc {
    u: usize,
    v: usize,
    cost: i32,
    variable: usize,
    next: usize,
}
#[derive(Default)]
struct Network {
    edges: Vec<Arc>,
    head: Vec<usize>,
    dist: Vec<i32>,
    prev: Vec<usize>,
    busy: Vec<bool>,
    queue: VecDeque<usize>,
    mark: Vec<usize>,
    time: Vec<usize>,
    rank: Vec<usize>,
    counts: Vec<[i32; 2]>,
}

impl Network {
    fn connect(&mut self, u: usize, v: usize, cost: i32, variable: usize) {
        let next = std::mem::replace(&mut self.head[u], self.edges.len());
        self.edges.push(Arc {
            u,
            v,
            cost,
            variable,
            next,
        });
    }
    fn build(
        &mut self,
        tiers: &[usize],
        lives: &[(usize, usize, usize)],
        values: &[usize],
        lo: usize,
        hi: usize,
    ) {
        self.time.clear();
        for &v in values {
            let (a, b, _) = lives[v];
            self.time.extend([a, b])
        }
        self.time.sort_unstable();
        self.time.dedup();
        let n = self.time.len();
        self.edges.clear();
        self.head.clear();
        self.head.resize(n, NONE);
        self.counts.clear();
        self.counts.resize(n, [0; 2]);
        self.rank
            .resize(self.time.last().copied().unwrap_or(0) + 1, 0);
        for (i, &t) in self.time.iter().enumerate() {
            self.rank[t] = i
        }
        for &v in values {
            let (a, b, w) = lives[v];
            let (l, r) = (self.rank[a], self.rank[b]);
            let j = usize::from(tiers[v] != lo);
            self.counts[l][j] += 1;
            self.counts[r][j] -= 1;
            if j == 0 {
                self.connect(l, r, w as i32, v)
            } else {
                debug_assert_eq!(tiers[v], hi);
                self.connect(r, l, -(w as i32), v)
            }
        }
        let mut cheap = 0i32;
        let mut expensive = 0i32;
        for i in 0..n.saturating_sub(1) {
            cheap += self.counts[i][0];
            expensive += self.counts[i][1];
            assert!(
                (0..(2 * lo) as i32).contains(&cheap) && (0..(2 * hi) as i32).contains(&expensive)
            );
            if cheap < (2 * lo - 1) as i32 {
                self.connect(i, i + 1, 0, NONE)
            }
            if expensive < (2 * hi - 1) as i32 {
                self.connect(i + 1, i, 0, NONE)
            }
        }
    }

    /// The last relaxation closing a predecessor loop was strict.
    /// Traversing each predecessor pointer at most once suffices.
    fn extract(&mut self) -> Option<(Vec<usize>, i32)> {
        let n = self.head.len();
        self.mark.clear();
        self.mark.resize(n, NONE);
        for root in 0..n {
            let mut j = root;
            while self.mark[j] == NONE && self.prev[j] != NONE {
                self.mark[j] = root;
                j = self.edges[self.prev[j]].u;
            }
            if self.mark[j] != root {
                continue;
            }
            let start = j;
            let mut sum = 0;
            let mut moves = Vec::new();
            loop {
                let edge = self.edges[self.prev[j]];
                sum += edge.cost;
                if edge.variable != NONE {
                    moves.push(edge.variable)
                }
                j = edge.u;
                if j == start {
                    break;
                }
            }
            assert!(sum < 0 && !moves.is_empty());
            return Some((moves, -sum));
        }
        None
    }
    fn find(&mut self, stats: &mut FlowStats) -> Option<(Vec<usize>, i32)> {
        let n = self.head.len();
        self.dist.clear();
        self.dist.resize(n, 0);
        self.prev.clear();
        self.prev.resize(n, NONE);
        self.queue.clear();
        self.queue.extend((0..n).rev());
        self.busy.clear();
        self.busy.resize(n, true);
        let mut check = n;
        while let Some(u) = self.queue.pop_front() {
            self.busy[u] = false;
            stats.scanned += 1;
            let mut i = self.head[u];
            while i != NONE {
                let a = self.edges[i];
                let alt = self.dist[u] + a.cost;
                if self.dist[a.v] > alt {
                    self.dist[a.v] = alt;
                    self.prev[a.v] = i;
                    if !self.busy[a.v] {
                        self.busy[a.v] = true;
                        if self.queue.front().is_some_and(|&j| self.dist[j] > alt) {
                            self.queue.push_front(a.v)
                        } else {
                            self.queue.push_back(a.v)
                        }
                    }
                    stats.relaxed += 1;
                    check -= 1;
                    if check == 0 {
                        if let Some(ans) = self.extract() {
                            return Some(ans);
                        }
                        check = n;
                    }
                }
                i = a.next;
            }
        }
        None
    }
}

fn optimize(
    tiers: &mut [usize],
    lives: &[(usize, usize, usize)],
    first: usize,
    last: usize,
    width: usize,
) -> FlowStats {
    let mut net = Network::default();
    let mut stats = FlowStats::default();
    let mut bins = vec![vec![]; last + 1];
    let mut values = Vec::new();
    for (v, &z) in tiers.iter().enumerate() {
        if z >= first && z <= last && lives[v].2 > 0 {
            bins[z].push(v)
        }
    }
    let mut stamp = vec![1usize; last + 1];
    let mut known = vec![vec![0usize; last + 1]; last + 1];
    let mut generation = 1;
    loop {
        let prev = generation;
        for gap in 1..=width.min(last - first) {
            for lo in first..=last - gap {
                let hi = lo + gap;
                if known[lo][hi] >= stamp[lo].max(stamp[hi]) || bins[hi].is_empty() {
                    continue;
                }
                values.clear();
                values.extend_from_slice(&bins[lo]);
                values.extend_from_slice(&bins[hi]);
                let old = generation;
                loop {
                    stats.pairs += 1;
                    net.build(tiers, lives, &values, lo, hi);
                    let Some((edit, gain)) = net.find(&mut stats) else {
                        break;
                    };
                    for &v in &edit {
                        tiers[v] = if tiers[v] == lo { hi } else { lo }
                    }
                    generation += 1;
                    let saving = gain as usize * gap;
                    stats.savings += saving;
                    stats.cycles += 1;
                    stats.edits.push((lo, hi, edit.len(), saving));
                }
                if generation > old {
                    bins[lo].clear();
                    bins[hi].clear();
                    for &v in &values {
                        bins[tiers[v]].push(v)
                    }
                    stamp[lo] = generation;
                    stamp[hi] = generation;
                }
                known[lo][hi] = generation;
            }
        }
        if prev == generation {
            break;
        }
    }
    stats
}
/// Optimize all requested pairs to a fixed point. This does not imply
/// optimality for simultaneous changes involving three or more tiers.
pub fn improve(
    p: &mut Program,
    first: usize,
    last: usize,
    width: usize,
) -> Result<FlowStats, String> {
    let before = p.verify()?;
    let end = last.min(*p.tiers.iter().max().unwrap());
    if first == 0 || first > end || end > 100 || width == 0 {
        return Err("invalid tier pair bounds".into());
    }
    let lives = p.lives();
    let s = optimize(&mut p.tiers, &lives, first, end, width);
    if p.score() + s.savings != before {
        return Err("residual cycle has wrong cost".into());
    }
    Ok(s)
}

/// Sample disjoint zero-cost cycles in the optimal residual graph.
/// Each temporal residual arc has at least one unit of capacity. Using an
/// arc at most once is conservative for tiers with several free addresses.
fn rotate(
    net: &mut Network,
    mut budget: usize,
    random: &mut impl FnMut(usize) -> usize,
) -> Vec<usize> {
    let mut movable = vec![];
    let mut tight = vec![false; net.edges.len()];
    let n = net.head.len();
    let mut visited = vec![0usize; n];
    for (i, a) in net.edges.iter().enumerate() {
        let slack = a.cost + net.dist[a.u] - net.dist[a.v];
        assert!(slack >= 0);
        if slack == 0 {
            tight[i] = true;
            if a.variable != NONE {
                movable.push(i)
            }
        }
    }
    let mut chosen = vec![];
    for end in (1..=movable.len()).rev() {
        if budget == 0 {
            break;
        }
        let pos = random(end);
        movable.swap(pos, end - 1);
        let i = movable[end - 1];
        if !tight[i] {
            continue;
        }
        let a = net.edges[i];
        let source = a.v;
        let target = a.u;
        net.queue.clear();
        net.queue.push_back(source);
        visited[source] = end;
        'search: while let Some(u) = net.queue.pop_front() {
            let mut j = net.head[u];
            while j != NONE {
                let b = net.edges[j];
                if tight[j] && visited[b.v] != end {
                    visited[b.v] = end;
                    net.prev[b.v] = j;
                    if b.v == target {
                        break 'search;
                    }
                    net.queue.push_back(b.v)
                }
                j = b.next
            }
        }
        if visited[target] != end {
            continue;
        }
        tight[i] = false;
        chosen.push(a.variable);
        let mut cost = a.cost;
        let mut u = target;
        while u != source {
            let j = net.prev[u];
            tight[j] = false;
            let b = net.edges[j];
            if b.variable != NONE {
                chosen.push(b.variable)
            }
            u = b.u;
            cost += b.cost;
        }
        assert_eq!(cost, 0);
        budget -= 1;
    }
    chosen
}

/// Explore equal-price allocations. Each pair is locally optimized before
/// the zero-cost cycle edits, so a walk can also improve the input score.
pub fn walk(
    p: &mut Program,
    pairs: &[(usize, usize)],
    budget: usize,
    mut random: impl FnMut(usize) -> usize,
) -> Result<Vec<(usize, usize, usize)>, String> {
    let before = p.verify()?;
    let lives = p.lives();
    let mut net = Network::default();
    let mut stats = FlowStats::default();
    let mut result = vec![];
    for &(lo, hi) in pairs {
        if lo == 0 || lo >= hi || hi > 100 {
            return Err("invalid pair".into());
        }
        let vars = p
            .tiers
            .iter()
            .enumerate()
            .filter(|(i, z)| (**z == lo || **z == hi) && lives[*i].2 > 0)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let mut count = 0;
        loop {
            net.build(&p.tiers, &lives, &vars, lo, hi);
            let Some((edit, gain)) = net.find(&mut stats) else {
                break;
            };
            for &v in &edit {
                p.tiers[v] = lo + hi - p.tiers[v]
            }
            count += edit.len();
            stats.savings += gain as usize * (hi - lo)
        }
        let edit = rotate(&mut net, budget, &mut random);
        for &v in &edit {
            p.tiers[v] = lo + hi - p.tiers[v]
        }
        count += edit.len();
        if count > 0 {
            result.push((lo, hi, count))
        }
    }
    if before != p.score() + stats.savings {
        return Err("unexpected pair walk cost".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_pairs_against_enumeration() {
        let mut seed = 187171371u64;
        let mut draw = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize % n
        };
        let mut net = Network::default();
        for trial in 0..800 {
            let (lo, hi) = if trial % 2 == 0 {
                (1usize, 2usize)
            } else {
                (2, 4)
            };
            let mut tiers = vec![];
            let mut live = vec![];
            let mut counts = vec![[0usize; 10]; hi + 1];
            for _ in 0..30 {
                if live.len() >= 10 {
                    break;
                }
                let a = draw(9);
                let b = a + 1 + draw(9 - a);
                let w = draw(5) + 1;
                let z = if draw(2) == 0 { lo } else { hi };
                if counts[z][a..b].iter().any(|&v| v == 2 * z - 1) {
                    continue;
                }
                for c in &mut counts[z][a..b] {
                    *c += 1
                }
                live.push((a, b, w));
                tiers.push(z);
            }
            // All random times fit within the SSA horizon of the real
            // programs. Give the tiny reference test the same allowance.
            net.rank.resize(12, 0);
            let mut values = (0..live.len()).collect::<Vec<_>>();
            let cost = |prices: &[usize]| {
                prices
                    .iter()
                    .zip(&live)
                    .map(|(&z, &(_, _, w))| z * w)
                    .sum::<usize>()
            };
            let feasible = |prices: &[usize]| {
                let mut occ = [[0usize; 10]; 5];
                for (&z, &(a, b, _)) in prices.iter().zip(&live) {
                    for x in &mut occ[z][a..b] {
                        *x += 1;
                        if *x >= 2 * z {
                            return false;
                        }
                    }
                }
                true
            };
            let mut best = cost(&tiers);
            for mask in 0..1 << live.len() {
                let p = (0..live.len())
                    .map(|i| if mask & (1 << i) == 0 { lo } else { hi })
                    .collect::<Vec<_>>();
                if feasible(&p) {
                    best = best.min(cost(&p))
                }
            }
            let mut stats = FlowStats::default();
            if hi == lo + 1 {
                stats = optimize(&mut tiers, &live, lo, hi, 1);
            } else {
                // The two-bin control excludes every intermediate tier.
                loop {
                    net.build(&tiers, &live, &values, lo, hi);
                    let Some((changes, _)) = net.find(&mut stats) else {
                        break;
                    };
                    for v in changes {
                        tiers[v] = lo + hi - tiers[v]
                    }
                }
            }
            assert!(feasible(&tiers));
            assert_eq!(cost(&tiers), best, "trial {trial} {stats:?}");
            values.reverse();
            net.build(&tiers, &live, &values, lo, hi);
            assert!(net.find(&mut FlowStats::default()).is_none());
            let flips = rotate(&mut net, 10, &mut draw);
            for i in flips {
                tiers[i] = lo + hi - tiers[i]
            }
            assert!(feasible(&tiers));
            assert_eq!(cost(&tiers), best);
        }
    }
}
