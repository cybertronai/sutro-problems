//! Price a short violation of a storage limit, then remove the violation
//! by changing the instruction order. On any fixed order the network is
//! the integral two-tier circulation in the parent module. After reaching
//! an optimum, consider one extra zero-cost arc spanning a few time cuts.
//! A negative cycle using that arc is an improving tier assignment that
//! fits every cut outside its endpoints. Try to make it feasible by an
//! exact search over dependency-closed subsets in the affected region.
//! The search is bounded; a rejected proposal proves no global bound.
use super::{FlowStats, Network, NONE};
use crate::{Code, Program};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const BASE: usize = 512;
const Z: usize = 40;
const W: usize = 22;
type Live = (usize, usize, usize);

#[derive(Clone, Debug)]
pub struct Options {
    pub first: usize,
    pub last: usize,
    pub width: usize,
    pub gap: usize,
    pub pad: usize,
    pub budget: usize,
    pub max_proposals: usize,
    pub seed: u64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            first: 1,
            last: 12,
            width: 2,
            gap: 3,
            pad: 4,
            budget: 512,
            max_proposals: 5000,
            seed: 38563,
        }
    }
}
#[derive(Default, Debug)]
pub struct Stats {
    pub pairs: usize,
    pub arcs: usize,
    pub popped: usize,
    pub proposals: usize,
    pub seen: usize,
    pub limited: usize,
    pub region: (usize, usize),
    pub order: Vec<usize>,
    pub tiers: (usize, usize),
    pub flips: Vec<usize>,
    pub gain: usize,
}
struct Search {
    heap: BinaryHeap<Reverse<(i32, usize)>>,
    touched: Vec<usize>,
    dist: Vec<i32>,
    path: Vec<usize>,
}
impl Search {
    fn new(n: usize) -> Self {
        Self {
            heap: BinaryHeap::new(),
            touched: vec![],
            dist: vec![i32::MAX; n],
            path: vec![NONE; n],
        }
    }
    // Reduced arc costs are nonnegative once net.find returns None.
    // Stop at the first shortest return path below the required threshold.
    fn route(
        &mut self,
        net: &Network,
        from: usize,
        to: usize,
        slack: i32,
        stats: &mut Stats,
    ) -> Option<Vec<usize>> {
        for u in self.touched.drain(..) {
            self.dist[u] = i32::MAX
        }
        self.heap.clear();
        self.dist[from] = 0;
        self.touched.push(from);
        self.heap.push(Reverse((0, from)));
        while let Some(Reverse((d, v))) = self.heap.pop() {
            if self.dist[v] != d {
                continue;
            }
            stats.popped += 1;
            if v == to {
                let mut flips = vec![];
                let mut u = v;
                while u != from {
                    let edge = net.edges[self.path[u]];
                    if edge.variable != NONE {
                        flips.push(edge.variable)
                    }
                    u = edge.u;
                }
                return Some(flips);
            }
            let mut j = net.head[v];
            while j != NONE {
                let a = net.edges[j];
                let alt = d + a.cost + net.dist[v] - net.dist[a.v];
                debug_assert!(alt >= d);
                if alt <= slack && alt < self.dist[a.v] {
                    if self.dist[a.v] == i32::MAX {
                        self.touched.push(a.v)
                    }
                    self.dist[a.v] = alt;
                    self.path[a.v] = j;
                    self.heap.push(Reverse((alt, a.v)));
                }
                j = a.next;
            }
        }
        None
    }
}
#[derive(Clone, Copy, Default)]
struct Step {
    deps: u32,
    dest: usize,
    sources: [(usize, u32); 2],
}
struct Schedule {
    steps: [Step; W],
    end: u32,
    visited: Vec<u32>,
    token: u32,
    slots: [i16; Z],
    order: [usize; W],
    budget: usize,
}
impl Schedule {
    fn new(n: usize) -> Self {
        Self {
            steps: [Step::default(); W],
            end: 0,
            visited: vec![0; 1 << n],
            token: 0,
            slots: [0; Z],
            order: [0; W],
            budget: 0,
        }
    }
    fn visit(&mut self, done: u32, stats: &mut Stats) -> bool {
        if done == self.end {
            return true;
        }
        if self.visited[done as usize] == self.token || self.budget == 0 {
            return false;
        }
        self.visited[done as usize] = self.token;
        self.budget -= 1;
        stats.seen += 1;
        let mut remaining = self.end ^ done;
        while remaining != 0 {
            let i = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let s = self.steps[i];
            if s.deps & !done != 0 {
                continue;
            }
            let next = done | (1 << i);
            let mut freed = [0, 0];
            for (j, &(z, mask)) in s.sources.iter().enumerate() {
                if z != 0 && mask & !next == 0 {
                    freed[j] = z;
                    self.slots[z] += 1;
                }
            }
            if self.slots[s.dest] > 0 {
                self.slots[s.dest] -= 1;
                self.order[done.count_ones() as usize] = i;
                if self.visit(next, stats) {
                    return true;
                }
                self.slots[s.dest] += 1;
            }
            for z in freed {
                if z != 0 {
                    self.slots[z] -= 1
                }
            }
            if self.budget == 0 {
                return false;
            }
        }
        false
    }

    fn arrange(
        &mut self,
        ctx: &Context<'_>,
        l: usize,
        r: usize,
        delta: &Delta<'_>,
        stats: &mut Stats,
        budget: usize,
    ) -> Option<Vec<usize>> {
        let p = ctx.p;
        self.slots = ctx.free[l];
        let tier = |v: usize| {
            if delta.ids.contains(&v) {
                delta.other(p.tiers[v])
            } else {
                p.tiers[v]
            }
        };
        for &v in delta.ids {
            let (a, b, _) = ctx.live[v];
            if a <= l && l < b {
                self.slots[p.tiers[v]] += 1;
                self.slots[delta.other(p.tiers[v])] -= 1;
            }
        }
        debug_assert!(self.slots.iter().all(|&n| n >= 0));
        self.end = (1u32 << (r - l)) - 1;
        for i in l..r {
            let op = p.ops[i];
            let mut step = Step {
                dest: tier(i + BASE),
                ..Default::default()
            };
            for (j, v) in [op.a, op.b].into_iter().enumerate() {
                if j == 1 && (op.code == Code::Copy || op.b == op.a) {
                    continue;
                }
                if v >= l + BASE {
                    step.deps |= 1 << (v - l - BASE)
                }
                if ctx.live[v].1 <= r {
                    let mut mask = 0;
                    for k in l..r {
                        let op = p.ops[k];
                        if op.a == v || (op.code != Code::Copy && op.b == v) {
                            mask |= 1 << (k - l)
                        }
                    }
                    step.sources[j] = (tier(v), mask);
                }
            }
            self.steps[i - l] = step;
        }
        self.token += 1;
        self.budget = budget;
        if self.visit(0, stats) {
            Some(self.order[..r - l].iter().map(|&i| i + l).collect())
        } else {
            if self.budget == 0 {
                stats.limited += 1
            }
            None
        }
    }
}
struct Context<'a> {
    p: &'a Program,
    live: Vec<Live>,
    free: Vec<[i16; Z]>,
}
impl<'a> Context<'a> {
    fn new(p: &'a Program) -> Result<Self, String> {
        let live = p.lives();
        let mut free = vec![[0i16; Z]; p.ops.len() + 2];
        for z in 1..Z {
            free[0][z] = (2 * z - 1) as i16
        }
        for (i, &(s, e, w)) in live.iter().enumerate() {
            let z = p.tiers[i];
            if w == 0 || s >= e || z >= Z {
                return Err("unsupported lifetime or tier for retiming".into());
            }
            free[s][z] -= 1;
            free[e][z] += 1;
        }
        for i in 1..free.len() {
            for j in 1..Z {
                free[i][j] += free[i - 1][j]
            }
        }
        if free.iter().flatten().any(|&v| v < 0) {
            return Err("infeasible starting tiers".into());
        }
        Ok(Self { p, live, free })
    }
}
struct Delta<'a> {
    lo: usize,
    hi: usize,
    ids: &'a [usize],
}
impl Delta<'_> {
    fn other(&self, z: usize) -> usize {
        self.lo + self.hi - z
    }
}
fn rebuild(p: &Program, s: &Stats) -> Result<Program, String> {
    let mut q = p.clone();
    let (lo, hi) = s.tiers;
    for &v in &s.flips {
        q.tiers[v] = lo + hi - q.tiers[v]
    }
    let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
    for (i, &k) in s.order.iter().enumerate() {
        map[BASE + k] = BASE + s.region.0 + i
    }
    for (i, mut op) in p.ops.iter().copied().enumerate() {
        op.a = map[op.a];
        op.b = map[op.b];
        q.ops[map[BASE + i] - BASE] = op;
    }
    for k in &mut q.outputs {
        *k = map[*k]
    }
    let tiers = q.tiers.clone();
    for &i in &s.order {
        q.tiers[map[BASE + i]] = tiers[BASE + i]
    }
    if q.verify()? + s.gain != p.score() {
        return Err("retiming gain mismatch".into());
    }
    q.addresses()?;
    Ok(q)
}

fn shuffle<T>(v: &mut [T], state: &mut u64) {
    for j in (1..v.len()).rev() {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = ((*state >> 16) as usize) % (j + 1);
        v.swap(x, j)
    }
}

pub fn search(p: &Program, opt: &Options) -> Result<(Program, Stats), String> {
    search_with(p, opt, None)
}

/// A provisional improvement. Its assignment fails at least one capacity
/// constraint in [start,end), so do not emit it without resynthesis.
#[derive(Clone, Debug)]
pub struct Offer {
    pub lo: usize,
    pub hi: usize,
    pub gain: usize,
    pub start: usize,
    pub end: usize,
    pub flips: Vec<usize>,
}

pub fn search_with(
    p: &Program,
    opt: &Options,
    mut proposals: Option<&mut Vec<Offer>>,
) -> Result<(Program, Stats), String> {
    let mut stats = Stats::default();
    if opt.first == 0
        || opt.last >= Z
        || opt.first >= opt.last
        || opt.gap == 0
        || opt.width == 0
        || opt.gap > W - 1
        || opt.pad > (W - opt.gap - 1) / 2
        || opt.budget == 0
        || opt.max_proposals == 0
    {
        return Err("invalid retiming options".into());
    }
    let ctx = Context::new(p)?;
    let mut seed = opt.seed;
    let mut net = Network::default();
    let mut flow = FlowStats::default();
    let mut scheduler = Schedule::new(opt.gap + 1 + 2 * opt.pad);
    let mut finder = Search::new(p.ops.len() + 2);
    let mut pairs = vec![];
    for lo in opt.first..opt.last {
        for hi in lo + 1..=(lo + opt.width.min(Z)).min(opt.last) {
            pairs.push((lo, hi))
        }
    }
    shuffle(&mut pairs, &mut seed);
    let mut arcs = vec![];
    for (lo, hi) in pairs {
        stats.pairs += 1;
        let mut values = p
            .tiers
            .iter()
            .enumerate()
            .filter(|(_, z)| **z == lo || **z == hi)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        shuffle(&mut values, &mut seed);
        if values.is_empty() {
            continue;
        }
        net.build(&p.tiers, &ctx.live, &values, lo, hi);
        if let Some((flips, gain)) = net.find(&mut flow) {
            stats.gain = gain as usize * (hi - lo);
            stats.flips = flips;
            stats.tiers = (lo, hi);
            return Ok((rebuild(p, &stats)?, stats));
        }
        arcs.clear();
        for i in 0..net.time.len() {
            if net.time[i] == 0 {
                continue;
            }
            for j in i + 1..net.time.len() {
                if net.time[j] - net.time[i] > opt.gap || net.time[j] > p.ops.len() {
                    break;
                }
                let delta = net.dist[j] - net.dist[i];
                if delta > 0 {
                    arcs.push((j, i, delta))
                }
                if delta < 0 {
                    arcs.push((i, j, -delta))
                }
            }
        }
        shuffle(&mut arcs, &mut seed);
        for &(from, to, diff) in &arcs {
            stats.arcs += 1;
            let Some(flips) = finder.route(&net, from, to, diff - 1, &mut stats) else {
                continue;
            };
            if flips.is_empty() {
                continue;
            }
            let change = flips
                .iter()
                .map(|&v| {
                    if p.tiers[v] == lo {
                        -(ctx.live[v].2 as i32)
                    } else {
                        ctx.live[v].2 as i32
                    }
                })
                .sum::<i32>();
            if change <= 0 {
                return Err("non-improving residual path".into());
            }
            let l = net.time[from.min(to)].saturating_sub(1 + opt.pad);
            let r = (net.time[from.max(to)] + opt.pad).min(p.ops.len());
            stats.proposals += 1;
            let delta = Delta {
                lo,
                hi,
                ids: &flips,
            };
            if let Some(order) = scheduler.arrange(&ctx, l, r, &delta, &mut stats, opt.budget) {
                stats.order = order;
                stats.gain = change as usize * (hi - lo);
                stats.region = (l, r);
                stats.tiers = (lo, hi);
                stats.flips = flips;
                return Ok((rebuild(p, &stats)?, stats));
            }
            if let Some(out) = proposals.as_mut() {
                let mut start = NONE;
                let mut end = 0;
                for t in net.time[from.min(to)]..net.time[from.max(to)] {
                    let mut incr = 0;
                    for &v in &flips {
                        let (a, b, _) = ctx.live[v];
                        if a <= t && t < b {
                            incr += if p.tiers[v] == lo { -1 } else { 1 }
                        }
                    }
                    if incr > ctx.free[t][lo] || -incr > ctx.free[t][hi] {
                        start = start.min(t);
                        end = t + 1;
                    }
                }
                if end <= start {
                    return Err("relaxed path would already be feasible".into());
                }
                let mut flips = flips;
                flips.sort_unstable();
                out.push(Offer {
                    lo,
                    hi,
                    gain: change as usize * (hi - lo),
                    start,
                    end,
                    flips,
                });
            }
            if stats.proposals >= opt.max_proposals {
                return Ok((p.clone(), stats));
            }
        }
    }
    Ok((p.clone(), stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256;
    #[test]
    fn replay_two_gaps() {
        let mut p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        for (seed, site, sha) in [
            (
                38563,
                7608,
                "0cc4a775503743a328907ee149dfa84cb90125bc0051c025abe10481a9c0f47b",
            ),
            (
                48080,
                7639,
                "b15716b8392ff7d0ad059380841ae4b273116986a08e5009bb0342c1579c129f",
            ),
        ] {
            let cfg = Options {
                gap: 2,
                seed,
                ..Default::default()
            };
            let (q, s) = search(&p, &cfg).unwrap();
            assert_eq!(s.gain, 1);
            assert_eq!(s.flips, vec![site]);
            let (l, r) = s.region;
            let mut permutation = s.order.clone();
            permutation.sort_unstable();
            assert_eq!(permutation, (l..r).collect::<Vec<_>>());
            assert_ne!(s.order, permutation);
            assert_eq!(q.verify().unwrap() + 1, p.score());
            let ir = q.emit().unwrap();
            assert_eq!(sha256(&ir), sha);
            assert_eq!(Program::parse(&ir).unwrap(), q);
            p = q;
        }
    }
    #[test]
    fn budget_does_not_publish_overfull_programs() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let cfg = Options {
            gap: 2,
            budget: 1,
            max_proposals: 40,
            ..Default::default()
        };
        let mut candidates = vec![];
        let (q, s) = search_with(&p, &cfg, Some(&mut candidates)).unwrap();
        assert_eq!(q, p);
        assert!(s.proposals <= cfg.max_proposals);
        assert!(!candidates.is_empty());
        for candidate in candidates {
            let mut invalid = p.clone();
            for v in candidate.flips {
                invalid.tiers[v] = candidate.lo + candidate.hi - p.tiers[v];
            }
            assert_eq!(p.score(), invalid.score() + candidate.gain);
            assert!(invalid.addresses().is_err());
        }
    }
}
