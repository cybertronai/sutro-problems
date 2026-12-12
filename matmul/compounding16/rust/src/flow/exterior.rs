//! Change storage at a remote endpoint of a local rewrite. Contract all
//! interior time nodes of a chosen window into one supernode. A path
//! leaving and returning to it reallocates values across the window
//! boundary without violating any exterior capacity. Ignore arcs whose
//! endpoints are both internal; a local synthesizer handles those values.
//! The current allocation is optimal for its pair. The residual potentials
//! therefore let us use a bounded, multi-source Dijkstra search outside.
use super::{FlowStats, Network, NONE};
use crate::Program;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Clone, Debug)]
pub struct Offer {
    pub first: usize,
    pub stop: usize,
    pub lo: usize,
    pub hi: usize,
    pub gain: i32,
    pub flips: Vec<usize>,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub pairs: usize,
    pub fixed: usize,
    pub windows: usize,
    pub disconnected: usize,
    pub expanded: usize,
    pub limited: usize,
    pub profitable: usize,
    pub neutral: usize,
    pub costly: usize,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub budget: usize,
    pub allowance: i32,
    pub cap: usize,
    pub windows: Vec<(usize, usize)>,
    pub pairs: Vec<(usize, usize)>,
}

struct Finder {
    dist: Vec<i32>,
    prev: Vec<usize>,
    touched: Vec<usize>,
    heap: BinaryHeap<Reverse<(i32, usize)>>,
}
impl Finder {
    fn new(n: usize) -> Self {
        Self {
            dist: vec![i32::MAX; n],
            prev: vec![NONE; n],
            touched: vec![],
            heap: BinaryHeap::new(),
        }
    }
    fn route(
        &mut self,
        net: &Network,
        l: usize,
        r: usize,
        slack: i32,
        budget: usize,
        stats: &mut Stats,
    ) -> Option<(Vec<usize>, i32)> {
        let a = net.time.partition_point(|&x| x <= l);
        let b = net.time.partition_point(|&x| x <= r);
        if a == b {
            stats.disconnected += 1;
            return None;
        }
        let min = *net.dist[a..b].iter().min().unwrap();
        let base = *net.dist[a..b].iter().max().unwrap();
        if base - min + slack < 0 {
            return None;
        }
        for u in self.touched.drain(..) {
            self.dist[u] = i32::MAX
        }
        self.heap.clear();
        // Source prices make the objective equal to the sum of original
        // arc costs once the path returns to any internal node.
        for u in a..b {
            let d = base - net.dist[u];
            self.heap.push(Reverse((d, u)));
            self.touched.push(u);
            self.dist[u] = d;
            self.prev[u] = NONE;
        }
        let mut best = slack + 1;
        let mut result = None;
        let mut pops = 0;
        while let Some(Reverse((d, u))) = self.heap.pop() {
            if d != self.dist[u] {
                continue;
            }
            if d + min - base >= best {
                break;
            }
            if pops == budget {
                stats.limited += 1;
                break;
            }
            pops += 1;
            let mut k = net.head[u];
            while k != NONE {
                let edge = net.edges[k];
                let v = edge.v;
                let next = d + edge.cost + net.dist[u] - net.dist[v];
                debug_assert!(next >= d);
                if (a..b).contains(&v) {
                    if (a..b).contains(&u) {
                        k = edge.next;
                        continue;
                    }
                    let fee = next + net.dist[v] - base;
                    if fee < best {
                        let mut flips = vec![];
                        let mut i = k;
                        while i != NONE {
                            let z = net.edges[i];
                            if z.variable != NONE {
                                flips.push(z.variable)
                            }
                            i = self.prev[z.u];
                        }
                        if !flips.is_empty() {
                            flips.sort_unstable();
                            result = Some((flips, -fee));
                            best = fee;
                        }
                    }
                } else if next < self.dist[v] && next + min - base < best {
                    if self.dist[v] == i32::MAX {
                        self.touched.push(v)
                    }
                    self.dist[v] = next;
                    self.prev[v] = k;
                    self.heap.push(Reverse((next, v)));
                }
                k = edge.next;
            }
        }
        stats.expanded += pops;
        result
    }
}
/// Produce proposals only. Each must be repaired and verified, including
/// the sentinels at cuts 0 (all inputs) and N (all final outputs).
pub fn collect(p: &Program, cfg: &Options) -> Result<(Vec<Offer>, Stats), String> {
    let n = p.ops.len();
    if cfg.windows.iter().any(|&(l, r)| l >= r || r > n)
        || cfg.pairs.iter().any(|&(a, b)| a == 0 || b <= a || b >= 64)
        || !(-1..=12).contains(&cfg.allowance)
        || cfg.budget == 0
        || cfg.cap == 0
    {
        return Err("invalid window or capacity bounds".into());
    }
    let mut net = Network::default();
    let mut state = Finder::new(n + 2);
    let mut out = vec![];
    let mut stats = Stats::default();
    let live = p.lives();
    for &(lo, hi) in &cfg.pairs {
        let ids = p
            .tiers
            .iter()
            .enumerate()
            .filter(|(i, z)| (**z == lo || **z == hi) && live[*i].2 > 0)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        if ids.is_empty() {
            continue;
        }
        net.build(&p.tiers, &live, &ids, lo, hi);
        stats.pairs += 1;
        if net.find(&mut FlowStats::default()).is_some() {
            stats.fixed += 1;
            continue;
        }
        let slack = cfg.allowance.div_euclid((hi - lo) as i32);
        for &(l, r) in &cfg.windows {
            stats.windows += 1;
            if let Some((flips, gain)) = state.route(&net, l, r, slack, cfg.budget, &mut stats) {
                let change = flips
                    .iter()
                    .map(|&v| {
                        if p.tiers[v] == lo {
                            -(live[v].2 as i32)
                        } else {
                            live[v].2 as i32
                        }
                    })
                    .sum::<i32>();
                if gain != change || flips.windows(2).any(|p| p[0] == p[1]) {
                    return Err("invalid exterior price".into());
                }
                match gain.cmp(&0) {
                    std::cmp::Ordering::Less => stats.costly += 1,
                    std::cmp::Ordering::Equal => stats.neutral += 1,
                    std::cmp::Ordering::Greater => stats.profitable += 1,
                }
                out.push(Offer {
                    first: l,
                    stop: r,
                    lo,
                    hi,
                    gain: gain * (hi - lo) as i32,
                    flips,
                });
                if out.len() == cfg.cap {
                    return Ok((out, stats));
                }
            }
        }
    }
    Ok((out, stats))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unchanged_feasibility_outside() {
        let p = Program::parse(include_str!("../../../results/leader.ir")).unwrap();
        let options = Options {
            budget: 300,
            allowance: 1,
            cap: 600,
            windows: (0..p.ops.len() - 28)
                .step_by(37)
                .map(|i| (i, i + 28))
                .collect(),
            pairs: (1..19).map(|k| (k, k + 1)).collect(),
        };
        let (offers, _) = collect(&p, &options).unwrap();
        assert!(offers.len() >= 25);
        let live = p.lives();
        for a in &offers {
            let mut q = p.clone();
            for &v in &a.flips {
                q.tiers[v] = a.lo + a.hi - p.tiers[v];
                let (s, e, _) = live[v];
                assert!(s <= a.first || e > a.stop);
            }
            assert_eq!(p.score() as i32 - q.score() as i32, a.gain);
            for z in [a.lo, a.hi] {
                let mut occ = vec![0i32; p.ops.len() + 2];
                for (i, &k) in q.tiers.iter().enumerate() {
                    if k == z {
                        occ[live[i].0] += 1;
                        occ[live[i].1] -= 1
                    }
                }
                let mut count = 0;
                for (t, c) in occ.into_iter().enumerate() {
                    count += c;
                    if t <= a.first || t >= a.stop {
                        assert!(count < 2 * z as i32)
                    }
                }
            }
        }
    }
}
