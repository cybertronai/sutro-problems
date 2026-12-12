//! Exact price comparison for completed proposals in a finite region.
//! Keep all lifetimes crossing either end at their original prices.
//! Incoming and outgoing values induce two time-varying capacities.
use super::{Patch, Prices, Trace};
use crate::{replay::START, N};
use std::collections::VecDeque;
use sutro16::Code;

#[derive(Clone, Copy, Default)]
struct Entry {
    tier: usize,
    end: usize,
    reads: i32,
    fixed: bool,
}
#[derive(Clone, Copy)]
struct Arc {
    to: usize,
    room: i32,
    fee: i32,
    next: usize,
}
const NONE: usize = usize::MAX;
struct Net {
    arcs: Vec<Arc>,
    first: Vec<usize>,
}
impl Net {
    fn new(n: usize) -> Self {
        Self {
            arcs: Vec::with_capacity(n * 5),
            first: vec![NONE; n],
        }
    }
    fn add(&mut self, u: usize, v: usize, room: i32, fee: i32) {
        if room <= 0 {
            return;
        }
        let at = self.arcs.len();
        self.arcs.push(Arc {
            to: v,
            room,
            fee,
            next: self.first[u],
        });
        self.arcs.push(Arc {
            to: u,
            room: 0,
            fee: -fee,
            next: self.first[v],
        });
        self.first[u] = at;
        self.first[v] = at + 1;
    }
    /// Initial arcs form a DAG. Successive shortest augmentations
    /// preserve optimality even with negative read rewards.
    fn cost(&mut self, src: usize, sink: usize, mut amount: i32) -> Option<i32> {
        let mut result = 0;
        let n = self.first.len();
        let mut dist = vec![0i32; n];
        let mut queued = vec![false; n];
        let mut pred = vec![NONE; n];
        let mut queue = VecDeque::with_capacity(n);
        while amount > 0 {
            dist.fill(i32::MAX);
            dist[src] = 0;
            queue.push_back(src);
            queued[src] = true;
            while let Some(u) = queue.pop_front() {
                queued[u] = false;
                let mut k = self.first[u];
                while k != NONE {
                    let e = self.arcs[k];
                    let v = e.to;
                    let d = dist[u] + e.fee;
                    if e.room > 0 && d < dist[v] {
                        dist[v] = d;
                        pred[v] = k;
                        if !queued[v] {
                            queued[v] = true;
                            if queue.front().is_some_and(|&w| d < dist[w]) {
                                queue.push_front(v);
                            } else {
                                queue.push_back(v);
                            }
                        }
                    }
                    k = e.next;
                }
            }
            if dist[sink] == i32::MAX {
                return None;
            }
            let mut u = sink;
            let mut push = amount;
            while u != src {
                let k = pred[u];
                push = push.min(self.arcs[k].room);
                u = self.arcs[k ^ 1].to;
            }
            u = sink;
            while u != src {
                let k = pred[u];
                self.arcs[k].room -= push;
                self.arcs[k ^ 1].room += push;
                u = self.arcs[k ^ 1].to;
            }
            result += push * dist[sink];
            amount -= push;
        }
        Some(result)
    }
}

/// 'delta' indicates capacity changes at each cut. The first entry
/// has the capacity at the start of the first new value's lifetime.
fn solve(mut delta: Vec<[i32; 2]>, intervals: &[(usize, usize, i32)]) -> Option<i32> {
    let n = delta.len();
    let (src, sink) = (n, n + 1);
    let mut net = Net::new(n + 2);
    let mut diff = vec![0; n];
    for &(s, e, reward) in intervals {
        if s >= e || e >= n {
            return None;
        }
        diff[s] += 1;
        diff[e] -= 1;
        net.add(s, e, 1, -reward);
    }
    for i in 1..n {
        let previous = delta[i - 1];
        for (v, w) in delta[i].iter_mut().zip(previous) {
            *v += w;
        }
    }
    let (mut old, mut supply, mut live) = (0, 0, 0);
    for (i, &[cheap, dear]) in delta.iter().enumerate() {
        live += diff[i];
        let room = cheap + dear - live;
        if room < 0 || dear < 0 || cheap < 0 {
            return None;
        }
        if i + 1 == n {
            break;
        }
        if cheap > old {
            net.add(src, i, cheap - old, 0);
            supply += cheap - old;
        } else if cheap < old {
            net.add(i, sink, old - cheap, 0);
        }
        old = cheap;
        // Never allow more unfilled cheap capacity than the total
        // unfilled capacity. This enforces the expensive limit too.
        net.add(i, i + 1, room.min(cheap), 0);
    }
    net.add(n - 1, sink, old, 0);
    net.cost(src, sink, supply).map(|w| -w)
}

impl Prices {
    /// Maximum savings relative to the parent with a restricted set
    /// of eligible lifetimes and fixed readers. A value must both be
    /// born and retire inside the padded region to change its price.
    /// None means these local conditions cannot be met. A whole-graph
    /// flow may still assign the proposal successfully.
    pub fn local_gain(&self, t: &Trace<'_>, p: &Patch, radius: usize) -> Option<i32> {
        let [a, b] = self.tier;
        if p.lo >= p.hi || p.hi > t.p.ops.len() || !p.incoming.is_empty() {
            return None;
        }
        let lo = p.lo.saturating_sub(radius);
        let hi = p.hi.saturating_add(radius).min(t.p.ops.len());
        let left = p.lo - lo;
        let right = left + p.ops.len();
        let n = right + hi - p.hi;
        let slot = |z: usize| {
            if z == a {
                Some(0)
            } else if z == b {
                Some(1)
            } else {
                None
            }
        };
        let mut delta = vec![[0i32; 2]; n + 1];
        delta[0] = [i32::from(t.free[lo][a]), i32::from(t.free[lo][b])];
        let mut entries = vec![Entry::default(); n];
        let mut exports = vec![NONE; p.hi - p.lo];
        for &(v, u) in &p.exports {
            if !(N + p.lo..N + p.hi).contains(&v) || u < START || u - START >= p.ops.len() {
                return None;
            }
            let at = u - START + left;
            exports[v - N - p.lo] = at;
            entries[at].fixed |= t.live[v].1 > hi;
        }
        let mut incoming = vec![];
        for i in 0..n {
            let (op, z) = if (left..right).contains(&i) {
                p.ops[i - left]
            } else {
                let old = if i < left { lo + i } else { p.hi + i - right };
                entries[i].fixed = t.live[N + old].1 > hi;
                (t.p.ops[old], t.p.tiers[N + old])
            };
            entries[i].tier = z;
            for u in [op.a, op.b]
                .into_iter()
                .take(if op.code == Code::Copy { 1 } else { 2 })
            {
                if u < N + lo {
                    if t.live[u].1 <= hi && slot(t.p.tiers[u]).is_some() {
                        incoming.push((u, i + 1));
                    }
                    continue;
                }
                let index = if u >= START {
                    left + (u - START)
                } else if u < N + p.lo {
                    u - (N + lo)
                } else if u < N + p.hi {
                    exports[u - (N + p.lo)]
                } else {
                    right + (u - (N + p.hi))
                };
                if index >= i {
                    return None;
                }
                entries[index].end = i + 1;
                entries[index].reads += 1;
            }
        }
        incoming.sort_unstable();
        let mut prev = NONE;
        for (u, e) in incoming.into_iter().rev() {
            if u != prev {
                delta[e][slot(t.p.tiers[u])?] += 1;
                prev = u;
            }
        }
        let mut old = 0;
        let mut intervals = vec![];
        for (i, x) in entries.into_iter().enumerate() {
            let Some(k) = slot(x.tier) else { continue };
            if x.fixed {
                delta[i + 1][k] -= 1;
            } else {
                if x.end == 0 {
                    return None;
                }
                intervals.push((i + 1, x.end, x.reads));
                if k == 0 {
                    old += x.reads
                }
            }
        }
        let new = solve(delta, &intervals)?;
        Some(p.gain + (new - old) * (b - a) as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parity::marginal::Options, replay, reserve::JOINT_BOUND, timing, Config, VARIED};
    use sutro16::Program;

    #[test]
    fn exact_under_changing_capacities() {
        for seed in 0..380u64 {
            let mut r = seed;
            let mut draw = |n: usize| {
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                (r >> 32) as usize % n
            };
            let n = 4 + draw(5);
            let cap = (0..n)
                .map(|_| [draw(5) as i32, draw(4) as i32])
                .collect::<Vec<_>>();
            let mut delta = cap.clone();
            for i in 1..n {
                delta[i][0] -= cap[i - 1][0];
                delta[i][1] -= cap[i - 1][1];
            }
            let intervals = (0..draw(10))
                .map(|_| {
                    let s = draw(n - 1);
                    (s, s + 1 + draw(n - s - 1), 1 + draw(6) as i32)
                })
                .collect::<Vec<_>>();
            let mut exact = None;
            for k in 0..1 << intervals.len() {
                let mut free = cap.clone();
                let mut value = 0;
                for (i, &(s, e, reads)) in intervals.iter().enumerate() {
                    let side = (k >> i) & 1usize;
                    for cut in &mut free[s..e] {
                        cut[side] -= 1
                    }
                    if side == 0 {
                        value += reads
                    }
                }
                if free.iter().flatten().all(|&x| x >= 0) {
                    exact = exact.max(Some(value))
                }
            }
            assert_eq!(solve(delta, &intervals), exact, "seed {seed}");
        }
    }

    /// Build the restricted problem again directly from a full
    /// substituted graph. Enumerate the legal assignments on small cases.
    fn brute(t: &Trace<'_>, p: &Patch, z: usize, w: usize, d: usize) -> Option<Option<i32>> {
        let q = replay::assemble_verified_graph(t.p, vec![p]).unwrap();
        let lo = p.lo.saturating_sub(d);
        let hi = (p.lo + p.ops.len() + d).min(q.ops.len());
        let mut free = vec![[(2 * z - 1) as i32, (2 * w - 1) as i32]; hi + 1 - lo];
        let mut inside = vec![];
        for (i, (s, e, reads)) in q.lives().into_iter().enumerate() {
            let tier = q.tiers[i];
            if (tier != z && tier != w) || s > hi || e <= lo {
                continue;
            }
            if s > lo && e <= hi {
                inside.push((s - lo, e - lo, reads, tier));
            } else {
                for cut in &mut free[s.saturating_sub(lo)..e.min(hi + 1) - lo] {
                    cut[usize::from(tier == w)] -= 1
                }
            }
        }
        if inside.len() > 12 {
            return None;
        }
        let mut best = None;
        for mask in 0usize..1usize << inside.len() {
            let mut rem = free.clone();
            let mut gain = p.gain;
            for (i, &(s, e, k, old)) in inside.iter().enumerate() {
                let side = (mask >> i) & 1;
                let tier = [z, w][side];
                for cut in &mut rem[s..e] {
                    cut[side] -= 1
                }
                gain += (old as i32 - tier as i32) * k as i32;
            }
            if rem.iter().flatten().all(|&x| x >= 0) {
                best = best.max(Some(gain))
            }
        }
        Some(best)
    }

    #[test]
    fn rebound_inputs_and_padding_match_substituted_graph() {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p)
            .unwrap()
            .with_delay(1)
            .with_forks(true)
            .with_late_exports(true);
        let mode = VARIED
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | JOINT_BOUND
            | timing::sum_relays(1);
        let mut tested = 0;
        for (a, b) in [(1, 2), (1, 3), (3, 4)] {
            let prices = Prices::new(&p, a, b).unwrap();
            assert_eq!(prices.gap, 0);
            for (i, at) in [0, 61, 126, 644, 2318, 3148, 4090].into_iter().enumerate() {
                let cfg = Config {
                    width: 125,
                    span: 0,
                    extra: 2,
                    seed: 1558119 + i as u64,
                    mode,
                    ..Config::default()
                };
                let c = Options {
                    width: 4 + i % 3,
                    completions: 7,
                    scale: [0, 40, -20][i % 3],
                    cfg,
                    ..Default::default()
                };
                let (list, _) = prices.alternatives(&t, at, c).unwrap();
                for patch in list.iter().take(2) {
                    let q = prices.recover(&p, vec![patch], c).unwrap();
                    assert!(q.addresses().is_ok());
                    let actual = p.score() as i32 - q.score() as i32;
                    let mut best = None;
                    for d in [0, 2, 7, 17, 30] {
                        let gain = prices.local_gain(&t, patch, d);
                        if d <= 2 {
                            if let Some(exact) = brute(&t, patch, a, b, d) {
                                assert_eq!(gain, exact);
                                tested += 1
                            }
                        }
                        assert!(gain >= best && gain <= Some(actual));
                        best = gain;
                    }
                }
            }
        }
        assert!(tested >= 20);
    }
}
