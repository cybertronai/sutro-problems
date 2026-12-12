//! Improving residual paths under a temporary one-slot overdraft.
//! A flow unit moving forward on a value arc assigns that value to the
//! cheap tier. Residual idle arcs preserve capacity at all other cuts.
use super::{scramble, Config, Index, Overlap, Prices, Proposal, Reverse};
use std::collections::{BinaryHeap, VecDeque};

#[derive(Clone, Copy, Debug)]
struct Arc {
    to: usize,
    value: usize,
    fee: i64,
}

struct Net {
    slots: Vec<usize>,
    adj: Vec<Vec<Arc>>,
    height: Vec<i64>,
    scale: i64,
    cheap: usize,
    dear: usize,
}

const IDLE: usize = usize::MAX;

impl Net {
    fn build(t: &Index<'_>, z: usize, w: usize, salt: Option<u64>) -> Result<Self, String> {
        let mut ids = vec![];
        let mut slots = vec![];
        for (i, &(s, e, r)) in t.lives.iter().enumerate() {
            if r > 0 && (t.p.tiers[i] == z || t.p.tiers[i] == w) {
                ids.push(i);
                slots.extend([s, e]);
            }
        }
        slots.sort_unstable();
        slots.dedup();
        let n = slots.len();
        let mut rank = vec![0; t.free.len()];
        for (i, &cut) in slots.iter().enumerate() {
            rank[cut] = i;
        }
        let mut adj = vec![vec![]; n];
        let scale = n as i64 * 16 + 1;
        for i in ids {
            let (s, e, r) = t.lives[i];
            let (s, e) = (rank[s], rank[e]);
            let (from, to, fee) = if t.p.tiers[i] == z {
                (e, s, r as i64)
            } else {
                (s, e, -(r as i64))
            };
            let tie = 1 + salt.map_or(0, |x| scramble(x ^ i as u64) % 16) as i64;
            adj[from].push(Arc {
                to,
                value: i,
                fee: fee * scale + tie,
            });
        }
        for (i, &at) in slots.iter().enumerate().take(n.saturating_sub(1)) {
            // Reclaim one currently idle cheap slot or relax one
            // expensive assignment. One path never uses an arc twice.
            if t.free[at][z] > 0 {
                adj[i + 1].push(Arc {
                    to: i,
                    value: IDLE,
                    fee: 0,
                });
            }
            if t.free[at][w] > 0 {
                adj[i].push(Arc {
                    to: i + 1,
                    value: IDLE,
                    fee: 0,
                });
            }
        }
        let mut height = vec![0i64; n];
        let mut q = (0..n).collect::<VecDeque<_>>();
        let mut active = vec![true; n];
        let mut hops = vec![0usize; n];
        while let Some(u) = q.pop_front() {
            active[u] = false;
            for a in &adj[u] {
                let v = a.to;
                let candidate = height[u] + a.fee;
                if height[v] > candidate {
                    height[v] = candidate;
                    hops[v] = hops[u] + 1;
                    if hops[v] >= n {
                        return Err(format!(
                            "negative cycle, optimize tier pair {z}/{w} before using --loan"
                        ));
                    }
                    if !active[v] {
                        q.push_back(v);
                        active[v] = true;
                    }
                }
            }
        }
        for (u, list) in adj.iter_mut().enumerate() {
            for a in list {
                a.fee += height[u] - height[a.to];
                debug_assert!(a.fee >= 0);
            }
        }
        Ok(Self {
            slots,
            adj,
            height,
            scale,
            cheap: z,
            dear: w,
        })
    }

    fn trace(
        &self,
        t: &Index<'_>,
        source: usize,
        target: usize,
        pred: &[(usize, usize)],
        price: i64,
    ) -> Result<Option<Proposal>, String> {
        let mut changes = vec![];
        let mut h = target;
        while h != source {
            let (u, i) = pred[h];
            if i != IDLE {
                changes.push((
                    i,
                    if t.p.tiers[i] == self.cheap {
                        self.dear
                    } else {
                        self.cheap
                    },
                ));
            }
            h = u;
        }
        if changes.is_empty() {
            return Ok(None);
        }
        let first = changes[0].0;
        let last = changes.last().unwrap().0;
        changes.sort_unstable();
        let lo = self.slots[source.min(target)];
        let hi = self.slots[source.max(target)];
        let mut delta = vec![0i16; hi - lo + 1];
        let mut gain = 0isize;
        let mut extent = 0;
        for &(i, z) in &changes {
            let (s, e, r) = t.lives[i];
            gain += (t.p.tiers[i] as isize - z as isize) * r as isize;
            extent = extent.max(lo.saturating_sub(s)).max(e.saturating_sub(hi));
            if s < hi && e > lo {
                let d = if z == self.cheap { 1 } else { -1 };
                delta[s.max(lo) - lo] += d;
                delta[e.min(hi) - lo] -= d;
            }
        }
        if gain < 0
            || -price.div_euclid(self.scale) * (self.dear - self.cheap) as i64 != gain as i64
        {
            return Err("residual price mismatch".into());
        }
        let mut d = 0i16;
        let mut burden = 0;
        let mut start = hi;
        let mut stop = lo;
        for (k, &add) in delta.iter().take(hi - lo).enumerate() {
            d += add;
            let at = lo + k;
            let over = (d - t.free[at][self.cheap]).max(-d - t.free[at][self.dear]);
            if over > 0 {
                if over != 1 {
                    return Err("projected more than one extra slot".into());
                }
                start = start.min(at);
                stop = at + 1;
                burden += 1;
            }
        }
        if burden == 0 && gain == 0 {
            return Ok(None);
        }
        if burden == 0 {
            return Err("improving residual path requires no borrowed slot".into());
        }
        let anchor = Overlap {
            old: last,
            new: first,
            start,
            stop,
        };
        Ok(Some(Proposal {
            anchor,
            changes,
            gain: gain as usize,
            salt: 0,
            extent,
            burden,
        }))
    }

    // A prescribed long-lived interval is the first arc. Remove the
    // starting vertex from the Dijkstra search so that no simple
    // completion can use the prescribed value a second time. Reversing
    // the residual graph also covers the last-arc case.
    fn forced(
        &self,
        t: &Index<'_>,
        c: &Config,
        round: usize,
        out: &mut Prices,
    ) -> Result<(), String> {
        let n = self.slots.len();
        let mut rev = vec![vec![]; n];
        for (u, list) in self.adj.iter().enumerate() {
            for &arc in list {
                rev[arc.to].push(Arc { to: u, ..arc })
            }
        }
        let mut dist = vec![i64::MAX; n];
        let mut pred = vec![(0, IDLE); n];
        let mut queue = BinaryHeap::new();
        let mut touched = vec![];
        let budget = if c.neutral { self.scale } else { 0 };
        for reverse in [false, true] {
            let arcs = if reverse { &rev } else { &self.adj };
            let height = |v: usize| {
                if reverse {
                    -self.height[v]
                } else {
                    self.height[v]
                }
            };
            for (u, &at) in self.slots.iter().enumerate().step_by(c.stride) {
                let rank = t.products.partition_point(|&i| i < at);
                if rank < c.start || rank >= c.stop && c.stop < t.products.len() {
                    continue;
                }
                let lo = if c.broad & (if reverse { 2 } else { 4 }) != 0 {
                    u
                } else {
                    self.slots.partition_point(|&v| v + c.handoff < at)
                };
                let hi = if c.broad & (if reverse { 4 } else { 2 }) != 0 {
                    u + 1
                } else {
                    self.slots.partition_point(|&v| v <= at + c.handoff)
                };
                let limit = budget + height(u) - (lo..hi).map(height).min().unwrap();
                for first in &arcs[u] {
                    let i = first.value;
                    if i == IDLE || first.fee >= limit || t.lives[i].1 - t.lives[i].0 < c.outer {
                        continue;
                    }
                    out.windows += 1;
                    dist[first.to] = first.fee;
                    pred[first.to] = (u, i);
                    touched.push(first.to);
                    queue.push(Reverse((first.fee, first.to)));
                    while let Some(Reverse((d, v))) = queue.pop() {
                        if d != dist[v] {
                            continue;
                        }
                        let fee = d + height(v) - height(u);
                        if (lo..hi).contains(&v) && fee < budget {
                            out.better += usize::from(fee < 0);
                            if let Some(mut p) = self.trace(t, u, v, &pred, fee)? {
                                out.changes += p.changes.len();
                                if (c.broad & 1 == 0 || p.extent > 24)
                                    && out.seen.insert(p.changes.clone())
                                {
                                    p.salt = scramble(
                                        c.seed
                                            ^ ((u as u64) << 32)
                                            ^ v as u64
                                            ^ ((round as u64) << 48)
                                            ^ ((i as u64) << 16)
                                            ^ u64::from(reverse),
                                    );
                                    out.proposals.push(p);
                                } else {
                                    out.duplicates += 1;
                                }
                            }
                        }
                        for a in &arcs[v] {
                            let cost = d + a.fee;
                            if a.to == u || cost >= limit || cost >= dist[a.to] {
                                continue;
                            }
                            if dist[a.to] == i64::MAX {
                                touched.push(a.to)
                            }
                            dist[a.to] = cost;
                            pred[a.to] = (v, a.value);
                            queue.push(Reverse((cost, a.to)));
                        }
                    }
                    out.pairs += touched.len();
                    for v in touched.drain(..) {
                        dist[v] = i64::MAX
                    }
                }
            }
        }
        Ok(())
    }

    fn paths(
        &self,
        t: &Index<'_>,
        c: &Config,
        round: usize,
        out: &mut Prices,
    ) -> Result<(), String> {
        if c.outer > 0 {
            return self.forced(t, c, round, out);
        }
        let budget = if c.neutral { self.scale } else { 0 };
        let n = self.slots.len();
        let mut dist = vec![i64::MAX; n];
        let mut pred = vec![(0, IDLE); n];
        let mut heap = BinaryHeap::new();
        let mut touched = vec![];
        for (u, &at) in self.slots.iter().enumerate().step_by(c.stride) {
            let rank = t.products.partition_point(|&i| i < at);
            if rank < c.start || rank >= c.stop && c.stop < t.products.len() {
                continue;
            }
            let lo = if c.broad & 4 != 0 {
                u
            } else {
                self.slots.partition_point(|&v| v + c.handoff < at)
            };
            let hi = if c.broad & 2 != 0 {
                u + 1
            } else {
                self.slots.partition_point(|&v| v <= at + c.handoff)
            };
            let limit = budget + self.height[u] - *self.height[lo..hi].iter().min().unwrap();
            if limit <= 0 {
                continue;
            }
            out.windows += 1;
            dist[u] = 0;
            touched.push(u);
            heap.push(Reverse((0i64, u)));
            while let Some(Reverse((d, v))) = heap.pop() {
                if d != dist[v] {
                    continue;
                }
                let fee = d + self.height[v] - self.height[u];
                if (lo..hi).contains(&v) && fee < budget {
                    out.better += usize::from(fee < 0);
                    if let Some(mut p) = self.trace(t, u, v, &pred, fee)? {
                        out.changes += p.changes.len();
                        if (c.broad & 1 == 0 || p.extent > 24) && out.seen.insert(p.changes.clone())
                        {
                            p.salt = scramble(
                                c.seed ^ ((u as u64) << 32) ^ v as u64 ^ ((round as u64) << 48),
                            );
                            out.proposals.push(p);
                        } else {
                            out.duplicates += 1;
                        }
                    }
                }
                for a in &self.adj[v] {
                    let cost = d + a.fee;
                    if cost >= limit || cost >= dist[a.to] {
                        continue;
                    }
                    if dist[a.to] == i64::MAX {
                        touched.push(a.to)
                    }
                    dist[a.to] = cost;
                    pred[a.to] = (v, a.value);
                    heap.push(Reverse((cost, a.to)));
                }
            }
            out.pairs += touched.len();
            for v in touched.drain(..) {
                dist[v] = i64::MAX;
            }
        }
        Ok(())
    }
}

pub(super) fn collect(t: &Index<'_>, c: &Config) -> Result<Prices, String> {
    let mut out = Prices::default();
    for round in 0..c.cycles {
        let salt = (round > 0 || c.broad & 32 != 0).then_some(scramble(round as u64 ^ c.seed));
        Net::build(t, c.floor, c.project, salt)?.paths(t, c, round, &mut out)?;
    }
    out.proposals.sort_unstable_by_key(|p| {
        let random = c.broad & 8 != 0;
        let limit = if random {
            0
        } else {
            p.burden * 1024 / p.gain.max(1)
        };
        let extent = if random { 0 } else { p.extent.min(512) };
        (limit, Reverse(extent), p.salt)
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{Program, Z};
    use super::*;

    #[test]
    fn one_cut_gains_match_exhaustive_assignments() {
        let mut rnd = 737621u64;
        let mut draw = || {
            rnd = scramble(rnd);
            rnd as usize
        };
        let mut improved = 0;
        for _ in 0..512 {
            let count = 2 + draw() % 7;
            let lives = (0..count)
                .map(|_| {
                    let s = draw() % 5;
                    (s, s + 1 + draw() % 3, 1 + draw() % 4)
                })
                .collect::<Vec<_>>();
            let cost = |tiers: &[usize]| {
                tiers
                    .iter()
                    .zip(&lives)
                    .map(|(z, r)| z * r.2)
                    .sum::<usize>()
            };
            let free = |tiers: &[usize]| {
                (0..=7)
                    .map(|at| {
                        let mut room = [0i16; Z];
                        room[1] = 1;
                        room[2] = 3;
                        for (&z, &(a, b, _)) in tiers.iter().zip(&lives) {
                            if a <= at && at < b {
                                room[z] -= 1;
                            }
                        }
                        room
                    })
                    .collect::<Vec<_>>()
            };
            let burden = |tiers: &[usize]| {
                free(tiers)
                    .iter()
                    .flatten()
                    .map(|&v| (-v).max(0) as usize)
                    .sum::<usize>()
            };
            let mut plain = None;
            let mut best = usize::MAX;
            for bits in 0..(1usize << count) {
                let tiers = (0..count)
                    .map(|i| 1 + ((bits >> i) & 1))
                    .collect::<Vec<_>>();
                let slots = burden(&tiers);
                let value = cost(&tiers);
                if slots == 0 && plain.as_ref().is_none_or(|(v, _)| *v > value) {
                    plain = Some((value, tiers));
                }
                if slots <= 1 {
                    best = best.min(value)
                }
            }
            let Some((old, tiers)) = plain else { continue };
            let p = Program {
                tiers,
                ops: vec![],
                outputs: vec![],
            };
            let t = Index {
                pricing: None,
                p: &p,
                free: free(&p.tiers),
                lives: lives.clone(),
                tags: vec![],
                aliases: vec![],
                products: vec![],
            };
            let c = Config {
                floor: 1,
                project: 2,
                handoff: 1,
                stride: 1,
                loan: true,
                ..Default::default()
            };
            let result = collect(&t, &c).unwrap();
            let gain = result.proposals.iter().map(|p| p.gain).max().unwrap_or(0);
            assert_eq!(gain, old - best);
            improved += usize::from(gain > 0);
            for outer in [0, 2] {
                let c = Config {
                    outer,
                    neutral: true,
                    cycles: 2,
                    handoff: 4,
                    ..c.clone()
                };
                for h in collect(&t, &c).unwrap().proposals {
                    let mut tiers = p.tiers.clone();
                    for &(i, z) in &h.changes {
                        tiers[i] = z
                    }
                    assert_eq!(old - cost(&tiers), h.gain);
                    assert_eq!(burden(&tiers), h.burden);
                    assert!(h.burden <= 4);
                    if outer > 0 {
                        assert!(h
                            .changes
                            .iter()
                            .any(|&(i, _)| t.lives[i].1 - t.lives[i].0 >= outer));
                    }
                }
            }
        }
        assert!(improved > 50);
    }
}
