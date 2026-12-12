//! Price a complete input with at most two simultaneous carriers.
//!
//! Product demands are fixed. Any gap can host a transfer, including
//! a fork that retains the sender. Each gap has separate prices before
//! and after its transfers. Ignore capacities inside the gap during
//! pricing. Reconstruction must still find a legal serial order.
//!
//! Write f[a] for the cost of retaining tier a, and g[a,b] (a < b)
//! for two distinct tiers. Dropping an unneeded carrier is free, hence
//! f[a] and f[b] are no larger than g[a,b]. An active pair always serves
//! a demand from its cheaper tier. The cheaper tier may die on that read.
//!
//! At an open gap a single carrier can be obtained from any single tier.
//! To obtain two, either keep both or keep a and buy b (or vice versa),
//! or start with a third tier x and use it twice. In the last case,
//! buying a then using the new a to buy b is already handled by the
//! one-survivor case. A temporary copy with a single child can be
//! bypassed. A temporary with two children can be cheaper: x -> 1,
//! 1 -> a (keep 1), 1 -> b costs x+2. With at most two final carriers
//! this is the only branching temporary needed, and tier 1 is cheapest.
const MAX: usize = 32;
const INF: i64 = i64::MAX / 8;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Action {
    /// Products at positive even ticks, transfers at odd ticks.
    pub time: usize,
    /// Source and destination tiers. A destination of zero is a read.
    pub source: usize,
    pub dest: usize,
    pub last: bool,
}
#[derive(Clone, Debug)]
pub struct Plan {
    pub fee: i64,
    pub actions: Vec<Action>,
}
#[derive(Default)]
struct Epoch {
    at: usize,
    before: Vec<(usize, i64)>,
    after: Vec<(usize, i64)>,
}
pub struct Rents {
    epochs: Vec<Epoch>,
    k: usize,
    unit: i64,
    horizon: usize,
}
#[derive(Clone, Copy, Default)]
struct Link {
    time: u32,
    source: u8,
    dest: u8,
    last: bool,
    prev: u32,
}
struct State<const TRACE: bool> {
    fee: [i64; MAX * MAX],
    origin: [u32; MAX * MAX],
    read: [i64; MAX],
    k: usize,
    log: Vec<Link>,
}
fn pair(a: usize, b: usize) -> usize {
    MAX * a.max(b) + a.min(b)
}
#[derive(Clone, Copy, Default)]
struct Choice {
    fee: i64,
    prev: u32,
    x: usize,
    keep: bool,
}
impl<const TRACE: bool> State<TRACE> {
    fn new(k: usize, unit: i64) -> Self {
        let mut s = Self {
            fee: [INF; MAX * MAX],
            origin: [0; MAX * MAX],
            read: [0; MAX],
            k,
            log: vec![Link::default()],
        };
        for z in 1..=k {
            s.read[z] = unit * z as i64;
            s.fee[z] = 0;
        }
        s
    }
    #[inline(always)]
    fn step(&mut self, prev: u32, t: usize, x: usize, dest: usize, last: bool) -> u32 {
        if !TRACE {
            return 0;
        }
        let id = self.log.len();
        self.log.push(Link {
            prev,
            time: t as u32,
            source: x as u8,
            dest: dest as u8,
            last,
        });
        id as u32
    }
    #[inline]
    fn rent(&mut self, prices: &[(usize, i64)], mask: &mut u32) {
        for &(z, inc) in prices {
            self.fee[z] += inc;
            *mask |= 1u32 << z;
            for x in 1..z {
                self.fee[MAX * z + x] += inc
            }
            for y in z + 1..=self.k {
                self.fee[MAX * y + z] += inc
            }
        }
    }
    fn product(&mut self, time: usize) {
        for y in 1..=self.k {
            let mut value = self.fee[y] + self.read[y];
            let mut parent = y;
            let mut supplier = y;
            for x in 1..y {
                let i = MAX * y + x;
                let alt = self.fee[i] + self.read[x];
                if alt < value {
                    value = alt;
                    parent = i;
                    supplier = x;
                }
            }
            self.fee[y] = value;
            self.origin[y] = self.step(self.origin[parent], time, supplier, 0, parent != y);
            for x in 1..y {
                let i = MAX * y + x;
                self.fee[i] += self.read[x];
                self.origin[i] = self.step(self.origin[i], time, x, 0, false);
            }
        }
    }
    fn transfers(&mut self, t: usize, changed: u32) {
        if changed == 0 {
            return;
        }
        let (mut one, mut two) = (
            Choice {
                fee: INF,
                ..Default::default()
            },
            Choice {
                fee: INF,
                ..Default::default()
            },
        );
        for z in 1..=self.k {
            let fee = self.fee[z] + self.read[z];
            if fee < one.fee {
                one = Choice {
                    fee,
                    prev: self.origin[z],
                    x: z,
                    keep: false,
                }
            }
            let fee = fee + self.read[z];
            if fee < two.fee {
                two = Choice {
                    fee,
                    prev: self.origin[z],
                    x: z,
                    keep: false,
                }
            }
        }
        if one.fee + 2 * self.read[1] < two.fee {
            // A temporary in the gap pays no rent. It will never win if
            // either target is tier 1 or the source tier: h is then cheaper.
            debug_assert!(one.x > 2);
            two = Choice {
                fee: one.fee + 2 * self.read[1],
                x: 1,
                prev: self.step(one.prev, t, one.x, 1, true),
                keep: false,
            };
        }
        let mut h = [Choice::default(); MAX];
        for y in 1..=self.k {
            if one.fee < self.fee[y] {
                self.fee[y] = one.fee;
                self.origin[y] = self.step(one.prev, t, one.x, y, true);
            }
            let mut c = Choice {
                fee: self.fee[y] + self.read[y],
                prev: self.origin[y],
                x: y,
                keep: true,
            };
            for x in 1..y {
                let i = MAX * y + x;
                let fee = self.fee[i] + self.read[x];
                if fee < c.fee {
                    c = Choice {
                        fee,
                        prev: self.origin[i],
                        x,
                        keep: false,
                    };
                }
            }
            h[y] = c;
        }
        // Previous states were closed. Only costs increased, so a
        // change can strictly help only pairs containing a charged tier.
        let mut mask = changed;
        while mask != 0 {
            let a = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            for b in 1..=self.k {
                if a == b || (mask >> b) & 1 != 0 {
                    continue;
                }
                let i = pair(a, b);
                let (c, d) = if h[a].fee <= h[b].fee {
                    (h[a], b)
                } else {
                    (h[b], a)
                };
                if self.fee[i] <= c.fee.min(two.fee) {
                    continue;
                }
                if c.fee <= two.fee {
                    self.fee[i] = c.fee;
                    self.origin[i] = self.step(c.prev, t, c.x, d, !c.keep);
                } else {
                    self.fee[i] = two.fee;
                    let first = self.step(two.prev, t, two.x, a, false);
                    self.origin[i] = self.step(first, t, two.x, b, true);
                }
            }
        }
    }
    fn finish(mut self, last: usize) -> Plan {
        let z = (1..=self.k)
            .min_by_key(|&z| self.fee[z] + self.read[z])
            .unwrap();
        let fee = self.fee[z] + self.read[z];
        let mut id = self.step(self.origin[z], last, z, 0, true);
        let mut actions = vec![];
        while id != 0 {
            let Link {
                time,
                source,
                dest,
                last,
                prev,
            } = self.log[id as usize];
            actions.push(Action {
                time: time as usize,
                source: source as usize,
                dest: dest as usize,
                last,
            });
            id = prev;
        }
        actions.reverse();
        Plan { fee, actions }
    }
}
impl Rents {
    /// Include unused row zero and one unpriced outside tier.
    pub fn new(prefix: &[Vec<i64>], unit: i64) -> Self {
        assert!((2..=MAX).contains(&prefix.len()) && unit > 0);
        let horizon = prefix[0].len() - 1;
        let mut epochs = vec![];
        for h in (0..horizon).step_by(2) {
            let mut e = Epoch {
                at: h,
                ..Default::default()
            };
            for (z, row) in prefix.iter().enumerate().skip(1) {
                if h > 0 && row[h] != row[h - 1] {
                    assert!(row[h] > row[h - 1]);
                    e.before.push((z, row[h] - row[h - 1]));
                }
                if row[h + 1] != row[h] {
                    assert!(row[h + 1] > row[h]);
                    e.after.push((z, row[h + 1] - row[h]));
                }
            }
            if h == 0 || !e.before.is_empty() || !e.after.is_empty() {
                epochs.push(e);
            }
        }
        Self {
            epochs,
            k: prefix.len() - 1,
            unit,
            horizon,
        }
    }
    pub fn price(&self, reads: &[usize]) -> Plan {
        self.solve::<true>(reads)
    }
    pub fn fee(&self, reads: &[usize]) -> i64 {
        self.solve::<false>(reads).fee
    }
    fn solve<const TRACE: bool>(&self, reads: &[usize]) -> Plan {
        let last = *reads.last().unwrap();
        assert!(
            last < self.horizon
                && reads[0] > 0
                && reads.iter().all(|v| v % 2 == 0)
                && reads.windows(2).all(|w| w[0] < w[1])
        );
        let mut s = State::<TRACE>::new(self.k, self.unit);
        let full = (u32::MAX >> (MAX - 1 - self.k)) & !1;
        let mut epochs = self.epochs.as_slice();
        let mut j = 0;
        loop {
            let t = reads[j].min(epochs.first().map_or(last, |e| e.at));
            let hit = epochs.first().filter(|e| e.at == t);
            let mut touched = if t == 0 { full } else { 0 };
            if let Some(e) = hit {
                s.rent(&e.before, &mut touched);
            }
            if t == last {
                return s.finish(last);
            }
            if reads[j] == t {
                s.product(t);
                touched = full;
                j += 1;
            }
            if let Some(e) = hit {
                s.rent(&e.after, &mut touched);
                epochs = &epochs[1..];
            }
            s.transfers(t + 1, touched);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn brute(reads: &[usize], price: &[Vec<i64>], unit: i64) -> i64 {
        forward(reads, price, unit, 2)
    }
    fn forward(reads: &[usize], price: &[Vec<i64>], unit: i64, width: u32) -> i64 {
        let k = price.len() - 1;
        let mut d = vec![INF; 1 << k];
        for i in 0..k {
            d[1 << i] = 0;
        }
        let last = *reads.last().unwrap();
        for t in 0..=last {
            if reads.contains(&t) {
                let mut next = vec![INF; 1 << k];
                for (m, &cost) in d.iter().enumerate() {
                    if cost >= INF {
                        continue;
                    }
                    for i in 0..k {
                        if m >> i & 1 == 0 {
                            continue;
                        }
                        let fee = cost + (i + 1) as i64 * unit;
                        for to in [m, m ^ (1 << i)] {
                            if to != 0 {
                                next[to] = next[to].min(fee);
                            }
                        }
                    }
                }
                d = next;
                if t == last {
                    break;
                }
            } else if t % 2 == 1 {
                loop {
                    let mut changed = false;
                    for m in 1..d.len() {
                        if d[m] >= INF {
                            continue;
                        }
                        for i in 0..k {
                            if m >> i & 1 == 0 {
                                continue;
                            }
                            let fee = d[m] + (i + 1) as i64 * unit;
                            for j in 0..k {
                                if m >> j & 1 != 0 {
                                    continue;
                                }
                                for to in [(m ^ (1 << i)) | (1 << j), m | (1 << j)] {
                                    if to.count_ones() <= width && fee < d[to] {
                                        d[to] = fee;
                                        changed = true
                                    }
                                }
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
            for (m, f) in d.iter_mut().enumerate() {
                if *f >= INF {
                    continue;
                }
                for i in 0..k {
                    if m >> i & 1 == 1 {
                        *f += price[i + 1][t + 1] - price[i + 1][t];
                    }
                }
            }
        }
        *d.iter().min().unwrap()
    }
    fn check_plan(p: Plan, reads: &[usize], price: &[Vec<i64>], unit: i64) {
        check_actions(p, reads, price, unit, 2)
    }
    fn check_actions(p: Plan, reads: &[usize], price: &[Vec<i64>], unit: i64, width: usize) {
        let mut born = [usize::MAX; MAX];
        born[p.actions[0].source] = 0;
        let mut total = 0;
        let mut requests = vec![];
        let mut prev = 0;
        for Action {
            time,
            source,
            dest,
            last,
        } in p.actions
        {
            assert!(time >= prev && born[source] != usize::MAX);
            prev = time;
            total += source as i64 * unit;
            if last {
                total += price[source][time] - price[source][born[source]];
                born[source] = usize::MAX;
            }
            if dest > 0 {
                assert!(time % 2 == 1 && source != dest && born[dest] == usize::MAX);
                born[dest] = time;
            } else {
                requests.push(time);
            }
            assert!(born.iter().filter(|&&b| b != usize::MAX).count() <= width);
        }
        assert_eq!(total, p.fee);
        assert!(born.iter().all(|&b| b == usize::MAX));
        assert_eq!(requests, reads);
    }
    #[test]
    fn both_destinations_from_a_temporary_carrier() {
        let mut prices = vec![vec![0; 18]; 6];
        for (z, v) in prices.iter_mut().enumerate().take(5).skip(1) {
            for t in 0..17 {
                v[t + 1] = v[t]
                    + if z < 3 || t == 0 || (z == 3 && t > 8) {
                        50
                    } else {
                        0
                    };
            }
        }
        let reads = (1..=8).map(|i| 2 * i).collect::<Vec<_>>();
        let oracle = Rents::new(&prices, 1);
        let plan = oracle.price(&reads);
        assert_eq!(brute(&reads, &prices, 1), 35);
        assert_eq!(plan.fee, 35);
        assert_eq!(oracle.fee(&reads), 35);
        assert_eq!(plan.actions.iter().filter(|x| x.time == 1).count(), 3);
        check_plan(plan, &reads, &prices, 1);
    }
    #[test]
    fn variable_width_matches_exhaustive_forward() {
        let mut seed = 193456u64;
        let mut r = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize % n
        };
        let mut cheaper = 0;
        for trial in 0..5000 {
            let n = 2 + r(17);
            let k = 1 + r(7);
            let unit = 1 + r(9) as i64;
            let density = 1 + r(9);
            let mut prices = vec![vec![0; 2 * n + 2]; k + 1];
            for v in prices.iter_mut().skip(1) {
                for t in 0..2 * n + 1 {
                    v[t + 1] = v[t] + if r(density) == 0 { r(48) as i64 } else { 0 };
                }
            }
            let mut reads = (1..n)
                .filter(|_| r(4) < 2)
                .map(|t| t * 2)
                .collect::<Vec<_>>();
            reads.push(2 * n);
            let oracle = crate::unlimited::Rents::new(&prices, unit);
            let pair = Rents::new(&prices, unit).fee(&reads);
            let answer = forward(&reads, &prices, unit, k as u32);
            assert!(answer <= pair);
            cheaper += usize::from(answer < pair);
            let full = oracle.run::<false, false>(&reads, INF, 999);
            let found = oracle.price(&reads, answer + 1, 999);
            assert_eq!(found.cost, answer);
            check_actions(
                Plan {
                    fee: found.cost,
                    actions: found.actions,
                },
                &reads,
                &prices,
                unit,
                k,
            );
            assert_eq!(
                full.cost, answer,
                "trial={trial} plain requests={reads:?} prices={prices:?} unit={unit}"
            );
            for bound in [INF, pair, answer + 1] {
                let report = oracle.solve(&reads, bound, 999);
                assert!(!report.clipped);
                assert_eq!(
                    report.cost, answer,
                    "trial={trial} upper={bound} requests={reads:?} prices={prices:?} unit={unit}"
                );
            }
        }
        assert!(cheaper > 0);
    }
    #[test]
    fn exact_against_all_sets() {
        let mut seed = 8391u64;
        let mut r = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize % n
        };
        for _ in 0..16000 {
            let n = 2 + r(17);
            let k = 1 + r(8);
            let unit = 1 + r(5) as i64;
            let density = 1 + r(10);
            let mut prices = vec![vec![0; 2 * n + 2]; k + 1];
            for v in prices.iter_mut().skip(1) {
                for t in 0..2 * n + 1 {
                    v[t + 1] = v[t] + if r(density) == 0 { r(48) as i64 } else { 0 };
                }
            }
            let mut reads = (1..n)
                .filter(|_| r(4) <= 1)
                .map(|t| t * 2)
                .collect::<Vec<_>>();
            reads.push(2 * n);
            let oracle = Rents::new(&prices, unit);
            let plan = oracle.price(&reads);
            assert_eq!(plan.fee, oracle.fee(&reads));
            assert_eq!(
                plan.fee,
                brute(&reads, &prices, unit),
                "requests={reads:?} prices={prices:?} unit={unit}"
            );
            check_plan(plan, &reads, &prices, unit);
        }
    }
}
