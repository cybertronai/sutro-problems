//! Capacity exchange with values beyond a moved group.
//!
//! Every fixed-lifetime value in one pool can use either of two tiers.
//! Suppose a gap contains n live pool values and has a,b free slots in
//! the lower and upper tiers after release. Then the number H assigned
//! to the upper tier satisfies max(0,n-a) <= H <= min(n,b). A choice of
//! upper tier is a unit forward arc over that value's lifetime. Backward
//! arcs between adjacent endpoints carry H, including these lower bounds.
//! Flow balance then enforces the inequalities simultaneously at all
//! gaps, even where an upper bound is imposed by a conflict elsewhere.
use super::{Cell, Frame, Move, Plan, Room, Rule, SCALE, Z};
use std::collections::VecDeque;

#[derive(Clone, Copy)]
struct Rental {
    id: usize,
    a: usize,
    b: usize,
    weight: usize,
}
struct Arc {
    to: usize,
    rev: usize,
    cap: usize,
    price: i32,
}
#[derive(Default)]
struct Network(Vec<Vec<Arc>>);
impl Network {
    fn new(n: usize) -> Self {
        Self((0..n).map(|_| vec![]).collect())
    }
    fn insert(&mut self, a: usize, b: usize, cap: usize, price: i32) -> usize {
        let i = self.0[a].len();
        let j = self.0[b].len();
        self.0[a].push(Arc {
            to: b,
            rev: j,
            cap,
            price,
        });
        self.0[b].push(Arc {
            to: a,
            rev: i,
            cap: 0,
            price: -price,
        });
        i
    }
    fn send(
        &mut self,
        start: usize,
        stop: usize,
        mut demand: usize,
        limit: usize,
    ) -> Option<usize> {
        let mut d = vec![0i32; self.0.len()];
        let mut path = vec![(0usize, 0usize); self.0.len()];
        let mut waiting = vec![false; self.0.len()];
        let mut q = VecDeque::with_capacity(self.0.len());
        let mut fee = 0;
        while demand > 0 {
            d.fill(i32::MAX);
            d[start] = 0;
            q.push_back(start);
            waiting[start] = true;
            while let Some(u) = q.pop_front() {
                waiting[u] = false;
                for (i, e) in self.0[u].iter().enumerate() {
                    if e.cap == 0 || d[e.to] <= d[u] + e.price {
                        continue;
                    }
                    d[e.to] = d[u] + e.price;
                    path[e.to] = (u, i);
                    if !waiting[e.to] && e.to != stop {
                        q.push_back(e.to);
                        waiting[e.to] = true;
                    }
                }
            }
            if d[stop] == i32::MAX {
                return None;
            }
            debug_assert!(d[stop] >= 0);
            let mut v = stop;
            let mut amount = demand;
            while v != start {
                let (u, i) = path[v];
                amount = amount.min(self.0[u][i].cap);
                v = u;
            }
            fee += amount * d[stop] as usize;
            if fee >= limit {
                return None;
            }
            v = stop;
            while v != start {
                let (u, i) = path[v];
                let j = self.0[u][i].rev;
                self.0[u][i].cap -= amount;
                self.0[v][j].cap += amount;
                v = u;
            }
            demand -= amount;
        }
        Some(fee)
    }
}
pub(super) struct Pool {
    tiers: [usize; 2],
    ticks: Vec<usize>,
    jobs: Vec<Rental>,
    count: Vec<usize>,
    capacity: Vec<[usize; 2]>,
    base: usize,
}
impl Pool {
    pub(super) fn new(
        tiers: [usize; 2],
        ids: &[usize],
        life: &[(usize, usize, usize)],
        room: &Room,
    ) -> Self {
        let mut ticks = Vec::with_capacity(ids.len() * 2);
        let mut base = 0;
        for &v in ids {
            let (a, b, w) = life[v];
            ticks.extend([a * SCALE, b * SCALE]);
            base += tiers[0] * w;
        }
        ticks.sort_unstable();
        ticks.dedup();
        let mut count = vec![0; ticks.len() - 1];
        let mut jobs = Vec::with_capacity(ids.len());
        for &id in ids {
            let (start, end, weight) = life[id];
            let a = ticks.binary_search(&(start * SCALE)).unwrap();
            let b = ticks.binary_search(&(end * SCALE)).unwrap();
            for n in &mut count[a..b] {
                *n += 1;
            }
            jobs.push(Rental { id, a, b, weight });
        }
        let capacity = ticks
            .windows(2)
            .zip(&count)
            .map(|(r, &n)| tiers.map(|z| room.minimum(z, r[0], r[1], n)))
            .collect();
        Self {
            tiers,
            ticks,
            jobs,
            count,
            capacity,
            base,
        }
    }
    fn interval(&self, t: usize) -> usize {
        self.ticks.partition_point(|&s| s <= t) - 1
    }
    pub(super) fn normalize(&self, t: usize) -> usize {
        self.ticks[self.interval(t)]
    }
    // Since all jobs must be in one of these two tiers, at least
    // n - other_capacity slots are occupied in each. Reserve these
    // upfront, avoiding conflicts that no member of the pool can fix.
    fn forced(&self, i: usize, j: usize) -> usize {
        self.count[i].saturating_sub(self.capacity[i][1 - j])
    }
    pub(super) fn fixed(&self, out: &mut Vec<Cell>) {
        for (i, t) in self.ticks.windows(2).enumerate() {
            for j in 0..2 {
                for _ in 0..self.forced(i, j) {
                    out.push(Cell {
                        z: self.tiers[j],
                        a: t[0],
                        b: t[1],
                    });
                }
            }
        }
    }
    pub(super) fn plan(&self, limit: usize, rules: &[Rule]) -> Option<Plan> {
        if self.base >= limit {
            return None;
        }
        let mut cap = self.capacity.clone();
        for r in rules {
            let i = self.interval(r.ban.t);
            let j = usize::from(r.ban.z == self.tiers[1]);
            assert_eq!(self.tiers[j], r.ban.z);
            cap[i][j] = cap[i][j].min(self.forced(i, j) + r.cap as usize);
        }
        let src = self.ticks.len();
        let dst = src + 1;
        let mut net = Network::new(dst + 1);
        let (mut last, mut units) = (0, 0);
        for (i, (&n, [a, b])) in self.count.iter().zip(cap).enumerate() {
            let lower = n.saturating_sub(a);
            let upper = n.min(b);
            if upper < lower {
                return None;
            }
            if upper > lower {
                net.insert(i + 1, i, upper - lower, 0);
            }
            if lower > last {
                net.insert(src, i, lower - last, 0);
                units += lower - last;
            } else if last > lower {
                net.insert(i, dst, last - lower, 0);
            }
            last = lower;
        }
        if last > 0 {
            net.insert(src - 1, dst, last, 0);
        }
        let diff = self.tiers[1] - self.tiers[0];
        let extra = self
            .jobs
            .iter()
            .map(|j| net.insert(j.a, j.b, 1, (j.weight * diff) as i32))
            .collect::<Vec<_>>();
        let cost = self.base + net.send(src, dst, units, limit - self.base)?;
        let mut result = Plan {
            cost,
            ..Default::default()
        };
        let mut usage = vec![[0usize; 2]; self.count.len()];
        for (j, edge) in self.jobs.iter().zip(extra) {
            let z = usize::from(net.0[j.a][edge].cap == 0);
            result.tiers.push((j.id, self.tiers[z]));
            for cell in &mut usage[j.a..j.b] {
                cell[z] += 1;
            }
        }
        for (i, pair) in usage.iter().enumerate() {
            for (j, &n) in pair.iter().enumerate() {
                for _ in self.forced(i, j)..n {
                    result.cells.push(Cell {
                        z: self.tiers[j],
                        a: self.ticks[i],
                        b: self.ticks[i + 1],
                    });
                }
            }
        }
        debug_assert_eq!(
            result
                .tiers
                .iter()
                .zip(&self.jobs)
                .map(|((_, z), j)| z * j.weight)
                .sum::<usize>(),
            cost
        );
        Some(result)
    }
}

/// Each physical slot has a sorted list of disjoint original intervals.
/// A query only needs values intersecting a short section of the program.
/// Late constraints on those values still apply across the full lifetime.
pub(super) struct Index(Vec<Vec<usize>>);
impl Index {
    pub(super) fn new(p: &sutro16::Program) -> Result<Self, String> {
        let mut lists = vec![vec![]; Z * Z + 1];
        for (v, a) in p.addresses()?.into_iter().enumerate() {
            lists[a].push(v)
        }
        Ok(Self(lists))
    }
}
pub(super) type Groups = Vec<([usize; 2], Vec<usize>)>;
impl Frame<'_> {
    pub(super) fn exchange_groups(
        &self,
        m: &Move,
        pairs: &[[usize; 2]],
        span: usize,
        partials: &[usize],
        roots: &[usize],
        terms: &[usize],
    ) -> Groups {
        let left = m.from.min(m.target).saturating_sub(span + 1);
        let right = m
            .from
            .max(m.target)
            .saturating_add(span + 2)
            .min(self.p.ops.len() + 1);
        let labels = self
            .index
            .get_or_init(|| Index::new(self.p).expect("invalid exterior allocation"));
        let mut seen = 0u64;
        let mut groups = Vec::new();
        for &[a, b] in pairs {
            assert!(0 < a && a < b && b <= Z && seen & ((1 << a) | (1 << b)) == 0);
            seen |= (1 << a) | (1 << b);
            let mut ids = vec![];
            for z in [a, b] {
                for list in &labels.0[(z - 1) * (z - 1) + 1..=z * z] {
                    let start = list.partition_point(|&v| self.life[v].1 <= left);
                    for &v in &list[start..] {
                        if self.life[v].0 >= right {
                            break;
                        }
                        if roots.binary_search(&self.raw[v]).is_err()
                            && partials.binary_search(&v).is_err()
                            && !terms.contains(&v)
                        {
                            ids.push(v)
                        }
                    }
                }
            }
            if !ids.is_empty() {
                groups.push(([a, b], ids))
            }
        }
        groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relocate::{Ban, Counters};
    use sutro_copy_search::Mt;
    #[test]
    fn exact_against_subsets() {
        let mut rnd = Mt::native(9823);
        for _ in 0..2500 {
            let n = 1 + rnd.below(9);
            let mut life = vec![];
            let h = 2 + rnd.below(9);
            for _ in 0..n {
                let start = rnd.below(h);
                life.push((start, start + 1 + rnd.below(h - start), 1 + rnd.below(5)));
            }
            let tiers = [1 + rnd.below(2), 3 + rnd.below(4)];
            let mut room = Room::new(8, h * SCALE);
            let mut available = vec![];
            for t in 0..h {
                let capacity = tiers.map(|z| rnd.below(2 * z));
                for (j, &z) in tiers.iter().enumerate() {
                    for _ in capacity[j]..2 * z - 1 {
                        room.change(
                            Cell {
                                z,
                                a: t * SCALE,
                                b: (t + 1) * SCALE,
                            },
                            false,
                        );
                    }
                }
                available.push(capacity);
            }
            let pool = Pool::new(tiers, &(0..n).collect::<Vec<_>>(), &life, &room);
            let mut rules = vec![];
            for _ in 0..rnd.below(6) {
                let j = rnd.below(2);
                let t = pool.ticks[0] / SCALE
                    + rnd.below((pool.ticks.last().unwrap() - pool.ticks[0]) / SCALE);
                let cap = rnd.below(4);
                available[t][j] =
                    available[t][j].min(cap + pool.forced(pool.interval(t * SCALE), j));
                rules.push(Rule {
                    ban: Ban {
                        z: tiers[j],
                        t: t * SCALE + rnd.below(SCALE),
                    },
                    cap: cap as u8,
                });
            }
            let best = (0..1usize << n)
                .filter_map(|mask| {
                    let mut rem = available.clone();
                    let mut fee = 0;
                    for (i, &(a, b, w)) in life.iter().enumerate() {
                        let j = (mask >> i) & 1;
                        for c in &mut rem[a..b] {
                            c[j] = c[j].checked_sub(1)?;
                        }
                        fee += w * tiers[j];
                    }
                    Some(fee)
                })
                .min();
            let got = pool.plan(10000, &rules);
            assert_eq!(best, got.as_ref().map(|plan| plan.cost));
            if let Some(plan) = got {
                assert!(pool.plan(plan.cost, &rules).is_none());
                let mut fee = 0;
                for &(v, z) in &plan.tiers {
                    let j = usize::from(z == tiers[1]);
                    let (a, b, w) = life[v];
                    for c in &mut available[a..b] {
                        assert!(c[j] > 0);
                        c[j] -= 1;
                    }
                    fee += w * z;
                }
                assert_eq!(fee, plan.cost);
            }
        }
    }

    #[test]
    fn exchange_across_boundaries() {
        let p = sutro16::Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let mut frame = Frame::new(&p).unwrap();
        for kind in ["product", "coupled", "swap", "exchange", "add"] {
            let mut stats = Counters::default();
            let mut hits = vec![];
            for rank in (0..4096).step_by(43) {
                let Some(m) = frame.movement(rank, if rank % 2 == 0 { 1 } else { -1 }, kind) else {
                    continue;
                };
                let grouped = rank % 3 == 0;
                if let Some(hit) = frame.exchange(
                    &m,
                    2,
                    120,
                    &mut stats,
                    2,
                    1,
                    grouped,
                    if grouped { 0 } else { 3 },
                    if rank % 2 == 0 {
                        &[[1, 2], [3, 4], [5, 7]][..]
                    } else {
                        &[[4, 5]][..]
                    },
                    3,
                ) {
                    if hits.len() < 3 {
                        assert_eq!(
                            frame.apply(&hit).unwrap().verify().unwrap() as i32,
                            62036 + hit.delta
                        );
                    }
                    hits.push(hit)
                }
            }
            let (q, n) = frame.pack(hits, 9, 24).unwrap();
            assert!(n > 0, "{kind}");
            assert!(q.verify().unwrap() <= 62045 && q.emit().is_ok());
        }
    }
}
