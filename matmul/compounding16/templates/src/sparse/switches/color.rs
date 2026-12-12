//! For each storage tier and interval between
//! successive endpoint times, precompute how many of those live names fit.
//! A branch saturating a constraint immediately excludes its full set.
use super::*;
use std::cmp::Reverse;
#[derive(Clone, Copy, Debug)]
pub(super) struct Endpoint {
    pub v: usize,
    pub other: usize,
    pub weight: i32,
}
type Bits = u128;
pub(super) struct Solution {
    pub flips: Vec<(usize, usize)>,
    pub gain: i32,
    pub relay: Option<usize>,
}
#[derive(Clone, Copy)]
pub(super) struct Split {
    pub index: usize,
    pub at: usize,
    pub prefix: i32,
}
pub(in crate::sparse) struct Coloring {
    min: Vec<Vec<Slots>>,
}
impl Coloring {
    pub fn new(t: &Trace<'_>) -> Self {
        let n = t.p.ops.len() + 1;
        let mut min = vec![t.room[..n].to_vec()];
        let mut len = 1;
        while len * 2 <= n {
            let prev = min.last().unwrap();
            let mut next = Vec::with_capacity(n + 1 - 2 * len);
            for (l, r) in prev.iter().zip(&prev[len..]) {
                next.push(std::array::from_fn(|z| l[z].min(r[z])))
            }
            min.push(next);
            len *= 2;
        }
        Self { min }
    }
    pub(in crate::sparse) fn room(&self, i: usize, j: usize) -> Slots {
        let k = (j - i).ilog2() as usize;
        let row = &self.min[k];
        std::array::from_fn(|z| row[i][z].min(row[j - (1 << k)][z]))
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve(
        &mut self,
        t: &Trace<'_>,
        cut: usize,
        items: &[Endpoint],
        p: &Params,
        r: &mut Rng,
        extra: i32,
        stats: &mut Stats,
        omit: Option<(usize, usize, usize)>,
        split: Option<Split>,
    ) -> Option<Solution> {
        let mut d = Search {
            limit: std::array::from_fn(|_| vec![]),
            available: [0; K],
            banned: [0; K],
            disjoint: [0; 128],
            slot: [0; K],
            order: [0; 128],
            weight: [0; 128],
            assigned: [0; 128],
            preference: [[0; 2]; 128],
            nodes: 0,
            budget: p.states,
            open: p.open,
        };
        let mut fee = 0;
        let m = items.len();
        let all = (1u128 << (m + usize::from(split.is_some()))) - 1;
        // A copy in a gap needs the old tier just before it and the
        // new tier just after it. Use odd timestamps for that transition.
        let mut times = vec![0, 2 * cut, 2 * cut + 2, 2 * t.p.ops.len() + 2];
        if let Some((lo, hi, _)) = omit {
            times.extend([2 * lo, 2 * lo + 2, 2 * hi]);
        }
        let mut spans = vec![(0, 0); m + 1];
        for (i, e) in items.iter().enumerate() {
            let (a, b, n) = t.live[e.v];
            let after = t.live[e.other].1;
            let z = t.p.tiers[e.v];
            let alt = t.p.tiers[e.other];
            debug_assert!(omit.is_some() || a <= cut && b > cut && after > cut);
            times.extend([2 * a, 2 * b, 2 * after]);
            spans[i] = (2 * a, 2 * after);
            d.available[z] += 1;
            fee += z as i32 * n as i32;
            d.weight[i] = e.weight;
            d.order[i] = r.draw(200) as u8;
            d.preference[i] = if r.draw(2) == 0 { [z, alt] } else { [alt, z] };
            for q in 1..K {
                let force = if i == 0 { omit.map(|u| u.2) } else { None };
                if p.locked && q != z
                    || force.is_some_and(|x| q != x)
                    || force.is_none() && q.abs_diff(z).min(q.abs_diff(alt)) > p.swing
                {
                    d.banned[q] |= 1u128 << i;
                }
            }
        }
        if let Some(x) = split {
            let at = 2 * x.at + 1;
            let (first, last) = spans[x.index];
            debug_assert!(first < at && at < last);
            times.push(at);
            spans[x.index] = (first, at);
            spans[m] = (at, last);
            d.disjoint[m] = 1 << x.index;
            d.disjoint[x.index] = 1 << m;
            d.weight[m] = d.weight[x.index] - x.prefix;
            d.weight[x.index] = x.prefix + 1;
            d.order[m] = r.draw(200) as u8;
            let e = items[x.index];
            let z = t.p.tiers[e.v];
            let alt = t.p.tiers[e.other];
            d.preference[m] = [alt, z];
            if p.locked {
                for q in 1..K {
                    if q != z {
                        d.banned[q] |= 1u128 << m
                    }
                }
            }
        }
        if p.open || split.is_some() {
            d.available.fill(127)
        }
        times.sort_unstable();
        times.dedup();
        for interval in times.windows(2) {
            if omit.is_some_and(|(lo, hi, _)| 2 * lo < interval[0] && interval[0] < 2 * hi) {
                continue;
            }
            let mut room = self.room(interval[0] / 2, interval[1].div_ceil(2));
            let mut set = 0;
            let k = interval[0];
            for e in items {
                let (a, b, _) = t.live[e.v];
                if 2 * a <= k && k < 2 * b {
                    room[t.p.tiers[e.v]] += 1
                }
            }
            for (i, &(a, b)) in spans.iter().enumerate() {
                if a <= k && k < b {
                    set |= 1u128 << i;
                }
            }
            if set == 0 {
                continue;
            }
            for (z, &free) in room.iter().enumerate().skip(1) {
                let cap = free as u32;
                if set == all {
                    d.available[z] = d.available[z].min(cap);
                }
                if cap == 0 {
                    d.banned[z] |= set;
                    continue;
                }
                if cap >= set.count_ones() || cap >= d.available[z] {
                    continue;
                }
                let ls = &mut d.limit[z];
                if ls.iter().any(|&(u, h)| set & !u == 0 && cap >= h) {
                    continue;
                }
                ls.retain(|&(u, h)| u & !set != 0 || h < cap);
                ls.push((set, cap));
            }
        }
        for z in 1..K {
            if d.available[z] == 0 {
                d.banned[z] = all
            }
        }
        let answer = d.assign(all, fee + extra);
        stats.nodes += d.nodes;
        stats.limited += usize::from(d.nodes >= d.budget && answer.is_none());
        let gain = answer? - extra;
        let flips = items
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let z = d.assigned[i];
                (z != t.p.tiers[e.v]).then_some((e.v, z))
            })
            .collect::<Vec<_>>();
        Some(Solution {
            flips,
            gain,
            relay: split.map(|_| d.assigned[m]),
        })
    }
}
struct Search {
    limit: [Vec<(Bits, u32)>; K],
    available: [u32; K],
    banned: [Bits; K],
    disjoint: [Bits; 128],
    slot: [Bits; K],
    order: [u8; 128],
    weight: [i32; 128],
    assigned: [usize; 128],
    preference: [[usize; 2]; 128],
    nodes: usize,
    budget: usize,
    open: bool,
}
impl Search {
    fn assign(&mut self, rem: Bits, cap: i32) -> Option<i32> {
        if cap < 0 || self.nodes >= self.budget {
            return None;
        }
        self.nodes += 1;
        if rem == 0 {
            return Some(cap);
        }
        let mut count = [0u8; 128];
        let mut seen = 0;
        let mut placed = 0;
        let mut bound = 0;
        // A unit charge must be paid for every uncolored interval. Through
        // tier z we can place at most the number of eligible names seen so
        // far and the previous bound plus the new slots. Count extra reads
        // separately at their cheapest available tier.
        for z in 1..K {
            let mut possible = rem & !self.banned[z];
            if possible == 0 {
                continue;
            }
            let fresh = possible & !seen;
            seen |= possible;
            let now = seen
                .count_ones()
                .min(placed + self.available[z] - self.slot[z].count_ones());
            bound += (now - placed) as i32 * z as i32;
            placed = now;
            while possible != 0 {
                let i = possible.trailing_zeros() as usize;
                possible &= possible - 1;
                count[i] += 1;
                if fresh & (1 << i) != 0 {
                    bound += (self.weight[i] - 1) * z as i32
                }
            }
            if bound > cap {
                return None;
            }
        }
        if placed < rem.count_ones() {
            return None;
        }
        let mut next = rem;
        let mut chosen = (u8::MAX, Reverse(0), 0, 0);
        while next != 0 {
            let i = next.trailing_zeros() as usize;
            next &= next - 1;
            chosen = chosen.min((count[i], Reverse(self.weight[i]), self.order[i], i))
        }
        let i = chosen.3;
        let bit = 1 << i;
        let [a, b] = self.preference[i];
        let cheap = self.open && self.order[i].is_multiple_of(3);
        let mut options = [(0usize, 0usize); K];
        let mut n = 0;
        for z in 1..K {
            if self.banned[z] & bit != 0 || z as i32 * self.weight[i] > cap {
                continue;
            }
            let price = if cheap {
                z
            } else if z == a {
                0
            } else if z == b {
                1
            } else {
                2 + z.abs_diff(a).min(z.abs_diff(b))
            };
            options[n] = (price, z);
            n += 1;
        }
        options[..n].sort_unstable();
        for &(_, z) in &options[..n] {
            let old = self.banned[z];
            self.slot[z] |= bit;
            self.banned[z] |= self.disjoint[i];
            self.assigned[i] = z;
            if self.slot[z].count_ones() == self.available[z] {
                self.banned[z] = Bits::MAX;
            } else {
                for &(s, v) in &self.limit[z] {
                    if s & bit != 0 && (self.slot[z] & s).count_ones() >= v {
                        self.banned[z] |= s
                    }
                }
            }
            if let Some(ok) = self.assign(rem ^ bit, cap - z as i32 * self.weight[i]) {
                return Some(ok);
            }
            self.slot[z] ^= bit;
            self.banned[z] = old;
            if self.nodes >= self.budget {
                break;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn instance() -> Search {
        let mut d = Search {
            limit: std::array::from_fn(|_| vec![]),
            available: [0; K],
            banned: [Bits::MAX; K],
            disjoint: [0; 128],
            slot: [0; K],
            order: [0; 128],
            weight: [1; 128],
            assigned: [0; 128],
            preference: [[2, 1]; 128],
            nodes: 0,
            budget: 20_000,
            open: true,
        };
        d.available[1..=3].copy_from_slice(&[2, 3, 5]);
        d.banned[1..=3].copy_from_slice(&[8, 0, 2]);
        d.limit[1].push((0b10101, 1));
        d.limit[2].push((0b11011, 2));
        d.disjoint[0] = 0b10;
        d.disjoint[1] = 0b01;
        d.weight[..5].copy_from_slice(&[1, 2, 5, 3, 4]);
        d
    }
    #[test]
    fn interval_capacity_branching_matches_cartesian_product() {
        let d = instance();
        let mut optimum = i32::MAX;
        for mut label in 0..3_usize.pow(5) {
            let mut mask = [0u128; 4];
            let mut fee = 0;
            for i in 0..5 {
                let z = label % 3 + 1;
                label /= 3;
                mask[z] |= 1 << i;
                fee += z as i32 * d.weight[i];
            }
            if (1..=3).all(|z| {
                mask[z].count_ones() <= d.available[z]
                    && mask[z] & d.banned[z] == 0
                    && mask[z] & 3 != 3
                    && d.limit[z]
                        .iter()
                        .all(|(m, h)| (mask[z] & m).count_ones() <= *h)
            }) {
                optimum = optimum.min(fee);
            }
        }
        assert!(optimum < i32::MAX);
        assert!(instance().assign(31, optimum - 1).is_none());
        let mut best = instance();
        assert_eq!(best.assign(31, optimum), Some(0));
        assert_ne!(best.assigned[0], best.assigned[1]);
    }
}
