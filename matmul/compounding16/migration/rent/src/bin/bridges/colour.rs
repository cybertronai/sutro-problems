//! Colour all local lifetimes whose endpoint positions may have changed.
//! The low-cost tiers have 1, 3, 5, ... slots. All static live-in and
//! live-out colours are reserved before the depth-first search starts.
use super::{W, Z};
use std::array;
#[path = "feedback.rs"]
mod feedback;
#[path = "variants.rs"]
mod variants;
pub(super) use feedback::Menu;
pub(crate) use variants::Bounds;

#[derive(Clone, Copy, Debug, Default)]
struct Interval {
    pos: usize,
    end: usize,
    weight: i32,
    bits: u64,
    minimum: i32,
    extra: i32,
    pool: usize,
    defer: usize,
    first: usize,
    nominal: i32,
}
impl Interval {
    fn offer(self, rank: usize) -> (usize, i32) {
        let tier = if rank < self.pool || rank > self.defer {
            rank
        } else if rank == self.defer {
            self.pool
        } else {
            rank + 1
        };
        (
            tier,
            self.weight * tier as i32 + if tier == self.pool { self.extra } else { 0 },
        )
    }
}
#[derive(Clone)]
pub struct Pool {
    intervals: [Interval; W],
    len: usize,
    /// Difference array before solving and residual capacity thereafter.
    room: [[i8; W]; Z],
    open: [u64; Z],
    pub tiers: [usize; W],
    pub nodes: usize,
    pub cap: Option<i32>,
}
impl Default for Pool {
    fn default() -> Self {
        Self {
            intervals: array::from_fn(|_| Interval::default()),
            len: 0,
            room: [[0; W]; Z],
            open: [0; Z],
            tiers: [0; W],
            nodes: 0,
            cap: None,
        }
    }
}
impl Pool {
    pub fn differences(&self) -> &[[i8; W]; Z] {
        &self.room
    }
    pub fn combine(&mut self, cheap: usize, dear: usize) {
        for j in 0..W {
            self.room[cheap][j] += self.room[dear][j];
            self.room[dear][j] = 0;
        }
    }
    pub fn reached(&self, z: usize, n: usize) -> bool {
        self.room[z][..n].contains(&0)
    }
    pub fn begin(&mut self, free: &[i8; Z]) {
        self.len = 0;
        self.cap = None;
        self.tiers.fill(0);
        for (z, line) in self.room.iter_mut().enumerate() {
            line.fill(0);
            line[0] = free[z];
        }
    }
    pub fn release(&mut self, z: usize, at: usize) {
        self.room[z][at] += 1;
    }
    pub fn reserve(&mut self, z: usize, at: usize) {
        self.room[z][at] -= 1;
        self.tiers[at] = z;
    }
    pub fn request(&mut self, pos: usize, end: usize, weight: usize) {
        debug_assert!(pos < end && end < W && weight != 0);
        self.intervals[self.len] = Interval {
            pos,
            end,
            weight: weight as i32,
            bits: ((1u64 << end) - 1) ^ ((1u64 << pos) - 1),
            ..Interval::default()
        };
        self.len += 1;
    }
    pub fn price(
        &mut self,
        cheap: usize,
        prices: &super::pricing::Prices,
        lo: usize,
        hi: usize,
        n: usize,
    ) {
        let map = |i: usize| if i + 1 == n { hi } else { (lo + i + 1).min(hi) };
        for v in &mut self.intervals[..self.len] {
            v.extra = prices.extra(cheap, map(v.pos), map(v.end), v.weight as usize);
            debug_assert!(v.extra >= 0);
            v.pool = cheap;
            v.defer = (cheap + (v.extra / v.weight) as usize).min(Z - 1);
        }
    }
    pub fn nominal(&self) -> i32 {
        self.intervals[..self.len]
            .iter()
            .map(|v| self.tiers[v.pos] as i32 * v.weight)
            .sum()
    }
    pub fn solve(&mut self, n: usize, limit: usize, mut budget: i32) -> Option<i32> {
        self.nodes = 0;
        if budget < 0 {
            return None;
        }
        for z in 1..Z {
            let mut count = 0;
            let mut bits = 0u64;
            for (i, d) in self.room[z][..n].iter_mut().enumerate() {
                count += *d;
                if count < 0 {
                    return None;
                }
                *d = count;
                if count > 0 {
                    bits |= 1u64 << i;
                }
            }
            self.open[z] = bits;
        }
        let mut cap = self.cap.unwrap_or(i32::MAX);
        let list = &mut self.intervals[..self.len];
        for v in list.iter_mut() {
            v.first = (1..Z).find(|&rank| v.bits & !self.open[v.offer(rank).0] == 0)?;
            v.minimum = v.offer(v.first).1;
            if self.cap.is_some() {
                let z = (1..Z).find(|&z| v.bits & !self.open[z] == 0)?;
                v.nominal = z as i32 * v.weight;
                cap -= v.nominal;
                if cap < 0 {
                    return None;
                }
            }
            budget -= v.minimum;
            if budget < 0 {
                return None;
            }
        }
        // Place short early values first so long ones do not consume
        // a cheap tier throughout a sequence of mutually disjoint uses.
        list.sort_unstable_by_key(|v| (-v.weight, v.end, v.pos));
        self.search(0, budget, limit, cap)
    }
    fn search(&mut self, at: usize, left: i32, limit: usize, cap: i32) -> Option<i32> {
        if at == self.len {
            return Some(left);
        }
        if self.nodes >= limit {
            return None;
        }
        self.nodes += 1;
        let v = self.intervals[at];
        for rank in v.first..Z {
            let (z, price) = v.offer(rank);
            let next = left - (price - v.minimum);
            if next < 0 || self.nodes > limit {
                break;
            }
            if v.bits & !self.open[z] != 0 {
                continue;
            }
            let remaining = cap - (z as i32 * v.weight - v.nominal);
            if remaining < 0 {
                continue;
            }
            let prior = self.open[z];
            self.tiers[v.pos] = z;
            for j in v.pos..v.end {
                self.room[z][j] -= 1;
                if self.room[z][j] == 0 {
                    self.open[z] &= !(1u64 << j);
                }
            }
            if let Some(ok) = self.search(at + 1, next, limit, remaining) {
                return Some(ok);
            }
            self.open[z] = prior;
            for j in v.pos..v.end {
                self.room[z][j] += 1;
            }
        }
        None
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rent_keeps_offers_sorted() {
        for pool in 1..Z {
            for weight in 1..=4 {
                for extra in 0..55 {
                    let v = Interval {
                        pool,
                        weight,
                        extra,
                        defer: (pool + (extra / weight) as usize).min(Z - 1),
                        ..Default::default()
                    };
                    let mut line = (1..Z).map(|r| v.offer(r)).collect::<Vec<_>>();
                    assert!(line.windows(2).all(|p| p[0].1 <= p[1].1));
                    line.sort_unstable();
                    for (i, (z, d)) in line.into_iter().enumerate() {
                        assert_eq!(z, i + 1);
                        assert_eq!(d, z as i32 * weight + if z == pool { extra } else { 0 });
                    }
                }
            }
        }
    }
    #[test]
    fn read_before_overwrite_and_long_interval() {
        let mut pool = Pool::default();
        let mut free = [0i8; Z];
        free[1] = 1;
        free[2] = 1;
        pool.begin(&free);
        pool.request(0, 4, 1);
        pool.request(1, 2, 1);
        pool.request(2, 3, 1);
        assert_eq!(pool.solve(5, 128, 4), Some(0));
        assert_eq!(pool.tiers[..3], [2, 1, 1]);
        pool.begin(&free);
        pool.request(0, 4, 1);
        pool.request(1, 2, 1);
        pool.request(2, 3, 1);
        assert_eq!(pool.solve(5, 128, 3), None);
    }
}
