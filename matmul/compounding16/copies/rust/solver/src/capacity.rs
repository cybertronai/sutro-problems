//! Six bit planes store 64 independent free-slot counts per word.
//! An interval update touches just the words it spans. A second-level bitmap
//! skips long stretches with no fully occupied gap.

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Cell {
    pub z: usize,
    pub a: usize,
    pub b: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Ban {
    pub t: usize,
    pub z: usize,
}

const ALL: u64 = u64::MAX;

#[derive(Clone)]
struct Tier {
    counts: Vec<[u64; 6]>,
    blocked: Vec<u64>,
    scarce: Vec<u64>,
    summary: Vec<u64>,
}
impl Tier {
    fn new(n: usize, free: usize) -> Self {
        assert!(free < 64);
        let words = n.div_ceil(64);
        let bits = std::array::from_fn(|i| if free >> i & 1 == 1 { ALL } else { 0 });
        Self {
            counts: vec![bits; words],
            blocked: vec![if free == 0 { ALL } else { 0 }; words],
            scarce: vec![if free < 2 { ALL } else { 0 }; words],
            summary: vec![if free == 0 { ALL } else { 0 }; words.div_ceil(64)],
        }
    }
    #[inline]
    fn change_word(&mut self, i: usize, mut toggles: u64, release: bool) {
        let counts = &mut self.counts[i];
        for bits in counts.iter_mut() {
            let across = if release { *bits } else { !*bits };
            *bits ^= toggles;
            toggles &= across;
            if toggles == 0 {
                break;
            }
        }
        assert_eq!(toggles, 0, "capacity underflow or overflow");
        self.scarce[i] = !(counts[1] | counts[2] | counts[3] | counts[4] | counts[5]);
        self.blocked[i] = self.scarce[i] & !counts[0];
        let bit = 1 << (i & 63);
        if self.blocked[i] == 0 {
            self.summary[i / 64] &= !bit
        } else {
            self.summary[i / 64] |= bit
        }
    }
    fn change(&mut self, a: usize, b: usize, release: bool) {
        assert!(a < b);
        let first = a / 64;
        let last = (b - 1) / 64;
        let left = ALL << (a & 63);
        let right = ALL >> (63 - ((b - 1) & 63));
        if first == last {
            self.change_word(first, left & right, release);
            return;
        }
        self.change_word(first, left, release);
        for j in first + 1..last {
            self.change_word(j, ALL, release)
        }
        self.change_word(last, right, release);
    }
    #[inline]
    fn first_block(&self, t: usize, n: usize) -> usize {
        if t >= n {
            return n;
        }
        let mut i = t / 64;
        let local = self.blocked[i] & (ALL << (t & 63));
        if local != 0 {
            return i * 64 + local.trailing_zeros() as usize;
        }
        i += 1;
        if i >= self.blocked.len() {
            return n;
        }
        let mut j = i / 64;
        let mut m = self.summary[j] & (ALL << (i & 63));
        while m == 0 {
            j += 1;
            if j == self.summary.len() {
                return n;
            }
            m = self.summary[j];
        }
        let w = 64 * j + m.trailing_zeros() as usize;
        64 * w + self.blocked[w].trailing_zeros() as usize
    }
    #[inline]
    fn shortage(&self, i: usize, cap: usize) -> u64 {
        match cap {
            0 => 0,
            1 => self.blocked[i],
            2 => self.scarce[i],
            64.. => ALL,
            _ => {
                let mut below = 0;
                for (j, &plane) in self.counts[i].iter().enumerate() {
                    if cap & (1 << j) == 0 {
                        below &= !plane
                    } else {
                        below |= !plane
                    }
                }
                below
            }
        }
    }
    fn clash(&self, a: usize, b: usize, cap: usize, mode: usize) -> Option<(usize, usize)> {
        let first = a / 64;
        let last = (b - 1) / 64;
        let mask = |i: usize| {
            let mut q = self.shortage(i, cap);
            if i == first {
                q &= ALL << (a & 63)
            }
            if i == last {
                q &= ALL >> (63 - ((b - 1) & 63))
            }
            q
        };
        if mode == 0 {
            for i in first..=last {
                let q = mask(i);
                if q != 0 {
                    return Some((1, i * 64 + q.trailing_zeros() as usize));
                }
            }
        } else if mode == 1 {
            for i in (first..=last).rev() {
                let q = mask(i);
                if q != 0 {
                    return Some((1, i * 64 + 63 - q.leading_zeros() as usize));
                }
            }
        } else {
            let n = (first..=last)
                .map(|i| mask(i).count_ones() as usize)
                .sum::<usize>();
            let mut left = n / 2;
            if n > 0 {
                for i in first..=last {
                    let mut q = mask(i);
                    let size = q.count_ones() as usize;
                    if left < size {
                        for _ in 0..left {
                            q &= q - 1
                        }
                        return Some((n, i * 64 + q.trailing_zeros() as usize));
                    }
                    left -= size;
                }
            }
        }
        None
    }
}

#[derive(Clone)]
pub struct Room {
    tiers: Vec<Tier>,
    pub n: usize,
    pub k: usize,
}
impl Room {
    pub fn new(k: usize, n: usize) -> Self {
        assert!((1..31).contains(&k) && n > 0);
        let tiers = (0..=k)
            .map(|z| Tier::new(n, (2 * z).saturating_sub(1)))
            .collect();
        Self { tiers, n, k }
    }
    pub fn change(&mut self, c: Cell, release: bool) {
        assert!(c.b <= self.n && c.z > 0);
        self.tiers[c.z].change(c.a, c.b, release)
    }
    pub fn book(&mut self, cells: &[Cell], release: bool) {
        for &c in cells {
            self.change(c, release)
        }
    }
    #[inline]
    pub fn end(&self, z: usize, a: usize) -> usize {
        self.tiers[z].first_block(a, self.n)
    }
    pub fn intersection(&self, left: &[Cell], right: &[Cell], mode: usize) -> Option<Ban> {
        let mut best = None;
        for x in left {
            for y in right {
                if x.z != y.z {
                    continue;
                }
                let a = x.a.max(y.a);
                let b = x.b.min(y.b);
                if a >= b {
                    continue;
                }
                if let Some((n, t)) = self.tiers[x.z].clash(a, b, 2, mode) {
                    let key = (n, t, x.z);
                    if mode < 2 {
                        return Some(Ban { t, z: x.z });
                    }
                    if best.is_none_or(|old| key > old) {
                        best = Some(key)
                    }
                }
            }
        }
        best.map(|(_, t, z)| Ban { t, z })
    }
    /// Return a tick with fewer than `cap` free slots on [a,b).
    /// Mode 0 picks the first, mode 1 the last, mode 2 counts and picks the median.
    pub fn deficit(
        &self,
        z: usize,
        a: usize,
        b: usize,
        cap: usize,
        mode: usize,
    ) -> Option<(usize, usize)> {
        assert!(a <= b && b <= self.n);
        if a == b || cap == 0 {
            return None;
        }
        self.tiers[z].clash(a, b, cap, mode)
    }
    /// Minimum free capacity on [a,b), clipped to cap. Empty intervals return cap.
    pub fn minimum(&self, z: usize, a: usize, b: usize, cap: usize) -> usize {
        assert!(a <= b && b <= self.n);
        if cap == 0 || a == b {
            return cap;
        }
        if self.end(z, a) < b {
            return 0;
        }
        if cap == 1 {
            return 1;
        }
        let tier = &self.tiers[z];
        let first = a / 64;
        let last = (b - 1) / 64;
        let mut best = cap;
        for i in first..=last {
            let mut select = ALL;
            if i == first {
                select &= ALL << (a & 63)
            }
            if i == last {
                select &= ALL >> (63 - ((b - 1) & 63))
            }
            if tier.scarce[i] & select != 0 {
                return 1;
            }
            if best > 2 {
                let mut cost = 0;
                for bit in (0..6).rev() {
                    let zero = select & !tier.counts[i][bit];
                    if zero == 0 {
                        cost |= 1 << bit
                    } else {
                        select = zero
                    }
                }
                best = best.min(cost);
            }
        }
        best
    }
    pub fn count(&self, z: usize, t: usize) -> usize {
        self.tiers[z].counts[t / 64]
            .iter()
            .enumerate()
            .map(|(i, w)| (((w >> (t & 63)) & 1) as usize) << i)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Mt;
    #[test]
    fn dynamic_intervals() {
        let mut rng = Mt::native(55);
        let n = 9943;
        let mut room = Room::new(27, n);
        let z = 4;
        let mut reference = vec![7usize; n];
        let mut active = Vec::new();
        for _ in 0..1800 {
            let a = rng.below(n);
            let b = (a + 1 + rng.below(1400)).min(n);
            if !active.is_empty() && rng.below(3) == 0 {
                let c: Cell = active.swap_remove(rng.below(active.len()));
                room.change(c, true);
                for x in &mut reference[c.a..c.b] {
                    *x += 1;
                }
            } else if !reference[a..b].contains(&0) {
                let c = Cell { z, a, b };
                room.change(c, false);
                for x in &mut reference[a..b] {
                    *x -= 1;
                }
                active.push(c);
            }
            let start = rng.below(n);
            assert_eq!(
                room.end(z, start),
                (start..n).find(|&j| reference[j] == 0).unwrap_or(n)
            );
            assert_eq!(room.count(z, start), reference[start]);
            for cap in [1, 2, 3, 8] {
                assert_eq!(
                    room.minimum(z, a, b, cap),
                    cap.min(*reference[a..b].iter().min().unwrap())
                );
                let ids = (a..b).filter(|&j| reference[j] < cap).collect::<Vec<_>>();
                for mode in 0..3 {
                    let got = room.deficit(z, a, b, cap, mode);
                    let expected = match mode {
                        0 => ids.first(),
                        1 => ids.last(),
                        _ => ids.get(ids.len() / 2),
                    };
                    assert_eq!(got.map(|q| q.1), expected.copied());
                    if mode == 2 {
                        assert_eq!(got.map_or(0, |q| q.0), ids.len())
                    }
                }
            }
            let ids = (a..b).filter(|&j| reference[j] < 2).collect::<Vec<_>>();
            for mode in 0..3 {
                let c = Cell { z, a, b };
                let got = room.intersection(&[c], &[c], mode).map(|x| x.t);
                let expected = match mode {
                    0 => ids.first(),
                    1 => ids.last(),
                    _ => ids.get(ids.len() / 2),
                };
                assert_eq!(got, expected.copied());
            }
        }
    }
}
