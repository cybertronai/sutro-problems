//! Two bit planes represent up to six raw symbols at 30 tiers. Four
//! symbols occupy each nibble of a plane. The second plane is empty for
//! an ordinary two-product exchange. A byte identifies one carrier.
use super::NONE;
const UNIT: u128 = u128::MAX / 15;
pub(super) type Space = u128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Live([u128; 2]);
#[inline]
fn mask(word: u128) -> u8 {
    let mut x = word;
    x |= x >> 64;
    x |= x >> 32;
    x |= x >> 16;
    x |= x >> 8;
    (x | x >> 4) as u8 & 15
}
#[inline]
fn counts(word: u128) -> u128 {
    (word & UNIT) + ((word >> 1) & UNIT) + ((word >> 2) & UNIT) + ((word >> 3) & UNIT)
}
#[inline]
pub(super) fn tier(bit: u8) -> usize {
    (bit as usize / 4) % 32
}
#[inline]
pub(super) fn owner(bit: u8) -> u8 {
    (bit & 3) + 4 * (bit / 128)
}
impl Live {
    #[inline]
    pub(super) fn signature(self) -> u64 {
        let y = self.0[0] ^ self.0[1].rotate_left(21);
        y as u64 ^ (y >> 64) as u64
    }
    #[inline]
    pub(super) fn put(&mut self, role: usize, z: usize) {
        self.0[role / 4] |= 1u128 << (4 * z + role % 4);
    }
    #[inline]
    fn inserted(mut self, bit: u8) -> Self {
        self.0[bit as usize / 128] |= 1u128 << (bit % 128);
        self
    }
    #[inline]
    pub(super) fn has(self, bit: u8) -> bool {
        self.0[bit as usize / 128] >> (bit % 128) & 1 != 0
    }
    #[inline]
    pub(super) fn includes(self, other: Self) -> bool {
        self.0[0] & other.0[0] == other.0[0] && self.0[1] & other.0[1] == other.0[1]
    }
    #[inline]
    pub(super) fn carriers(self, role: u8) -> u128 {
        self.0[role as usize / 4] & (UNIT << (role % 4))
    }
    #[inline]
    pub(super) fn cheapest(self, role: u8) -> u8 {
        let pos = self.carriers(role).trailing_zeros() as u8;
        if pos == 128 {
            NONE
        } else {
            128 * (role / 4) + pos
        }
    }
    #[inline]
    fn available(self) -> u8 {
        mask(self.0[0]) | mask(self.0[1]) << 4
    }
    #[inline]
    fn keep(self, roles: u8) -> Self {
        Self([
            self.0[0] & (UNIT * (roles & 15) as u128),
            self.0[1] & (UNIT * (roles >> 4) as u128),
        ])
    }
    /// More carriers are never worse at the same price. Enumerate
    /// maximal subsets only at overfilled tiers after each event.
    #[inline]
    fn trim(self, cap: Space, target: u8, out: &mut impl FnMut(Self)) {
        fn subsets(live: Live, cap: Space, bad: u128, target: u8, out: &mut impl FnMut(Live)) {
            if bad == 0 {
                if target == NONE || live.has(target) {
                    out(live)
                }
                return;
            }
            let shift = bad.trailing_zeros() - 3;
            let keep = (cap >> shift & 15) as u32;
            let clear = !(15u128 << shift);
            let low = live.0[0] >> shift & 15;
            let high = live.0[1] >> shift & 15;
            let bits = low | high << 4;
            let mut take = bits;
            loop {
                if take.count_ones() == keep {
                    let a = (live.0[0] & clear) | ((take & 15) << shift);
                    let b = (live.0[1] & clear) | ((take >> 4) << shift);
                    subsets(Live([a, b]), cap, bad & (bad - 1), target, out);
                }
                if take == 0 {
                    break;
                }
                take = (take - 1) & bits;
            }
        }
        let count = counts(self.0[0]) + counts(self.0[1]);
        // A sentinel high bit per nibble prevents borrows across tiers.
        let bad = (!(cap + (UNIT << 3) - count)) & (UNIT << 3);
        if bad == 0 {
            out(self);
        } else {
            subsets(self, cap, bad, target, out);
        }
    }
    pub(super) fn routes(
        self,
        needed: u8,
        capture: bool,
        cap: Space,
        mut offer: impl FnMut(Self, u8, i32),
    ) {
        let retained = self.keep(needed);
        let mut release = |word: Self, target, pay| {
            word.trim(cap, target, &mut |next| {
                if next.available() == needed {
                    offer(next, target, pay);
                }
            });
        };
        release(retained, NONE, 0);
        if !capture {
            return;
        }
        let mut roles = needed;
        let usable = (cap | (cap >> 1) | (cap >> 2)) & UNIT;
        while roles != 0 {
            let role = roles.trailing_zeros() as u8;
            roles &= roles - 1;
            let source = self.cheapest(role);
            if source == NONE {
                continue;
            }
            let mut locations = (usable << (role % 4)) & !self.0[role as usize / 4];
            while locations != 0 {
                let target = 128 * (role / 4) + locations.trailing_zeros() as u8;
                locations &= locations - 1;
                release(retained.inserted(target), target, tier(source) as i32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trim_competing_planes() {
        let mut x = Live::default();
        for s in 0..6 {
            x.put(s, 11);
        }
        let mut seen = Vec::new();
        x.trim(3 << (4 * 11), NONE, &mut |v| seen.push(v.available()));
        seen.sort_unstable();
        let wanted = (0u8..64)
            .filter(|m| m.count_ones() == 3)
            .collect::<Vec<_>>();
        assert_eq!(seen, wanted);
        for s in 0..6 {
            let bit = x.cheapest(s);
            assert_eq!(tier(bit), 11);
            assert_eq!(owner(bit), s);
        }
    }
}
