//! MT19937 with the two initializations used by the archived experiments.
//! Matching the Python permutation and tie breaks lets a replay compare every
//! selected plan and output byte, not just the final read cost.

#[derive(Clone)]
pub struct Mt {
    state: [u32; 624],
    index: usize,
}

impl Mt {
    pub fn native(seed: u32) -> Self {
        let mut state = [0; 624];
        state[0] = seed;
        for i in 1..624 {
            let v = state[i - 1];
            state[i] = 1812433253u32
                .wrapping_mul(v ^ (v >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }
    pub fn python(seed: u64) -> Self {
        let mut g = Self::native(19650218);
        let mut i = 1;
        let key = [seed as u32, (seed >> 32) as u32];
        let n = if key[1] == 0 { 1 } else { 2 };
        for j in 0..624 {
            let v = g.state[i - 1];
            let h = j % n;
            g.state[i] = (g.state[i] ^ (v ^ (v >> 30)).wrapping_mul(1664525))
                .wrapping_add(key[h])
                .wrapping_add(h as u32);
            i += 1;
            if i == 624 {
                g.state[0] = g.state[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            let v = g.state[i - 1];
            g.state[i] =
                (g.state[i] ^ (v ^ (v >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i == 624 {
                g.state[0] = g.state[623];
                i = 1;
            }
        }
        g.state[0] = 1 << 31;
        g
    }
    #[inline]
    #[allow(clippy::should_implement_trait)] // Infinite stream, callers need u32 directly.
    pub fn next(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let v = self.state[i] & 0x80000000 | self.state[(i + 1) % 624] & 0x7fffffff;
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (v >> 1)
                    ^ ((0u32.wrapping_sub(v & 1)) & 0x9908b0df);
            }
            self.index = 0;
        }
        let mut x = self.state[self.index];
        self.index += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^ (x >> 18)
    }
    pub fn chance(&mut self) -> f64 {
        let high = (self.next() >> 5) as u64;
        let low = (self.next() >> 6) as u64;
        ((high << 26) | low) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0 && n <= u32::MAX as usize);
        let shift = (n as u32).leading_zeros();
        loop {
            let x = (self.next() >> shift) as usize;
            if x < n {
                return x;
            }
        }
    }
    pub fn seed32(&mut self) -> u32 {
        loop {
            let x = self.next();
            if self.next() >> 31 == 0 {
                return x;
            }
        }
    }
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, self.below(i + 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compatible_streams() {
        let mut r = Mt::native(5489);
        assert_eq!(r.next(), 3499211612);
        let mut r = Mt::python(343747);
        for x in [2321562692, 2101593691, 852331716, 1734371444, 2473139543] {
            assert_eq!(r.next(), x);
        }
        let mut r = Mt::python(2819334);
        let mut v = (0..35).collect::<Vec<_>>();
        r.shuffle(&mut v);
        assert_eq!(
            v,
            [
                0, 22, 30, 23, 34, 25, 11, 28, 20, 10, 16, 3, 32, 15, 26, 19, 4, 27, 9, 5, 17, 14,
                33, 1, 7, 13, 6, 12, 29, 8, 24, 31, 21, 18, 2
            ]
        );
        assert_eq!(r.chance(), 0.20034388845594675);
        assert_eq!(r.seed32(), 791409787);
    }
}
