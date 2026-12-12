//! Reproduce seeded tie breaks and start orders from the published controls.
//! These are the standard MT19937 recurrence and initialization by a one-word
//! key, followed by the 53-bit float or integer rejection sampling rule.
pub struct Ties {
    w: [u32; 624],
    i: usize,
}

impl Ties {
    pub fn new(seed: u32) -> Self {
        let mut w = [0u32; 624];
        w[0] = 19650218;
        for i in 1..624 {
            w[i] = 1812433253u32
                .wrapping_mul(w[i - 1] ^ (w[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        let mut i = 1;
        for pass in 0..2 {
            let k = if pass == 0 { 1664525u32 } else { 1566083941u32 };
            for _ in 0..624 - pass {
                let v = w[i] ^ k.wrapping_mul(w[i - 1] ^ (w[i - 1] >> 30));
                w[i] = if pass == 0 {
                    v.wrapping_add(seed)
                } else {
                    v.wrapping_sub(i as u32)
                };
                i += 1;
                if i == 624 {
                    w[0] = w[623];
                    i = 1;
                }
            }
        }
        w[0] = 0x80000000;
        Self { w, i: 624 }
    }
    fn word(&mut self) -> u32 {
        if self.i == 624 {
            for j in 0..624 {
                let v = (self.w[j] & 0x80000000) | (self.w[(j + 1) % 624] & 0x7fffffff);
                self.w[j] = self.w[(j + 397) % 624] ^ (v >> 1) ^ (0x9908b0df * (v & 1));
            }
            self.i = 0;
        }
        let mut y = self.w[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }
    pub fn tie(&mut self) -> u64 {
        ((self.word() >> 5) as u64) << 26 | (self.word() >> 6) as u64
    }
    pub fn below(&mut self, n: usize) -> usize {
        assert!((1..=u32::MAX as usize).contains(&n));
        loop {
            let y = (self.word() >> (n as u32).leading_zeros()) as usize;
            if y < n {
                return y;
            }
        }
    }
    pub fn shuffle<T>(&mut self, a: &mut [T]) {
        for i in (1..a.len()).rev() {
            a.swap(i, self.below(i + 1));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_seed() {
        let mut r = Ties::new(721);
        assert_eq!(
            [r.word(), r.word(), r.word(), r.word(), r.word()],
            [658744927, 3131973681, 1777288500, 790803981, 3265763294]
        );
        let mut r = Ties::new(721);
        assert_eq!(r.tie(), 1381488225073280);
        let mut shuffled: Vec<_> = (0..13).collect();
        r.shuffle(&mut shuffled);
        assert_eq!(shuffled, vec![4, 3, 0, 10, 8, 11, 1, 9, 12, 7, 5, 2, 6]);
    }
}
