//! Compatibility with the integer seed, getrandbits and shuffle used by
//! the historical control. The proposal and acceptance streams are local.
const N: usize = 624;
pub struct Rng {
    state: [u32; N],
    pos: usize,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        let keys = [seed as u32, (seed >> 32) as u32];
        let size = if keys[1] != 0 { 2 } else { 1 };
        let mut a = [0u32; N];
        a[0] = 19650218;
        for i in 1..N {
            let prev = a[i - 1];
            a[i] = (prev ^ (prev >> 30))
                .wrapping_mul(1812433253)
                .wrapping_add(i as u32);
        }
        let mut i = 1;
        for j in 0..N {
            let prev = a[i - 1];
            a[i] = (a[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1664525))
                .wrapping_add(keys[j % size])
                .wrapping_add((j % size) as u32);
            i += 1;
            if i >= N {
                a[0] = a[N - 1];
                i = 1;
            }
        }
        for _ in 1..N {
            let prev = a[i - 1];
            a[i] = (a[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                a[0] = a[N - 1];
                i = 1;
            }
        }
        a[0] = 1 << 31;
        Self { state: a, pos: N }
    }
    fn next(&mut self) -> u32 {
        if self.pos == N {
            let a = &mut self.state;
            for i in 0..N {
                let x = (a[i] & 0x80000000) | (a[(i + 1) % N] & 0x7fffffff);
                a[i] = a[(i + 397) % N] ^ (x >> 1) ^ if x & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.pos = 0;
        }
        let mut z = self.state[self.pos];
        self.pos += 1;
        z ^= z >> 11;
        z ^= (z << 7) & 0x9d2c5680;
        z ^= (z << 15) & 0xefc60000;
        z ^ (z >> 18)
    }
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0 && n <= u32::MAX as usize);
        let shift = (n as u32).leading_zeros();
        loop {
            let v = (self.next() >> shift) as usize;
            if v < n {
                return v;
            }
        }
    }
    pub fn tie(&mut self) -> u64 {
        ((self.next() as u64 >> 5) << 26) | (self.next() as u64 >> 6)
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
    fn compatible_stream() {
        let mut r = Rng::new(1);
        assert_eq!(r.next(), 577090037);
        assert_eq!(r.next(), 2444712010);
        let mut r = Rng::new(42);
        let mut a = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        r.shuffle(&mut a);
        assert_eq!(a, [7, 3, 2, 8, 5, 6, 9, 4, 0, 1]);
    }
}
