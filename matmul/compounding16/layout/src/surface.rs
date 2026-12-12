//! At a matched second occurrence of a product index, its decision no
//! longer affects any continuation. Keep the attained prices of different
//! decisions in a shared binary decision diagram, keyed by the order in
//! which those decisions become final. This avoids repeating the suffix
//! for every already completed prefix.
use std::collections::HashMap;

#[derive(Clone, Copy, Default)]
struct Fork {
    bit: u16,
    zero: usize,
    one: usize,
}

#[derive(Clone, Copy)]
pub struct Prefix {
    pub live: u64,
    pub mask: u16,
    pub cost: i32,
    set: usize,
}
impl Prefix {
    pub fn new(live: u64) -> Self {
        Self {
            live,
            mask: 0,
            cost: 0,
            set: 1,
        }
    }
}
#[derive(Default)]
pub struct Catalog {
    layers: [u8; 16],
    nodes: Vec<Fork>,
    unique: HashMap<(u16, usize, usize), usize>,
    unions: HashMap<(usize, usize), usize>,
    keys: HashMap<(u64, u16, i32), usize>,
    next: Vec<Prefix>,
}
impl Catalog {
    pub fn new(closes: impl Iterator<Item = u16>) -> Self {
        let mut layers = [0u8; 16];
        for (i, bit) in closes.filter(|&b| b != 0).enumerate() {
            layers[bit.trailing_zeros() as usize] = (i + 1) as u8;
        }
        // Zero represents the empty set and one the singleton empty mask.
        Self {
            layers,
            nodes: vec![Fork::default(); 2],
            ..Self::default()
        }
    }
    fn intern(&mut self, bit: u16, zero: usize, one: usize) -> usize {
        // A zero decision has no effect on a mask. Omitting these nodes
        // also omits all-negative subtrees when only the empty mask fits.
        if one == 0 {
            return zero;
        }
        let at = *self
            .unique
            .entry((bit, zero, one))
            .or_insert(self.nodes.len());
        if at == self.nodes.len() {
            self.nodes.push(Fork { bit, zero, one });
        }
        at
    }
    fn union(&mut self, a: usize, b: usize) -> usize {
        if a == 0 || a == b {
            return b;
        }
        if b == 0 {
            return a;
        }
        let key = (a.min(b), a.max(b));
        if let Some(&v) = self.unions.get(&key) {
            return v;
        }
        let x = self.nodes[a];
        let y = self.nodes[b];
        let z = if x.bit == y.bit {
            let lo = self.union(x.zero, y.zero);
            let hi = self.union(x.one, y.one);
            self.intern(x.bit, lo, hi)
        } else if y.bit == 0
            || x.bit != 0
                && self.layers[x.bit.trailing_zeros() as usize]
                    > self.layers[y.bit.trailing_zeros() as usize]
        {
            let lo = self.union(x.zero, b);
            self.intern(x.bit, lo, x.one)
        } else {
            let lo = self.union(a, y.zero);
            self.intern(y.bit, lo, y.one)
        };
        self.unions.insert(key, z);
        z
    }
    pub fn add(&mut self, s: Prefix, live: u64, mask: u16, cost: i32, close: u16) {
        // The layers record the closing order for the union operation.
        // If this stage closes a positive decision, put it above all older
        // decisions. Keep any open decisions directly in the search key.
        let mut set = s.set;
        let mut mask = mask;
        if mask & close != 0 {
            set = self.intern(close, 0, set);
            mask &= !close;
        }
        let at = *self
            .keys
            .entry((live, mask, cost))
            .or_insert(self.next.len());
        if at == self.next.len() {
            self.next.push(Prefix {
                live,
                mask,
                cost,
                set,
            });
        } else {
            let other = self.next[at].set;
            self.next[at].set = self.union(set, other);
        }
    }
    pub fn advance(&mut self, states: &mut Vec<Prefix>) {
        std::mem::swap(states, &mut self.next);
        self.next.clear();
        self.keys.clear();
    }
    fn collect(&self, set: usize, mask: u16, cost: i32, output: &mut Vec<(u16, i32)>) {
        match set {
            0 => {}
            1 => output.push((mask, cost)),
            _ => {
                let f = self.nodes[set];
                self.collect(f.zero, mask, cost, output);
                self.collect(f.one, mask | f.bit, cost, output);
            }
        }
    }
    pub fn prices(mut self, states: Vec<Prefix>, initial: i32) -> Vec<(u16, i32)> {
        let mut combined = Vec::<(i32, usize)>::new();
        for s in states {
            debug_assert_eq!(s.mask, 0);
            let cost = s.cost - initial;
            if let Some((_, set)) = combined.iter_mut().find(|q| q.0 == cost) {
                *set = self.union(*set, s.set);
            } else {
                combined.push((cost, s.set));
            }
        }
        let mut out = Vec::new();
        for (cost, set) in combined {
            self.collect(set, 0, cost, &mut out);
        }
        out.sort_unstable();
        out.dedup_by_key(|s| s.0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merged_prefixes_keep_the_minimum_price_for_every_mask() {
        let order = [1u16 << 5, 1, 1 << 12, 1 << 2];
        let mut d = Catalog::new(order.into_iter());
        let mut states = vec![Prefix::new(1), Prefix::new(2)];
        for bit in order {
            for &s in &states {
                for m in [0, bit] {
                    // Two histories merge even though their completed
                    // choices differ. The high-price duplicate must lose.
                    let cost = s.cost + if m != 0 { 1 } else { 0 };
                    d.add(s, 0, m, cost, bit);
                    d.add(s, 0, m, cost + 1, bit);
                }
            }
            d.advance(&mut states);
        }
        let prices = d.prices(states, 0);
        assert_eq!(prices.len(), 16);
        for (m, z) in prices {
            assert_eq!(m & !0x1025, 0);
            assert_eq!(z, m.count_ones() as i32);
        }
    }
}
