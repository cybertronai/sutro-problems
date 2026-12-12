//! Binary elimination over the 16 by 16 product incidences of one line
//! pair. Row k contains the products of the kth pair of raw input trees.
//! Column m contains the products of a pair of reductions.
use super::Switch;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Bits([u64; 4]);
impl Bits {
    pub fn raw(k: usize, cols: u16) -> Self {
        let mut v = Self::default();
        v.0[k / 4] = (cols as u64) << ((k % 4) * 16);
        v
    }
    pub fn output(m: usize, mut rows: u16) -> Self {
        let mut v = Self::default();
        while rows != 0 {
            let k = rows.trailing_zeros() as usize;
            rows &= rows - 1;
            v.set(k * 16 + m);
        }
        v
    }
    pub fn xor(mut self, v: Self) -> Self {
        for (x, y) in self.0.iter_mut().zip(v.0) {
            *x ^= y
        }
        self
    }
    pub fn common(mut self, v: Self) -> Self {
        for (x, y) in self.0.iter_mut().zip(v.0) {
            *x &= y
        }
        self
    }
    pub fn get(self, bit: usize) -> bool {
        self.0[bit / 64] & (1 << (bit % 64)) != 0
    }
    pub fn set(&mut self, bit: usize) {
        self.0[bit / 64] |= 1 << (bit % 64);
    }
    pub fn first(self) -> Option<usize> {
        self.0
            .iter()
            .enumerate()
            .find(|(_, v)| **v != 0)
            .map(|(i, x)| i * 64 + x.trailing_zeros() as usize)
    }
    pub fn weight(self) -> u32 {
        self.0.into_iter().map(u64::count_ones).sum()
    }
}
#[derive(Clone, Copy, Default)]
pub(super) struct Row {
    pub residual: Bits,
    pub used: Bits,
}
#[derive(Default)]
pub(super) struct System {
    pivots: Vec<Option<Row>>,
    selected: Vec<Switch>,
}
impl System {
    pub fn reduce(&self, bits: Bits) -> Row {
        let mut q = bits;
        let mut row = Row::default();
        while let Some(j) = q.first() {
            if let Some(&Some(p)) = self.pivots.get(j) {
                q = q.xor(p.residual);
                row.used = row.used.xor(p.used);
            } else {
                row.residual.set(j);
                q.0[j / 64] &= !(1 << (j % 64));
            }
        }
        row
    }
    /// Return a dependency, or install an independent new column.
    pub fn insert(&mut self, s: Switch) -> Option<Bits> {
        let mut row = self.reduce(s.bits);
        if let Some(i) = row.residual.first() {
            row.used.set(self.selected.len());
            self.selected.push(s);
            self.pivots.resize(256, None);
            self.pivots[i] = Some(row);
            None
        } else {
            Some(row.used)
        }
    }
    pub fn complete(&self, mut c: Bits, v: &mut Vec<Switch>) {
        while let Some(j) = c.first() {
            v.push(self.selected[j]);
            c.0[j / 64] &= !(1 << (j % 64));
        }
    }
}
