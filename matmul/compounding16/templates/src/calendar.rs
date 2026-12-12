//! A reversible range-minimum calendar. Its leaves count unoccupied
//! addresses just before each instruction.
use crate::{Slots, K};
pub struct Calendar {
    n: usize,
    trees: Vec<Tree>,
}
#[derive(Clone, Copy, Default)]
struct Cell {
    low: i8,
    carry: i8,
}
struct Tree(Vec<Cell>);
impl Tree {
    fn alter(&mut self, i: usize, l: usize, r: usize, x: usize, y: usize, d: i8) {
        if x <= l && r <= y {
            self.0[i].low += d;
            self.0[i].carry += d;
            return;
        }
        let m = (l + r) / 2;
        if x < m {
            self.alter(i * 2, l, m, x, y, d)
        }
        if y > m {
            self.alter(i * 2 + 1, m, r, x, y, d)
        }
        self.0[i].low = self.0[i].carry + self.0[i * 2].low.min(self.0[i * 2 + 1].low);
    }
    fn permits(&self, i: usize, l: usize, r: usize, x: usize, y: usize, left: i8) -> bool {
        let node = self.0[i];
        if node.low + left > 0 {
            return true;
        }
        if x <= l && r <= y {
            return false;
        }
        let m = (l + r) / 2;
        (x >= m || self.permits(i * 2, l, m, x, y, left + node.carry))
            && (y <= m || self.permits(i * 2 + 1, m, r, x, y, left + node.carry))
    }
}
impl Calendar {
    pub fn new(room: &[Slots]) -> Self {
        let n = room.len().next_power_of_two();
        let mut trees = vec![];
        for z in 0..K {
            let mut cells = vec![Cell { low: 100, carry: 0 }; 2 * n];
            for (i, t) in room.iter().enumerate() {
                cells[n + i].low = t[z]
            }
            for i in (1..n).rev() {
                cells[i].low = cells[i * 2].low.min(cells[i * 2 + 1].low)
            }
            trees.push(Tree(cells))
        }
        Calendar { trees, n }
    }
    #[inline]
    pub fn alter(&mut self, z: usize, a: usize, b: usize, d: i8) {
        if a < b {
            self.trees[z].alter(1, 0, self.n, a, b, d)
        }
    }
    #[inline]
    pub fn permits(&self, z: usize, a: usize, b: usize) -> bool {
        self.permits_many(z, a, b, 1)
    }
    pub fn permits_many(&self, z: usize, a: usize, b: usize, count: i8) -> bool {
        a >= b || self.trees[z].permits(1, 0, self.n, a, b, 1 - count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reversible_interval_minimum() {
        let mut room = vec![[2i8; K]; 257];
        let mut cal = Calendar::new(&room);
        let mut random = crate::sweep::Rng(91875);
        for _ in 0..4000 {
            let z = 1 + random.draw(K - 1);
            let a = random.draw(room.len());
            let b = a + random.draw(room.len() + 1 - a);
            let d = if random.draw(2) == 0 { -1 } else { 1 };
            assert_eq!(cal.permits(z, a, b), room[a..b].iter().all(|r| r[z] > 0));
            cal.alter(z, a, b, d);
            for v in &mut room[a..b] {
                v[z] += d
            }
        }
        for (j, r) in room.iter().enumerate() {
            for (z, &v) in r.iter().enumerate().skip(1) {
                assert_eq!(cal.permits(z, j, j + 1), v > 0)
            }
        }
    }
}
