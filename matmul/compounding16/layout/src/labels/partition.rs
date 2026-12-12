//! Product (r,c,k), input A(r,k), input B(k,c) and dot C(r,c)
//! labels each have a class induced by three coordinate partitions.
//! Within a class a label is a small integer in ascending order.
use super::formula::{Cnf, Lit, F};
use super::{N, NONE};

pub fn draw(seed: &mut u64, n: usize) -> usize {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    (z ^ (z >> 31)) as usize % n
}

#[derive(Clone, Copy, Debug)]
pub struct Partition {
    names: [[u16; 16]; 3],
    paired: bool,
}
impl Partition {
    /// Place the selected indices on each axis in one group. For example
    /// [3,0xf0,0] groups rows 0,1 and columns 4..7, leaving k fixed.
    pub fn sets(masks: [u16; 3]) -> Result<Self, String> {
        let sizes = masks.map(|m| m.count_ones().max(1));
        if sizes.iter().product::<u32>() > 128 {
            return Err("Choose groups of at most 128 products".into());
        }
        let names = masks
            .map(|mask| std::array::from_fn(|i| if mask >> i & 1 != 0 { mask } else { 1 << i }));
        Ok(Self {
            names,
            paired: false,
        })
    }
    /// Draw disjoint pairs, with decimal digits giving the number of row,
    /// column and contraction pairs. The possible row pairings respect the
    /// 5+5+6 split. Column pairings keep the two panels separate.
    pub fn pairs(mut shape: usize, mut seed: u64) -> Result<Self, String> {
        if shape / 100 > 7 || shape / 10 % 10 > 8 || shape % 10 > 8 {
            return Err("At most 7 row, 8 column and 8 contraction pairs".into());
        }
        let mut names = std::array::from_fn(|_| std::array::from_fn(|i| 1u16 << i));
        for axis in (0..3).rev() {
            let n = shape % 10;
            shape /= 10;
            let bounds: &[usize] = match axis {
                0 => &[0, 5, 10, 16],
                1 => &[0, 8, 16],
                _ => &[0, 16],
            };
            let mut pairs = vec![];
            for rows in bounds.windows(2) {
                let mut order = (rows[0]..rows[1]).collect::<Vec<usize>>();
                if axis != 2 || draw(&mut seed, 2) == 1 {
                    for i in 1..order.len() {
                        order.swap(i, draw(&mut seed, i + 1))
                    }
                }
                for r in order.chunks_exact(2) {
                    pairs.push([r[0], r[1]])
                }
            }
            for i in 1..pairs.len() {
                pairs.swap(i, draw(&mut seed, i + 1))
            }
            for [a, b] in pairs.into_iter().take(n) {
                let mask = 1 << a | 1 << b;
                names[axis][a] = mask;
                names[axis][b] = mask;
            }
        }
        Ok(Self {
            names,
            paired: true,
        })
    }
    // Within each coordinate pair, demand that the first raw group
    // encounters both names in ascending order. This removes a global
    // permutation symmetry of each axis.
    pub(super) fn anchor(self, f: &mut Cnf, bins: &Bins, all: &[Vec<Lit>]) {
        if !self.paired {
            return;
        }
        for axis in 0..3 {
            let mut seen = [false; 16];
            for id in 0..N {
                if axis == 0 && id >= 256 || axis == 1 && id < 256 {
                    continue;
                }
                let point = |v: usize| match axis {
                    0 => v / 16,
                    1 => v % 16,
                    _ => {
                        if v < 256 {
                            v % 16
                        } else {
                            v / 16 % 16
                        }
                    }
                };
                let name = point(id);
                if seen[name] {
                    continue;
                }
                let mask = self.names[axis][name];
                if mask.count_ones() == 1 {
                    continue;
                }
                let mut terms = vec![];
                for (j, used) in seen.iter_mut().enumerate() {
                    if mask >> j & 1 != 0 {
                        terms.push(j);
                        *used = true;
                    }
                }
                let mut earlier = vec![F; terms.len()];
                let members = bins.list(id);
                for &v in members {
                    let mut now = vec![F; terms.len()];
                    for (&w, &x) in members.iter().zip(&all[v]) {
                        let j = terms.iter().position(|&n| n == point(w)).unwrap();
                        now[j] = f.or(now[j], x);
                    }
                    for j in 1..terms.len() {
                        f.clause([-now[j], earlier[j - 1]])
                    }
                    for j in 0..terms.len() {
                        earlier[j] = f.or(earlier[j], now[j])
                    }
                }
            }
        }
    }
}
pub(super) const BASE: usize = 768;
const ITEMS: usize = BASE + 4096;
pub(super) struct Bins {
    pub(super) color: [usize; ITEMS],
    pub(super) class: [usize; ITEMS],
    pub(super) members: Vec<Vec<usize>>,
    pub(super) fixed: [bool; N],
}

impl Bins {
    pub(super) fn new(p: Partition) -> Self {
        let [a, b, k] = p.names;
        let mut color = [0; ITEMS];
        let mut class = [0; ITEMS];
        let mut members = vec![];
        let mut fixed = [false; N];
        let mut anchors = [NONE; 3];
        let co = |v: usize, m: [u16; 16]| m[v].trailing_zeros() as usize;
        let mut names = [NONE; ITEMS];
        for i in 0..ITEMS {
            let (r, j, l) = (i / 256, i / 16 % 16, i % 16);
            let rep = match r {
                0 => 16 * co(j, a) + co(l, k),
                1 => 256 + 16 * co(j, k) + co(l, b),
                2 => 512 + 16 * co(j, a) + co(l, b),
                _ => BASE + 256 * co(r - 3, a) + 16 * co(j, b) + co(l, k),
            };
            if names[rep] == NONE {
                names[rep] = members.len();
                members.push(vec![])
            }
            // For a single group, pin its first raw class in which every
            // name differs on only that axis. Global renaming is free.
            if i < N && !p.paired {
                let options = if r == 0 {
                    [(0, a[j]), (2, k[l])]
                } else {
                    [(2, k[j]), (1, b[l])]
                };
                if (options[0].1.count_ones() > 1) != (options[1].1.count_ones() > 1) {
                    let d = options.iter().find(|t| t.1.count_ones() > 1).unwrap().0;
                    if anchors[d] == NONE {
                        anchors[d] = rep
                    }
                    fixed[i] = anchors[d] == rep;
                }
            }
            let g = names[rep];
            color[i] = members[g].len();
            class[i] = g;
            members[g].push(i)
        }
        Self {
            color,
            class,
            members,
            fixed,
        }
    }
    pub(super) fn list(&self, i: usize) -> &[usize] {
        &self.members[self.class[i]]
    }
    pub(super) fn selected(&self, i: usize) -> bool {
        self.list(i).len() > 1
    }
    /// Product projection onto A, B or the final dot (roles 0, 1, 2).
    pub(super) fn point(v: usize, kind: usize) -> usize {
        if v < BASE {
            return v;
        }
        let a = v - BASE;
        match kind {
            0 => 16 * (a / 256) + a % 16,
            1 => 256 + 16 * (a % 16) + a / 16 % 16,
            2 => 512 + a / 16,
            _ => unreachable!(),
        }
    }
    /// Project a product decision to a one-hot raw or output class.
    pub(super) fn project(&self, id: usize, x: &[Lit], role: usize, f: &mut Cnf) -> Vec<Lit> {
        if id < BASE {
            return x.to_vec();
        }
        let to = Self::point(id, role);
        let mut out = vec![F; self.list(to).len() + 1];
        for (&name, &v) in self.list(id).iter().zip(x) {
            let d = Self::point(name, role);
            let c = self.color[d];
            out[c] = f.or(out[c], v);
        }
        out
    }
    pub(super) fn index(tag: u32, mul: bool) -> usize {
        if tag >> 31 != 0 {
            tag as usize & 511
        } else if mul {
            BASE + (tag >> 16) as usize * 16 + tag.trailing_zeros() as usize
        } else {
            512 + (tag >> 16) as usize
        }
    }
}
