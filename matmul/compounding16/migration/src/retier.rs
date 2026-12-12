//! Price a simultaneous change of consumption order and partial-sum tiers.
//! When all old partials overlap, every routing passes through the same
//! central interval. Enumerate admissible tiers at births and test the
//! reversed sweep at retirements. The two sweeps share the peak load.
use crate::{
    permutations::{Perm, Table, MAX},
    trace::{Port, Trace, TIERS},
};
use sutro_copy_search::Mt;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Link {
    pub cost: i32,
    pub source: [u8; MAX],
}
pub const INF: i32 = 1 << 20;
pub const FORBIDDEN: Link = Link {
    cost: INF,
    source: [0; MAX],
};
pub const OLD: Link = Link {
    cost: 0,
    source: [0; MAX],
};
type Caps = [u8; TIERS];

#[derive(Default)]
struct Sweep {
    n: usize,
    born: Perm,
    retire: Perm,
    starts: [Caps; MAX],
    ends: [Caps; MAX],
    budget: i32,
    old: [u8; MAX],
}
impl Sweep {
    fn build(free: &[[i8; TIERS]], terms: &[(usize, usize, usize)]) -> Option<Self> {
        let n = terms.len();
        let a = terms.iter().map(|x| x.0).max().unwrap();
        let b = terms.iter().map(|x| x.1).min().unwrap();
        if a >= b {
            return None;
        }
        let mut s = Self {
            n,
            ..Self::default()
        };
        let mut held = [0; TIERS];
        for (i, &(_, _, z)) in terms.iter().enumerate() {
            s.born[i] = i;
            s.retire[i] = i;
            s.old[i] = z as u8;
            s.budget += z as i32;
            held[z] += 1;
        }
        let count = |caps: &mut Caps, l: usize, r: usize, present: &[u8; TIERS]| {
            for tick in &free[l..r] {
                for z in 1..TIERS {
                    caps[z] = caps[z].min(tick[z] as u8 + present[z]);
                }
            }
        };
        s.born[..n].sort_unstable_by_key(|&i| terms[i].0);
        s.retire[..n].sort_unstable_by_key(|&i| std::cmp::Reverse(terms[i].1));
        let mut center = [255; TIERS];
        count(&mut center, a, b, &held);
        let mut suffix = center;
        let mut active = held;
        let mut hi = a;
        for &i in s.born[..n].iter().rev() {
            let (lo, _, z) = terms[i];
            count(&mut suffix, lo, hi, &active);
            s.starts[i] = suffix;
            active[z] -= 1;
            hi = lo;
        }
        let mut prefix = center;
        let mut active = held;
        let mut lo = b;
        for &j in s.retire[..n].iter().rev() {
            let (_, hi, z) = terms[j];
            count(&mut prefix, lo, hi, &active);
            s.ends[j] = prefix;
            active[z] -= 1;
            lo = hi;
        }
        Some(s)
    }
    fn generate(&self) -> Vec<Link> {
        struct Dfs<'a> {
            s: &'a Sweep,
            avail: Vec<usize>,
            left: Caps,
            choice: Link,
            out: Vec<Link>,
        }
        impl Dfs<'_> {
            fn visit(&mut self, pos: usize) {
                if pos == self.s.n {
                    self.out.push(self.choice);
                    return;
                }
                // Simpler suffix lower bound where only central capacity matters.
                let mut need = self.s.n - pos;
                let mut min_add = 0;
                for &z in &self.avail {
                    let k = need.min(self.left[z] as usize);
                    min_add += (z * k) as i32;
                    need -= k;
                    if need == 0 {
                        break;
                    }
                }
                if self.choice.cost + min_add > 0 {
                    return;
                }
                let i = self.s.born[pos];
                let cap = &self.s.starts[self.s.born[self.s.n - 1]];
                for ix in 0..self.avail.len() {
                    let z = self.avail[ix];
                    if self.choice.cost + z as i32 > 0 {
                        break;
                    }
                    if cap[z] - self.left[z] >= self.s.starts[i][z] {
                        continue;
                    }
                    self.choice.source[i] = z as u8;
                    self.choice.cost += z as i32;
                    self.left[z] -= 1;
                    self.visit(pos + 1);
                    self.left[z] += 1;
                    self.choice.cost -= z as i32;
                }
            }
        }
        let left = self.starts[self.born[self.n - 1]];
        let avail = (1..TIERS)
            .filter(|&z| left[z] > 0 && z as i32 <= self.budget)
            .collect();
        let mut dfs = Dfs {
            s: self,
            avail,
            left,
            choice: Link {
                cost: -self.budget,
                ..OLD
            },
            out: Vec::new(),
        };
        dfs.visit(0);
        dfs.out
    }
    fn accepts(&self, h: &Perm, c: &Link) -> bool {
        let mut used = [0; TIERS];
        for &j in &self.retire[..self.n] {
            let z = c.source[h[j]] as usize;
            used[z] += 1;
            if used[z] > self.ends[j][z] {
                return false;
            }
        }
        true
    }
    fn links(&self, table: &Table, shuffle: Option<u32>) -> Vec<Link> {
        let mut plans = self.generate();
        if let Some(draw) = shuffle {
            Mt::native(draw).shuffle(&mut plans);
            plans.sort_by_key(|c| c.cost);
        } else {
            plans.sort_by_key(|c| (c.cost, c.source != self.old));
        }
        table
            .list
            .iter()
            .map(|h| {
                plans
                    .iter()
                    .find(|c| self.accepts(h, c))
                    .copied()
                    .unwrap_or(FORBIDDEN)
            })
            .collect()
    }
}
pub fn solve(
    t: &Trace<'_>,
    inputs: &[Port],
    table: &Table,
    shuffle: Option<u32>,
) -> Option<Vec<Link>> {
    let terms = inputs
        .iter()
        .map(|p| {
            let (a, b, _) = t.life[p.src];
            (a, b, t.p.tiers[p.src])
        })
        .collect::<Vec<_>>();
    Sweep::build(&t.free, &terms).map(|s| s.links(table, shuffle))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_against_time_tick_enumeration() {
        let mut rng = Mt::native(649107);
        for _ in 0..28 {
            let n = 2 + rng.below(3);
            let terms = (0..n)
                .map(|i| (i + 1, 13 - ((i * 3) % 7), 1 + rng.below(4)))
                .collect::<Vec<_>>();
            let mut free = [[0i8; TIERS]; 14];
            for v in &mut free {
                for f in &mut v[1..=4] {
                    *f = rng.below(3) as i8;
                }
            }
            let t = Table::from(n);
            let sweep = Sweep::build(&free, &terms).unwrap();
            let links = sweep.links(t, Some(rng.seed32()));
            for (h, link) in t.list.iter().zip(&links) {
                let mut best = INF;
                for mut id in 0..4usize.pow(n as u32) {
                    let mut scratch = free;
                    let mut delta = 0;
                    for j in 0..n {
                        let z = 1 + id % 4;
                        id /= 4;
                        let (a, b, old) = terms[j];
                        delta += z as i32 - old as i32;
                        for tick in &mut scratch[a..b] {
                            tick[old] += 1
                        }
                        for tick in &mut scratch[terms[h[j]].0..b] {
                            tick[z] -= 1
                        }
                    }
                    if delta <= 0 && scratch.iter().all(|v| v.iter().all(|&x| x >= 0)) {
                        best = best.min(delta)
                    }
                }
                assert_eq!(link.cost, best, "{terms:?} {h:?}");
            }
        }
        assert!(Sweep::build(&[[0; TIERS]; 5], &[(0, 1, 1), (2, 3, 2)]).is_none());
    }
}
