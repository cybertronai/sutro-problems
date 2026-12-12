//! A local opportunity is a pair of nearby products carrying different
//! lines whose other two indices agree in exactly one coordinate.
//! Switching exactly one end creates a shared operand or reduction.
//! Project those XOR equations onto the free parity dependencies.
//! A greedy consistent prefix lets many independent dependencies move
//! at once without asking the local solver to establish equivalence.
use super::{search::mix, Bits, Options, Switch};
use crate::{Trace, N};
use std::cmp::Reverse;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub(super) struct Link {
    pub(super) bits: [usize; 2],
    pub rank: [usize; 2],
    pub kind: usize,
    pub weight: usize,
}
impl Link {
    pub fn crosses(&self, m: Bits) -> bool {
        m.get(self.bits[0]) != m.get(self.bits[1])
    }
    pub fn start(&self, width: usize, seed: u64, len: usize) -> usize {
        let [a, b] = self.rank;
        let lo = (b + 1).saturating_sub(width);
        let hi = a.min(len - width);
        lo + mix(seed ^ ((a as u64) << 32) ^ b as u64) as usize % (hi - lo + 1)
    }
}
pub(super) fn mask(s: &[Switch]) -> Bits {
    s.iter()
        .filter(|s| s.first)
        .fold(Bits::default(), |m, s| m.xor(s.bits))
}
#[derive(Default)]
pub(super) struct Targets(pub Vec<Link>);
impl Targets {
    pub fn new(t: &Trace<'_>, id: usize, c: Options) -> Self {
        if c.mask & super::PROJECTION == 0 {
            return Self::default();
        }
        let (axis, x, y) = (id / 256, id / 16 % 16, id % 16);
        let location = |i: usize| {
            let tag = t.tags[t.mul[i].at + N];
            let (r, col, k) = (
                (tag >> 20) as usize,
                (tag >> 16) as usize & 15,
                tag.trailing_zeros() as usize,
            );
            match axis {
                0 => (r, k * 16 + col),
                1 => (col, k * 16 + r),
                _ => (k, r * 16 + col),
            }
        };
        let tier = |i: usize, kind: usize| {
            let at = t.mul[i].at;
            let op = t.p.ops[at];
            if kind == 2 {
                t.p.tiers[at + N]
            } else {
                let v = if t.tags[op.a] as usize >> 8 & 1 == kind {
                    op.a
                } else {
                    op.b
                };
                t.p.tiers[v]
            }
        };
        let mut links = vec![];
        for i in 0..t.mul.len() {
            let (a, b) = location(i);
            if a != x {
                continue;
            }
            let start = (i + 1).saturating_sub(c.width);
            for j in start..(i + c.width).min(t.mul.len()) {
                let (d, e) = location(j);
                if d != y {
                    continue;
                }
                let kind = if b / 16 == e / 16 {
                    usize::from(axis == 1)
                } else if b % 16 == e % 16 {
                    if axis == 2 {
                        1
                    } else {
                        2
                    }
                } else {
                    continue;
                };
                let joint = tier(i, kind) + tier(j, kind);
                let weight = (joint + 1).min(16) * (c.width - i.abs_diff(j) + 2);
                links.push(Link {
                    bits: [b, e],
                    rank: [i.min(j), i.max(j)],
                    kind,
                    weight,
                });
            }
        }
        Self(links)
    }
    pub fn score(&self, m: Bits) -> usize {
        self.0
            .iter()
            .filter(|v| v.crosses(m))
            .map(|v| v.weight)
            .sum()
    }
}

#[derive(Clone, Copy, Debug)]
struct Equation {
    bits: Bits,
    rhs: bool,
}
#[derive(Default)]
struct System(Vec<Option<Equation>>);
impl System {
    fn insert(&mut self, mut q: Equation) -> bool {
        while let Some(i) = q.bits.first() {
            if let Some(Some(s)) = self.0.get(i) {
                q.bits = q.bits.xor(s.bits);
                q.rhs ^= s.rhs;
            } else {
                self.0.resize(self.0.len().max(i + 1), None);
                self.0[i] = Some(q);
                return true;
            }
        }
        !q.rhs
    }
    fn solve(&self) -> Bits {
        let mut out = Bits::default();
        for (i, pivot) in self.0.iter().enumerate().rev() {
            if let Some(q) = pivot {
                if (q.bits.common(out).weight() & 1 == 1) != q.rhs {
                    out.set(i)
                }
            }
        }
        out
    }
}
#[derive(Default)]
pub(super) struct Free {
    // At most 256 distinct independent masks affect product labels.
    vectors: Vec<(Bits, Vec<Switch>)>,
    pivots: Vec<Option<Bits>>,
}
impl Free {
    pub fn add(&mut self, switches: Vec<Switch>) {
        let original = mask(&switches);
        let mut bits = original;
        while let Some(i) = bits.first() {
            if let Some(Some(q)) = self.pivots.get(i) {
                bits = bits.xor(*q)
            } else {
                self.pivots.resize(self.pivots.len().max(i + 1), None);
                self.pivots[i] = Some(bits);
                self.vectors.push((original, switches));
                return;
            }
        }
    }
    pub fn combinations(&self, targets: &Targets, c: Options, base: &[Switch]) -> Vec<Vec<Switch>> {
        if targets.0.is_empty() || self.vectors.is_empty() {
            return vec![];
        }
        let initial = mask(base);
        let mut rows = vec![];
        for link in &targets.0 {
            let mut bits = Bits::default();
            for (i, (v, _)) in self.vectors.iter().enumerate() {
                if link.crosses(*v) {
                    bits.set(i)
                }
            }
            if bits != Bits::default() {
                let [a, b] = link.rank;
                let key = mix(c.cfg.seed ^ ((a as u64) << 32) ^ b as u64);
                rows.push((
                    link.weight,
                    key,
                    Equation {
                        bits,
                        rhs: !link.crosses(initial),
                    },
                ));
            }
        }
        let mut generated = vec![];
        let mut seen = std::collections::BTreeSet::new();
        for trial in 0..c.steps.min(8) {
            rows.sort_unstable_by_key(|&(w, key, _)| {
                let r = mix(key ^ trial as u64);
                let value = if trial == 0 {
                    w * 256
                } else {
                    w * (4 + (r as usize & 255))
                };
                (Reverse(value), r)
            });
            let mut system = System::default();
            for &(_, _, row) in &rows {
                system.insert(row);
            }
            let solution = system.solve();
            if solution.weight() == 0 || !seen.insert(solution) {
                continue;
            }
            let mut toggles = BTreeMap::new();
            let mut flip = |s: Switch| {
                if toggles.remove(&s.key()).is_none() {
                    toggles.insert(s.key(), s);
                }
            };
            for &s in base {
                flip(s)
            }
            for (j, (_, switches)) in self.vectors.iter().enumerate() {
                if solution.get(j) {
                    for &s in switches {
                        flip(s)
                    }
                }
            }
            generated.push(toggles.into_values().collect());
        }
        generated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parity, Config};
    use sutro16::Program;

    #[test]
    fn projection_keeps_the_lexicographically_best_constraints() {
        let vars = |v: u64| {
            let mut out = Bits::default();
            for j in 0..8 {
                if (v >> j) & 1 != 0 {
                    out.set(j)
                }
            }
            out
        };
        for seed in 1..=64 {
            let mut rows = vec![];
            let mut s = System::default();
            for i in 0..19 {
                let v = mix(seed * 37 + i);
                let q = Equation {
                    bits: vars(v),
                    rhs: (v >> 8) & 1 == 1,
                };
                s.insert(q);
                rows.push(q);
            }
            let score = |r: Bits| {
                rows.iter().fold(0u32, |cost, q| {
                    let satisfied = (q.bits.common(r).weight() & 1 == 1) == q.rhs;
                    (cost << 1) + u32::from(satisfied)
                })
            };
            assert_eq!(
                score(s.solve()),
                (0..256).map(|v| score(vars(v))).max().unwrap()
            );
        }
    }

    #[test]
    fn crossing_predictions_match_renamed_product_tags() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let c = parity::Options {
            mask: parity::PROJECT | 2815,
            width: 9,
            cap: 6,
            steps: 3,
            length: 128,
            bases: 2,
            cfg: Config {
                seed: 1487001,
                extra: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let labels = parity::switches::Labels::new(&t, c.mask);
        let mut categories = [0; 3];
        let value = |s: &Trace<'_>, rank: usize, kind: usize| {
            let x = s.tags[s.mul[rank].at + N];
            let k = x.trailing_zeros();
            let dot = x >> 16;
            match kind {
                0 => (dot >> 4) * 16 + k,
                1 => k * 16 + (dot & 15),
                _ => dot,
            }
        };
        for id in [
            1,
            18,
            35,
            86,
            103,
            171,
            173,
            205,
            256 + 1,
            256 + 18,
            256 + 171,
            512 + 1,
            512 + 35,
            512 + 103,
            512 + 137,
            512 + 171,
            512 + 205,
            512 + 239,
        ] {
            let links = Targets::new(&t, id, c);
            let mut counts = parity::Counts::default();
            let proposals =
                parity::search::collect(&t, id, c, labels.choices(&t, c, id), &[], &mut counts);
            for plan in proposals {
                let bits = mask(&plan.switches);
                let mut q = p.clone();
                for &s in &plan.switches {
                    s.change(&mut q)
                }
                let u = Trace::build(&q, false).unwrap();
                for link in &links.0 {
                    let [a, b] = link.rank;
                    let kind = link.kind;
                    assert_ne!(value(&t, a, kind), value(&t, b, kind));
                    assert_eq!(link.crosses(bits), value(&u, a, kind) == value(&u, b, kind));
                    if link.crosses(bits) {
                        categories[kind] += 1
                    }
                }
            }
        }
        assert!(categories.iter().all(|&n| n > 0), "{categories:?}");
    }
}
