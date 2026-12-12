//! Price capacity conflicts in each contracted-label assignment. A
//! candidate uses each logical raw name once per matched group. Thus
//! the change in live slots is additive over its donor assignments.
use super::{Edge, Index, Port, Site, SIZE};
use crate::Z;

pub(super) const SCALE: i64 = 4;
#[derive(Clone, Copy, Debug, Default)]
struct Change {
    z: usize,
    old: usize,
    new: usize,
}
impl Change {
    fn charge(self, prices: &Prices) -> i64 {
        let Self { z, old, new } = self;
        if old == new {
            return 0;
        }
        prices.points[super::slot(prices.tiers, z)]
            .iter()
            .map(|&(i, w)| w * (i64::from(i < new) - i64::from(i < old)))
            .sum()
    }
    fn add(self, events: &mut Vec<(usize, usize, i32)>) {
        if self.old != self.new {
            events.push((self.z, self.old, 1));
            events.push((self.z, self.new, -1));
        }
    }
}

pub(super) fn previous(t: &Index<'_>) -> Vec<usize> {
    let mut prior = vec![0; t.lives.len()];
    for (i, o) in t.p.ops.iter().enumerate() {
        for v in [o.a, o.b] {
            if i + 1 < t.lives[v].1 {
                prior[v] = i + 1;
            }
        }
    }
    prior
}
/// `old` is the use in the donor, as it appears in the parent. Assigning
/// that donor here changes the old use time to `at` and its source to `v`.
fn intervals(t: &Index<'_>, prior: &[usize], old: Port, at: usize, v: usize) -> [Change; 2] {
    let x = old.src;
    let end = t.lives[x].1;
    let old_end = if old.at + 1 == end { prior[x] } else { end };
    let mut a = Change {
        z: t.p.tiers[x],
        old: end,
        new: old_end,
    };
    if x == v {
        a.new = a.new.max(at + 1);
        [a, Change::default()]
    } else {
        debug_assert!(old_end > 0);
        let b = t.lives[v].1;
        [
            a,
            Change {
                z: t.p.tiers[v],
                old: b,
                new: b.max(at + 1),
            },
        ]
    }
}

/// Change in the non-nominal part of the existing two-tier dual.
/// The alias losing a read need not be the same as the one gaining it.
pub(super) fn charge(
    t: &Index<'_>,
    prior: &[usize],
    src: Port,
    at: usize,
    v: usize,
    dual: &crate::pricing::Prices,
) -> i64 {
    let [a, b] = intervals(t, prior, src, at, v);
    let extra = |id: usize, d: Change, w: usize| {
        let (s, end, r) = t.lives[id];
        i64::from(dual.extra(d.z, s, d.new, w) - dual.extra(d.z, s, end, r))
    };
    let x = src.src;
    let r = t.lives[x].2;
    if x == v {
        extra(x, a, r)
    } else {
        extra(x, a, r - 1) + extra(v, b, t.lives[v].2 + 1)
    }
}

#[derive(Default)]
pub(super) struct Prices {
    pub tiers: [usize; 2],
    points: [Vec<(usize, i64)>; Z],
    pub budget: i64,
    pub count: usize,
}
impl Prices {
    pub fn new(tiers: [usize; 2]) -> Self {
        Self {
            tiers,
            ..Self::default()
        }
    }
    pub fn price(&self, t: &Index<'_>, prior: &[usize], src: Port, at: usize, v: usize) -> i64 {
        if self.count == 0 {
            return 0;
        }
        let [a, b] = intervals(t, prior, src, at, v);
        a.charge(self) + b.charge(self)
    }
    /// Raise the price of one overloaded cut in each constant-load range.
    /// Other cuts retain their previous prices. A lower bound computed
    /// with these prices is valid for this restricted assignment problem.
    pub fn raise(
        &mut self,
        t: &Index<'_>,
        prior: &[usize],
        sites: &[Site],
        map: &[usize; SIZE],
        edges: &[[Option<Edge>; SIZE]],
        iteration: usize,
    ) -> bool {
        let mut events = vec![];
        for (i, dst) in sites.iter().enumerate() {
            let j = map[i];
            let edge = edges[i][j].as_ref().unwrap();
            let from = &sites[j];
            for ((p, q), &v) in dst.ports.iter().zip(&from.ports).zip(&edge.inputs) {
                for d in intervals(t, prior, *q, p.at, v) {
                    Change {
                        z: super::slot(self.tiers, d.z),
                        ..d
                    }
                    .add(&mut events);
                }
            }
        }
        events.sort_unstable();
        let mut changed = false;
        let mut extra = 0;
        for pair in events.windows(2) {
            let (z, i, x) = pair[0];
            extra += x;
            let (w, j, _) = pair[1];
            if extra <= 0 || z != w || i == j {
                continue;
            }
            if let Some(at) = (i..j).find(|&at| i32::from(t.free[at][z]) < extra) {
                let step = match iteration {
                    0..=7 => SCALE,
                    8..=15 => 2,
                    _ => 1,
                };
                changed = true;
                self.budget += step * i64::from(t.free[at][z]);
                if let Some(point) = self.points[z].iter_mut().find(|p| p.0 == at) {
                    point.1 += step;
                } else {
                    self.points[z].push((at, step));
                    self.count += 1;
                }
            }
        }
        changed
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    #[test]
    fn changing_one_read_matches_physical_intervals() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let prior = previous(&t);
        let mut n = 0;
        for (at, o) in p.ops.iter().enumerate() {
            let x = o.a;
            if t.tags[x] >> 31 == 0 || t.lives[x].2 <= 1 {
                continue;
            }
            let end = t.lives[x].1;
            let [a, b] = intervals(&t, &prior, Port { at, src: x }, at + 7, x);
            assert_eq!(a.old, end);
            assert_eq!(a.new, end.max(at + 8));
            assert_eq!(b.old, b.new);
            if at + 1 != end || x < 512 {
                continue;
            }
            let ancestor = p.ops[x - 512].a;
            let [a, b] = intervals(&t, &prior, Port { at, src: x }, at, ancestor);
            let mut q = p.clone();
            q.ops[at].a = ancestor;
            let lives = q.lives();
            assert_eq!(a.new, lives[x].1);
            assert_eq!(b.new, lives[ancestor].1);
            n += 1;
            if n == 128 {
                break;
            }
        }
        assert!(n > 32);
    }
}
