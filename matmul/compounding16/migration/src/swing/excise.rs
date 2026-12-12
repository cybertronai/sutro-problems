//! Merge a capture with its previous version. The copy may have been
//! necessary in the old order. Releasing another value early, or moving
//! its consumers forward, can make the merged lifetime affordable.
use super::{Motion, Settings, Trace, N};
use sutro16::{Code, Op, Program};
use sutro_copy_search::Mt;

#[derive(Clone, Copy, Debug)]
pub(super) struct Excise {
    pub at: usize,
    pub last: usize,
    pub src: usize,
    pub users: usize,
}
impl Excise {
    pub fn promoted(self) -> bool {
        self.src >= self.at + N
    }
    pub fn edit(self, p: &Program, i: usize, op: &mut Op) {
        if self.promoted() {
            if i == self.at {
                // Relocate this definition into the old copy's slot.
                // The dummy copy is pruned after scheduling.
                *op = Op {
                    code: Code::Copy,
                    a: 0,
                    b: 0,
                };
                return;
            }
            if N + i == self.src {
                *op = p.ops[self.at];
            }
        }
        for v in [&mut op.a, &mut op.b] {
            if *v == self.at + N {
                *v = self.src
            }
        }
    }
    pub fn count(self, v: usize, reads: usize) -> usize {
        if v == self.src {
            reads - 1 + self.users
        } else {
            reads
        }
    }
    pub fn price(self, t: &Trace<'_>) -> i32 {
        let z = t.p.tiers[self.src] as i32;
        (z - t.p.tiers[N + self.at] as i32) * self.users as i32 - z
    }
}
pub(super) fn candidates(
    t: &Trace<'_>,
    s: &Settings,
    products: &[usize],
    sites: &[usize],
    rng: &mut Mt,
) -> Vec<Motion> {
    if s.pin == 0 || s.flex == 0 {
        return vec![];
    }
    let mut list = vec![];
    let mut add = |removed: usize, src: usize| {
        if removed < N {
            return;
        }
        let at = removed - N;
        let (_, last, users) = t.life[removed];
        if last > t.p.ops.len() || last - at > 32 {
            return;
        }
        let d = Excise {
            at,
            last,
            src,
            users,
        };
        let rank = (1 + products.partition_point(|&i| i < at)).min(products.len());
        let near = sites.iter().map(|&x| x.abs_diff(rank)).min().unwrap_or(0);
        let price = d.price(t);
        let alpha = if price <= 0 { 0 } else { 1 + price.min(4) };
        let key = (near, alpha, rng.seed32());
        let m = Motion {
            rank,
            at,
            width: 0,
            by: 0,
            pinned: None,
            feed: None,
            route: None,
            tail: None,
            rotate: None,
            stage: false,
            excise: Some(d),
        };
        list.push((key, m));
    };
    for (i, op) in t.p.ops.iter().enumerate() {
        if op.code != Code::Copy {
            continue;
        }
        // Keep the earlier tier, the later tier, or try both. Either
        // surviving operand can have users outside the local region.
        if s.mode != 6 {
            add(i + N, op.a);
        }
        if s.mode != 5 {
            add(op.a, i + N);
        }
    }
    list.sort_unstable_by_key(|x| x.0);
    list.into_iter().take(s.count).map(|x| x.1).collect()
}
