//! Plan the boundary between two copies jointly with the local schedule.
//! Within this window all consumers before the relay use its input. All
//! later consumers use its output. External uses remain fixed. A subset
//! and its active tiers are sufficient to price every continuation.
use super::{pin::Order, Motion, Settings, Trace, N};
use crate::trace::RAW;
use sutro16::{Code, Op, Program};
use sutro_copy_search::Mt;

#[derive(Clone, Copy, Debug)]
pub(super) struct Route {
    pub at: usize,
    pub src: usize,
    pub delta: i32,
    pub changes: u32,
}
impl Route {
    pub fn dst(self) -> usize {
        N + self.at
    }
    pub fn either(self, v: usize) -> bool {
        v == self.src || v == self.dst()
    }
    pub fn count(self, v: usize, n: usize) -> usize {
        let d = if v == self.src {
            -self.delta
        } else if v == self.dst() {
            self.delta
        } else {
            0
        };
        (n as i32 + d) as usize
    }
    pub fn price(self, t: &Trace<'_>) -> i32 {
        self.delta * (t.p.tiers[self.dst()] as i32 - t.p.tiers[self.src] as i32)
    }
    pub fn finish(&mut self, p: &Program, o: Order, stage: bool) {
        let mut next = self.src;
        for &j in &o.seq[..o.n + usize::from(stage)] {
            let at = j as usize + o.lo;
            if at == self.at {
                next = self.dst();
                continue;
            }
            if j as usize == o.n {
                continue;
            }
            let op = p.ops[at];
            if [op.a, op.b]
                .into_iter()
                .any(|v| self.either(v) && v != next)
            {
                self.changes |= 1 << j;
                self.delta += if next == self.src { -1 } else { 1 };
            }
        }
    }
    pub fn edit(self, local: usize, op: &mut Op) {
        if self.changes & (1 << local) == 0 {
            return;
        }
        for v in [&mut op.a, &mut op.b] {
            if *v == self.src {
                *v = self.dst();
            } else if *v == self.dst() {
                *v = self.src;
            }
        }
    }
}
pub(super) fn candidates(
    t: &Trace<'_>,
    s: &Settings,
    products: &[usize],
    sites: &[usize],
    target: i32,
    rng: &mut Mt,
) -> Vec<Motion> {
    if s.pin == 0 || s.flex == 0 {
        return vec![];
    }
    let mut list = vec![];
    for (at, op) in t.p.ops.iter().enumerate() {
        if op.code != Code::Copy || t.tags[op.a] & RAW == 0 {
            continue;
        }
        let rank = (1 + products.partition_point(|&i| i < at)).min(products.len());
        let near = sites.iter().map(|&x| x.abs_diff(rank)).min().unwrap_or(0);
        let route = Route {
            at,
            src: op.a,
            delta: 0,
            changes: 0,
        };
        let fixed = s.mode == 9;
        let width = usize::from(fixed);
        let span = if fixed { s.span.min(31) as i32 } else { 0 };
        for by in -span..=span {
            if fixed
                && (by == 0
                    || target != 0 && (by.signum() != target.signum() || s.exact && by != target))
            {
                continue;
            }
            if at as i32 + by < 0 || (at as i32 + by) as usize >= t.p.ops.len() {
                continue;
            }
            let motion = Motion {
                rank,
                at,
                width,
                by,
                pinned: None,
                feed: None,
                tail: None,
                rotate: None,
                stage: false,
                excise: None,
                route: Some(route),
            };
            let Some((lo, hi)) = motion.region(t.p, s.margin) else {
                continue;
            };
            if !(lo..hi).any(|i| {
                i != at && {
                    let other = t.p.ops[i];
                    route.either(other.a) || route.either(other.b)
                }
            }) {
                continue;
            }
            let key = (
                near,
                if target == 0 {
                    0
                } else {
                    (by - target).unsigned_abs()
                },
                rng.seed32(),
            );
            list.push((key, motion));
        }
    }
    list.sort_unstable_by_key(|x| x.0);
    list.into_iter().take(s.count).map(|x| x.1).collect()
}
