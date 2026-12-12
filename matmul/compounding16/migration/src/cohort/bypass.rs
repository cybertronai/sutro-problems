//! A value that stays live through the whole edit can sometimes move to
//! a cheaper tier if every blocking cut is inside the rewritten frame.
//! Index candidates by the first full cut. Lifetime checks outside each
//! frame need only the other endpoint of the blocked interval.
use super::Frame;
use crate::trace::{Trace, N};
use sutro_copy_search::Mt;

#[derive(Clone, Copy)]
struct Lease {
    value: usize,
    tier: usize,
    last: usize,
    saving: i32,
}

pub(super) struct Index {
    starts: Vec<Vec<Lease>>,
}
impl Index {
    pub fn new(t: &Trace<'_>, limit: usize) -> Self {
        if limit == 0 {
            return Self { starts: vec![] };
        }
        let mut starts = vec![Vec::<Lease>::new(); t.free.len()];
        for (v, &(a, b, w)) in t.life.iter().enumerate().skip(N) {
            if b <= a + 2 {
                continue;
            }
            let old = t.p.tiers[v];
            for z in 1..old {
                if t.free[a][z] == 0 || t.free[b - 1][z] == 0 {
                    continue;
                }
                let interior = &t.free[a + 1..b - 1];
                let Some(i) = interior.iter().position(|f| f[z] == 0) else {
                    continue;
                };
                let first = a + 1 + i;
                let last = a + 1 + interior.iter().rposition(|f| f[z] == 0).unwrap();
                if last - first > 136 {
                    continue;
                }
                starts[first].push(Lease {
                    value: v,
                    tier: z,
                    last,
                    saving: (w * (old - z)) as i32,
                });
            }
        }
        Self { starts }
    }
    pub fn expand(&self, t: &Trace<'_>, f: &mut Frame, limit: usize, rng: &mut Mt) -> usize {
        if limit == 0 || f.gaps.is_empty() || f.removed.len() != f.hi - f.lo {
            return 0;
        }
        let mut offers = vec![];
        for item in self.starts[f.lo + 1..f.hi].iter().flatten() {
            let v = item.value;
            let (start, end, _) = t.life[v];
            if item.last >= f.hi
                || start > f.lo
                || end <= f.hi
                || f.channels.iter().any(|c| c.input == v)
            {
                continue;
            }
            offers.push((-item.saving, rng.seed32(), item));
        }
        offers.sort_unstable_by_key(|x| (x.0, x.1));
        let n = offers.len().min(limit);
        for (_, _, item) in offers.into_iter().take(n) {
            let mut gap = f.gaps[0].clone();
            let old = t.p.tiers[item.value];
            for room in [&mut gap.room, &mut gap.after] {
                room[old] += 1;
                room[item.tier] -= 1;
                debug_assert!(room[item.tier] >= 0);
            }
            gap.delta -= item.saving;
            gap.bypass = Some((item.value, item.tier));
            f.gaps.push(gap);
        }
        n
    }
}
