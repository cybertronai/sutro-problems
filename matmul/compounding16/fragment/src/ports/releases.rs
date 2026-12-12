//! Candidate cuts from the first cheaper destination which stays
//! vacant until an arithmetic value's next read. An endpoint can be
//! between a multiplication and a later addition, or even between two
//! copies with no product separating them.
use super::{solve_one, Counts, Hit, Index, Options};
use crate::{Trace, N};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Site {
    pub value: usize,
    pub cut: usize,
    pub tier: usize,
}
impl Index {
    /// Enumerate distinct clearance times, retaining the cheapest tier
    /// for each time. The span is in product ranks, not instructions.
    pub fn releases(&self, t: &Trace<'_>, max_gap: usize) -> Vec<Site> {
        let mut keys = BTreeMap::new();
        for v in N..t.live.len() {
            let (birth, end, _) = t.live[v];
            if t.tags[v] >> 31 != 0 || end <= birth + 1 {
                continue;
            }
            let rank = t.mul.partition_point(|p| p.at < birth);
            for z in 1..t.p.tiers[v] {
                if t.free[end - 1][z] <= 0 {
                    continue;
                }
                let (mut lo, mut hi) = (birth, end - 1);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if self.0.min(mid, end, z) > 0 {
                        hi = mid
                    } else {
                        lo = mid + 1
                    }
                }
                if t.mul.partition_point(|p| p.at < lo) - rank <= max_gap {
                    keys.entry((v, lo)).or_insert(z);
                }
            }
        }
        keys.into_iter()
            .map(|((value, cut), tier)| Site { value, cut, tier })
            .collect()
    }
    pub fn try_site(
        &self,
        t: &Trace<'_>,
        s: Site,
        c: Options,
        counts: &mut Counts,
    ) -> Result<Option<Hit>, String> {
        if s.value < N || s.value >= t.live.len() || s.cut == 0 || s.cut > t.p.ops.len() {
            return Ok(None);
        }
        let birth = s.value - N + 1;
        let end = t.live[s.value].1;
        if s.cut < birth || s.cut >= end {
            return Ok(None);
        }
        let left = t.mul.partition_point(|p| p.at < birth);
        let right = t.mul.partition_point(|p| p.at < s.cut);
        let rank = left.saturating_sub(c.width);
        let second = right.saturating_sub(c.right.max(1));
        let before = |i: usize, narrow: bool| {
            if narrow {
                t.mul.get(i).map_or(0, |p| p.at)
            } else if i > 0 {
                t.mul[i - 1].at + 1
            } else {
                0
            }
        };
        let after = |i: usize| t.mul.get(i).map_or(t.p.ops.len(), |p| p.at);
        let a = before(rank, c.mask & 4 != 0);
        let b = if c.mask & 1 != 0 {
            after(left).min(s.cut)
        } else {
            birth
        };
        let d = if c.mask & 2 != 0 {
            after(right).min(end - 1)
        } else {
            s.cut
        };
        let shoulder = before(second, c.mask & 8 != 0);
        let window = if b >= shoulder || c.mask & 16 != 0 && right - rank <= 32 {
            t.slice_with(a, d, c.cfg.mode)
        } else {
            t.separated(a, b, shoulder, d, c.cfg.mode)
        };
        let Some(mut f) = window else { return Ok(None) };
        let Some(g) = f.groups.iter().position(|g| g.end == s.value) else {
            return Ok(None);
        };
        if self.attach(t, &mut f, c.alternatives).is_none() {
            return Ok(None);
        }
        f.destinations.as_mut().unwrap().target = Some(g);
        let mut ans = solve_one(t, self, f, rank, c, counts)?;
        if let Some(h) = &mut ans {
            h.details["release"] = serde_json::json!([s.value, s.cut, s.tier]);
        }
        Ok(ans)
    }
}

pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    max_gap: usize,
    skip: usize,
    limit: usize,
    at: Option<usize>,
    jobs: usize,
) -> Result<(Vec<Hit>, Counts, usize), String> {
    let idx = Index::new(t);
    let list = idx
        .releases(t, max_gap)
        .into_iter()
        .filter(|s| at.is_none_or(|v| s.value == v))
        .skip(skip)
        .take(limit)
        .collect::<Vec<_>>();
    let n = list.len();
    let (hits, counts) = super::scan(jobs, |offset, own, out| {
        for &s in list.iter().skip(offset).step_by(jobs.max(1)) {
            if let Some(h) = idx.try_site(t, s, c, own)? {
                out.push(h)
            }
        }
        Ok(())
    })?;
    Ok((hits, counts, n))
}
