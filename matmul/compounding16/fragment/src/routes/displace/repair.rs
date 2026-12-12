//! Cover outstanding capacity violations with one to three disjoint
//! mutable product windows. Prices of all other instructions stay fixed.
//! Bound the combined bill by each arm's relaxation, then replace each
//! estimate by the actual local optimum found as the arms are solved.
use super::{Counts, Proposal};
use crate::{
    reserve, routes::unlock::Options, solve, transfer::Hit, Config, Fragment, Patch, Trace, N,
};
use serde_json::json;
use sutro16::Program;
mod adaptive;

type Span = (usize, usize);
pub(crate) trait Schedule {
    fn rank(&self, cut: usize) -> usize;
    fn position(&self, rank: usize) -> usize;
    fn end(&self) -> usize;
    fn slice(&mut self, lo: usize, hi: usize, c: Options) -> Option<Fragment>;
    fn extract(&mut self, start: usize, c: Options) -> Option<Fragment>;
}
struct Priced<'a, 'p> {
    p: &'a Proposal,
    t: &'a Trace<'p>,
    tmp: &'a Program,
}
impl Schedule for Priced<'_, '_> {
    fn rank(&self, cut: usize) -> usize {
        self.t.mul.partition_point(|p| p.at < cut)
    }
    fn extract(&mut self, q: usize, c: Options) -> Option<Fragment> {
        let f = self.t.extract_with(q, q + c.width, c.cfg.mode)?;
        self.slice(f.lo, f.hi, c)
    }
    fn position(&self, rank: usize) -> usize {
        self.t.mul[rank].at
    }
    fn end(&self) -> usize {
        self.tmp.ops.len()
    }
    fn slice(&mut self, lo: usize, hi: usize, c: Options) -> Option<Fragment> {
        let t = self.t;
        let mut free = t.free[lo];
        for &(id, z) in &self.p.changes {
            let (s, e, _) = t.live[id];
            if s <= lo && lo < e {
                free[t.p.tiers[id]] += 1;
                free[z] -= 1;
            }
        }
        if free.iter().any(|&v| v < 0) {
            return None;
        }
        t.slice_core::<false>(lo, hi, c.cfg.mode, 0, 0, Some((self.tmp, free)))
    }
}
impl Proposal {
    fn areas(&self, schedule: &impl Schedule, width: usize) -> Option<Vec<Span>> {
        let at = |q| schedule.rank(q);
        let mut spans: Vec<Span> = vec![];
        for &(a, b, _) in &self.bad {
            if at(b) - at(a - 1) > width {
                return None;
            }
            if let Some((l, r)) = spans.last_mut() {
                if at(b) - at(*l - 1) <= width {
                    *r = (*r).max(b);
                    continue;
                }
                if a <= *r {
                    return None;
                }
            }
            if spans.len() == 3 {
                return None;
            }
            spans.push((a, b));
        }
        Some(spans)
    }

    fn windows(
        &self,
        t: &Trace<'_>,
        schedule: &mut impl Schedule,
        span: Span,
        c: Options,
    ) -> Vec<Fragment> {
        let (a, b) = span;
        let rank = |v| schedule.rank(v);
        let lo = rank(b).saturating_sub(c.width);
        let hi = rank(a - 1).min(t.mul.len() - c.width);
        let mut starts = (lo..=hi).collect::<Vec<_>>();
        starts.sort_unstable_by_key(|&q| {
            let x = (self.key ^ q as u64).wrapping_mul(0x94d049bb133111eb);
            ((q * 2).abs_diff(lo + hi) > 1, x)
        });
        let mut windows = vec![];
        for q in starts {
            let Some(f) = schedule.extract(q, c) else {
                continue;
            };
            if f.lo >= a
                || f.hi < b
                || self.bad.iter().any(|&(first, stop, _)| {
                    (first..stop).contains(&f.lo) || (first..stop).contains(&f.hi)
                })
            {
                continue;
            }
            windows.push(f);
            if windows.len() >= c.steps {
                break;
            }
        }
        windows
    }
    fn compose(&self, t: &Trace<'_>, mut edits: Vec<Patch>, limited: usize) -> Hit {
        edits.sort_unstable_by_key(|e| e.lo);
        let mut lo = edits[0].lo;
        let mut hi = edits.last().unwrap().hi;
        let gain = edits.iter().map(|e| e.gain).sum::<i32>() + self.gain;
        let windows = edits
            .iter()
            .map(|e| (e.lo, e.hi, e.gain))
            .collect::<Vec<_>>();
        edits[0].gain += self.gain;
        for &(id, z) in &self.changes {
            let (s, e, _) = t.live[id];
            lo = lo.min(s.saturating_sub(1));
            hi = hi.max(e);
            if id < N + edits[0].lo {
                edits[0].incoming.push((id, z));
            } else if !edits.iter().any(|p| (N + p.lo..N + p.hi).contains(&id)) {
                edits.push(Patch::replace(id, t.p.ops[id - N], z));
            }
        }
        edits.sort_unstable_by_key(|e| e.lo);
        let prices = self
            .changes
            .iter()
            .map(|&(i, z)| (i, t.p.tiers[i], z))
            .collect::<Vec<_>>();
        let details = json!({"windows":windows,"bad":self.bad,"prices":prices,"depth":self.depth,
                           "old_gain":self.gain,"gain":gain,"limited":limited,"since":lo,"until":hi});
        Hit {
            lo,
            hi,
            edits,
            rank: self.key,
            details,
            gain,
        }
    }
    fn attempt(
        &self,
        t: &Trace<'_>,
        windows: &[&Fragment],
        c: Options,
        n: &mut Counts,
    ) -> Result<Option<Hit>, String> {
        if windows.windows(2).any(|p| p[0].hi > p[1].lo) {
            return Ok(None);
        }
        let mut order = windows
            .iter()
            .map(|&f| (f.bill - reserve::occupied(f, c.cfg), f))
            .collect::<Vec<_>>();
        order.sort_unstable_by_key(|v| v.0);
        let mut budget = self.gain + c.cfg.extra + order.iter().map(|v| v.0).sum::<i32>();
        if budget < 0 {
            return Ok(None);
        }
        let mut edits = vec![];
        let mut limited = 0;
        for (estimate, f) in order {
            budget -= estimate;
            n.solves += 1;
            let (hit, s) = solve(
                f,
                Config {
                    extra: budget,
                    ..c.cfg
                },
            )?;
            n.work.add(s);
            limited += s.limited;
            let Some(p) = hit else { return Ok(None) };
            budget += p.gain;
            edits.push(p)
        }
        n.hits[edits.len() - 1] += 1;
        Ok(Some(self.compose(t, edits, limited)))
    }
    pub(super) fn repair(
        &self,
        t: &Trace<'_>,
        tmp: &mut Program,
        c: Options,
        n: &mut Counts,
    ) -> Result<Option<Hit>, String> {
        for &(id, z) in &self.changes {
            tmp.tiers[id] = z
        }
        let result = self.run(t, &mut Priced { p: self, t, tmp }, c, n);
        for &(id, _) in &self.changes {
            tmp.tiers[id] = t.p.tiers[id]
        }
        result
    }
    pub(super) fn run(
        &self,
        t: &Trace<'_>,
        schedule: &mut impl Schedule,
        c: Options,
        n: &mut Counts,
    ) -> Result<Option<Hit>, String> {
        if c.mask & super::ADAPTIVE != 0 {
            return self.adaptive(t, schedule, c, n);
        }
        let Some(spans) = self.areas(schedule, c.width) else {
            return Ok(None);
        };
        n.tested += 1;
        let options = spans
            .into_iter()
            .map(|span| self.windows(t, schedule, span, c))
            .collect::<Vec<_>>();
        if options.iter().any(Vec::is_empty) {
            return Ok(None);
        }
        let count = options.iter().map(Vec::len).product();
        for mut i in 0..count {
            let set = options
                .iter()
                .map(|arm| {
                    let a = i % arm.len();
                    i /= arm.len();
                    &arm[a]
                })
                .collect::<Vec<_>>();
            if let Some(h) = self.attempt(t, &set, c, n)? {
                return Ok(Some(h));
            }
        }
        Ok(None)
    }
}
