//! Predict occupancy changes on original instruction cuts. Deleted
//! instructions can remove some of these cuts and a fresh copy creates
//! one extra cut. The view reconstructs those changes before the repairs.
use super::{Counts, Options, Plan, EARLY, MERGE, PREFIX, RELAY, SEGMENT, SUFFIX, TRANSFER};
use crate::{splice::RangeMin, Trace, N};
pub(super) type Event = (usize, usize, i16);
pub(super) fn change(events: &mut Vec<Event>, z: usize, start: usize, stop: usize, d: i16) {
    if start < stop {
        events.push((z, start, d));
        events.push((z, stop, -d));
    }
}
impl Plan {
    fn account(&mut self, t: &Trace<'_>, c: Options, events: &mut Vec<Event>) -> bool {
        let old = self.old;
        let v = self.v;
        let read = &t.reads[old][self.start..self.stop];
        let tier = |id: usize| t.p.tiers[id] as i32;
        let fresh = self.stage != 0;
        let z = if fresh { self.stage as i32 } else { tier(v) };
        self.gain = (tier(old) - z) * read.len() as i32 - if fresh { tier(v) } else { 0 };
        // Deleting an empty alias can also strand its producer.
        if old != v && read.len() == t.reads[old].len() {
            let mut u = old;
            loop {
                if u < N {
                    return false;
                }
                self.erased.push(u);
                u = t.p.ops[u - N].a;
                self.gain += tier(u);
                if u == v {
                    break;
                }
                if t.reads[u].len() > 1 {
                    break;
                }
            }
        }
        if self.gain + c.slack + c.cfg.extra < 0 {
            return false;
        }
        self.footprint(t, events, |_, _, _| {})
    }
    pub(super) fn footprint(
        &self,
        t: &Trace<'_>,
        events: &mut Vec<Event>,
        mut track: impl FnMut(usize, usize, bool),
    ) -> bool {
        let old = self.old;
        let v = self.v;
        let fresh = self.stage != 0;
        let read = &t.reads[old][self.start..self.stop];
        let touched = std::iter::once(old).chain((old != v).then_some(v)).chain(
            self.erased
                .iter()
                .map(|&id| t.p.ops[id - N].a)
                .filter(|&u| u != v),
        );
        events.clear();
        let stop = read.last().unwrap() + 1;
        if fresh {
            change(events, self.stage, self.at + 1, stop, 1)
        }
        for u in touched {
            let (s, e, _) = t.live[u];
            let z = t.p.tiers[u];
            if self.erased.contains(&u) {
                change(events, z, s, e, -1);
                continue;
            }
            let mut end = t.reads[u]
                .iter()
                .rev()
                .find(|&&j| !self.erased.contains(&(j + N)) && (u != old || !read.contains(&j)))
                .map_or(0, |v| v + 1);
            let release = fresh && u == v && end <= self.at;
            if u == v {
                end = end.max(if fresh { self.at + 1 } else { stop });
            }
            if end <= s {
                return false;
            }
            change(events, z, end, e, -1);
            change(events, z, e, end, 1);
            track(u, end, release);
        }
        true
    }
    fn pressure(
        &mut self,
        t: &Trace<'_>,
        idx: &RangeMin,
        c: Options,
        events: &mut [Event],
    ) -> bool {
        events.sort_unstable();
        let mut demand = 0i16;
        let mut from = 0;
        let mut cuts = 0;
        let mut first = usize::MAX;
        let mut last = 0;
        for &(z, stop, d) in events.iter() {
            if demand > 0 && from < stop && i16::from(idx.min(from, stop, z)) < demand {
                for at in from..stop {
                    if i16::from(t.free[at][z]) >= demand || self.erased.contains(&(at + N - 1)) {
                        continue;
                    }
                    if at == 0 || at >= t.p.ops.len() {
                        return false;
                    }
                    cuts += 1;
                    if cuts
                        > c.length
                            .saturating_mul(if c.mask & super::ADAPTIVE != 0 { 8 } else { 3 })
                    {
                        return false;
                    }
                    first = first.min(at);
                    last = last.max(at);
                }
            }
            demand += d;
            from = stop;
        }
        debug_assert_eq!(demand, 0);
        self.pressure = cuts;
        if cuts != 0 {
            // A single short repair has priority over separated repairs.
            let spread = t.mul.partition_point(|p| p.at <= last)
                - t.mul.partition_point(|p| p.at < first - 1);
            self.pressure += usize::from(spread > c.width) * 4;
        } else if self.gain + c.cfg.extra < 0 && self.stage == 0 {
            return false;
        }
        true
    }
    fn priority(&self) -> (i32, u64) {
        (self.pressure as i32 - 2 * self.gain, self.key)
    }
}
fn intervals(n: usize, mask: usize) -> Vec<(usize, usize)> {
    let mut list = vec![];
    for a in 0..n {
        for b in a + 1..=n {
            let bit = if a == 0 && b == n {
                MERGE
            } else if a == 0 {
                PREFIX
            } else if b == n {
                SUFFIX
            } else {
                SEGMENT
            };
            if mask & bit != 0 {
                list.push((a, b))
            }
        }
    }
    list
}
pub(super) fn collect(
    t: &Trace<'_>,
    c: Options,
    filter: Option<usize>,
    n: &mut Counts,
) -> Vec<Plan> {
    let mut bins = vec![vec![]; N];
    for (i, &tag) in t.tags.iter().enumerate() {
        if tag >> 31 != 0 {
            bins[(tag & 511) as usize].push(i)
        }
    }
    let idx = RangeMin::new(t.free.clone());
    let band = crate::walk::interval(c.cfg).map(|(a, b)| (t.mul[a].at, t.mul[b - 1].at + 1));
    let mut plans = Vec::new();
    let mut events = vec![];
    for ids in bins {
        for &old in &ids {
            if filter.is_some_and(|id| id != old) {
                continue;
            }
            let readers = &t.reads[old];
            let mut local = vec![];
            n.aliases += 1;
            for (start, stop) in intervals(readers.len(), c.mask) {
                let first = readers[start];
                if band.is_some_and(|(lo, hi)| first >= hi || readers[stop - 1] < lo) {
                    continue;
                }
                for &v in &ids {
                    if v >= N + first {
                        break;
                    }
                    let mut add = |stage: usize, at: usize| {
                        let mut key = c.cfg.seed;
                        for x in [old, v, start, stop, stage, at] {
                            key = (key ^ x as u64).wrapping_mul(0x9e3779b97f4a7c15);
                            key ^= key >> 31;
                        }
                        let mut p = Plan {
                            old,
                            v,
                            start,
                            stop,
                            stage,
                            at,
                            key,
                            erased: vec![],
                            gain: 0,
                            pressure: 0,
                        };
                        n.proposed += 1;
                        if p.account(t, c, &mut events) {
                            n.priced += 1;
                            if p.pressure(t, &idx, c, &mut events) {
                                local.push(p)
                            }
                        }
                    };
                    if old != v {
                        add(0, first)
                    }
                    let kind = if old == v { RELAY } else { TRANSFER };
                    if c.mask & kind == 0 {
                        continue;
                    }
                    for stage in c.first..=c.last.min(t.p.tiers[old] + c.slack as usize) {
                        add(stage, first);
                        if c.mask & EARLY != 0 {
                            for d in 1..=c.gap.min(first) {
                                if v >= N + first - d {
                                    break;
                                }
                                add(stage, first - d);
                            }
                        }
                    }
                }
            }
            n.plausible += local.len();
            local.sort_unstable_by_key(Plan::priority);
            local.truncate(c.cap);
            plans.extend(local);
        }
    }
    plans.sort_unstable_by_key(|v| v.key);
    plans
}
