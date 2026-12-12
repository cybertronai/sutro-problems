//! A sparse view of the provisional schedule. Map the original cuts to
//! edited coordinates and materialize just the operations of a proposed
//! repair. Full-program construction is reserved for successful repairs.
use super::{plans::Event, Options, Plan};
use crate::{
    routes::{displace::Schedule, unlock},
    Fragment, Slots, Trace, N, NIL, T,
};
use sutro16::{Code, Op, Program};

pub(super) struct Buffer<'p> {
    p: Program,
    t: Trace<'p>,
}
impl<'p> Buffer<'p> {
    pub(super) fn new(t: &Trace<'p>) -> Result<Self, String> {
        let mut copy = Trace::new(t.p)?
            .with_forks(t.forks)
            .with_late_exports(t.late)
            .with_alias_slots(t.alias_slots)
            .with_delay(t.delay);
        copy.live.push((0, 0, 0));
        copy.tags.push(0);
        copy.free.push([0; T]);
        let mut p = t.p.clone();
        p.tiers.push(0);
        Ok(Self { p, t: copy })
    }
}
pub(super) struct View<'a, 'p> {
    t: &'a Trace<'p>,
    plan: &'a Plan,
    scratch: &'a mut Buffer<'p>,
    events: Vec<Event>,
    ends: Vec<(usize, usize)>,
    release: bool,
    added: usize,
    shift: Option<super::shift::Shift>,
}
impl<'a, 'p> View<'a, 'p> {
    pub(super) fn new(t: &'a Trace<'p>, plan: &'a Plan, scratch: &'a mut Buffer<'p>) -> Self {
        let mut events = vec![];
        let mut ends = vec![];
        let mut release = false;
        let fresh = plan.stage != 0;
        let ok = plan.footprint(t, &mut events, |u, end, release_now| {
            release |= release_now;
            ends.push((u, end));
        });
        debug_assert!(ok);
        events.sort_unstable();
        let added = if fresh {
            plan.at - plan.erased.iter().filter(|&&id| id < plan.at + N).count()
        } else {
            NIL
        };
        scratch.p.ops.resize(
            t.p.ops.len() + usize::from(fresh) - plan.erased.len(),
            t.p.ops[0],
        );
        Self {
            t,
            plan,
            scratch,
            events,
            ends,
            release,
            added,
            shift: None,
        }
    }
    pub(super) fn events(&self) -> &[Event] {
        &self.events
    }
    pub(super) fn id(&self, old: usize) -> usize {
        if old < N {
            old
        } else {
            N + self.at(old - N)
        }
    }
    pub(super) fn shift(&mut self, choice: super::shift::Shift) {
        let (s, e, _) = self.t.live[choice.id];
        let old = self.t.p.tiers[choice.id];
        super::plans::change(&mut self.events, old, s, e, -1);
        super::plans::change(&mut self.events, choice.z, s, e, 1);
        self.events.sort_unstable();
        self.shift = Some(choice);
    }
    /// The new cut corresponding to the original cut before i.
    fn cut(&self, i: usize) -> usize {
        i + usize::from(self.added != NIL && self.plan.at < i)
            - self.plan.erased.iter().filter(|&&id| id < N + i).count()
    }
    fn at(&self, i: usize) -> usize {
        self.cut(i) + usize::from(self.added != NIL && self.plan.at == i)
    }
    fn original(&self, i: usize, op: bool) -> usize {
        let mut j = i - usize::from(self.added < i);
        for &id in self.plan.erased.iter().rev() {
            if id < N + j + usize::from(op) {
                j += 1
            }
        }
        j
    }
    fn free(&self, cut: usize) -> Slots {
        let inserted = self.added != NIL && cut == self.added + 1;
        let i = if inserted {
            self.plan.at
        } else {
            self.original(cut, false)
        };
        let mut slots = self.t.free[i];
        for &(z, j, d) in &self.events {
            if j <= i {
                slots[z] -= d as i8
            }
        }
        if inserted {
            if self.release {
                slots[self.t.p.tiers[self.plan.v]] += 1
            }
            slots[self.plan.stage] -= 1;
        }
        slots
    }
    pub(super) fn excess(&self, c: Options) -> Option<Vec<(usize, usize, usize)>> {
        let mut bad = vec![];
        let mut demand = 0i16;
        let mut from = 0;
        for &(z, stop, d) in &self.events {
            if demand > 0 {
                for at in from..stop {
                    if i16::from(self.t.free[at][z]) < demand
                        && !self.plan.erased.contains(&(at + N - 1))
                    {
                        bad.push((z, self.cut(at)));
                        if bad.len() > c.length.saturating_mul(8) {
                            return None;
                        }
                    }
                }
            }
            demand += d;
            from = stop;
        }
        if self.added != NIL {
            for (z, &free) in self.free(self.added + 1).iter().enumerate() {
                if free < 0 {
                    bad.push((z, self.added + 1))
                }
            }
        }
        bad.sort_unstable();
        let mut ranges: Vec<(usize, usize, usize)> = vec![];
        for (z, i) in bad {
            if i == 0 || i >= self.scratch.p.ops.len() {
                return None;
            }
            if let Some(q) = ranges.last_mut().filter(|q| q.2 == z && q.1 == i) {
                q.1 += 1;
                if q.1 - q.0 > c.length {
                    return None;
                }
            } else {
                if ranges.len() >= if c.mask & super::ADAPTIVE != 0 { 32 } else { 8 } {
                    return None;
                }
                ranges.push((i, i + 1, z))
            }
        }
        ranges.sort_unstable();
        Some(ranges)
    }
    fn value(&mut self, old: usize) -> usize {
        if old == NIL {
            let map = self.added + N;
            let end = self.t.reads[self.plan.old][self.plan.stop - 1] + 1;
            self.scratch.p.tiers[map] = self.plan.stage;
            self.scratch.t.tags[map] = self.t.tags[self.plan.v];
            self.scratch.t.live[map] = (self.added + 1, self.cut(end), 1);
            return map;
        }
        let map = self.id(old);
        let end = if self.release && old == self.plan.v {
            self.added + 1
        } else {
            let e = self
                .ends
                .iter()
                .find(|v| v.0 == old)
                .map_or(self.t.live[old].1, |v| v.1);
            self.cut(e)
        };
        self.scratch.p.tiers[map] = self
            .shift
            .filter(|v| v.id == old)
            .map_or(self.t.p.tiers[old], |v| v.z);
        self.scratch.t.tags[map] = self.t.tags[old];
        self.scratch.t.live[map] = (map.saturating_sub(N - 1), end, 1);
        map
    }
    fn prepare(&mut self, lo: usize, hi: usize) {
        let first = self.t.reads[self.plan.old][self.plan.start];
        let last = self.t.reads[self.plan.old][self.plan.stop - 1];
        for i in lo..hi {
            if i == self.added {
                let a = self.value(self.plan.v);
                self.value(NIL);
                self.scratch.p.ops[i] = Op {
                    code: Code::Copy,
                    a,
                    b: a,
                };
                continue;
            }
            let j = self.original(i, true);
            let mut op = self.t.p.ops[j];
            if (first..=last).contains(&j) {
                let target = if self.added == NIL { self.plan.v } else { NIL };
                if op.a == self.plan.old {
                    op.a = target
                }
                if op.b == self.plan.old {
                    op.b = target
                }
            }
            op.a = self.value(op.a);
            op.b = self.value(op.b);
            self.value(j + N);
            self.scratch.p.ops[i] = op;
        }
    }
}
impl Schedule for View<'_, '_> {
    fn position(&self, rank: usize) -> usize {
        self.at(self.t.mul[rank].at)
    }
    fn end(&self) -> usize {
        self.scratch.p.ops.len()
    }
    fn slice(&mut self, lo: usize, hi: usize, c: unlock::Options) -> Option<Fragment> {
        let free = self.free(lo);
        if free.iter().any(|&v| v < 0) {
            return None;
        }
        self.prepare(lo, hi);
        self.scratch
            .t
            .slice_core::<false>(lo, hi, c.cfg.mode, 0, 0, Some((&self.scratch.p, free)))
    }
    fn rank(&self, cut: usize) -> usize {
        self.t.mul.partition_point(|p| self.at(p.at) < cut)
    }
    fn extract(&mut self, a: usize, c: unlock::Options) -> Option<Fragment> {
        let b = a + c.width;
        let pos = |j: usize| self.at(self.t.mul[j].at);
        let lo = if a == 0 { 0 } else { pos(a - 1) + 1 };
        let hi = if b == self.t.mul.len() {
            self.scratch.p.ops.len()
        } else {
            pos(b)
        };
        let left = pos(a) - lo;
        let right = hi - pos(b - 1) - 1;
        self.prepare(lo, hi);
        for total in 0..=left + right {
            for l in 0..=total.min(left) {
                let r = total - l;
                if r > right {
                    continue;
                }
                let free = self.free(lo + l);
                if let Some(f) = self.scratch.t.slice_core::<false>(
                    lo + l,
                    hi - r,
                    c.cfg.mode,
                    0,
                    0,
                    Some((&self.scratch.p, free)),
                ) {
                    return Some(f);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        reroute::{plans, Counts},
        timing, Config,
    };
    #[test]
    fn projected_cuts_and_windows_match_complete_rebuilds() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p)
            .unwrap()
            .with_delay(1)
            .with_forks(true)
            .with_late_exports(true);
        let cfg = Config {
            mode: timing::BOUNDARY_COPIES,
            extra: 0,
            ..Default::default()
        };
        let c = Options {
            mask: 127,
            slack: 1,
            cfg,
            ..Default::default()
        };
        let u = unlock::Options {
            cfg,
            width: c.width,
            ..Default::default()
        };
        let mut scratch = Buffer::new(&t).unwrap();
        let mut count = [0; 4];
        for plan in plans::collect(&t, c, None, &mut Counts::default()) {
            let k = usize::from(!plan.erased.is_empty()) + 2 * usize::from(plan.stage != 0);
            if count[k] >= 10 {
                continue;
            }
            count[k] += 1;
            let q = plan.provisional(&t).unwrap();
            let reference = Trace::build(&q, false)
                .unwrap()
                .with_delay(1)
                .with_forks(true)
                .with_late_exports(true);
            let mut view = View::new(&t, &plan, &mut scratch);
            for cut in 0..=q.ops.len() {
                assert_eq!(view.free(cut), reference.free[cut], "{plan:?} cut {cut}");
            }
            let at = view.cut(plan.at);
            assert_eq!(view.rank(at), reference.mul.partition_point(|p| p.at < at));
            let a = view
                .rank(at)
                .saturating_sub(2)
                .min(reference.mul.len() - c.width);
            let orig = reference.extract_with(a, a + c.width, cfg.mode);
            let fast = view.extract(a, u);
            let shape = |f: Fragment| (f.lo, f.hi, f.bill, f.base, f.free, f.initial);
            assert_eq!(orig.map(shape), fast.map(shape), "{plan:?}");
            if count.iter().all(|&v| v == 10) {
                break;
            }
        }
        assert_eq!(count, [10; 4]);
    }
}
