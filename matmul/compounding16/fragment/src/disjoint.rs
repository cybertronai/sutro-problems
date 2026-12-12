//! Joint product scheduling over two separated regions. The fixed gap
//! becomes one event in the beam. We account for the slot demands of
//! every cut of its immutable schedule, including its initial cut.
use crate::{Fragment, Mask, Slots, State, Trace, M, N, NIL, T};
use sutro16::Op;
mod pricing;
pub(crate) use pricing::Assignments;
pub(crate) const MODES: usize = 15 << 1;
/// Give the left beam up to this many points of credit against a
/// cheaper reassignment of private values in the fixed middle order.
pub fn reprice(limit: usize) -> usize {
    limit.min(15) << 1
}

pub(crate) const BARRIER: Mask = 1 << (M - 1);

#[derive(Clone)]
pub(crate) struct Frozen {
    pub(crate) start: usize,
    pub(crate) ops: Vec<(Op, usize)>,
    need: Slots,
    change: Slots,
    before: Mask,
    after: Mask,
    first: Mask,
    last: Mask,
    leave: Mask,
    enter: Mask,
    table: Option<pricing::Table>,
}
impl Frozen {
    fn new(t: &Trace<'_>, f: &Fragment, b: usize, c: usize, mode: usize) -> Option<Self> {
        if f.groups.len() + f.events.len() >= M {
            return None;
        }
        let mut need = [0; T];
        let mut change = [0; T];
        for (z, v) in need.iter_mut().enumerate().skip(1) {
            let at = t.free[b][z];
            *v = at - t.free[b..=c].iter().map(|u| u[z]).min()?;
            change[z] = t.free[c][z] - at;
        }
        let here = |u: usize| (b + N..c + N).contains(&u);
        let reads = |u: usize| u != NIL && t.used_inside(u, b, c);
        let dies = |u: usize| u != NIL && (b + 1..=c).contains(&t.live[u].1);
        let mut before = 0;
        let mut after = 0;
        let mut first = 0;
        let mut last = 0;
        let mut leave = 0;
        let mut enter = 0;
        for (i, g) in f.groups.iter().enumerate() {
            if reads(g.end) {
                before |= g.jobs;
                first |= 1 << i;
            }
            if g.inputs.iter().any(|&u| here(u)) {
                after |= g.jobs;
                last |= 1 << i;
            }
        }
        for (i, r) in f.raw.iter().enumerate() {
            let early = dies(r.origin) && !here(r.origin);
            let final_export = dies(r.exit) || dies(r.secondary);
            if early || final_export {
                before |= r.jobs;
            }
            if early || reads(r.exit) || reads(r.secondary) {
                leave |= 1 << i;
            }
            // Do not release an old mobile source ahead of a fixed
            // use in the gap. If the source survives both windows it
            // already occupies its slot independently of the beam.
            if here(r.origin) || reads(r.origin) && r.fixed == 0 {
                enter |= 1 << i;
                after |= r.jobs;
            }
        }
        if before & after != 0 || first & last != 0 || leave & enter != 0 {
            return None;
        }
        let ops = (b..c).map(|k| (t.p.ops[k], t.p.tiers[k + N])).collect();
        Some(Self {
            start: b,
            ops,
            need,
            change,
            before,
            after,
            first,
            last,
            leave,
            enter,
            table: pricing::Table::build(t, b, c, ((mode & MODES) >> 1) as i32),
        })
    }
    /// Block event and product moves whose sources are still missing.
    pub(crate) fn allowed(&self, f: &Fragment) -> (Mask, Mask) {
        let mut blocked = self.last | BARRIER;
        let mut i = f.groups.len();
        for &v in &f.events {
            if self.enter & (1 << v) != 0 {
                blocked |= 1 << i
            }
            i += 1;
        }
        for &v in &f.partials {
            if self.last & (1 << v) != 0 {
                blocked |= 1 << i
            }
            i += 1;
        }
        for &v in &f.relays {
            if self.enter & (1 << v) != 0 {
                blocked |= 1 << i
            }
            i += 1;
        }
        for &v in &f.moves {
            if self.last & (1 << v) != 0 {
                blocked |= 1 << i
            }
            i += 1;
        }
        (!self.after, !blocked)
    }
    pub(crate) fn allowance(&self) -> i32 {
        self.table.as_ref().map_or(0, |t| t.allowance)
    }
    pub(crate) fn savings_bound(&self) -> i32 {
        self.table.as_ref().map_or(0, |t| t.bound)
    }
    pub(crate) fn replay(&self, id: usize, memo: &Assignments) -> (i32, Vec<(usize, usize)>) {
        if id == 0 {
            return (0, vec![]);
        }
        self.table.as_ref().unwrap().replay(id, memo)
    }

    pub(crate) fn cross(
        &self,
        f: &Fragment,
        k: &State,
        free: &mut Slots,
        memo: &mut Assignments,
    ) -> Option<(i32, usize)> {
        if k.todo & self.before != 0 || k.tails & self.first != 0 {
            return None;
        }
        for &idx in &f.moves {
            if self.first & (1 << idx) != 0 && k.parts[f.groups[idx].start] != 0 {
                return None;
            }
        }
        let mut required = self.leave;
        while required != 0 {
            let i = required.trailing_zeros() as usize;
            required &= required - 1;
            let r = &f.raw[i];
            if r.out != 0
                && (k.mobile[i] >= T as u8 || r.exports.is_none() && r.jobs & k.todo == r.jobs)
            {
                return None;
            }
        }
        let locked = if self.table.is_some() {
            pricing::locked()
        } else {
            1
        };
        if (locked..T).any(|z| free[z] < self.need[z]) {
            return None;
        }
        let plan = if let Some(t) = &self.table {
            let fits = (1..locked).all(|z| free[z] >= self.need[z]);
            t.cross(free, fits, memo)?
        } else {
            (0, 0)
        };
        for (z, v) in free.iter_mut().enumerate().skip(1) {
            *v += self.change[z];
            debug_assert!(*v >= 0);
        }
        Some(plan)
    }
}
impl Fragment {
    /// Old operation interval that this search must emit unchanged.
    pub fn fixed_region(&self) -> Option<(usize, usize)> {
        self.frozen
            .as_ref()
            .map(|g| (g.start, g.start + g.ops.len()))
    }
}

impl Trace<'_> {
    pub(crate) fn used_inside(&self, u: usize, b: usize, c: usize) -> bool {
        let reads = &self.reads[u];
        let first = reads.partition_point(|&v| v < b);
        reads.get(first).is_some_and(|&v| v < c)
    }
    /// Two half-open operation intervals. Only their products and
    /// arithmetic are flexible. The middle instructions are left alone.
    pub fn separated(
        &self,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        mode: usize,
    ) -> Option<Fragment> {
        if !(a < b && b < c && c < d && d <= self.p.ops.len()) {
            return None;
        }
        let mut f = self.slice_core::<true>(a, d, mode, b, c, None)?;
        f.frozen = Some(Box::new(Frozen::new(self, &f, b, c, mode)?));
        Some(f)
    }
    /// Select regions by product rank. Mask bits 0 and 1 retain the
    /// non-multiplications adjacent to the gap in the flexible arms.
    /// Bits 2 and 3 narrow their outer edges to the nearest product.
    pub fn disjoint(
        &self,
        a: usize,
        width: usize,
        gap: usize,
        right: usize,
        mask: usize,
        mode: usize,
    ) -> Option<Fragment> {
        let b = a.checked_add(width)?;
        let c = b.checked_add(gap)?;
        let d = c.checked_add(right)?;
        if width == 0 || gap == 0 || right == 0 || d > self.mul.len() {
            return None;
        }
        let lo = if mask & 4 != 0 {
            self.mul[a].at
        } else if a == 0 {
            0
        } else {
            self.mul[a - 1].at + 1
        };
        let hi = if mask & 8 != 0 {
            self.mul[d - 1].at + 1
        } else if d == self.mul.len() {
            self.p.ops.len()
        } else {
            self.mul[d].at
        };
        let start = if mask & 1 != 0 {
            self.mul[b].at
        } else {
            self.mul[b - 1].at + 1
        };
        let end = if mask & 2 != 0 {
            self.mul[c - 1].at + 1
        } else {
            self.mul[c].at
        };
        self.separated(lo, start, end, hi, mode)
    }
}
