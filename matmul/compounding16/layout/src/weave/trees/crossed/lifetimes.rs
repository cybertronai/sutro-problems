//! Reorder the 64 products of four reductions while adjusting the actual
//! last reads of their shared inputs. The remaining products determine
//! which original input aliases are still needed. They also determine
//! the outstanding monomials, so histories can merge by that bit set and
//! the multiset of live partial sums alone.
use super::{
    classify, decode, densify, joint, mix, Edits, Event, Kind, Motion, Pair, Problem, Source, Step,
    Tokens,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use sutro16::{Op, Program};

mod capture;
mod fold;
mod pressure;
mod relay;
mod resident;
mod restore;
mod trade;
use capture::{Capture, Decisions};
pub mod contract;
use contract::Removal;
const N: usize = 512;
const SKIP: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Read {
    bit: u64,
    op: Op,
    fee: [i32; 2],
    owner: u8,
}
/// After a cut, an original input is still required if either a fixed
/// user or any one of the selected products has not yet read it.
struct Carrier {
    z: usize,
    selected: u64,
    after_capture: u64,
    predecessor: u8,
    outside: usize,
    end: usize,
    until: usize,
}
struct Cut {
    event: Event,
    reads: Vec<Read>,
    due: u64,
    lock: Option<(u64, u128, i32)>,
    pool: Option<[usize; 2]>,
    prices: Option<pressure::Pool>,
    release: Vec<(u64, u64, usize, u8)>,
    reserve: Vec<(u64, u64, usize, u8)>,
    restore: Option<restore::Goal>,
    fence: bool,
    readers: u8,
    siblings: Option<[u64; 2]>,
    future_discount: i32,
    required: u8,
    external: u8,
}
impl Cut {
    fn take(&self, e: &mut Event, z: usize) -> Option<()> {
        // Transfer a deficit to the companion tier only when necessary.
        // Final assignment prices the complete pool.
        let z = if e.cap[z] == 0 {
            let [a, b] = self.pool?;
            if z == a {
                b
            } else if z == b {
                a
            } else {
                return None;
            }
        } else {
            z
        };
        e.cap[z] = e.cap[z].checked_sub(1)?;
        if e.cap[z] == 0 {
            e.tiers &= !(1 << z);
        }
        Some(())
    }
    fn needed(&self, left: u64, target: u16, before: u64, after: u64, predecessor: u8) -> bool {
        if let (3, Some(users)) = (predecessor, self.siblings) {
            let mut pending = before & left;
            let issued = capture::active(target);
            for (i, u) in users.into_iter().enumerate() {
                if issued & (1 << i) != 0 {
                    pending &= !u;
                }
            }
            return pending != 0 || self.external & !issued != 0;
        }
        if capture::active(target) & predecessor == 0 {
            before & left != 0 || predecessor & self.external != 0
        } else {
            after & left != 0
        }
    }
    fn adjust(
        &self,
        left: u64,
        target: u16,
        residents: Option<(&resident::Residents, usize)>,
    ) -> Option<Event> {
        let mut e = self.event;
        let needed = |before, after, pred| self.needed(left, target, before, after, pred);
        for &(before, after, z, predecessor) in &self.release {
            if !needed(before, after, predecessor) {
                e.cap[z] += 1;
                e.tiers |= 1 << z;
            }
        }
        if let Some((residents, slot)) = residents {
            residents.reserve(&mut e, slot)?;
        }
        for &(before, after, z, predecessor) in &self.reserve {
            if needed(before, after, predecessor) {
                self.take(&mut e, z)?;
            }
        }
        for z in target.to_le_bytes() {
            if z != 0 && z != capture::DONE {
                self.take(&mut e, z as usize)?;
            }
        }
        if let Some(prices) = self.prices {
            prices.widen(&mut e);
        }
        Some(e)
    }
}

struct Plan {
    residents: Option<resident::Residents>,
    retire: u8,
    firm: [u64; 2],
    fold_bits: u64,
    fold_limit: i32,
    capture: Decisions,
    prices: Option<[i32; 3]>,
    cuts: Vec<Cut>,
    source: Vec<Source>,
    original: i32,
    minimum: [i32; 64],
    bound: i32,
    removal: [Option<Removal>; 2],
}
impl Plan {
    fn build(
        p: &Problem,
        outputs: &[usize; 4],
        c: joint::Limits,
        motion: Motion,
        refetch: bool,
        removal: [Option<Removal>; 2],
    ) -> Self {
        let Motion { slide, dense, .. } = motion;
        let settings = crate::weave::Settings {
            sum_free: if dense == 0 && removal[0].is_none() {
                c.free
            } else {
                0
            },
            ..c.settings
        };
        let (mut events, original, _, future, open) =
            Pair::schedule(&p.trace, &p.groups, outputs, settings);
        assert_eq!((future, open), (64, 0));
        let base = &p.trace.p;
        let lives = &p.groups.lives;
        let redirect = |mut op: Op| {
            for r in removal.into_iter().rev().flatten() {
                if r.trigger.is_some() {
                    continue;
                }
                if op.a == r.copy {
                    op.a = r.parent;
                }
                if op.b == r.copy {
                    op.b = r.parent;
                }
            }
            op
        };
        let trade = removal[0].and_then(|r| r.trade).filter(|t| t.carry);
        let clock = |id| trade.map_or(id, |t| t.clock(id));
        let mut selected = vec![0u64; lives.len()];
        let mut delayed = Vec::new();
        let mut source = Vec::new();
        let mut carriers = Vec::new();
        for e in &events {
            if !matches!(e.kind, Kind::Product { .. }) {
                continue;
            }
            let op = redirect(base.ops[e.v - N]);
            let position = clock(e.v);
            let mut first = position.saturating_sub(slide);
            for v in [op.a, op.b] {
                if selected[v] == 0 {
                    carriers.push(v);
                }
                selected[v] |= 1 << source.len();
                if position > e.v {
                    delayed.push((v, position + 1 - N));
                }
                first = first.max(N + lives[v].0);
            }
            source.push(Source {
                op: e.v,
                first,
                kind: e.kind,
            });
        }
        let mut retire = 0u8;
        for r in relay::Relay::labels(removal) {
            if r.retire {
                retire |= 1 << outputs.iter().position(|&v| v == r.output).unwrap();
            }
        }
        let mut firm = [0; 2];
        let mut fixed_labels = [u32::MAX; 64];
        for (i, s) in source.iter().enumerate() {
            for r in removal.iter().flatten() {
                let Some(t) = r.trade.filter(|t| t.firm) else {
                    continue;
                };
                if let Some(aim) = t.target(s.op) {
                    if aim == 0 {
                        fixed_labels[i] = p.groups.tags[r.copy];
                    } else {
                        firm[aim as usize - 1] |= 1u64 << i;
                    }
                }
            }
        }
        let capture = Decisions::new(p, &source, removal, slide);
        // Use the actual old bill for a redivided set of external
        // readers. The per-reader state transition prices each new use
        // relative to the nominal old tier of its assigned capture.
        let mut removal = removal;
        for (i, r) in removal.iter_mut().flatten().enumerate() {
            r.rebate += capture.copies[i].adjustment;
        }
        let mut outside_reads = [Vec::new(), Vec::new()];
        let mut handoffs = Vec::new();
        // Split a spanning reservation at its previous last read.
        // Selected products are already scheduling events.
        for &(v, until) in &delayed {
            if lives[v].1 < until {
                let end = lives[v].1 + N - 1;
                if !removal.iter().flatten().any(|r| r.copy == end)
                    && !events.iter().any(|e| !e.after && e.v == end)
                {
                    handoffs.push(end);
                    resident::checkpoint(&mut events, end);
                }
            }
        }
        for (i, r) in removal.into_iter().flatten().enumerate() {
            if r.trigger.is_none() {
                carriers.push(r.copy);
            }
            if let Some(old) = r.previous {
                if selected[old] == 0 {
                    carriers.push(old);
                }
                // A stale alias may have to occupy a slot between its
                // former last read and the first movable operation. The
                // previous source may release its own slot earlier.
                let end = lives[r.parent].1 + N - 1;
                let label = p.groups.tags[old] as usize & 511;
                let previous = p
                    .trace
                    .uses(label)
                    .filter_map(|(id, _, _)| {
                        let op = base.ops[id - N];
                        (id != r.copy
                            && (op.a == old || op.b == old)
                            && source.binary_search_by_key(&id, |s| s.op).is_err())
                        .then_some(id)
                    })
                    .max()
                    .unwrap_or(old);
                for at in [end, previous] {
                    if at >= N && at < r.copy && !events.iter().any(|e| !e.after && e.v == at) {
                        handoffs.push(at);
                        resident::checkpoint(&mut events, at);
                    }
                }
            }
            if selected[r.parent] == 0 && !((capture.fork || capture.siblings) && i == 1) {
                carriers.push(r.parent);
            }
            if r.external {
                // Split the capacity calculation at the old capture
                // and last fixed user. The latter is a read-only fence.
                if r.forward {
                    outside_reads[i] = Capture::outside(p, &source, r)
                        .filter(|&id| !removal.iter().flatten().any(|r| r.copy == id))
                        .collect();
                }
                for v in [r.copy, capture.copies[i].last_user]
                    .into_iter()
                    .chain(outside_reads[i].iter().copied())
                {
                    resident::checkpoint(&mut events, v);
                }
            }
            // The deleted copy is an arithmetic opportunity and an
            // explicit checkpoint for the input whose life may grow.
            let reach = if r.capture > 0 { dense.min(slide) } else { 0 };
            let first = r.copy.saturating_sub(reach).max(N - 1);
            let last = (r.copy + reach).min(base.tiers.len() - 1);
            for v in first..=last {
                if events.iter().any(|e| e.v == v && e.after) {
                    continue;
                }
                events.push(Event {
                    v,
                    after: true,
                    kind: Kind::Fold,
                    can_copy: false,
                    can_add: true,
                    optional: true,
                    cap: [0; 32],
                    tiers: 0,
                    open: 0,
                    future: 0,
                    spare: 0,
                });
            }
        }
        let residents =
            resident::Residents::new(p, outputs, &selected, removal, motion.corridor, refetch);
        if let Some(residents) = &residents {
            for (at, &fence) in residents.fence.iter().enumerate() {
                if fence {
                    resident::checkpoint(&mut events, at + N - 1);
                }
            }
        }
        if dense > 0 || removal[0].is_some() {
            if trade.is_some() {
                let mut shifted = source.clone();
                for s in &mut shifted {
                    s.op = clock(s.op);
                }
                densify(&mut events, p, &shifted, dense, c.free, slide);
            } else {
                densify(&mut events, p, &source, dense, c.free, slide);
            }
        }
        let mut outside = lives.iter().map(|l| l.0).collect::<Vec<_>>();
        let mut q = 0;
        for (i, op) in base.ops.iter().enumerate() {
            if q < 64 && source[q].op == N + i {
                q += 1;
                continue;
            }
            if removal
                .iter()
                .flatten()
                .any(|r| r.trigger.is_none() && r.copy == N + i)
            {
                continue;
            }
            // A new copy inherits a suffix of the old source's users.
            // Those are priced at their actual cut and cannot also
            // keep the source's original reservation alive.
            for id in [op.a, op.b] {
                if !removal
                    .iter()
                    .flatten()
                    .any(|r| r.trigger.is_some_and(|at| N + i >= at && id == r.parent))
                {
                    outside[id] = i + 1;
                }
            }
        }
        assert_eq!(q, 64);
        for r in removal.into_iter().flatten() {
            if r.trigger.is_none() {
                outside[r.copy] = lives[r.copy].0;
            }
        }
        let carriers = carriers
            .into_iter()
            .map(|v| {
                let (after_capture, predecessor) = capture.remaining(v, selected[v]);
                let deadline = delayed
                    .iter()
                    .filter_map(|&(id, t)| (id == v).then_some(t))
                    .max()
                    .unwrap_or(0)
                    .max(lives[v].1);
                Carrier {
                    z: base.tiers[v],
                    selected: selected[v],
                    after_capture,
                    predecessor,
                    outside: outside[v],
                    end: lives[v].1,
                    until: if let Some(r) = removal.iter().flatten().find(|r| r.parent == v) {
                        let mut end = deadline.max(lives[r.copy].1);
                        if capture.fork && r.forward || capture.siblings {
                            end = end.max(lives[removal[1].unwrap().copy].1);
                        }
                        end + slide
                    } else {
                        deadline + slide
                    },
                }
            })
            .collect::<Vec<_>>();
        let mut aliases = vec![Vec::<usize>::new(); N];
        if refetch {
            for (v, &tag) in p.groups.tags.iter().enumerate() {
                if tag >> 31 != 0 && outside[v] > lives[v].0 {
                    aliases[tag as usize & 511].push(v);
                }
            }
        }
        let mut end = p.trace.room.n;
        let mut later = 0;
        let mut later_capture = 0u8;
        let mut future_discount = 0;
        let mut cuts = Vec::new();
        let mut minimum = [i32::MAX; 64];
        for e in events.into_iter().rev() {
            let at = e.v + usize::from(e.after) - N;
            let start = e.v + 1 - N;
            let stop = end.max(start + 1);
            let mut readers = 0u8;
            for (i, ids) in outside_reads.iter().enumerate() {
                if !e.after && ids.contains(&e.v) {
                    readers |= 1 << i;
                }
            }
            let fence = readers != 0
                || !e.after
                    && (handoffs.contains(&e.v)
                        || capture.copies.iter().any(|c| e.v == c.last_user)
                        || residents.as_ref().is_some_and(|r| r.fence[start]));
            let external = capture.flags(|c| e.v < c.last_user);
            let required = external & !later_capture & !capture.flags(|c| c.forward);
            if !fence {
                later_capture |= capture.flags(|c| c.options(&e, u64::MAX) != 0);
            }
            let mut release = Vec::new();
            let mut reserve = Vec::new();
            // The interval may span unselected operations. Refund a slot
            // only if the outside users have finished throughout it.
            // Likewise cover an overrun even at its final cut alone.
            for v in &carriers {
                if start >= v.outside && stop <= v.end {
                    release.push((v.selected, v.after_capture, v.z, v.predecessor));
                } else if stop > v.end && start <= v.until {
                    reserve.push((v.selected, v.after_capture, v.z, v.predecessor));
                }
            }
            let due = !later;
            let mut reads = Vec::new();
            for (i, s) in source.iter().enumerate() {
                if fence || at + N < s.first || at + N > clock(s.op) + slide {
                    continue;
                }
                let bit = 1u64 << i;
                let old_op = base.ops[s.op - N];
                let mut op = redirect(old_op);
                let Kind::Product { owner, .. } = s.kind else {
                    unreachable!()
                };
                if refetch {
                    for a in [&mut op.a, &mut op.b].iter_mut() {
                        let old = **a;
                        if p.groups.tags[old] == fixed_labels[i]
                            || capture
                                .copies
                                .iter()
                                .any(|c| old == c.parent && c.users & bit != 0)
                        {
                            continue;
                        }
                        // Keep at least one original reader for each copy.
                        if outside[old] == lives[old].0
                            && selected[old].trailing_zeros() == i as u32
                        {
                            continue;
                        }
                        for &v in &aliases[p.groups.tags[old] as usize & 511] {
                            if base.tiers[v] < base.tiers[**a]
                                && (lives[v].0..outside[v]).contains(&at)
                            {
                                **a = v;
                            }
                        }
                    }
                }
                let fee = [
                    base.tiers[op.a] as i32 - base.tiers[old_op.a] as i32,
                    base.tiers[op.b] as i32 - base.tiers[old_op.b] as i32,
                ];
                minimum[i] = minimum[i].min(fee[0] + fee[1] + capture.discount(bit));
                reads.push(Read {
                    op,
                    bit,
                    owner,
                    fee,
                });
                later |= bit;
            }
            cuts.push(Cut {
                event: e,
                reads,
                due,
                lock: None,
                pool: removal[0].and_then(|r| r.pool),
                prices: None,
                restore: None,
                fence,
                readers,
                siblings: capture.siblings.then(|| capture.copies.map(|r| r.users)),
                future_discount,
                required,
                external,
                release,
                reserve,
            });
            future_discount += capture.read_cost(readers, 0x0101);
            end = start + usize::from(e.after);
        }
        cuts.reverse();
        let mut prices = None;
        if let Some(r) = removal[0] {
            if let Some(share) = r.share {
                prices = pressure::Pool::install(base, &mut cuts, share, r.shadow, r.slope);
            }
        }
        if removal[0].is_some() && motion.corridor > 0 {
            contract::corridor(p, outputs, &mut cuts, removal, motion.corridor);
            if removal[0].is_some_and(|r| r.restore) {
                restore::Goal::install(&mut cuts, &source);
            }
        }
        assert_eq!(later, u64::MAX);
        let bound = original + c.budget + removal.iter().flatten().map(|r| r.rebate).sum::<i32>()
            - minimum.iter().sum::<i32>();
        let mut fold_bits = 0;
        let mut fold_limit = 0;
        if let Some(f) = removal[0].filter(|r| r.fuse).and_then(|r| r.fold) {
            for (i, s) in source.iter().enumerate() {
                if s.op == f.first || s.op == f.second {
                    fold_bits |= 1u64 << i;
                }
            }
            assert_eq!(fold_bits.count_ones(), 2);
            fold_limit = f.level as i32;
        }
        Self {
            retire,
            firm,
            fold_bits,
            fold_limit,
            residents,
            capture,
            prices,
            cuts,
            source,
            original,
            minimum,
            bound,
            removal,
        }
    }
}
#[derive(Clone, Copy)]
struct State {
    step: Step<u128>,
    left: u64,
    cost: i32,
    pressure: i32,
    target: u16,
    marks: u32,
    resident_slot: usize,
    restore: i32,
    previous: usize,
}
impl State {
    fn start() -> Self {
        Self {
            step: Step {
                live: 0,
                mask: 0,
                cost: 0,
                left: SKIP,
                right: SKIP,
                inserted: SKIP,
            },
            left: u64::MAX,
            target: 0,
            marks: 0,
            resident_slot: 0,
            restore: 0,
            cost: 0,
            pressure: 0,
            previous: 0,
        }
    }
    fn priority(self, salt: u64, capture: Decisions) -> (i32, u64, u64, u128) {
        let live = self.step.live;
        (
            self.cost
                + self.pressure
                + self.restore
                + 2 * live.len() as i32
                + capture.lower(self.left, self.target),
            mix(salt
                ^ (self.resident_slot as u64).rotate_left(33)
                ^ (self.marks as u64).rotate_left(17)
                ^ (self.target as u64).rotate_left(46)
                ^ self.left.rotate_left(11)
                ^ live as u64
                ^ (live >> 64) as u64),
            self.left,
            live,
        )
    }
}
#[derive(Default)]
struct Stats {
    edges: usize,
    peak: usize,
    discarded: usize,
}
impl Plan {
    fn solve(&self, c: joint::Limits, either: bool, stats: &mut Stats) -> Option<Vec<State>> {
        let mut layers = vec![vec![State::start()]];
        let mut cache = HashMap::<(u64, u128, u16, u32, usize), usize>::new();
        let mut buckets = (0..260).map(|_| Vec::<State>::new()).collect::<Vec<_>>();
        for (t, cut) in self.cuts.iter().enumerate() {
            let mut next = Vec::<State>::new();
            cache.clear();
            let remaining = self.cuts.len() - t - 1;
            for (previous, &p) in layers.last()?.iter().enumerate() {
                let due = p.left & cut.due;
                if due.count_ones() > 1 {
                    continue;
                }
                let [default, alternate, third] = self.residents.as_ref().map_or_else(
                    || [resident::Choice::default(), resident::DROP, resident::DROP],
                    |r| r.choices(&cut.event, p.resident_slot),
                );
                let mut consider = |read: Option<Read>, create: u16, pick: resident::Choice| {
                    let resident_slot = pick.slot;
                    if resident_slot == usize::MAX {
                        return;
                    }
                    let bit = read.map_or(0, |r| r.bit);
                    if bit != 0
                        && (self.firm[0] & bit != 0 && capture::level(p.target, 0) == 0
                            || self.firm[1] & bit != 0 && capture::level(p.target, 1) == 0)
                    {
                        return;
                    }
                    let left = p.left ^ bit;
                    let need = left.count_ones() as usize;
                    if left & cut.due != 0
                        || need > remaining
                        || cut.lock.is_some_and(|(m, _, _)| m != left)
                        || cut.restore.is_some_and(|g| !g.permits(left))
                    {
                        return;
                    }
                    let Some(target) =
                        self.capture
                            .advance(p.target, create, left, cut.required, cut.external)
                    else {
                        return;
                    };
                    let Some(mut action) = cut.adjust(
                        left,
                        target,
                        self.residents.as_ref().map(|r| (r, resident_slot)),
                    ) else {
                        return;
                    };
                    action.future = need;
                    action.spare = remaining - need;
                    let delta = if let Some(r) = read {
                        action.kind = Kind::Product {
                            owner: r.owner,
                            bit: 0,
                        };
                        r.fee[0] + r.fee[1] + self.capture.surcharge(bit, p.target)
                            - self.minimum[bit.trailing_zeros() as usize]
                    } else if create != 0 || cut.fence {
                        action.kind = Kind::Join;
                        action.can_copy = false;
                        action.can_add = false;
                        action.optional = true;
                        if create == 0 {
                            self.capture.read_cost(cut.readers, p.target)
                        } else {
                            self.capture.charge(create, p.target)
                        }
                    } else {
                        action.can_copy = c.settings.relays || matches!(action.kind, Kind::Copy);
                        action.kind = Kind::Join;
                        action.can_add = true;
                        action.optional = true;
                        0
                    };
                    let pressure = if self.residents.is_some() {
                        pick.lower
                    } else {
                        p.pressure + cut.prices.map_or(0, |v| v.inputs(cut, left, target))
                    };
                    action.options_marked(p.step.live, 0, Some(0), p.marks, |step| {
                        stats.edges += 1;
                        if self.retire != 0
                            && step.left != SKIP
                            && step.right == SKIP
                            && self.retire & (1 << (step.live.get(step.inserted) & 3)) != 0
                        {
                            return;
                        }
                        if cut
                            .lock
                            .is_some_and(|(_, live, z)| live != step.live || z != step.cost)
                        {
                            return;
                        }
                        let mut pressure = pressure;
                        if let Some(prices) = cut.prices {
                            let Some(charge) = prices.sums(&action, step.live) else {
                                return;
                            };
                            pressure += charge;
                        }
                        let cost = p.cost + step.cost + delta + pick.price;
                        let todo = 2 * need + step.live.len() - 4;
                        let (extra, restore) = if let Some(g) = cut.restore {
                            let Some(fee) = g.quote(left, step.live) else {
                                return;
                            };
                            // Within a product-count bucket, the remaining
                            // number of additions varies by the live count.
                            (fee, fee - step.live.len() as i32)
                        } else {
                            (0, 0)
                        };
                        if cut.prices.is_none()
                            && cost
                                + todo as i32
                                + pick.lower
                                + extra
                                + self.capture.lower(left, target)
                                + cut.future_discount
                                > self.bound
                        {
                            return;
                        }
                        let marks = if self.fold_bits != 0 {
                            let Some(marks) = fold::advance(
                                p.marks,
                                bit & self.fold_bits != 0,
                                step,
                                self.fold_limit,
                            ) else {
                                return;
                            };
                            marks
                        } else {
                            0
                        };
                        let i = *cache
                            .entry((left, step.live, target, marks, resident_slot))
                            .or_insert(next.len());
                        let q = State {
                            step,
                            left,
                            cost,
                            pressure,
                            target,
                            marks,
                            resident_slot,
                            restore,
                            previous,
                        };
                        if i == next.len() {
                            next.push(q);
                        } else if next[i].cost + next[i].pressure > cost + pressure {
                            next[i] = q;
                        }
                    });
                };
                if due == 0 {
                    consider(None, 0, default);
                    for choice in [alternate, third] {
                        if choice.slot != usize::MAX {
                            debug_assert!(cut.fence);
                            consider(None, 0, choice);
                        }
                    }
                    if cut.lock.is_none() && !cut.fence {
                        for (i, capture) in self.capture.copies.iter().enumerate() {
                            if capture::level(p.target, i) != 0
                                || self.capture.fork && i == 0 && capture::level(p.target, 1) != 0
                            {
                                continue;
                            }
                            let mut tiers = capture.options(&cut.event, p.left);
                            while tiers != 0 {
                                consider(None, (tiers.trailing_zeros() as u16) << (i * 8), default);
                                tiers &= tiers - 1;
                            }
                        }
                    }
                }
                let allow = if either {
                    p.left
                } else {
                    p.left & p.left.wrapping_neg()
                };
                for &r in &cut.reads {
                    if r.bit & allow != 0 {
                        consider(Some(r), 0, default);
                    }
                }
            }
            if next.is_empty() {
                return None;
            }
            stats.peak = stats.peak.max(next.len());
            if next.len() > c.width {
                let salt = mix(c.seed ^ t as u64);
                let mut lo = 259;
                let mut hi = 0;
                for q in next.drain(..) {
                    let i = 4 * q.left.count_ones() as usize + capture::active(q.target) as usize;
                    lo = lo.min(i);
                    hi = hi.max(i);
                    buckets[i].push(q);
                }
                for b in &mut buckets[lo..=hi] {
                    if b.len() > c.width {
                        b.select_nth_unstable_by_key(c.width, |q| q.priority(salt, self.capture));
                        stats.discarded += b.len() - c.width;
                        b.truncate(c.width);
                    }
                    next.append(b);
                }
            }
            layers.push(next);
        }
        let (mut i, _) = layers
            .last()?
            .iter()
            .enumerate()
            .filter(|(_, q)| q.left == 0 && q.step.live.len() == 4 && q.marks == 0)
            .min_by_key(|(_, q)| q.cost + q.pressure)?;
        let mut path = Vec::new();
        for layer in layers.iter().rev() {
            path.push(layer[i]);
            i = layer[i].previous;
        }
        path.reverse();
        Some(path)
    }
    fn replay(
        &self,
        p: &Problem,
        outputs: [usize; 4],
        path: &[State],
        report: &mut Value,
    ) -> Result<Program, String> {
        let mut edits = Edits::new(&p.trace.p);
        let mut ids = Vec::new();
        let mut shifts = Vec::new();
        let mut order = Vec::new();
        let mut redirects = Vec::new();
        let mut fees = [0, 0, -self.original];
        for r in self.removal.into_iter().flatten() {
            if r.trigger.is_none() {
                edits.drop[r.copy] = true;
            }
            fees[r.side] -= r.rebate;
        }
        let mut uses = [0; 2];
        let mut new_copy = [SKIP; 2];
        let mut forwarded = Vec::new();
        let route = self.removal[0].and_then(|r| r.trade);
        let mut delivery = [[0usize; 2]; 4];
        let mut exchanges = Vec::new();
        for (cut, pair) in self.cuts.iter().zip(path.windows(2)) {
            let e = &cut.event;
            let v = pair[1];
            fees[2] += v.step.cost;
            if let Some([id, a, b, n]) = self
                .residents
                .as_ref()
                .and_then(|r| r.movement(&p.trace.p, e, v.resident_slot))
            {
                let label = p.groups.tags[id];
                let axis = if label >> 31 != 0 {
                    (label as usize >> 8) & 1
                } else {
                    2
                };
                fees[axis] += (b as i32 - a as i32) * n as i32;
                edits.q.tiers[id] = b;
                exchanges.push([id, a, b, n]);
            }
            let bit = pair[0].left ^ v.left;
            let mut site = SKIP;
            if !cut.fence {
                v.step.apply(e, &mut edits, &mut ids, Some(&mut site));
                if !e.after
                    && self
                        .removal
                        .iter()
                        .flatten()
                        .any(|r| r.trigger.is_none() && e.v == r.copy)
                    && v.step.inserted != SKIP
                {
                    edits.drop[e.v] = false;
                }
            }
            if cut.readers != 0 {
                let before = p.trace.p.ops[e.v - N];
                let op = &mut edits.q.ops[e.v - N];
                for i in 0..2 {
                    if cut.readers & (1 << i) == 0 {
                        continue;
                    }
                    let r = self.removal[i].unwrap();
                    let (site, fee) = self.capture.outside(i, pair[0].target, new_copy);
                    if site == SKIP {
                        return Err("outside reader used missing capture".into());
                    }
                    let prior = r.source(e.v, before).ok_or("lost a divided reader")?;
                    if before.a == prior {
                        op.a = site;
                    }
                    if before.b == prior {
                        op.b = site;
                    }
                    if capture::level(pair[0].target, i) == 0 {
                        let paid = fee
                            + p.trace.p.tiers[if r.trigger.is_some() {
                                r.parent
                            } else {
                                r.copy
                            }] as i32
                            - p.trace.p.tiers[prior] as i32;
                        forwarded.push((prior, e.v, site, paid));
                    }
                    fees[r.side] += fee;
                }
            }
            let first = new_copy[0];
            for (i, copy) in new_copy.iter_mut().enumerate() {
                let tier = capture::level(v.target, i);
                if capture::level(pair[0].target, i) != 0 || tier == 0 {
                    continue;
                }
                let link = self.removal[i].ok_or("lost parent for capture")?;
                if bit != 0 || *copy != SKIP || tier == capture::DONE {
                    return Err("invalid capture event".into());
                }
                let mut c = self.capture.copies[i];
                if self.capture.fork && i == 1 {
                    c.parent = first;
                    c.price = capture::level(pair[0].target, 0) as i32;
                }
                *copy = c.insert(&mut edits, e, tier);
                fees[link.side] += c.charge(tier);
                report[if i == 0 { "capture" } else { "second_capture" }] = json!([
                    link.copy - N,
                    e.v + usize::from(e.after) - N,
                    if link.trigger.is_some() {
                        0
                    } else {
                        p.trace.p.tiers[link.copy]
                    },
                    tier as usize,
                    (v.left & c.users).count_ones() as usize
                ]);
            }
            if bit != 0 {
                let r = cut
                    .reads
                    .iter()
                    .find(|r| r.bit == bit)
                    .ok_or("lost a product")?;
                let r = self.capture.assign(*r, pair[0].target, new_copy);
                let i = bit.trailing_zeros() as usize;
                order.push(i);
                let from = self.source[i].op - N;
                let to = e.v + usize::from(e.after) - N;
                if from != to {
                    shifts.push([from, to]);
                }
                if let Some(t) = route {
                    if let Some(k) = t.terms().iter().position(|&id| id == from + N) {
                        let branch = if t.parallel { k / 2 } else { 0 };
                        let parent = self.removal[branch].unwrap().parent;
                        let reads = |id| r.op.a == id || r.op.b == id;
                        let outcome = if reads(parent) {
                            0
                        } else if !t.parallel || branch == 0 {
                            if reads(new_copy[0]) {
                                1
                            } else if !t.parallel && reads(new_copy[1]) {
                                2
                            } else {
                                3
                            }
                        } else if reads(new_copy[1]) {
                            2
                        } else {
                            3
                        };
                        if t.firm && outcome != t.aim[k] as usize {
                            return Err("misrouted product in fixed trade".into());
                        }
                        delivery[k] = [outcome, to + N];
                    }
                }
                fees[0] += r.fee[0];
                fees[1] += r.fee[1];
                if r.fee != [0, 0] {
                    redirects.push((i, r.op.a, r.op.b, r.fee));
                }
                if site == SKIP {
                    return Err("missing moved product".into());
                }
                if site >= edits.q.tiers.len() {
                    edits.inserted[site - edits.q.tiers.len()].1 = r.op;
                } else {
                    edits.q.ops[site - N] = r.op;
                }
            } else if site != SKIP {
                return Err("unexpected product".into());
            }
            let mut used = [0u8; 32];
            for i in 0..v.step.live.len() {
                used[(v.step.live.get(i) / 4) as usize] += 1;
            }
            uses[0] += used
                .iter()
                .zip(e.cap)
                .map(|(&n, z)| n.saturating_sub(z) as usize)
                .sum::<usize>();
            uses[1] += cut
                .reserve
                .iter()
                .filter(|(mask, after, _, parent)| {
                    cut.needed(v.left, v.target, *mask, *after, *parent)
                })
                .count();
        }
        let last = path.last().unwrap();
        let mut seen = 0;
        for (i, &id) in ids.iter().enumerate() {
            let j = (last.step.live.get(i) & 3) as usize;
            seen |= 1 << j;
            edits.q.outputs[outputs[j]] = id;
        }
        if seen != 15 || order.len() != 64 {
            return Err("missing intersection output".into());
        }
        for (i, &copy) in new_copy.iter().enumerate() {
            if self.capture.copies[i].fixed == 0 || self.capture.copies[i].forward {
                continue;
            }
            if copy == SKIP {
                return Err("missing capture with fixed readers".into());
            }
            let r = self.removal[i].unwrap();
            for id in Capture::outside(p, &self.source, r) {
                if self.removal.iter().flatten().any(|r| r.copy == id) {
                    continue;
                }
                let op = &mut edits.q.ops[id - N];
                let prior = p.trace.p.ops[id - N];
                let old = r.source(id, prior).ok_or("lost a fixed reader")?;
                if prior.a == old {
                    op.a = copy;
                }
                if prior.b == old {
                    op.b = copy;
                }
            }
        }
        let mut q = edits.build()?;
        let mut delta = last.cost + self.minimum.iter().sum::<i32>()
            - self.original
            - self.removal.iter().flatten().map(|r| r.rebate).sum::<i32>();
        if fees.iter().sum::<i32>() != delta || q.score() as i32 != p.trace.p.score() as i32 + delta
        {
            return Err("retimed input price mismatch".into());
        }
        if self.removal[0].is_some_and(|r| r.share.is_some()) {
            report["pressure"] = json!(last.pressure);
        }
        let mut fusion = None;
        if let Some(f) = self.removal[0].and_then(|r| r.fold) {
            let want = p.groups.tags[f.first] | p.groups.tags[f.second];
            if let Some(v) = q.tags()?.iter().position(|&t| t == want) {
                fusion = Some((v, q.tiers[v]));
            }
            if self.fold_bits != 0 && fusion.is_none_or(|(_, z)| z >= f.level) {
                return Err("paired terms did not merge in a cheaper tier".into());
            }
        }
        if let Some([a, b]) = self.removal[0].and_then(|r| r.pool) {
            let changed = sutro16::flow::pooled::assign(&mut q, a, b, 0, 0)?;
            let price = q.score() as i32 - p.trace.p.score() as i32;
            report["pool"] =
                json!({"tiers":[a,b],"changed":changed,"before":delta,"delta":price-delta});
            delta = price;
        }
        if let Some((v, z)) = fusion {
            report["fusion"] = json!([v, z, q.tiers[v]]);
        }
        if q.verify()? as i32 != p.trace.p.score() as i32 + delta {
            return Err("pooled assignment price mismatch".into());
        }
        q.addresses()?;
        classify(p, &q, report)?;
        if let Some(t) = route {
            report["delivery"] = json!(&delivery[..t.terms().len()]);
        }
        report["delta"] = json!(delta);
        report["fees"] = json!(fees);
        report["shifts"] = json!(shifts);
        report["redirects"] = json!(redirects);
        if self.residents.is_some() {
            report["exchanges"] = json!(exchanges);
        }
        if self.capture.copies[0].forward {
            report["forwarded"] = json!(forwarded);
        }
        report["usage"] = json!(uses);
        report["order"] = json!(order
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| (i != j).then_some([i, j]))
            .collect::<Vec<_>>());
        Ok(q)
    }
}
/// A subsequent repair may put back a sum transfer removed during
/// scheduling. Record all such instructions on the final IR.
pub fn final_relays(q: &Program) -> Result<Value, String> {
    let tags = q.tags()?;
    let mut list = Vec::new();
    for (i, op) in q.ops.iter().enumerate() {
        let v = i + N;
        if op.code == sutro16::Code::Copy && tags[v] >> 31 == 0 {
            list.push([
                v,
                op.a,
                (tags[v] >> 16) as usize,
                q.tiers[op.a],
                q.tiers[v],
                tags[v] as u16 as usize,
            ]);
        }
    }
    Ok(json!(list))
}

pub fn search(
    p: &Problem,
    [r, s]: [usize; 2],
    c: joint::Limits,
    motion: Motion,
    refetch: bool,
) -> Result<(Option<Program>, Value), String> {
    let (_, rows) = decode(r)?;
    let (_, cols) = decode(s)?;
    if r >= 256 || s < 256 || c.width == 0 || !c.hold || motion.slide == 0 {
        return Err(
            "live inputs require a pair on each axis, positive width, motion and fixed labels"
                .into(),
        );
    }
    let outputs = std::array::from_fn(|i| 16 * rows[i / 2] + cols[i % 2]);
    let (q, mut report) = group(p, outputs, c, motion, refetch)?;
    report["crossed"] = json!([r, s - 256]);
    Ok((q, report))
}

/// Collections of four distinct outputs. "Lines" uses complete
/// combinations along a row or column, respecting the original groups
/// of rows and columns unless the wider search is requested. "Near"
/// starts at a multiplication and takes the next four different labels.
pub fn groups(
    p: &Problem,
    kind: &str,
    wide: bool,
    band: [usize; 2],
) -> Result<Vec<[usize; 4]>, String> {
    let mut keys = std::collections::BTreeSet::new();
    if kind == "near" {
        let mut order = vec![0; 4096];
        for (u, &rank) in p.groups.ranks.iter().enumerate() {
            order[rank] = u / 16;
        }
        for start in band[0]..band[1].min(4096) {
            let mut ids = [0; 4];
            let mut len = 0;
            for &id in &order[start..] {
                if !ids[..len].contains(&id) {
                    ids[len] = id;
                    len += 1;
                    if len == 4 {
                        ids.sort_unstable();
                        keys.insert(ids);
                        break;
                    }
                }
            }
        }
    } else if kind == "lines" {
        for transpose in [false, true] {
            let section = |v: usize| if transpose { (v / 5).min(2) } else { v / 8 };
            for d in 3..16 {
                for a in 0..d - 2 {
                    if !wide && section(a) != section(d) {
                        continue;
                    }
                    for b in a + 1..d - 1 {
                        for c in b + 1..d {
                            for line in 0..16 {
                                let group = [a, b, c, d].map(|j| {
                                    if transpose {
                                        j * 16 + line
                                    } else {
                                        line * 16 + j
                                    }
                                });
                                if group.iter().any(|&g| {
                                    (0..16).any(|k| {
                                        (band[0]..band[1]).contains(&p.groups.ranks[16 * g + k])
                                    })
                                }) {
                                    keys.insert(group);
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        return Err("choose --groups lines or near".into());
    }
    Ok(keys.into_iter().collect())
}

pub fn group(
    p: &Problem,
    outputs: [usize; 4],
    c: joint::Limits,
    motion: Motion,
    refetch: bool,
) -> Result<(Option<Program>, Value), String> {
    if c.width == 0
        || !c.hold
        || motion.slide == 0
        || outputs[3] >= 256
        || outputs.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(
            "select four different outputs in increasing order for a fixed-label lifetime search"
                .into(),
        );
    }
    evaluate(p, outputs, c, motion, refetch, [None, None])
}
fn evaluate(
    p: &Problem,
    outputs: [usize; 4],
    c: joint::Limits,
    motion: Motion,
    refetch: bool,
    removal: [Option<Removal>; 2],
) -> Result<(Option<Program>, Value), String> {
    let plan = Plan::build(p, &outputs, c, motion, refetch, removal);
    let mut stats = Stats::default();
    let path = plan.solve(c, motion.either, &mut stats);
    let mut report = json!({"outputs":outputs,"edges":stats.edges,"peak":stats.peak,"discarded":stats.discarded,"discount":plan.minimum.iter().sum::<i32>()});
    if let Some(residents) = &plan.residents {
        report["residents"] = json!(residents.count);
    }
    if let Some(prices) = plan.prices {
        report["prices"] = json!(prices);
    }
    if let Some(r) = removal[0] {
        if let Some(f) = r.fold {
            report["fold"] = json!(f.fields());
        }
        if r.external {
            report["outside_users"] = json!(plan.capture.copies[0].fixed);
        }
        if let Some(first) = r.trigger {
            report["birth"] = json!([r.copy, r.parent, first]);
        } else {
            report["removed"] = json!([r.copy, r.parent]);
        }
        report["raw_delta"] = json!(r.delta);
        if let Some(s) = removal[1] {
            report["partner"] = json!([s.copy, s.parent]);
            if plan.capture.siblings {
                report["siblings"] = json!(true);
            }
            if r.separate {
                report["ranks"] = json!([r.rank, s.rank]);
            }
            let mut delta = r.delta + s.delta;
            if plan.capture.fork {
                delta += (p.groups.lives[s.copy].2 as i32 - 1) * (r.rebate - s.rebate);
                report["forked"] = json!(true);
            }
            report["raw_delta"] = json!(delta);
            report["second_outside_users"] = json!(plan.capture.copies[1].fixed);
        }
    }
    let q = path
        .map(|path| plan.replay(p, outputs, &path, &mut report))
        .transpose()?;
    let relays = relay::Relay::labels(removal);
    if !relays.is_empty() {
        report["relays"] = json!(relay::Relay::describe(&p.trace.p, &p.groups.tags, &relays));
        if let Some(q) = &q {
            let retained = relay::Relay::describe(q, &q.tags()?, &relays);
            if plan.retire != 0 && !retained.is_empty() {
                return Err("sum relay survived its removal".into());
            }
            report["remaining_relays"] = json!(retained);
        }
    }
    let q = q.filter(|v| v.score() <= p.trace.p.score() + c.budget as usize);
    Ok((q, report))
}

#[cfg(test)]
mod tests;
