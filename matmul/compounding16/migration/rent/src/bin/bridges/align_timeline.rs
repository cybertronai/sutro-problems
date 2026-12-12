//! Compress the old timeline at mobile reads, load slots and all cuts
//! at which a variable suffix joins its fixed prefix. Only the smallest
//! available capacity between consecutive events can bind.
use super::turn::Turn;
use super::{super::align_lines::footprint::RangeMin, Code, Config, Index, Key, Mask, N};
use crate::Z;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub(super) struct Task(pub [usize; 4], pub Option<usize>, pub Option<Turn>);
impl Task {
    fn place(self, at: usize) -> usize {
        self.2.map_or(at, |turn| turn.location(at))
    }
    fn source(self, at: usize) -> usize {
        self.2.map_or(at, |turn| turn.source(at))
    }
    pub fn lines(self) -> impl Iterator<Item = usize> {
        std::iter::once(self.0[1]).chain(self.1)
    }
    pub fn ids(self) -> Vec<usize> {
        let mut v = self.0.to_vec();
        v.extend(self.1);
        if let Some(t) = self.2 {
            v.extend([t.a, t.b]);
            v.extend(t.third);
            v.push(t.length);
            if t.ends[0] != 0 {
                v.extend(t.ends.into_iter().take(2 + usize::from(t.third.is_some())));
            }
        }
        v
    }
}
#[derive(Clone, Copy)]
pub(super) struct Family {
    pub first: usize,
    pub count: usize,
    pub owner: usize,
}
#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub v: usize,
    pub index: usize,
    pub flex: bool,
    pub group: Family,
    pub tier: usize,
}
#[derive(Default)]
pub(super) enum Event {
    #[default]
    Boundary,
    Exterior {
        name: usize,
        options: Vec<Slot>,
    },
    Load {
        name: usize,
        group: Family,
        tiers: Vec<usize>,
        old: usize,
        flex: bool,
        choices: Vec<Vec<Slot>>,
    },
    Product {
        offset: usize,
        bit: u32,
        old: usize,
        later: bool,
        exchange: bool,
        reverse: bool,
        choices: [Vec<(Slot, Slot)>; 2],
    },
}
#[derive(Default)]
pub(super) struct Layer {
    pub cut: usize,
    pub kind: Event,
    pub expire: Mask,
    pub expire_side: u128,
    pub required: Mask,
    pub must: u32,
    pub reference: Key,
    forbidden: Mask,
    ready: Mask,
    necessary: u32,
    constraints: Vec<(Mask, u32)>,
}
impl Layer {
    pub fn permits(&self, live: Mask) -> bool {
        !live.intersects(self.forbidden)
            && (self.necessary == 0 || self.ready.count(live) == self.necessary)
            && self.constraints.iter().all(|&(m, n)| m.count(live) <= n)
    }
}
pub(super) struct Schedule<'a, 'b> {
    pub t: &'a Index<'b>,
    pub c: &'a Config,
    min: RangeMin,
    pub products: [[usize; 16]; 256],
    aliases: Vec<Vec<usize>>,
    tail: Vec<[usize; 3]>,
    last_copy: Vec<usize>,
}
#[derive(Clone, Copy)]
struct Alias {
    v: usize,
    end: usize,
    label: usize,
    flex: bool,
    optional: bool,
    group: Family,
    tier: usize,
}
fn name(axis: usize, line: usize, k: usize) -> usize {
    if axis == 1 {
        16 * line + k
    } else {
        256 + 16 * k + line
    }
}
impl<'a, 'b> Schedule<'a, 'b> {
    pub fn new(t: &'a Index<'b>, c: &'a Config) -> Self {
        let mut aliases = vec![vec![]; N];
        for (v, &tag) in t.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[tag as usize % N].push(v);
            }
        }
        let mut products = [[0; 16]; 256];
        let mut last_copy = vec![0; t.tags.len()];
        let mut tail = vec![[0usize; 3]; t.tags.len()];
        for (at, o) in t.p.ops.iter().enumerate() {
            for v in std::iter::once(o.a).chain((o.code != Code::Copy).then_some(o.b)) {
                let [a, b, _] = tail[v];
                tail[v] = [at + 1, a, b];
            }
            if o.code == Code::Mul {
                let tag = t.tags[N + at];
                products[(tag >> 16) as usize][tag.trailing_zeros() as usize] = at;
            } else if o.code == Code::Copy {
                last_copy[o.a] = at + 1;
            }
        }
        Self {
            t,
            c,
            min: RangeMin::new(t),
            products,
            aliases,
            tail,
            last_copy,
        }
    }

    fn eligible(&self, at: usize, v: usize) -> bool {
        let (s, e, _) = self.t.lives[v];
        s <= at && at < e + self.c.align_gap
    }
    fn slots(
        &self,
        vars: &[Alias],
        range: std::ops::Range<usize>,
        cut: usize,
        label: usize,
        required: Option<usize>,
    ) -> Vec<Slot> {
        let mut options = vec![];
        let mut fixed = None;
        for i in range {
            let u = vars[i];
            let (start, stop) = if u.v >= self.t.tags.len() {
                (u.end, u.end + 2 * self.c.align_distance + 1)
            } else {
                let (s, e, _) = self.t.lives[u.v];
                (2 * s, 2 * (e + self.c.align_gap))
            };
            if (!u.flex && u.label != label)
                || (u.flex && self.c.align_dual == 1 && u.label / 2 != label / 2)
                || required.is_some_and(|x| x != u.v)
                || cut <= start
                || cut > stop
            {
                continue;
            }
            let x = Slot {
                v: u.v,
                index: if u.end < cut { i } else { usize::MAX },
                flex: u.flex,
                group: u.group,
                tier: u.tier,
            };
            if x.index == usize::MAX {
                let z = self.t.p.tiers[u.v];
                if fixed.is_none_or(|(t, _)| z < t) {
                    fixed = Some((z, x));
                }
            } else {
                options.push(x);
            }
        }
        if let Some((_, x)) = fixed {
            options.push(x);
        }
        options
    }

    pub fn build(&self, task: Task) -> Option<Vec<Layer>> {
        let [axis, line, k, l] = task.0;
        let t = self.t;
        let c = self.c;
        let labels = [k, l];
        let mut rows = BTreeMap::<usize, Layer>::new();
        let mut vars = vec![];
        let mut alias_sides = vec![];
        for (row, i) in task.lines().enumerate() {
            for (side, &key) in labels.iter().enumerate() {
                let label = 2 * row + side;
                for &v in &self.aliases[name(axis, i, key)] {
                    let mobile = v >= N && c.align_sweep >= 2;
                    let end = if c.align_sweep == 1 {
                        self.last_copy[v]
                    } else {
                        0
                    }
                    .max(t.lives[v].0);
                    let idx = vars.len();
                    let old = t.p.tiers[v];
                    let top = if mobile { c.align_flex } else { 0 };
                    let group = Family {
                        first: idx,
                        count: top + usize::from(old > top),
                        owner: alias_sides.len(),
                    };
                    for tier in std::iter::once(old).chain((1..=top).filter(|&z| z != old)) {
                        vars.push(Alias {
                            v,
                            end: 2 * end,
                            label,
                            flex: mobile && c.align_sweep >= 4,
                            optional: mobile && c.align_sweep >= 3,
                            group,
                            tier,
                        });
                    }
                    if mobile {
                        alias_sides.push(idx);
                    }
                }
            }
        }
        // Existing operations end on even cuts. Each odd cut before a
        // selected product offers one temporary. Omitting it leaves the
        // same old cut on both sides. Retaining it charges one source.
        if c.align_insert > 0 {
            for j in 0..16 {
                let output = if axis == 1 {
                    16 * line + j
                } else {
                    16 * j + line
                };
                for (label, &key) in labels.iter().enumerate() {
                    let cut = 2 * self.products[output][key] + 1;
                    let group = Family {
                        first: vars.len(),
                        count: c.align_insert,
                        owner: alias_sides.len(),
                    };
                    let v = t.tags.len() + 2 * j + label;
                    for tier in 1..=c.align_insert {
                        vars.push(Alias {
                            v,
                            end: cut,
                            label,
                            flex: true,
                            optional: true,
                            group,
                            tier,
                        });
                    }
                    alias_sides.push(group.first);
                }
            }
        }
        let count = vars.len();
        if alias_sides.len() > 64 {
            return None;
        }
        for idx in alias_sides {
            let u = vars[idx];
            let cut = u.end;
            let source = (c.align_mode & 1 != 0).then(|| t.p.ops[u.v - N].a);
            let choices = (0..2 * task.lines().count())
                .map(|label| self.slots(&vars, 0..count, cut, label, source))
                .collect();
            rows.entry(cut).or_default().kind = Event::Load {
                name: u.v,
                group: u.group,
                tiers: vars[idx..idx + u.group.count]
                    .iter()
                    .map(|x| x.tier)
                    .collect(),
                old: u.label,
                flex: u.flex,
                choices,
            };
        }
        let mut hit = false;
        for j in 0..16 {
            // An opposite alias can see one or both lines. Its fixed
            // prefix ends at the newest read outside these product slots.
            // At most two reads are mobile, so the last three suffice.
            let mut visits = Vec::with_capacity(2);
            for (row, i) in task.lines().enumerate() {
                let output = if axis == 1 { i * 16 + j } else { j * 16 + i };
                let pos = labels.map(|key| task.place(self.products[output][key]));
                let changed = c.align_mode & 2 == 0
                    && (c.align_span == 0
                        || t.rank[pos[0]].abs_diff(t.rank[pos[1]]) <= c.align_span);
                let mut primary = [0; 2];
                let mut opposite = [0; 2];
                for label in 0..2 {
                    let at = task.source(pos[label]);
                    hit |= (c.low..c.high).contains(&t.rank[at]);
                    let op = t.p.ops[at];
                    let key = name(axis, i, labels[label]);
                    let (a, b) = if t.tags[op.a] as usize % N == key {
                        (op.a, op.b)
                    } else {
                        (op.b, op.a)
                    };
                    primary[label] = a;
                    opposite[label] = b;
                    debug_assert_eq!(t.tags[b] as usize % N, name(3 - axis, j, labels[label]));
                }
                visits.push((row, pos, changed, primary, opposite));
            }
            let from = vars.len();
            for (label, &key) in labels.iter().enumerate() {
                for &v in &self.aliases[name(3 - axis, j, key)] {
                    if !visits.iter().any(|&(_, pos, changed, _, _)| {
                        self.eligible(pos[label], v)
                            || task.2.is_some() && self.eligible(task.source(pos[label]), v)
                            || (changed && self.eligible(pos[1 - label], v))
                    }) {
                        continue;
                    }
                    let born = t.lives[v].0;
                    let end = self.tail[v]
                        .into_iter()
                        .find(|&time| {
                            !visits
                                .iter()
                                .any(|&(_, pos, _, _, _)| task.source(pos[label]) + 1 == time)
                        })
                        .unwrap_or(0)
                        .max(born);
                    vars.push(Alias {
                        v,
                        end: 2 * end,
                        label,
                        flex: false,
                        optional: false,
                        group: Family {
                            first: vars.len(),
                            count: 1,
                            owner: 0,
                        },
                        tier: t.p.tiers[v],
                    });
                }
            }
            for (row, pos, changed, primary, opposite) in visits {
                let offset = 2 * row;
                for old in 0..2 {
                    let at = pos[old];
                    let cut = 2 * (at + 1);
                    let choices = std::array::from_fn(|label| {
                        if !changed && label != old {
                            return vec![];
                        }
                        let a = (c.align_mode & 1 != 0).then_some(primary[label]);
                        let b = (c.align_mode & 4 != 0).then_some(opposite[label]);
                        let left = self.slots(&vars, 0..count, cut, offset + label, a);
                        let right = self.slots(&vars, from..vars.len(), cut, label, b);
                        left.into_iter()
                            .flat_map(|x| right.iter().map(move |&y| (x, y)))
                            .collect()
                    });
                    rows.entry(cut).or_default().kind = Event::Product {
                        offset,
                        bit: 1 << (16 * row + j),
                        old,
                        later: at > pos[1 - old],
                        exchange: changed,
                        reverse: t.p.ops[task.source(at)].a != primary[old],
                        choices,
                    };
                }
            }
        }
        if let Some(m) = task.2.filter(|_| c.align_spare > 0) {
            self.exterior(m, &mut rows, &mut vars);
        }
        if !hit || vars.len() > 512 {
            return None;
        }
        self.layers(rows, vars, task.2)
    }

    /// A transpose can create a deficit at an arithmetic release cut
    /// that no raw supplier can repair. Choose short exterior intervals
    /// overlapping those cuts and delay assigning each until its read.
    fn exterior(&self, m: Turn, rows: &mut BTreeMap<usize, Layer>, vars: &mut Vec<Alias>) {
        let t = self.t;
        let width = self.c.align_spare;
        let first = m.a;
        let last = m.b.max(m.third.unwrap_or(0)) + m.length;
        let mobile = |i: usize| {
            [m.a, m.b]
                .into_iter()
                .chain(m.third)
                .any(|s| i >= s && i < s + m.length)
        };
        let shifts = m.deltas(t);
        let mut candidates = vec![];
        // Moved packet tails are born at their new location and die
        // at the old consumer. External inputs to a moved add have the
        // opposite dependency, keeping their birth but changing death.
        if self.c.align_carry != 0 {
            for src in [m.a, m.b].into_iter().chain(m.third) {
                let dst = m.location(src);
                if self.c.align_carry & 2 != 0 {
                    let v = N + src + m.length - 1;
                    let born = dst + m.length;
                    let end = t.lives[v].1;
                    candidates.push((i16::MIN, 0, end - born, t.p.tiers[v], end - 1, v, born));
                }
                if self.c.align_carry & 1 != 0 {
                    for d in 1..m.length {
                        let op = t.p.ops[src + d];
                        let v = if op.a == N + src + d - 1 { op.b } else { op.a };
                        let born = t.lives[v].0;
                        let end = dst + d + 1;
                        candidates.push((
                            i16::MIN + 1,
                            0,
                            end - born,
                            t.p.tiers[v],
                            end - 1,
                            v,
                            born,
                        ));
                    }
                }
            }
        }
        for read in first.saturating_sub(3)..(last + 40).min(t.p.ops.len()) {
            let op = t.p.ops[read];
            if op.code == Code::Mul || mobile(read) {
                continue;
            }
            let inputs = std::iter::once(op.a).chain((op.code == Code::Add).then_some(op.b));
            for v in inputs {
                if v < N || t.tags[v] >> 31 != 0 || mobile(v - N) || t.p.tiers[v] > width {
                    continue;
                }
                let (s, e, w) = t.lives[v];
                if s > last + 3 || w != 1 {
                    continue;
                }
                debug_assert_eq!(e, read + 1);
                let z = t.p.tiers[v];
                let mut free = 0i16;
                let mut lowest = 0i16;
                for &(cut, ref delta) in &shifts {
                    let when = cut / 2;
                    if when >= e {
                        break;
                    }
                    free += delta[z];
                    if when < s {
                        lowest = free;
                    } else {
                        lowest = lowest.min(free);
                    }
                }
                let near = [m.a, m.b]
                    .into_iter()
                    .chain(m.third)
                    .map(|p| {
                        if e <= p {
                            p + 1 - e
                        } else {
                            s.saturating_sub(p + m.length)
                        }
                    })
                    .min()
                    .unwrap();
                // Give priority to a tier that loses capacity, then a
                // short nearby interval. Do not select two definitions
                // consumed at one operation.
                candidates.push((lowest.min(0), near, (e - s).min(64), z, read, v, s));
            }
        }
        candidates.sort_unstable();
        let mut count = 0;
        for (_, _, _, z, read, v, born) in candidates {
            let cut = 2 * (read + 1);
            let e = rows.entry(cut).or_default();
            if !matches!(e.kind, Event::Boundary) {
                continue;
            }
            let group = Family {
                first: vars.len(),
                count: width + usize::from(z > width),
                owner: 0,
            };
            let mut options = vec![];
            for tier in std::iter::once(z).chain((1..=width).filter(|&x| x != z)) {
                options.push(Slot {
                    v,
                    index: vars.len(),
                    flex: false,
                    group,
                    tier,
                });
                vars.push(Alias {
                    v,
                    end: 2 * born,
                    label: 0,
                    flex: false,
                    optional: false,
                    group,
                    tier,
                });
            }
            e.kind = Event::Exterior { name: v, options };
            count += 1;
            if count == self.c.align_room {
                break;
            }
        }
    }

    fn layers(
        &self,
        mut rows: BTreeMap<usize, Layer>,
        vars: Vec<Alias>,
        turn: Option<Turn>,
    ) -> Option<Vec<Layer>> {
        let t = self.t;
        let mut shifts = turn.map_or_else(Vec::new, |m| m.deltas(t));
        // These predecessor intervals now have dynamic end points.
        // Remove the static shift because the old full suffix becomes
        // free and the state reserves its replacement through the new end.
        if self.c.align_carry & 1 != 0 {
            for (&cut, layer) in &rows {
                if let Event::Exterior { name, .. } = layer.kind {
                    let old = 2 * t.lives[name].1;
                    if old != cut {
                        let mut free = [0i16; Z];
                        free[t.p.tiers[name]] = 1;
                        shifts.push((old, free));
                        shifts.push((cut, free.map(|x| -x)));
                    }
                }
            }
            shifts.sort_unstable_by_key(|x| x.0);
        }
        for (cut, _) in &shifts {
            rows.entry(*cut).or_default();
        }
        let mut shifts = shifts.into_iter().peekable();
        let mut delta = [0i16; Z];
        let last = *rows.last_key_value()?.0;
        for (i, u) in vars.iter().enumerate() {
            if u.end == 0 || u.end > last {
                continue;
            }
            let e = rows.entry(u.end).or_default();
            e.expire.insert(i);
            if u.flex {
                e.expire_side |= 3 << (2 * u.group.owner);
            }
            if !u.optional && u.end == 2 * t.lives[u.v].0 {
                e.required.insert(i);
                e.must += u32::from(i == u.group.first);
            }
        }
        let mut horizon: [Vec<(Mask, u32)>; Z] = std::array::from_fn(|_| vec![]);
        let mut earliest = vec![usize::MAX; vars.len()];
        if self.c.align_look & 2 != 0 {
            // A copy with no fixed readers has to be in use by the
            // earliest slot that could possibly receive its value.
            for (&cut, layer) in &rows {
                let mut offer = |x: Slot| {
                    if x.index != usize::MAX {
                        earliest[x.index] = earliest[x.index].min(cut);
                    }
                };
                match &layer.kind {
                    Event::Boundary => (),
                    Event::Exterior { options, .. } => {
                        for &x in options {
                            offer(x);
                        }
                    }
                    Event::Load { choices, .. } => {
                        for &x in choices.iter().flatten() {
                            offer(x);
                        }
                    }
                    Event::Product { choices, .. } => {
                        for &(x, y) in choices.iter().flatten() {
                            offer(x);
                            offer(y);
                        }
                    }
                }
            }
        }
        let mut layers = Vec::with_capacity(rows.len());
        let mut start = 0;
        for (cut, mut layer) in rows {
            layer.cut = cut;
            let mut freed = [0u32; Z];
            let mut through = [Mask::default(); Z];
            for (i, u) in vars.iter().enumerate() {
                if u.end >= cut {
                    continue;
                }
                let z = u.tier;
                through[z].insert(i);
                if i == u.group.first && u.v < t.tags.len() && cut <= 2 * t.lives[u.v].1 {
                    freed[z] += 1;
                    layer.reference.live.insert(i);
                    if u.flex {
                        layer.reference.side |= (u.label as u128) << (2 * u.group.owner);
                    }
                }
                if self.c.align_look & 2 != 0
                    && !u.optional
                    && u.end == 2 * t.lives[u.v].0
                    && cut <= earliest[i]
                {
                    layer.ready.insert(i);
                    layer.necessary += u32::from(i == u.group.first);
                }
            }
            // A suffix already paid for at this layer also occupies
            // every preceding cut down to its base. The sets of suffixes
            // crossing successive cuts are nested for each tier.
            for (z, &m) in through.iter().enumerate().skip(1) {
                let variables = m.count(m);
                if variables == 0 && delta[z] >= 0 {
                    continue;
                }
                let list = &mut horizon[z];
                if self.c.align_look & 1 == 0 {
                    list.clear();
                }
                let adjustment = freed[z] as i32 + delta[z] as i32;
                if adjustment < variables as i32 {
                    let allowance = adjustment + self.min.get(z, start / 2, cut.div_ceil(2)) as i32;
                    if allowance < 0 {
                        return Some(Vec::new());
                    }
                    let available = allowance as u32;
                    if available < variables {
                        while list.last().is_some_and(|&(_, cap)| cap >= available) {
                            list.pop();
                        }
                        if list.last().is_none_or(|&(old, _)| old != m) {
                            list.push((m, available));
                        }
                    }
                }
                for &(bits, available) in list.iter() {
                    if available == 0 {
                        for (dst, src) in layer.forbidden.0.iter_mut().zip(bits.0) {
                            *dst |= src;
                        }
                    } else {
                        layer.constraints.push((bits, available));
                    }
                }
            }
            debug_assert!(turn.is_some() || layer.permits(layer.reference.live));
            while shifts.peek().is_some_and(|x| x.0 == cut) {
                for (v, d) in delta.iter_mut().zip(shifts.next().unwrap().1) {
                    *v += d;
                }
            }
            layers.push(layer);
            start = cut;
        }
        if self.c.align_look & 4 != 0 {
            let mut allowed = u32::MAX;
            for e in &mut layers {
                let permitted = |x: Slot| x.index == usize::MAX || !e.forbidden.contains(x.index);
                match &mut e.kind {
                    Event::Boundary => (),
                    Event::Exterior { options, .. } => options.retain(|&x| permitted(x)),
                    Event::Load { choices, .. } => {
                        for options in choices {
                            options.retain(|&x| permitted(x));
                        }
                    }
                    Event::Product {
                        choices, bit, old, ..
                    } => {
                        for options in choices.iter_mut() {
                            options.retain(|&(x, y)| permitted(x) && permitted(y));
                        }
                        if choices[1 - *old].is_empty() {
                            allowed &= !*bit;
                        }
                    }
                }
            }
            for e in &mut layers {
                if let Event::Product { bit, exchange, .. } = &mut e.kind {
                    *exchange &= allowed & *bit != 0;
                }
            }
        }
        Some(layers)
    }
}
