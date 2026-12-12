//! Paired reductions at one opposite line. The first occurrence of k
//! chooses a destination, and the second must go to the other destination.
//! Thus every two terms belonging to the same destination can be added,
//! even if their original reductions had different shapes.
use super::{Price, Settings};
use crate::{
    duplex::{Edits, Trace},
    phase::Axis,
    surface::{Catalog, Prefix},
};
use std::collections::HashMap;
use sutro16::{Code, Op, Program};

const N: usize = 512;
const LIMIT: usize = 10;
const INF: i32 = 1 << 20;
const SKIP: usize = usize::MAX;

pub(super) struct Groups {
    pub(super) tags: Vec<u32>,
    pub(super) lives: Vec<(usize, usize, usize)>,
    dots: Vec<Vec<usize>>,
    pub(super) occurrences: Vec<usize>,
    pub(super) ranks: Vec<usize>,
}
impl Groups {
    pub fn new(p: &Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let mut dots = vec![vec![]; 256];
        let lives = p.lives();
        for (v, &(_, _, reads)) in lives.iter().enumerate().skip(N) {
            let t = tags[v];
            if t >> 31 == 0 {
                if reads != 1 {
                    return Err(format!("expected single-use reduction at {v}"));
                }
                dots[(t >> 16) as usize].push(v)
            }
        }
        let mut occurrences = vec![0; 4096];
        let mut ranks = vec![0; 4096];
        let mut rank = 0;
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Mul {
                continue;
            }
            let tag = tags[i + N];
            let u = (tag >> 16) as usize * 16 + (tag as u16).trailing_zeros() as usize;
            if occurrences[u] != 0 {
                return Err("repeated elementary product".into());
            }
            occurrences[u] = i + N;
            ranks[u] = rank;
            rank += 1;
        }
        if rank != 4096 {
            return Err("missing elementary products".into());
        }
        Ok(Self {
            tags,
            lives,
            dots,
            occurrences,
            ranks,
        })
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Product { bit: u16, owner: u8 },
    Join,
    Copy,
    Fold,
}

#[derive(Clone, Copy)]
struct Event {
    // Operations with after=true are inserted just after an old product.
    v: usize,
    after: bool,
    kind: Kind,
    can_copy: bool,
    can_add: bool,
    optional: bool,
    cap: [u8; 32],
    tiers: u32,
    open: u16,
    future: usize,
    spare: usize,
}
#[derive(Clone, Copy)]
struct Step<L = u64> {
    live: L,
    mask: u16,
    cost: i32,
    left: usize,
    right: usize,
    inserted: usize,
}
#[inline]
fn length(x: u64) -> usize {
    (64 - x.leading_zeros() as usize).div_ceil(6)
}
#[inline]
fn token(x: u64, i: usize) -> u8 {
    ((x >> (i * 6)) & 63) as u8
}
#[inline]
fn take(x: u64, i: usize) -> u64 {
    let mask = (1u64 << (6 * i)) - 1;
    (x & mask) | ((x >> 6) & !mask)
}
#[inline]
fn push(x: u64, i: usize, u: u8) -> u64 {
    let mask = (1u64 << (6 * i)) - 1;
    (x & mask) | ((x & !mask) << 6) | ((u as u64) << (6 * i))
}
/// A multiset of (tier, output) tokens. A pair needs six bits per
/// token. A four-output intersection uses seven bits per token.
trait Tokens: Copy {
    const OWNERS: u8;
    const MAX: usize;
    fn len(self) -> usize;
    fn get(self, i: usize) -> u8;
    fn remove(self, i: usize) -> Self;
    fn insert(self, i: usize, u: u8) -> Self;
}
impl Tokens for u64 {
    const OWNERS: u8 = 2;
    const MAX: usize = LIMIT;
    fn len(self) -> usize {
        length(self)
    }
    fn get(self, i: usize) -> u8 {
        token(self, i)
    }
    fn remove(self, i: usize) -> Self {
        take(self, i)
    }
    fn insert(self, i: usize, u: u8) -> Self {
        push(self, i, u)
    }
}
impl Event {
    /// Each live token is a tier and a logical output number. Products
    /// already assigned to the same output always have disjoint support.
    #[inline]
    fn options<L: Tokens>(
        &self,
        live: L,
        mask: u16,
        fixed: Option<u16>,
        emit: impl FnMut(Step<L>),
    ) {
        self.options_marked(live, mask, fixed, 0, emit);
    }
    #[inline]
    fn options_marked<L: Tokens>(
        &self,
        live: L,
        mask: u16,
        fixed: Option<u16>,
        marks: u32,
        mut emit: impl FnMut(Step<L>),
    ) {
        let duplicate = |i: usize| {
            live.get(i - 1) == live.get(i) && ((marks >> (i - 1)) ^ (marks >> i)) & 1 == 0
        };
        let n = live.len();
        let mut offer = |base: L, owner: Option<u8>, next_mask: u16, left: usize, right: usize| {
            let len = base.len();
            let held = len + usize::from(owner.is_some());
            if held > L::MAX
                || held + self.future > self.spare + L::OWNERS as usize
                || held + self.future < L::OWNERS as usize
            {
                return;
            }
            let mut available = self.tiers;
            let mut slots = self.cap;
            for i in 0..len {
                let z = (base.get(i) / L::OWNERS) as usize;
                if slots[z] == 0 {
                    return;
                }
                slots[z] -= 1;
                if slots[z] == 0 {
                    available &= !(1 << z);
                }
            }
            if let Some(c) = owner {
                let mut at = 0;
                while available != 0 {
                    let z = available.trailing_zeros();
                    available &= available - 1;
                    let dest = (z as u8 * L::OWNERS) + c;
                    while at < len && base.get(at) < dest {
                        at += 1;
                    }
                    emit(Step {
                        live: base.insert(at, dest),
                        mask: next_mask,
                        cost: z as i32,
                        left,
                        right,
                        inserted: at,
                    })
                }
            } else {
                emit(Step {
                    live: base,
                    mask: next_mask,
                    cost: 0,
                    left,
                    right,
                    inserted: SKIP,
                })
            }
        };
        if let Kind::Product { bit, owner } = self.kind {
            if let Some(f) = fixed {
                let v = u8::from(f & bit != 0);
                offer(live, Some(owner ^ v), mask, SKIP, SKIP);
            } else if self.open & bit != 0 {
                let v = u8::from(mask & bit != 0);
                offer(live, Some(owner ^ v), mask, SKIP, SKIP);
            } else {
                offer(live, Some(owner), mask, SKIP, SKIP);
                // Reversing every destination just exchanges the two outputs.
                if bit != 1 << 15 {
                    offer(live, Some(owner ^ 1), mask | bit, SKIP, SKIP);
                }
            }
            return;
        }
        if self.optional {
            offer(live, None, mask, SKIP, SKIP);
        }
        for i in 0..n {
            let a = live.get(i);
            if i > 0 && duplicate(i) {
                continue;
            }
            if self.can_copy {
                offer(live.remove(i), Some(a % L::OWNERS), mask, i, SKIP);
            }
            if self.can_add {
                for j in i + 1..n {
                    let b = live.get(j);
                    if (a ^ b) % L::OWNERS != 0 || j > i + 1 && duplicate(j) {
                        continue;
                    }
                    offer(live.remove(j).remove(i), Some(a % L::OWNERS), mask, i, j);
                }
            }
        }
    }
}

pub(super) struct Pair {
    outputs: [usize; 2],
    events: Vec<Event>,
    initial: i32,
    unsupported: bool,
    pub peak: usize,
}
impl Pair {
    pub fn new(
        trace: &Trace,
        groups: &Groups,
        axis: Axis,
        pair: [usize; 2],
        other: usize,
        c: Settings,
    ) -> Self {
        Self::outputs(trace, groups, pair.map(|r| axis.out(r, other)), c)
    }
    fn outputs(trace: &Trace, groups: &Groups, outputs: [usize; 2], c: Settings) -> Self {
        let (events, initial, peak, future, open) = Self::schedule(trace, groups, &outputs, c);
        Self {
            outputs,
            events,
            initial,
            unsupported: peak > LIMIT || future != 32 || open != 0,
            peak,
        }
    }
    fn schedule(
        trace: &Trace,
        groups: &Groups,
        outputs: &[usize],
        c: Settings,
    ) -> (Vec<Event>, i32, usize, usize, u16) {
        let p = &trace.p;
        let mut order = Vec::new();
        for (owner, &g) in outputs.iter().enumerate() {
            order.extend(groups.dots[g].iter().map(|&v| (v, owner as u8)));
        }
        order.sort_unstable();
        let initial = order.iter().map(|&(v, _)| p.tiers[v] as i32).sum();
        let mut events = Vec::new();
        let mut booked = [0u8; 32];
        let mut open = 0;
        let mut peak = 0;
        for (i, &(v, owner)) in order.iter().enumerate() {
            let op = p.ops[v - N];
            let kind = match op.code {
                Code::Mul => Kind::Product {
                    bit: groups.tags[v] as u16,
                    owner,
                },
                Code::Copy => {
                    booked[p.tiers[op.a]] -= 1;
                    Kind::Copy
                }
                Code::Add => {
                    booked[p.tiers[op.a]] -= 1;
                    booked[p.tiers[op.b]] -= 1;
                    Kind::Join
                }
            };
            booked[p.tiers[v]] += 1;
            peak = peak.max(booked.iter().copied().sum::<u8>() as usize);
            let at = v - N + 1;
            let stop = order.get(i + 1).map_or(trace.room.n, |&(u, _)| u - N + 1);
            let synthetic = if op.code == Code::Mul { c.folds } else { 0 };
            for j in 0..=synthetic {
                let after = j > 0;
                let kind = if after { Kind::Fold } else { kind };
                let mut cap = booked;
                let end = if j < synthetic { at + 1 } else { stop };
                for (z, q) in cap
                    .iter_mut()
                    .enumerate()
                    .take(c.sum_free.min(trace.room.k) + 1)
                    .skip(1)
                {
                    *q += trace.room.minimum(z, at, end, 2) as u8
                }
                let tiers = cap
                    .iter()
                    .enumerate()
                    .fold(0u32, |m, (z, &count)| m | (u32::from(count > 0) << z));
                let optional = after || op.code == Code::Copy || c.folds > 0;
                let can_add = after || op.code == Code::Add || c.folds > 0 && op.code == Code::Copy;
                let can_copy =
                    !after && (op.code == Code::Copy || c.relays && op.code == Code::Add);
                events.push(Event {
                    v,
                    after,
                    kind,
                    optional,
                    can_add,
                    can_copy,
                    cap,
                    tiers,
                    open,
                    future: 0,
                    spare: 0,
                });
                if let Kind::Product { bit, .. } = kind {
                    open ^= bit;
                }
            }
        }
        let mut spare = 0;
        let mut future = 0;
        for event in events.iter_mut().rev() {
            event.spare = spare;
            event.future = future;
            if matches!(event.kind, Kind::Product { .. }) {
                future += 1;
            } else if event.can_add {
                spare += 1;
            }
        }
        (events, initial, peak, future, open)
    }
    pub fn prices(&self, c: Settings) -> Price {
        let mut w = Walk::new(self, None, c.states);
        if self.unsupported || w.min(0, 0, 0) > self.initial || w.truncated {
            return Price::fallback(w.visits, 0);
        }
        let close = |e: &Event| match e.kind {
            Kind::Product { bit, .. } => e.open & bit,
            _ => 0,
        };
        let mut catalog = Catalog::new(self.events.iter().map(close));
        let mut current = vec![Prefix::new(0)];
        let mut forward = 0;
        for (i, e) in self.events.iter().enumerate() {
            forward += current.len();
            if forward > c.states * 8 || w.truncated {
                return Price::fallback(w.visits, forward);
            }
            let closed = close(e);
            for &st in &current {
                e.options(st.live, st.mask, None, |s| {
                    let cost = st.cost + s.cost;
                    if cost + w.min(i + 1, s.live, s.mask) > self.initial + c.slack {
                        return;
                    }
                    catalog.add(st, s.live, s.mask, cost, closed);
                });
            }
            catalog.advance(&mut current);
        }
        let masks = catalog.prices(current, self.initial);
        Price {
            masks,
            suffix: w.visits,
            forward,
            fallback: false,
        }
    }
    pub fn assign(&self, mask: u16, edits: &mut Edits, seed: u64) -> Result<i32, String> {
        self.emit(mask, edits, seed, &mut [])
    }
    pub(super) fn emit(
        &self,
        mask: u16,
        edits: &mut Edits,
        seed: u64,
        sites: &mut [usize],
    ) -> Result<i32, String> {
        let mut w = Walk::new(self, Some(mask), usize::MAX);
        let best = w.min(0, 0, 0);
        if best >= INF {
            return Err("missing reduction assignment".into());
        }
        let mut ids = Vec::new();
        let mut live = 0;
        for (i, e) in self.events.iter().enumerate() {
            let goal = w.min(i, live, 0);
            let mut choice = None;
            let mut tie = u64::MAX;
            let mut index = 0;
            e.options(live, 0, Some(mask), |s| {
                if s.cost + w.min(i + 1, s.live, 0) == goal {
                    let rank = if seed == 0 {
                        index
                    } else {
                        super::mix(seed ^ (i as u64 * 256 + index))
                    };
                    if rank < tie {
                        choice = Some(s);
                        tie = rank;
                    }
                    index += 1;
                }
            });
            let s = choice.ok_or("lost optimal reduction")?;
            s.apply(e, edits, &mut ids, sites.get_mut(i));
            live = s.live;
        }
        for (i, &v) in ids.iter().enumerate() {
            edits.q.outputs[self.outputs[(token(live, i) & 1) as usize]] = v
        }
        Ok(best - self.initial)
    }
}

impl<L> Step<L> {
    fn apply(&self, e: &Event, edits: &mut Edits, ids: &mut Vec<usize>, site: Option<&mut usize>) {
        let s = self;
        if s.inserted == SKIP {
            if !e.after {
                edits.drop[e.v] = true;
            }
            return;
        }
        let z = s.cost as usize;
        let v = if s.left != SKIP {
            let b = if s.right == SKIP {
                None
            } else {
                Some(ids.remove(s.right))
            };
            let a = ids.remove(s.left);
            let op = Op {
                code: if b.is_some() { Code::Add } else { Code::Copy },
                a,
                b: b.unwrap_or(a),
            };
            if e.after {
                let new = edits.q.tiers.len() + edits.inserted.len();
                edits.inserted.push((e.v + 1, op, z));
                new
            } else {
                edits.q.ops[e.v - N] = op;
                e.v
            }
        } else {
            let target = if e.after {
                let new = edits.q.tiers.len() + edits.inserted.len();
                edits.inserted.push((
                    e.v + 1,
                    Op {
                        code: Code::Mul,
                        a: 0,
                        b: 0,
                    },
                    z,
                ));
                new
            } else {
                e.v
            };
            if let Some(site) = site {
                *site = target;
            }
            target
        };
        if !e.after {
            edits.q.tiers[v] = z;
        }
        ids.insert(s.inserted, v);
    }
}

struct Walk<'a> {
    pair: &'a Pair,
    fixed: Option<u16>,
    cache: Vec<HashMap<(u64, u16), i32>>,
    visits: usize,
    cap: usize,
    truncated: bool,
}
impl<'a> Walk<'a> {
    fn new(pair: &'a Pair, fixed: Option<u16>, cap: usize) -> Self {
        Self {
            pair,
            fixed,
            cache: (0..pair.events.len()).map(|_| HashMap::new()).collect(),
            visits: 0,
            cap,
            truncated: false,
        }
    }
    fn min(&mut self, i: usize, live: u64, mask: u16) -> i32 {
        if i == self.pair.events.len() {
            return if length(live) == 2 && (token(live, 0) ^ token(live, 1)) & 1 != 0 {
                0
            } else {
                INF
            };
        }
        if self.truncated {
            return INF;
        }
        let event = self.pair.events[i];
        let mask = mask & event.open;
        if let Some(&v) = self.cache[i].get(&(live, mask)) {
            return v;
        }
        self.visits += 1;
        if self.visits > self.cap {
            self.truncated = true;
            return INF;
        }
        let mut best = INF;
        event.options(live, mask, self.fixed, |s| {
            best = best.min(s.cost + self.min(i + 1, s.live, s.mask))
        });
        self.cache[i].insert((live, mask), best);
        best
    }
}

impl Pair {
    pub(super) fn slots(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let mut rank = 0;
        let mut dst = 0;
        self.events.iter().map(move |e| {
            rank = if e.after {
                if e.v == dst {
                    rank + 1
                } else {
                    1
                }
            } else {
                0
            };
            dst = e.v;
            (e.v - N + 1, rank)
        })
    }
    pub(super) fn price(&self) -> i32 {
        self.initial
    }
    pub(super) fn reserve(&mut self, i: usize, live: u64) {
        let e = &mut self.events[i];
        e.cap = [0; 32];
        e.tiers = 0;
        for at in 0..length(live) {
            let z = token(live, at) / 2;
            e.cap[z as usize] += 1;
            e.tiers |= 1 << z;
        }
    }
    pub(super) fn enlarge(&mut self, i: usize, cap: [u8; 32], tiers: u32) {
        self.events[i].cap = cap;
        self.events[i].tiers = tiers;
    }
    pub(super) fn held(&self, i: usize) -> [u8; 32] {
        self.events[i].cap
    }
    pub(super) fn finish(&self, live: u64) -> bool {
        length(live) == 2 && (token(live, 0) ^ token(live, 1)) & 1 != 0
    }
    pub(super) fn transfer(
        &self,
        i: Option<usize>,
        live: u64,
        mask: u16,
        mut out: impl FnMut(u64, i32),
    ) {
        if let Some(i) = i {
            self.events[i].options(live, 0, Some(mask), |s| out(s.live, s.cost));
        } else {
            out(live, 0);
        }
    }
}
impl Pair {
    pub(super) fn fixed(&self, mask: u16, cap: usize) -> (Option<i32>, usize) {
        let mut w = Walk::new(self, Some(mask), cap);
        let price = w.min(0, 0, 0);
        (
            (!w.truncated && price < INF).then_some(price - self.initial),
            w.visits,
        )
    }
}

impl Pair {
    pub(super) fn request(&self, i: usize) -> u32 {
        if let Kind::Product { bit, .. } = self.events[i].kind {
            (bit as u32) << 16
        } else {
            0
        }
    }
    pub(super) fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.events.iter().filter(|e| !e.after).map(|e| e.v)
    }
    /// Offer an extra arithmetic event at a cut touched by an operand.
    /// The caller provides a pair whose capacities contain only the old
    /// arithmetic reservations. Idle slots are recomputed after insertion.
    pub(super) fn sites(
        &mut self,
        trace: &Trace,
        mut sites: Vec<usize>,
        free: usize,
        relays: bool,
    ) {
        sites.sort_unstable();
        sites.dedup();
        let first = self.events.first().unwrap().v;
        let last = self.events.last().unwrap().v;
        for v in sites {
            if v < first || v > last || self.events.iter().any(|e| e.v == v && e.after) {
                continue;
            }
            self.events.push(Event {
                v,
                after: true,
                kind: Kind::Fold,
                can_copy: relays,
                can_add: true,
                optional: true,
                cap: [0; 32],
                tiers: 0,
                open: 0,
                future: 0,
                spare: 0,
            });
        }
        self.events.sort_by_key(|e| (e.v, e.after));
        let mut cap = [0; 32];
        let mut open = 0;
        for e in &mut self.events {
            if !e.after {
                cap = e.cap;
            }
            e.cap = cap;
            e.open = open;
            if let Kind::Product { bit, .. } = e.kind {
                open ^= bit;
            }
            if relays && e.after {
                e.can_copy = true;
            }
        }
        let mut end = trace.room.n;
        let mut spare = 0;
        let mut future = 0;
        for e in self.events.iter_mut().rev() {
            let at = e.v - N + 1;
            for (z, q) in e
                .cap
                .iter_mut()
                .enumerate()
                .take(free.min(trace.room.k) + 1)
                .skip(1)
            {
                *q += trace.room.minimum(z, at, end.max(at + 1), 2) as u8;
            }
            e.tiers = e
                .cap
                .iter()
                .enumerate()
                .fold(0u32, |m, (z, &count)| m | (u32::from(count > 0) << z));
            e.spare = spare;
            e.future = future;
            if matches!(e.kind, Kind::Product { .. }) {
                future += 1;
            } else if e.can_add {
                spare += 1;
            }
            end = at + usize::from(e.after);
        }
    }
}

impl Pair {
    pub(super) fn scoped(
        trace: &Trace,
        groups: &Groups,
        outputs: [usize; 2],
        uses: [usize; 4],
        c: Settings,
    ) -> Self {
        let mut pair = Self::outputs(trace, groups, outputs, c);
        for event in &mut pair.events {
            if let Kind::Product { bit, .. } = &mut event.kind {
                *bit = 1 << uses.iter().position(|&v| v == event.v).unwrap_or(15);
            }
        }
        pair
    }
}

impl Pair {
    /// Replace the selected product events by optional arithmetic sites.
    /// Each site can also host a new product subject to its timing band.
    pub(super) fn mobilize(&mut self, old: &[usize], span: usize, relays: bool) -> Vec<u8> {
        let mut choices = Vec::new();
        for e in &mut self.events {
            if !e.after && old.contains(&e.v) {
                e.kind = Kind::Join;
                e.optional = true;
                e.can_add = true;
                e.can_copy = relays;
            }
            let mut terms = 0;
            if !matches!(e.kind, Kind::Product { .. }) {
                for (i, &site) in old.iter().enumerate() {
                    if e.v.abs_diff(site) <= span {
                        terms |= 1 << i;
                    }
                }
            }
            if terms > 0 {
                e.can_add = true;
            }
            choices.push(terms);
        }
        self.finalize();
        choices
    }
    pub(super) fn finalize(&mut self) {
        let mut spare = 0;
        let mut future = 0;
        for e in self.events.iter_mut().rev() {
            e.future = future;
            e.spare = spare;
            if matches!(e.kind, Kind::Product { .. }) {
                future += 1;
            } else if e.can_add {
                spare += 1;
            }
        }
    }
    pub(super) fn restore_labels(&mut self, groups: &Groups) {
        for e in &mut self.events {
            if let Kind::Product { bit, .. } = &mut e.kind {
                *bit = groups.tags[e.v] as u16;
            }
        }
    }
    pub(super) fn commit(&mut self, i: usize, owner: u8) {
        // The placement already selected the owner. Its label does not
        // change when another product uses the first mask bit.
        self.events[i].kind = Kind::Product { bit: 0, owner };
    }
    pub(super) fn mobile(
        &self,
        i: Option<usize>,
        live: u64,
        step: Transfer,
        mut out: impl FnMut(u64, i32),
    ) {
        let Transfer {
            owner,
            pending,
            mask,
            trade: [release, spend],
        } = step;
        let Some(i) = i else {
            out(live, 0);
            return;
        };
        let mut e = self.events[i];
        if release > 0 {
            e.cap[release] += 1;
            e.tiers |= 1 << release;
        }
        if spend > 0 {
            e.cap[spend] -= 1;
            if e.cap[spend] == 0 {
                e.tiers &= !(1 << spend);
            }
        }
        let need = pending.count_ones() as usize;
        if e.spare < need {
            return;
        }
        e.spare -= need;
        e.future += need;
        if let Some(owner) = owner {
            e.kind = Kind::Product { bit: 0, owner };
        }
        e.options(live, 0, Some(mask), |s| out(s.live, s.cost));
    }
}

pub(super) struct Transfer {
    pub owner: Option<u8>,
    pub pending: u8,
    pub mask: u16,
    pub trade: [usize; 2],
}

pub mod crossed;
