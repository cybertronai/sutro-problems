//! Resolve perpendicular grids at their 2 x 2 intersection. For each k
//! the four products must name four different destinations, even when
//! both the row and column coordinates change. Outside the intersection
//! the two sets of reduction pairs are disjoint.
use super::{Edits, Event, Kind, Pair, Step, Tokens};
use crate::weave::{
    decode,
    joint::{
        self,
        trellis::{Gate, Prefix},
    },
    mix,
    swap::Motion,
    Problem, Projection,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use sutro16::{Code, Program};

pub mod lifetimes;

impl Tokens for u128 {
    const OWNERS: u8 = 4;
    const MAX: usize = 18;
    fn len(self) -> usize {
        (128 - self.leading_zeros() as usize).div_ceil(7)
    }
    fn get(self, i: usize) -> u8 {
        ((self >> (7 * i)) & 127) as u8
    }
    fn remove(self, i: usize) -> Self {
        let mask = (1u128 << (7 * i)) - 1;
        (self & mask) | ((self >> 7) & !mask)
    }
    fn insert(self, i: usize, u: u8) -> Self {
        let mask = (1u128 << (7 * i)) - 1;
        (self & mask) | ((self & !mask) << 7) | ((u as u128) << (7 * i))
    }
}
#[derive(Clone, Copy)]
struct State {
    step: Step<u128>,
    occupied: u64,
    prefix: [Prefix; 2],
    cost: i32,
    parent: usize,
    progress: usize,
    pending: bool,
}
impl State {
    fn new() -> Self {
        Self {
            step: Step {
                live: 0,
                mask: 0,
                cost: 0,
                left: 0,
                right: 0,
                inserted: 0,
            },
            occupied: 0,
            prefix: [Prefix::default(); 2],
            cost: 0,
            parent: 0,
            progress: 0,
            pending: false,
        }
    }
    /// The gates for a reversed pair advance together when the second
    /// source fires. The pending member keeps both its bits until it fires.
    fn stage(&self) -> usize {
        2 * self.progress + usize::from(self.pending)
    }
    fn finish(&self, axes: usize) -> bool {
        let v = self.step.live;
        self.progress == 64
            && self.occupied == 0
            && v.len() == 4
            && (0..4).fold(0u8, |owners, i| owners | (1 << (v.get(i) & 3))) == 15
            && self.prefix.iter().filter(|p| p.novel).count() >= axes
    }
    fn priority(&self, salt: u64) -> (i32, u64, u64, u128, u64) {
        let v = self.step.live;
        let x = self.prefix[0].mask as u64 | ((self.prefix[1].mask as u64) << 32);
        let y = v as u64 ^ (v >> 64) as u64;
        (
            self.cost + 2 * v.len() as i32,
            mix(y ^ x.rotate_left(13) ^ self.occupied ^ salt),
            x,
            v,
            self.occupied,
        )
    }
}

/// Logical owners 0,1,2,3 encode the row in bit one and the column in
/// bit zero. The row choice depends on the original column, and vice versa.
fn bits(owner: u8, term: u16) -> [u32; 2] {
    [owner & 1, owner >> 1].map(|i| (term as u32) << (i * 16))
}
fn product(event: &mut Event, prefix: [Prefix; 2], occupied: u64) -> Option<u64> {
    let Kind::Product { owner, bit } = event.kind else {
        return Some(occupied);
    };
    let [a, b] = bits(owner, bit);
    let next = owner ^ (u8::from(a & prefix[0].mask != 0) << 1) ^ u8::from(b & prefix[1].mask != 0);
    let shift = 4 * bit.trailing_zeros();
    let location = 1u64 << (shift + next as u32);
    if occupied & location != 0 {
        return None;
    }
    event.kind = Kind::Product {
        owner: next,
        bit: 0,
    };
    let used = occupied | location;
    let block = 15u64 << shift;
    Some(if used & block == block {
        used ^ block
    } else {
        used
    })
}

#[derive(Default)]
struct Counts {
    edges: usize,
    collisions: usize,
    peak: usize,
    discarded: usize,
    delta: Option<i32>,
}

#[derive(Clone, Copy)]
struct Source {
    op: usize,
    first: usize,
    kind: Kind,
}
impl Source {
    fn new(
        p: &Problem,
        e: &Event,
        rows: [usize; 2],
        cols: [usize; 2],
        slide: usize,
    ) -> Option<Self> {
        let Kind::Product { bit, .. } = e.kind else {
            return None;
        };
        let k = bit.trailing_zeros() as usize;
        let mut first = e.v.saturating_sub(slide);
        // Keep the new read after the last possible input copy. Each of
        // the two reserved operand pairs may relabel any of its copies.
        // Advancing such a read only shortens its required lifetime.
        for id in rows
            .map(|r| 16 * r + k)
            .into_iter()
            .chain(cols.map(|j| 256 + 16 * k + j))
        {
            for (at, _, product) in p.trace.uses(id) {
                if !product && at < e.v {
                    first = first.max(at + 1);
                }
            }
        }
        Some(Self {
            op: e.v,
            first,
            kind: e.kind,
        })
    }
}
fn densify(
    events: &mut Vec<Event>,
    p: &Problem,
    sources: &[Source],
    dense: usize,
    free: usize,
    delay: usize,
) {
    let mut keys = std::collections::BTreeSet::new();
    for s in sources {
        let start = s.op.saturating_sub(dense).max(s.first).max(512);
        for at in start..s.op {
            keys.insert(at - 1);
        }
        let last = (s.op + delay.min(dense)).min(p.trace.p.tiers.len());
        // Also offer a synthetic site following each possible late read.
        for at in s.op..last {
            keys.insert(at);
        }
    }
    for e in events.iter().filter(|e| e.after) {
        keys.remove(&e.v);
    }
    for v in keys {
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
    events.sort_by_key(|e| (e.v, e.after));
    let mut held = [0; 32];
    for e in events.iter_mut() {
        if e.after {
            e.cap = held;
        } else {
            held = e.cap;
        }
    }
    let mut end = p.trace.room.n;
    for e in events.iter_mut().rev() {
        let start = e.v + 1 - 512;
        for (z, q) in e
            .cap
            .iter_mut()
            .enumerate()
            .take(free.min(p.trace.room.k) + 1)
            .skip(1)
        {
            *q += p.trace.room.minimum(z, start, end.max(start + 1), 2) as u8;
        }
        e.tiers = e
            .cap
            .iter()
            .enumerate()
            .fold(0u32, |mask, (z, &n)| mask | (u32::from(n != 0) << z));
        end = start + usize::from(e.after);
    }
}
struct Task {
    events: Vec<Event>,
    gates: [Vec<Gate>; 2],
    original: i32,
    c: joint::Limits,
    axes: usize,
    sources: Vec<Source>,
    mobile: bool,
    either: bool,
}
struct Schedule {
    steps: Vec<Step<u128>>,
    prefix: [Prefix; 2],
    order: Vec<usize>,
}
impl Task {
    fn solve(&self, stats: &mut Counts) -> Option<Schedule> {
        let mut layers = vec![vec![State::new()]];
        let mut cache = HashMap::<(u128, u64, u64, u64, u64, usize), usize>::new();
        for (t, e) in self.events.iter().enumerate() {
            let mut next = Vec::<State>::new();
            cache.clear();
            for (parent, p) in layers.last().unwrap().iter().enumerate() {
                let scheduled = matches!(e.kind, Kind::Product { .. });
                let allow_reverse =
                    self.either && !p.pending && p.progress + 1 < self.sources.len();
                // 0 is an arithmetic action, 1 takes the oldest source,
                // 2 takes its successor and marks the oldest as pending.
                for which in 0..=1 + usize::from(allow_reverse) {
                    let fire = which != 0;
                    let mut event = *e;
                    let pending = if fire { which == 2 } else { p.pending };
                    let progress = p.progress + usize::from(fire);
                    let gates_before = p.progress + usize::from(p.pending);
                    let gates_after = progress + usize::from(pending);
                    let decisions = gates_after - gates_before;
                    if !self.mobile {
                        if fire != scheduled {
                            continue;
                        }
                    } else {
                        let source = self.sources.get(p.progress - usize::from(p.pending));
                        if fire {
                            let Some(oldest) = source else {
                                continue;
                            };
                            let s = if pending {
                                &self.sources[p.progress + 1]
                            } else {
                                oldest
                            };
                            let at = e.v + usize::from(e.after);
                            if at < s.first || at > oldest.op || pending && e.v >= oldest.op {
                                continue;
                            }
                            event.kind = s.kind;
                        } else {
                            if source.is_some_and(|s| e.v >= s.op) {
                                continue;
                            }
                            event.kind = Kind::Join;
                            event.can_add = true;
                            event.can_copy = self.c.settings.relays || matches!(e.kind, Kind::Copy);
                            event.optional = true;
                        }
                        let remaining = self.events.len() - t - 1;
                        event.future = self.sources.len() - progress;
                        if remaining < event.future {
                            continue;
                        }
                        event.spare = remaining - event.future;
                    }
                    let options = if self.c.hold { 0 } else { (1 << decisions) - 1 };
                    let advance = |axis: usize, dx: usize| {
                        let mut q = p.prefix[axis];
                        for j in 0..decisions {
                            q = q.advance(
                                &self.gates[axis][gates_before + j],
                                dx & (1 << j) != 0,
                                self.axes == 2,
                            )?;
                        }
                        Some(q)
                    };
                    let open_bits = |axis: usize| {
                        let mut open = if gates_after == 0 {
                            0
                        } else {
                            self.gates[axis][gates_after - 1].open
                        };
                        if pending {
                            if let Kind::Product { owner, bit } = self.sources[progress - 1].kind {
                                open |= bits(owner, bit)[axis];
                            }
                        }
                        open
                    };
                    for dx in 0..=options {
                        let Some(x) = advance(0, dx) else {
                            continue;
                        };
                        for dy in 0..=options {
                            let Some(y) = advance(1, dy) else {
                                continue;
                            };
                            let prefix = [x, y];
                            let mut action = event;
                            let Some(occupied) = product(&mut action, prefix, p.occupied) else {
                                stats.collisions += 1;
                                continue;
                            };
                            let open = (x.mask & open_bits(0)) as u64
                                | (((y.mask & open_bits(1)) as u64) << 32);
                            action.options(p.step.live, 0, Some(0), |step| {
                                stats.edges += 1;
                                let cost = p.cost + step.cost;
                                let todo = 2 * action.future + step.live.len() - 4;
                                if cost + todo as i32 > self.original + self.c.budget {
                                    return;
                                }
                                let q = State {
                                    step,
                                    prefix,
                                    occupied,
                                    cost,
                                    parent,
                                    progress,
                                    pending,
                                };
                                let key =
                                    (step.live, occupied, open, x.group(), y.group(), q.stage());
                                let i = *cache.entry(key).or_insert(next.len());
                                if i == next.len() {
                                    next.push(q);
                                } else if next[i].cost > cost {
                                    next[i] = q;
                                }
                            });
                        }
                    }
                }
            }
            if next.is_empty() {
                return None;
            }
            let width = self.c.width;
            stats.peak = stats.peak.max(next.len());
            if next.len() > width {
                let salt = mix(self.c.seed ^ t as u64);
                let mut prune = |pool: &mut Vec<State>| {
                    if pool.len() > width {
                        pool.select_nth_unstable_by_key(width, |p| p.priority(salt));
                        stats.discarded += pool.len() - width;
                        pool.truncate(width);
                    }
                };
                if self.mobile && next.iter().any(|q| q.stage() != next[0].stage()) {
                    let mut buckets = std::collections::BTreeMap::<usize, Vec<State>>::new();
                    for state in next.drain(..) {
                        buckets.entry(state.stage()).or_default().push(state);
                    }
                    for pool in buckets.values_mut() {
                        prune(pool);
                        next.append(pool);
                    }
                } else {
                    prune(&mut next);
                }
            }
            layers.push(next);
        }
        let (mut index, best) = layers
            .last()?
            .iter()
            .enumerate()
            .filter(|(_, p)| p.finish(self.axes))
            .min_by_key(|(_, p)| p.cost)?;
        let mut steps = Vec::new();
        let mut order = Vec::new();
        for t in (1..layers.len()).rev() {
            let q = &layers[t][index];
            steps.push(q.step);
            index = q.parent;
            let p = &layers[t - 1][index];
            if q.progress > p.progress {
                order.push(p.progress + usize::from(q.pending) - usize::from(p.pending));
            }
        }
        steps.reverse();
        order.reverse();
        stats.delta = Some(best.cost - self.original);
        Some(Schedule {
            steps,
            prefix: best.prefix,
            order,
        })
    }
}

pub fn search(
    p: &Problem,
    projections: [&Projection; 2],
    c: joint::Limits,
    axes: usize,
    motion: Motion,
) -> Result<(Option<Program>, Value), String> {
    let Motion {
        slide,
        dense,
        either,
        ..
    } = motion;
    let [(a, rows), (b, cols)] = [
        decode(projections[0].board.id)?,
        decode(projections[1].board.id)?,
    ];
    if a == b || projections[0].board.id >= 256 || axes > 2 || c.width == 0 || c.hold && axes > 0 {
        return Err("select a row pair followed by a column pair and a nonempty beam".into());
    }
    let outputs = std::array::from_fn::<_, 4, _>(|i| rows[i / 2] * 16 + cols[i % 2]);
    let active = [cols, rows];
    let codes = [projections[0].parallel(cols), projections[1].parallel(rows)];
    let ranks = codes.each_ref().map(|q| q.full.rank - q.ordinary.rank);
    let mut report = json!({"crossed":[projections[0].board.id,projections[1].board.id-256],
        "rank":ranks,"active_rank":codes.each_ref().map(|q|q.full.rank)});
    if ranks.iter().filter(|&&r| r > 0).count() < axes {
        return Ok((None, report));
    }
    let settings = super::Settings {
        sum_free: if dense == 0 { c.free } else { 0 },
        ..c.settings
    };
    let (mut events, original, _, future, open) =
        Pair::schedule(&p.trace, &p.groups, &outputs, settings);
    if future != 64 || open != 0 {
        return Err("invalid intersection".into());
    }
    let sources = events
        .iter()
        .filter_map(|e| Source::new(p, e, rows, cols, slide))
        .collect::<Vec<_>>();
    if dense > 0 {
        densify(&mut events, p, &sources, dense, c.free, 0);
    }
    let gates = std::array::from_fn(|i| {
        let requests = sources
            .iter()
            .map(|e| {
                let decision = if let Kind::Product { owner, bit } = e.kind {
                    bits(owner, bit)[i]
                } else {
                    0
                };
                (None, decision)
            })
            .collect::<Vec<_>>();
        Gate::compile(&requests, &codes[i], 32)
    });
    let task = Task {
        events,
        gates,
        original,
        c,
        axes,
        sources,
        mobile: slide > 0,
        either: either && slide > 0,
    };
    let mut stats = Counts::default();
    let result = task.solve(&mut stats);
    report["delta"] = json!(stats.delta);
    report["peak"] = json!(stats.peak);
    report["edges"] = json!(stats.edges);
    report["collisions"] = json!(stats.collisions);
    report["discarded"] = json!(stats.discarded);
    let Some(Schedule {
        steps,
        prefix,
        order,
    }) = result
    else {
        return Ok((None, report));
    };
    let mut edits = Edits::new(&p.trace.p);
    let mut fees = [0, 0, stats.delta.unwrap()];
    let mut classes = [0; 2];
    let mut masks = Vec::new();
    for i in 0..2 {
        let requested = prefix[i].mask;
        let seed = if c.hold || c.seed == 0 {
            0
        } else {
            mix(c.seed ^ i as u64)
        };
        let (defect, mut solution) = codes[i].lift(requested, seed)?;
        let omit = active[i].map(|v| 16 + v);
        let mask =
            |s: &crate::weave::Solution| s.mask[omit[0]] as u32 | ((s.mask[omit[1]] as u32) << 16);
        if mask(&solution) == !requested {
            solution.mask = solution.mask.map(|m| !m);
        }
        if mask(&solution) != requested || (defect != 0) != prefix[i].novel {
            return Err("perpendicular lift disagrees".into());
        }
        fees[i] = joint::extend(&projections[i].board, solution, omit, &mut edits)?;
        classes[i] = defect;
        masks.push(solution.mask[..16].to_vec());
    }
    if either {
        report["swapped"] = json!(order
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s > i).then_some(i))
            .collect::<Vec<_>>());
    }
    let ops = order
        .iter()
        .map(|&i| edits.q.ops[task.sources[i].op - 512])
        .collect::<Vec<_>>();
    let mut ids = Vec::new();
    let mut count = 0;
    let mut advanced = Vec::new();
    for (e, s) in task.events.iter().zip(&steps) {
        let mut site = usize::MAX;
        s.apply(e, &mut edits, &mut ids, Some(&mut site));
        if site != usize::MAX {
            let from = task.sources[order[count]].op;
            if site >= edits.q.tiers.len() {
                edits.inserted[site - edits.q.tiers.len()].1 = ops[count];
            } else {
                edits.q.ops[site - 512] = ops[count];
            }
            if site != from {
                advanced.push([from - 512, e.v + usize::from(e.after) - 512]);
            }
            count += 1;
        }
    }
    if count != 64 {
        return Err("missing intersection products".into());
    }
    report["advanced"] = json!(advanced);
    let live = steps.last().unwrap().live;
    for (i, &id) in ids.iter().enumerate() {
        edits.q.outputs[outputs[(live.get(i) & 3) as usize]] = id;
    }
    let q = edits.build()?;
    if q.verify()? as i32 != p.trace.p.score() as i32 + fees.iter().sum::<i32>() {
        return Err("intersection price mismatch".into());
    }
    q.addresses()?;
    report["fees"] = json!(fees);
    report["class"] = json!(classes);
    report["mask"] = json!(masks);
    classify(p, &q, &mut report)?;
    Ok((Some(q), report))
}
fn classify(p: &Problem, q: &Program, report: &mut Value) -> Result<(), String> {
    let tags = q.tags()?;
    let before = p
        .trace
        .p
        .ops
        .iter()
        .zip(&p.groups.tags[512..])
        .filter(|(o, _)| o.code == Code::Mul);
    let after = q
        .ops
        .iter()
        .zip(&tags[512..])
        .filter(|(o, _)| o.code == Code::Mul);
    let mut changed = [0; 4];
    let mut products = 0;
    let mut reordered = 0;
    for ((_, &x), (_, &y)) in before.zip(after) {
        products += usize::from(x != y);
        reordered += usize::from((x ^ y) as u16 != 0);
        let d = (x ^ y) >> 16;
        changed[usize::from(d & 15 != 0) + 2 * usize::from(d & 240 != 0)] += 1;
    }
    report["products"] = json!(products);
    report["reordered"] = json!(reordered);
    report["directions"] = json!(changed);
    Ok(())
}

pub fn touches(p: &Problem, ids: [usize; 2], [a, b]: [usize; 2]) -> Result<bool, String> {
    let (_, r) = decode(ids[0])?;
    let (_, c) = decode(ids[1])?;
    Ok(r.iter().any(|&i| {
        c.iter()
            .any(|&j| (0..16).any(|k| (a..b).contains(&p.groups.ranks[256 * i + 16 * j + k])))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weave::Settings;

    #[test]
    fn four_destinations_are_distinct_unless_both_flips_depend_on_position() {
        for k in [0, 15] {
            let mut legal = 0;
            for x in 0u32..4 {
                for y in 0u32..4 {
                    let prefix = [x, y].map(|m| {
                        let mut q = Prefix::default();
                        q.mask = ((m & 1) | ((m >> 1) << 16)) << k;
                        q
                    });
                    let mut occupied = Some(0);
                    for i in [3, 0, 1, 2] {
                        let mut event = Event {
                            v: 0,
                            after: false,
                            kind: Kind::Product {
                                owner: i,
                                bit: 1 << k,
                            },
                            can_copy: false,
                            can_add: false,
                            optional: false,
                            cap: [0; 32],
                            tiers: 0,
                            open: 0,
                            future: 0,
                            spare: 0,
                        };
                        occupied = occupied.and_then(|m| product(&mut event, prefix, m));
                    }
                    let one_uniform = matches!(x, 0 | 3) || matches!(y, 0 | 3);
                    assert_eq!(occupied, one_uniform.then_some(0));
                    legal += usize::from(one_uniform);
                }
            }
            assert_eq!(legal, 12);
        }
    }

    #[test]
    fn all_eighteen_seven_bit_tokens_are_recoverable() {
        let mut live = 0u128;
        for i in 0..(<u128 as Tokens>::MAX) {
            live = live.insert(i, 127 - i as u8);
        }
        assert_eq!(live.len(), 18);
        for i in 0..18 {
            assert_eq!(live.get(i), 127 - i as u8);
            assert_eq!(live.remove(i).insert(i, live.get(i)), live);
        }
    }

    fn scene() -> (Problem, Projection, Projection, joint::Limits) {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let problem = Problem::new(p).unwrap();
        let rows = Projection::new(&problem, 206).unwrap();
        let cols = Projection::new(&problem, 274).unwrap();
        let c = joint::Limits {
            settings: Settings {
                folds: 1,
                relays: true,
                ..Settings::default()
            },
            width: 256,
            budget: 2,
            seed: 6500911 ^ (206u64 << 16) ^ 274,
            hold: false,
            free: 3,
            sites: 0,
        };
        (problem, rows, cols, c)
    }

    #[test]
    fn both_grids_leave_their_separate_projection_classes() {
        let (p, r, s, c) = scene();
        let m = Motion {
            slide: 6,
            dense: 2,
            ..Motion::default()
        };
        let (q, info) = search(&p, [&r, &s], c, 2, m).unwrap();
        let q = q.unwrap();
        assert_eq!(q.verify().unwrap(), 62036);
        assert_eq!(info["directions"], json!([3350, 444, 258, 44]));
        assert!(info["class"].as_array().unwrap().iter().all(|w| *w != 0));
        let ir = q.emit().unwrap();
        assert_eq!(Program::parse(&ir).unwrap(), q);
        assert_eq!(
            sutro16::sha256(&ir),
            "d4b7fed4116a6b11ac29603b3ad456f9376d3390f27e04557f83d69a870c6c10"
        );
    }
}
