//! Optimize two to four outputs over their 16-term reductions. For each k
//! there is an independent choice of which physical multiply belongs to
//! each output. We also choose both raw aliases. An accepted trajectory
//! consumes every term once, so the active state needs only each term's
//! label and tier. Its k subset is irrelevant to future feasibility.
mod assign;
pub mod joint;
use crate::sweep::Rng;
use crate::trace::Trace;
use crate::{Slots, K, N};
use assign::{Solution, Solver};
use serde_json::{json, Value};
use sutro16::{Code, Op, Program};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub axes: usize,
    pub limit: usize,
    pub span: usize,
    pub beam: usize,
    pub choices: usize,
    pub seed: u64,
    pub strict: bool,
    pub aliases: bool,
    pub exchange: bool,
    pub flexible: bool,
    pub jitter: usize,
    pub pressure: i32,
    pub guide: i32,
    pub timing: usize,
    pub block: bool,
    pub guests: usize,
    pub matching: usize,
    pub alias_depth: usize,
    pub move_copy: usize,
    pub copy_tier: usize,
    pub home: i32,
    pub outputs: usize,
    pub rectangle: bool,
}
#[derive(Clone, Copy, Default)]
struct Product {
    tick: usize,
    raw: usize,
    other: usize,
    port: usize,
}
#[derive(Clone, Copy, Default, Debug)]
struct Adjustment {
    z: usize,
    start: usize,
    end: usize,
    spare: i8,
}
#[derive(Clone, Default, Debug)]
struct OptionK {
    shift: Option<(usize, usize, usize)>,
    side: [usize; 4],
    moved: [usize; 4],
    inputs: [[usize; 2]; 4],
    excess: i32,
    delta: Vec<Adjustment>,
}
struct Index {
    pos: Vec<Vec<usize>>,
    history: Vec<[usize; 4]>,
    aliases: Vec<Vec<usize>>,
}
impl Index {
    fn new(tr: &Trace<'_>) -> Self {
        let mut history = vec![[0usize; 4]; tr.tags.len()];
        let mut pos = vec![vec![]; 256];
        let mut aliases = vec![vec![]; N];
        for (v, &tag) in tr.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[tag as usize & 511].push(v)
            } else {
                pos[(tag >> 16) as usize].push(v - N + 1)
            }
            if v >= N {
                let op = tr.p.ops[v - N];
                let t = v - N + 1;
                for u in [op.a, op.b] {
                    if t < tr.live[u].1 {
                        history[u].rotate_right(1);
                        history[u][0] = t;
                    }
                    if op.code == Code::Copy {
                        break;
                    }
                }
            }
        }
        Index {
            pos,
            history,
            aliases,
        }
    }
    /// One block changes at most four reads of a single alias.
    fn recent(&self, tr: &Trace<'_>, v: usize) -> [usize; 5] {
        let [a, b, c, d] = self.history[v];
        [tr.live[v].1, a, b, c, d]
    }
    fn product(&self, tr: &Trace<'_>, tick: usize, axis: usize) -> Product {
        let op = tr.p.ops[tick - 1];
        let side = usize::from(tr.tags[op.a] > tr.tags[op.b]);
        let port = axis ^ side;
        Product {
            tick,
            raw: [op.a, op.b][port],
            other: [op.a, op.b][1 - port],
            port,
        }
    }
    fn alternatives(
        &self,
        tr: &Trace<'_>,
        old: Product,
        now: usize,
        first: usize,
        flexible: bool,
    ) -> Vec<(usize, Vec<Adjustment>)> {
        let x = old.raw;
        let (_, end, reads) = tr.live[x];
        let mut ans = vec![];
        let tag = tr.tags[x] as usize & 511;
        for &u in &self.aliases[tag] {
            if tr.live[u].0 >= now || x != u && (!flexible || reads == 1) {
                continue;
            }
            let mut delta = vec![];
            let tail = if old.tick == end {
                self.history[x][0].max(first)
            } else {
                end
            };
            if u == x {
                let replacement = now.max(tail);
                if replacement != end {
                    delta.push(Adjustment {
                        z: tr.p.tiers[x],
                        start: replacement.min(end),
                        end: replacement.max(end),
                        spare: if replacement < end { 1 } else { -1 },
                    });
                }
            } else {
                // Ignore possible relief before the first of the two products.
                // Do not allow pressure to spill before this decision.
                if tr.live[u].1 < first {
                    continue;
                }
                if tail < end {
                    delta.push(Adjustment {
                        z: tr.p.tiers[x],
                        start: tail,
                        end,
                        spare: 1,
                    })
                }
                if tr.live[u].1 < now {
                    delta.push(Adjustment {
                        z: tr.p.tiers[u],
                        start: tr.live[u].1,
                        end: now,
                        spare: -1,
                    })
                }
            }
            ans.push((u, delta))
        }
        ans
    }
    /// Reassign either input port of up to two reads in a four-product
    /// block. A carrier whose only reads belonged to this block must keep
    /// at least one of them. Outside uses always survive.
    fn alias_options(
        &self,
        tr: &Trace<'_>,
        jobs: [Product; 4],
        order: [usize; 4],
        cfg: Config,
        out: &mut Vec<OptionK>,
    ) {
        let depth = cfg.alias_depth;
        let slots = jobs.map(|x| x.tick);
        let first = *slots.iter().min().unwrap();
        let inputs = jobs.map(|x| [x.raw, x.other]);
        let assigned = order.map(|x| inputs[x]);
        let base = inputs
            .iter()
            .flatten()
            .map(|&v| tr.p.tiers[v] as i32)
            .sum::<i32>();
        let mut group = vec![(assigned, 0usize)];
        for j in 0..4 {
            for port in 0..2 {
                let u = assigned[j][port];
                let id = tr.tags[u] as usize & 511;
                let mut options = self.aliases[id]
                    .iter()
                    .copied()
                    .filter(|&v| {
                        u != v
                            && tr.live[v].0 < slots[j]
                            && tr.live[v].1 >= first
                            && tr.p.tiers[v] <= tr.p.tiers[u] + 2
                    })
                    .collect::<Vec<_>>();
                options.sort_unstable_by_key(|&v| (tr.p.tiers[v], v));
                let size = group.len();
                for v in options.into_iter().take(2) {
                    for i in 0..size {
                        let (mut vals, n) = group[i];
                        if n < depth {
                            vals[j][port] = v;
                            group.push((vals, n + 1));
                        }
                    }
                }
                if tr.live[u].0 >= slots[j] {
                    group.retain(|(vals, _)| vals[j][port] != u);
                }
                if group.is_empty() {
                    return;
                }
            }
        }
        let moved = std::array::from_fn(|i| usize::from(order[i] != i));
        let side = order.map(|i| i % cfg.outputs);
        'plan: for (new, n) in group {
            if n == 0 {
                continue;
            }
            let excess = new
                .iter()
                .flatten()
                .map(|&v| tr.p.tiers[v] as i32)
                .sum::<i32>()
                - base;
            let mut ids = inputs
                .iter()
                .chain(&new)
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            ids.sort_unstable();
            ids.dedup();
            let mut delta = vec![];
            for v in ids {
                let old = tr.live[v].1;
                let outside = self
                    .recent(tr, v)
                    .into_iter()
                    .find(|t| !slots.contains(t))
                    .unwrap_or(0);
                let local = (0..4)
                    .filter(|&i| new[i].contains(&v))
                    .map(|i| slots[i])
                    .max()
                    .unwrap_or(0);
                let end = outside.max(local);
                if end == 0 {
                    continue 'plan;
                }
                if old != end {
                    delta.push(Adjustment {
                        z: tr.p.tiers[v],
                        start: first.max(old.min(end)),
                        end: old.max(end),
                        spare: if end > old { -1 } else { 1 },
                    });
                }
            }
            if excess <= 0 || !delta.is_empty() {
                out.push(OptionK {
                    shift: None,
                    side,
                    moved,
                    inputs: new,
                    excess,
                    delta,
                })
            }
        }
    }
    /// One input copy may move inside the block. The predecessor survives
    /// through the insertion cut so the transient and the new stored value
    /// both fit. Other blocks use distinct raw tags.
    fn copies(
        &self,
        tr: &Trace<'_>,
        jobs: [Product; 4],
        order: [usize; 4],
        cfg: Config,
        out: &mut Vec<OptionK>,
    ) {
        let radius = cfg.move_copy;
        let slots = jobs.map(|x| x.tick);
        let first = *slots.iter().min().unwrap();
        let inputs = order.map(|x| [jobs[x].raw, jobs[x].other]);
        let mut ids = inputs.iter().flatten().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        ids.dedup();
        for &u in &ids {
            let born = tr.live[u].0;
            if born < first
                || (0..4).any(|i| {
                    inputs[i]
                        .iter()
                        .any(|&v| v != u && tr.live[v].0 >= slots[i])
                })
            {
                continue;
            }
            let earliest = (0..4)
                .filter(|&i| inputs[i].contains(&u))
                .map(|i| slots[i])
                .min()
                .unwrap();
            let parent = tr.p.ops[born - 1].a;
            let earliest_birth = born
                .saturating_sub(radius)
                .max(first)
                .max(tr.live[parent].0);
            let latest_birth = (born + radius).min(earliest - 1);
            let mut vars = ids.clone();
            if !vars.contains(&parent) {
                vars.push(parent)
            }
            let unchanged_last = tr.live[u].1;
            let block_stop = *slots.iter().max().unwrap();
            for target in earliest_birth..=latest_birth {
                if target == born && cfg.copy_tier == 0 {
                    continue;
                }
                if target > born
                    && (born..target).any(|i| {
                        let op = tr.p.ops[i];
                        !slots.contains(&(i + 1)) && (op.a == u || op.b == u)
                    })
                {
                    continue;
                }
                let tail = |v: usize| {
                    let outside = self
                        .recent(tr, v)
                        .into_iter()
                        .find(|&t| !slots.contains(&t) && t != born)
                        .unwrap_or(0);
                    let local = (0..4)
                        .filter(|&i| inputs[i].contains(&v))
                        .map(|i| slots[i])
                        .max()
                        .unwrap_or(0);
                    outside.max(local)
                };
                let z = tr.p.tiers[u];
                let end = tail(u);
                let mut levels = vec![z];
                if unchanged_last <= block_stop && end <= block_stop {
                    if cfg.copy_tier & 1 != 0 {
                        levels.extend((1..K.min(z + 2)).filter(|&q| q != z));
                    }
                    if cfg.copy_tier & 2 != 0 && target == born {
                        levels.push(0)
                    }
                }
                for d in levels {
                    if target == born && d == z {
                        continue;
                    }
                    // Tier zero removes this copy and redirects all uses,
                    // including those outside the selected output pair.
                    let drop = d == 0;
                    let mut delta = vec![];
                    if z != d {
                        delta.push(Adjustment {
                            z,
                            start: born,
                            end: unchanged_last,
                            spare: 1,
                        });
                        if !drop {
                            delta.push(Adjustment {
                                z: d,
                                start: target,
                                end,
                                spare: -1,
                            });
                        }
                    } else if target != born {
                        delta.push(Adjustment {
                            z,
                            start: target.min(born),
                            end: target.max(born),
                            spare: if target < born { -1 } else { 1 },
                        });
                    }
                    for &v in &vars {
                        if v == u && d != z {
                            continue;
                        }
                        let old = tr.live[v].1;
                        let end = tail(v).max(if v != parent {
                            0
                        } else if drop {
                            end
                        } else {
                            target + 1
                        });
                        if end != old {
                            delta.push(Adjustment {
                                z: tr.p.tiers[v],
                                start: old.min(end),
                                end: old.max(end),
                                spare: if end > old { -1 } else { 1 },
                            });
                        }
                    }
                    let mut moved = std::array::from_fn(|i| usize::from(order[i] != i));
                    moved[0] += 1;
                    let reads = tr.live[u].2 as i32;
                    let excess = if drop {
                        tr.p.tiers[parent] as i32 * (reads - 1) - z as i32 * reads
                    } else {
                        (d as i32 - z as i32) * reads
                    };
                    out.push(OptionK {
                        shift: Some((u, target, d)),
                        inputs,
                        side: order.map(|i| i % cfg.outputs),
                        moved,
                        delta,
                        excess,
                    });
                }
            }
        }
    }
    /// One cycle of four products may use any permutation of the two
    /// paired k values and two output labels. This changes which
    /// physical read is last for either raw operand, including a B
    /// carrier shared by both rows in a column.
    fn block(&self, tr: &Trace<'_>, jobs: [Product; 4], cfg: Config) -> Vec<OptionK> {
        let flexible = cfg.aliases && cfg.alias_depth > 0;
        let slots = jobs.map(|x| x.tick);
        let inputs = jobs.map(|x| [x.raw, x.other]);
        let mut alias = inputs.iter().flatten().copied().collect::<Vec<_>>();
        alias.sort_unstable();
        alias.dedup();
        let external = alias
            .iter()
            .map(|&u| {
                self.recent(tr, u)
                    .into_iter()
                    .find(|t| !slots.contains(t))
                    .unwrap_or(0)
            })
            .collect::<Vec<_>>();
        let mut all = vec![];
        for a in 0..4 {
            for b in 0..4 {
                if b == a {
                    continue;
                }
                for c in 0..4 {
                    if c == a || c == b {
                        continue;
                    }
                    let order = [a, b, c, 6 - a - b - c];
                    if !cfg.exchange
                        && order
                            .iter()
                            .enumerate()
                            .any(|(i, &v)| i % cfg.outputs != v % cfg.outputs)
                    {
                        continue;
                    }
                    if flexible {
                        self.alias_options(tr, jobs, order, cfg, &mut all);
                    }
                    if cfg.move_copy > 0 || cfg.copy_tier & 3 != 0 {
                        self.copies(tr, jobs, order, cfg, &mut all);
                    }
                    let new = order.map(|x| inputs[x]);
                    if (0..4).any(|j| new[j].iter().any(|&u| tr.live[u].0 >= slots[j])) {
                        continue;
                    }
                    let mut delta = vec![];
                    for (i, &u) in alias.iter().enumerate() {
                        let old = tr.live[u].1;
                        let end = (0..4)
                            .filter(|&j| new[j].contains(&u))
                            .map(|j| slots[j])
                            .max()
                            .unwrap()
                            .max(external[i]);
                        if old != end {
                            delta.push(Adjustment {
                                z: tr.p.tiers[u],
                                start: old.min(end),
                                end: old.max(end),
                                spare: if end > old { -1 } else { 1 },
                            })
                        }
                    }
                    let moved = std::array::from_fn(|i| usize::from(order[i] != i));
                    let side = order.map(|i| i % cfg.outputs);
                    // Multiple rows may read a new temporary alias of their
                    // shared input. Keep the parent through the insertion
                    // cut and release it only after the transient fits.
                    if cfg.copy_tier & 4 != 0 {
                        for (i, &u) in alias.iter().enumerate() {
                            let head = *slots.iter().min().unwrap();
                            let reads = (0..4)
                                .filter(|&j| new[j].contains(&u) && slots[j] > head)
                                .map(|j| slots[j]);
                            let count = reads.clone().count();
                            if count < 2 {
                                continue;
                            }
                            let first = reads.clone().min().unwrap();
                            let last = reads.max().unwrap();
                            let tick = first - 1;
                            let old = tr.p.tiers[u];
                            let fresh = tr.p.tiers.len() + u;
                            let mut args = new;
                            for (j, pair) in args.iter_mut().enumerate() {
                                if slots[j] <= head {
                                    continue;
                                }
                                for x in pair {
                                    if *x == u {
                                        *x = fresh;
                                    }
                                }
                            }
                            let credit = old * (count - 1);
                            for z in 1..=4.min((credit + 1) / count) {
                                let mut extra = delta.clone();
                                let until = first.max(external[i]);
                                if until < last {
                                    extra.push(Adjustment {
                                        z: old,
                                        start: until,
                                        end: last,
                                        spare: 1,
                                    })
                                }
                                extra.push(Adjustment {
                                    z,
                                    start: tick,
                                    end: last,
                                    spare: -1,
                                });
                                let mut changes = moved;
                                changes[0] += 1;
                                all.push(OptionK {
                                    shift: Some((fresh, tick, z)),
                                    side,
                                    moved: changes,
                                    inputs: args,
                                    excess: (count * z) as i32 - credit as i32,
                                    delta: extra,
                                });
                            }
                        }
                    }
                    all.push(OptionK {
                        shift: None,
                        side,
                        moved,
                        inputs: new,
                        excess: 0,
                        delta,
                    })
                }
            }
        }
        if flexible || cfg.move_copy > 0 || cfg.copy_tier > 0 {
            all.sort_by_key(|x| (x.excess, x.delta.len(), x.inputs, x.shift));
            all.dedup_by_key(|x| (x.inputs, x.shift));
            if all.len() > 255 {
                let reference = all
                    .iter()
                    .position(|x| x.inputs == inputs && x.shift.is_none())
                    .unwrap();
                if reference >= 255 {
                    all.swap(reference, 254);
                }
                all.truncate(255);
            }
        }
        all
    }
    /// With three or four outputs, permute the output labels at each k
    /// while keeping the shared input port at its original physical slot.
    fn several(&self, tr: &Trace<'_>, jobs: &[Product], cfg: Config) -> Vec<OptionK> {
        let first = jobs.iter().map(|j| j.tick).min().unwrap();
        let mut layer = vec![OptionK::default()];
        for (i, p) in jobs.iter().enumerate() {
            let mut next = vec![];
            for (j, &old) in jobs.iter().enumerate() {
                if !cfg.exchange && j != i {
                    continue;
                }
                let mut options = self.alternatives(tr, old, p.tick, first, cfg.aliases);
                options.sort_by_key(|(u, _)| (*u != old.raw, tr.p.tiers[*u], *u));
                for (u, delta) in options.into_iter().take(3) {
                    let bill = tr.p.tiers[u] as i32 - tr.p.tiers[old.raw] as i32;
                    if bill > 0 && delta.is_empty() {
                        continue;
                    }
                    for prev in &layer {
                        if prev.side[..i].contains(&j) {
                            continue;
                        }
                        let mut q = prev.clone();
                        q.inputs[i] = [u, p.other];
                        q.side[i] = j;
                        q.moved[i] = usize::from(i != j || u != old.raw);
                        q.excess += bill;
                        q.delta.extend_from_slice(&delta);
                        next.push(q);
                    }
                }
            }
            layer = next;
        }
        layer.sort_by_key(|x| (x.excess, x.delta.len(), x.inputs));
        if layer.len() > 255 {
            let original = layer.iter().position(|x| x.moved == [0; 4]).unwrap();
            if original >= 255 {
                layer.swap(original, 254);
            }
            layer.truncate(255);
        }
        layer
    }
    fn choices(&self, tr: &Trace<'_>, p: [Product; 2], cfg: Config) -> Vec<OptionK> {
        let first = p[0].tick.min(p[1].tick);
        let mut ans = vec![];
        for flip in 0..=usize::from(cfg.exchange) {
            let a = self.alternatives(tr, p[flip], p[0].tick, first, cfg.aliases);
            let b = self.alternatives(tr, p[1 ^ flip], p[1].tick, first, cfg.aliases);
            for (x, l) in &a {
                for (y, r) in &b {
                    let mut delta = l.clone();
                    delta.extend_from_slice(r);
                    let z = |v: usize| tr.p.tiers[v] as i32;
                    let excess = z(*x) + z(*y) - z(p[0].raw) - z(p[1].raw);
                    if delta.is_empty() && excess > 0 && flip == 0 {
                        continue;
                    }
                    ans.push(OptionK {
                        shift: None,
                        side: [flip, 1 ^ flip, 0, 0],
                        moved: [flip; 4],
                        inputs: [[*x, p[0].other], [*y, p[1].other], [0; 2], [0; 2]],
                        excess,
                        delta,
                    })
                }
            }
        }
        ans.sort_by_key(|x| (x.excess, x.moved[0], x.delta.len(), x.inputs));
        ans
    }
}
#[derive(Clone, Copy, Debug)]
enum Demand {
    Multiply {
        first: bool,
        last: bool,
        job: usize,
        k: usize,
        port: usize,
    },
    Add,
}
#[derive(Clone, Copy, Debug)]
struct Event {
    tick: usize,
    side: usize,
    kind: Demand,
    original: u8,
}
const MENUS: usize = 4;
#[derive(Clone, Copy)]
struct Guest {
    value: usize,
    a: usize,
    b: usize,
    z: usize,
}
struct Capacity {
    space: Slots,
    menus: [Slots; MENUS],
}
struct Price {
    bill: i32,
    surcharge: [i32; K],
    assignment: [usize; MENUS],
}
struct Segment {
    start: usize,
    base: Slots,
    menu: usize,
}
struct Layer {
    event: Event,
    parts: Vec<Segment>,
    active: Vec<usize>,
    easy: Slots,
    required: Slots,
    reference: Slots,
    wanted: [u8; 16],
    pending: [u8; 16],
    tail: i32,
    max_terms: usize,
    guests: Vec<Guest>,
    rebate: i32,
}
impl Layer {
    fn capacity(&self, choices: &[Vec<OptionK>], pending: &[u8; 16]) -> Capacity {
        let mut cap = Capacity {
            space: [100i8; K],
            menus: [[100i8; K]; MENUS],
        };
        for part in &self.parts {
            let mut s = part.base;
            for &k in &self.active {
                for adj in &choices[k][pending[k] as usize].delta {
                    if adj.start <= part.start && part.start < adj.end {
                        s[adj.z] += adj.spare
                    }
                }
            }
            for (v, w) in cap.space.iter_mut().zip(s) {
                *v = (*v).min(w)
            }
            if part.menu != MENUS {
                let m = &mut cap.menus[part.menu];
                for (v, w) in m.iter_mut().zip(s) {
                    *v = (*v).min(w)
                }
            }
        }
        cap
    }
    /// Each guest is a single-use arithmetic term whose lifetime is
    /// entirely inside this gap, disjoint from all other chosen guests.
    /// Its cheapest tier is independent of every other guest. Reserving
    /// one more persistent slot can only change that price in one tier.
    fn quote(&self, cap: &Capacity, remaining: &Slots) -> Option<Price> {
        let mut price = Price {
            bill: 0,
            surcharge: [0; K],
            assignment: [0; MENUS],
        };
        for (i, g) in self.guests.iter().enumerate() {
            let free = |z: usize| cap.menus[i][z] - (cap.space[z] - remaining[z]);
            let z = (1..K).find(|&j| free(j) > 0)?;
            price.assignment[i] = z;
            price.bill += z as i32 - g.z as i32;
            if free(z) == 1 {
                let second = (z + 1..K).find(|&j| free(j) > 0).unwrap_or(10000);
                price.surcharge[z] += (second - z) as i32;
            }
        }
        Some(price)
    }
}
/// Two consecutive contraction indices are often far apart in the
/// schedule. Pair indices in execution order or by their nearest four
/// multiplication slots. The selected pairing is local to these outputs.
fn matching(products: &[[Product; 4]; 16], mode: usize, seed: u64) -> [usize; 16] {
    let mut list = std::array::from_fn(|i| i);
    match mode {
        0 => {}
        1..=3 => list.sort_by_key(|&i| match mode {
            1 => products[i][0].tick + products[i][1].tick,
            _ => products[i][mode - 2].tick,
        }),
        _ => {
            let mut rng = Rng(seed);
            let mut edges = vec![];
            for i in 1..16 {
                for j in 0..i {
                    let x = products[i].map(|p| p.tick);
                    let y = products[j].map(|p| p.tick);
                    let d = x[0].abs_diff(y[0]) + x[1].abs_diff(y[1]);
                    let lo = x[0].min(x[1]).min(y[0]).min(y[1]);
                    let hi = x[0].max(x[1]).max(y[0]).max(y[1]);
                    let key = match mode {
                        4 => d,
                        5 => hi - lo,
                        _ => d + rng.draw(mode.saturating_sub(5) * 6),
                    };
                    edges.push((key, i, j));
                }
            }
            edges.sort_unstable();
            let mut used = [false; 16];
            let mut pos = 0;
            for (_, i, j) in edges {
                if used[i] || used[j] {
                    continue;
                }
                used[i] = true;
                used[j] = true;
                list[pos] = i;
                list[pos + 1] = j;
                pos += 2;
            }
        }
    }
    list
}
struct Problem {
    pair: Vec<usize>,
    axis: usize,
    choices: Vec<Vec<OptionK>>,
    layers: Vec<Layer>,
    before: i32,
}
impl Problem {
    fn new(
        tr: &Trace<'_>,
        index: &Index,
        pair: &[usize],
        axis: usize,
        cfg: Config,
    ) -> Option<Self> {
        let mut products = [[Product::default(); 4]; 16];
        let mut events = vec![];
        let mut before = 0;
        for (side, &out) in pair.iter().enumerate() {
            for &tick in &index.pos[out] {
                let v = N + tick - 1;
                let kind = if tr.p.ops[tick - 1].code == Code::Mul {
                    let k = tr.tags[v].trailing_zeros() as usize;
                    let prod = index.product(tr, tick, axis);
                    products[k][side] = prod;
                    Demand::Multiply {
                        first: false,
                        last: false,
                        job: if cfg.block && cfg.outputs == 2 {
                            2 * (k % 2) + side
                        } else {
                            side
                        },
                        k: if cfg.block && cfg.outputs == 2 {
                            k / 2
                        } else {
                            k
                        },
                        port: prod.port,
                    }
                } else {
                    Demand::Add
                };
                let z = tr.p.tiers[v];
                before += z as i32;
                events.push(Event {
                    tick,
                    side,
                    kind,
                    original: z as u8,
                })
            }
        }
        if cfg.span > 0
            && products.iter().all(|p| {
                let slots = p[..cfg.outputs].iter().map(|x| x.tick);
                slots.clone().max().unwrap() - slots.min().unwrap() > cfg.span
            })
        {
            return None;
        }
        let choices = if cfg.block && cfg.outputs == 4 {
            products
                .iter()
                .map(|&jobs| index.block(tr, jobs, cfg))
                .collect::<Vec<_>>()
        } else if cfg.block {
            if cfg.matching != 0 {
                let order = matching(&products, cfg.matching, cfg.seed);
                let mut inv = [0; 16];
                for (i, &k) in order.iter().enumerate() {
                    inv[k] = i;
                }
                for e in &mut events {
                    if let Demand::Multiply { k, job, .. } = &mut e.kind {
                        let key = inv[2 * *k + *job / 2];
                        *job = 2 * (key % 2) + *job % 2;
                        *k = key / 2;
                    }
                }
                products = order.map(|k| products[k]);
            }
            products
                .chunks_exact(2)
                .map(|p| index.block(tr, [p[0][0], p[0][1], p[1][0], p[1][1]], cfg))
                .collect::<Vec<_>>()
        } else {
            products
                .iter()
                .map(|&p| {
                    if cfg.outputs == 2 {
                        index.choices(tr, [p[0], p[1]], cfg)
                    } else {
                        index.several(tr, &p[..cfg.outputs], cfg)
                    }
                })
                .collect::<Vec<_>>()
        };
        if choices.iter().any(|a| a.is_empty() || a.len() > 255) {
            return None;
        }
        // Insert optional additions at cuts adjacent to a product. For
        // repeated opportunities the intermediate must still occupy a slot.
        if cfg.timing > 0 {
            let mut extra = vec![];
            for e in &events {
                let mut offer = |tick| {
                    extra.push(Event {
                        tick,
                        side: e.side,
                        kind: Demand::Add,
                        original: 0,
                    })
                };
                match e.kind {
                    Demand::Multiply { .. } => {
                        if cfg.timing & 1 != 0 {
                            offer(e.tick)
                        }
                        if cfg.timing & 2 != 0 && e.tick > 1 {
                            offer(e.tick - 1)
                        }
                    }
                    Demand::Add => {
                        if cfg.timing & 4 != 0 {
                            offer(e.tick)
                        }
                    }
                }
            }
            events.extend(extra);
        }
        events.sort_by_key(|e| e.tick);
        let mut seen = [0u8; 16];
        let mut released = [0i8; K];
        let mut expected = Vec::<u8>::new();
        let mut pending = [0u8; 16];
        let mut layers = vec![];
        let mut active = vec![];
        for i in 0..events.len() {
            let mut event = events[i];
            let start = event.tick;
            let end = events
                .get(i + 1)
                // An inserted addition follows an existing instruction. Its operands
                // must still fit after that instruction and before the inserted reads.
                .map(|e| e.tick + usize::from(e.original == 0))
                .unwrap_or(tr.p.ops.len() + 1)
                .max(start + 1);
            let op = tr.p.ops[start - 1];
            match &mut event.kind {
                Demand::Multiply { first, last, k, .. } => {
                    *first = seen[*k] == 0;
                    seen[*k] += 1;
                    *last = seen[*k] == if cfg.block { 4 } else { cfg.outputs as u8 };
                    if *first {
                        active.push(*k)
                    } else if *last {
                        active.retain(|&v| v != *k)
                    }
                }
                Demand::Add if event.original == 0 => {}
                Demand::Add => {
                    released[tr.p.tiers[op.a]] -= 1;
                    released[tr.p.tiers[op.b]] -= 1
                }
            }
            if event.original > 0 {
                released[event.original as usize] += 1;
            }
            // The original active labels and outstanding block choices
            // provide a cheap distance to a known feasible continuation.
            let mut wanted = [0u8; 16];
            if cfg.home > 0 {
                let base = event.side * K;
                match event.kind {
                    Demand::Multiply { first, last, k, .. } => {
                        if first {
                            let j = choices[k]
                                .iter()
                                .position(|q| {
                                    q.moved == [0; 4]
                                        && q.excess == 0
                                        && q.shift.is_none()
                                        && q.delta.is_empty()
                                })
                                .unwrap_or(0);
                            pending[k] = j as u8;
                        }
                        if last {
                            pending[k] = 0;
                        }
                    }
                    Demand::Add if event.original > 0 => {
                        for v in [op.a, op.b] {
                            let term = (base + tr.p.tiers[v]) as u8;
                            let pos = expected.binary_search(&term).unwrap();
                            expected.remove(pos);
                        }
                    }
                    Demand::Add => {}
                }
                if event.original > 0 {
                    let val = base as u8 + event.original;
                    let j = expected.partition_point(|&x| x <= val);
                    expected.insert(j, val);
                }
                let n = 16.min(expected.len());
                wanted[..n].copy_from_slice(&expected[..n]);
            }
            let mut cuts = vec![start, end];
            let mut guests = vec![];
            let stop = events
                .get(i + 1)
                .map(|e| e.tick)
                .unwrap_or(tr.p.ops.len() + 1);
            if cfg.guests > 0 && stop > start + 1 {
                let mut last = start;
                for tick in start + 1..stop.min(start + 65) {
                    let v = N + tick - 1;
                    if tick < last || tr.tags[v] >> 31 != 0 {
                        continue;
                    }
                    let (a, b, _) = tr.live[v];
                    if b > stop || b - a > 6 {
                        continue;
                    }
                    let z = tr.p.tiers[v];
                    last = b;
                    cuts.push(a);
                    cuts.push(b);
                    guests.push(Guest { value: v, a, b, z });
                    if guests.len() >= cfg.guests.min(MENUS) {
                        break;
                    }
                }
            }
            for &k in &active {
                for route in &choices[k] {
                    for d in &route.delta {
                        for t in [d.start, d.end] {
                            if start < t && t < end {
                                cuts.push(t)
                            }
                        }
                    }
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut parts = vec![];
            let mut easy = [100i8; K];
            for pair in cuts.windows(2) {
                let mut base = [100i8; K];
                for s in &tr.room[pair[0]..pair[1]] {
                    for z in 1..K {
                        base[z] = base[z].min(s[z])
                    }
                }
                for z in 1..K {
                    base[z] += released[z]
                }
                let menu = guests
                    .iter()
                    .position(|g| g.a <= pair[0] && pair[0] < g.b)
                    .unwrap_or(MENUS);
                if menu != MENUS {
                    base[guests[menu].z] += 1
                }
                let mut optimistic = base;
                for &k in &active {
                    let mut plus = [0i8; K];
                    for route in &choices[k] {
                        let mut freed = [0i8; K];
                        for x in &route.delta {
                            if x.spare > 0 && x.start <= pair[0] && pair[0] < x.end {
                                if cfg.alias_depth > 0
                                    || cfg.matching > 0
                                    || cfg.move_copy > 0
                                    || cfg.copy_tier > 0
                                {
                                    freed[x.z] += 1;
                                    plus[x.z] = plus[x.z].max(freed[x.z]);
                                } else {
                                    plus[x.z] = 1;
                                }
                            }
                        }
                    }
                    for z in 1..K {
                        optimistic[z] += plus[z]
                    }
                }
                for z in 1..K {
                    easy[z] = easy[z].min(optimistic[z])
                }
                parts.push(Segment {
                    start: pair[0],
                    base,
                    menu,
                });
            }
            layers.push(Layer {
                event,
                parts,
                active: active.clone(),
                easy,
                required: easy,
                reference: released,
                wanted,
                pending,
                tail: 0,
                max_terms: 0,
                rebate: guests.iter().map(|g| g.z as i32 - 1).sum(),
                guests,
            })
        }
        let mut remaining = 0;
        let mut survivors = cfg.outputs;
        let mut need = [100i8; K];
        for layer in layers.iter_mut().rev() {
            layer.tail = remaining;
            remaining -= layer.rebate;
            layer.max_terms = survivors;
            if matches!(layer.event.kind, Demand::Multiply { .. }) {
                survivors -= 1;
                remaining += (1..K).find(|&z| layer.easy[z] > 0)? as i32 - 1;
            } else {
                survivors += 1;
                if cfg.timing == 0 {
                    remaining += (1..K).find(|&z| layer.easy[z] > 0)? as i32 - 1;
                }
            }
            if let Demand::Multiply { first: true, k, .. } = layer.event.kind {
                remaining += choices[k][0].excess
            }
            for (z, a) in need.iter_mut().enumerate() {
                *a = (*a).min(layer.easy[z])
            }
            layer.required = need;
            if matches!(layer.event.kind, Demand::Add) {
                need = [100i8; K]
            }
        }
        Some(Problem {
            pair: pair.to_vec(),
            axis,
            choices,
            layers,
            before,
        })
    }
    fn apply(&self, q: &mut Program, s: &Solution) -> Value {
        let ops = std::mem::take(&mut q.ops);
        let tiers = std::mem::take(&mut q.tiers);
        q.tiers.extend_from_slice(&tiers[..N]);
        let mut mapping = vec![usize::MAX; 2 * tiers.len()];
        for (i, u) in mapping[..N].iter_mut().enumerate() {
            *u = i
        }
        let mut active = Vec::<(u8, usize)>::new();
        let mut shifted = vec![];
        for (layer, step) in self.layers.iter().zip(&s.steps) {
            if let Demand::Multiply { first: true, k, .. } = layer.event.kind {
                if let Some(pair) = self.choices[k][step.left as usize].shift {
                    shifted.push(pair);
                }
            }
        }
        let mut labels = 0;
        let mut reread = 0;
        let mut time_changes = 0;
        let mut k = 0;
        for (i, &old) in ops.iter().enumerate() {
            let tick = i + 1;
            let scheduled = self
                .layers
                .get(k)
                .is_some_and(|l| l.event.tick == tick && l.event.original > 0);
            if !scheduled && !shifted.iter().any(|&(v, _, _)| v == i + N) {
                mapping[i + N] = q.tiers.len();
                q.ops.push(Op {
                    a: mapping[old.a],
                    b: mapping[old.b],
                    ..old
                });
                q.tiers.push(tiers[i + N]);
            }
            while k < self.layers.len() && self.layers[k].event.tick == tick {
                let e = self.layers[k].event;
                let step = s.steps[k];
                k += 1;
                if step.term == 0 {
                    continue;
                }
                let label = step.term as usize / K;
                if e.side != label {
                    labels += 1
                }
                if e.original == 0 {
                    time_changes += 1
                }
                let dest = q.tiers.len();
                let op = match e.kind {
                    Demand::Multiply { k, port, job, .. } => {
                        let [source, other] = self.choices[k][step.left as usize].inputs[job];
                        let mut args = [old.a, old.b];
                        if source != args[port] {
                            reread += 1
                        }
                        args[port] = source;
                        args[1 - port] = other;
                        Op {
                            code: Code::Mul,
                            a: mapping[args[0]],
                            b: mapping[args[1]],
                        }
                    }
                    Demand::Add => {
                        let (x, a) = active.remove(step.right as usize);
                        let (y, b) = active.remove(step.left as usize);
                        assert!(x as usize / K == label && y as usize / K == label);
                        Op {
                            code: Code::Add,
                            a,
                            b,
                        }
                    }
                };
                q.ops.push(op);
                q.tiers.push(step.term as usize % K);
                let pos = active.partition_point(|&(z, _)| z <= step.term);
                active.insert(pos, (step.term, dest));
            }
            for &(v, when, d) in &shifted {
                if tick == when {
                    let src = if v >= tiers.len() {
                        mapping[v - tiers.len()]
                    } else {
                        mapping[ops[v - N].a]
                    };
                    assert!(src < q.tiers.len() && mapping[v] == usize::MAX);
                    if d == 0 {
                        mapping[v] = src;
                        continue;
                    }
                    mapping[v] = q.tiers.len();
                    q.ops.push(Op {
                        code: Code::Copy,
                        a: src,
                        b: src,
                    });
                    q.tiers.push(d);
                }
            }
        }
        let mut pending = [0u8; 16];
        let mut relabeled = vec![];
        let mut held = Vec::<u8>::new();
        for (layer, step) in self.layers.iter().zip(&s.steps) {
            if let Demand::Multiply { k, last, .. } = layer.event.kind {
                pending[k] = if last { 0 } else { step.left }
            }
            if step.term != 0 {
                if matches!(layer.event.kind, Demand::Add) {
                    held.remove(step.right as usize);
                    held.remove(step.left as usize);
                }
                let pos = held.partition_point(|&z| z <= step.term);
                held.insert(pos, step.term)
            }
            if !layer.guests.is_empty() {
                let cap = layer.capacity(&self.choices, &pending);
                let mut left = cap.space;
                for &term in &held {
                    left[term as usize % K] -= 1
                }
                let price = layer.quote(&cap, &left).expect("missing guest assignment");
                for (g, dst) in layer.guests.iter().zip(price.assignment) {
                    if g.z != dst {
                        relabeled.push([g.value, g.z, dst]);
                        q.tiers[mapping[g.value]] = dst
                    }
                }
            }
        }
        assert_eq!(k, self.layers.len());
        assert_eq!(active.len(), self.pair.len());
        for id in &mut q.outputs {
            *id = mapping[*id]
        }
        for (term, v) in active {
            q.outputs[self.pair[term as usize / K]] = v
        }
        json!({"outputs":self.pair,"axis":self.axis,"gain":s.gain,"changed_labels":labels,"raw":reread,"changes":s.moved,"before":self.before,"retimed":time_changes,"external":relabeled,"shifted":shifted})
    }
}
pub struct Outcome {
    pub q: Program,
    pub changes: Vec<Value>,
    pub data: Value,
}
fn pairs(cfg: Config) -> Vec<(Vec<usize>, usize)> {
    let mut pairs = vec![];
    for axis in 0..2 {
        if cfg.axes & (1 << axis) == 0 {
            continue;
        }
        // A 2 by 2 output tile reads both input ports more than once.
        // The block solver tracks all four reads of every carrier, so it
        // can also change the diagonal without fixing a common index.
        if cfg.rectangle {
            for a in 0..16 {
                for b in 0..a {
                    for x in 0..16 {
                        for y in 0..x {
                            let index = |i: usize, j: usize| {
                                if axis == 0 {
                                    16 * i + j
                                } else {
                                    16 * j + i
                                }
                            };
                            let [u, v, w, t] = [index(a, x), index(b, x), index(a, y), index(b, y)];
                            if cfg.outputs == 4 {
                                pairs.push((vec![u, v, w, t], axis))
                            } else {
                                pairs.push((vec![u, t], axis));
                                pairs.push((vec![v, w], axis))
                            }
                        }
                    }
                }
            }
            continue;
        }
        for line in 0usize..16 {
            for a in 0..16 {
                for b in 0..a {
                    let out = |j: usize| {
                        if axis == 0 {
                            j * 16 + line
                        } else {
                            line * 16 + j
                        }
                    };
                    if cfg.outputs == 2 {
                        pairs.push((vec![out(a), out(b)], axis))
                    } else {
                        for c in 0..b {
                            if cfg.outputs == 3 {
                                pairs.push((vec![out(a), out(b), out(c)], axis))
                            } else {
                                for d in 0..c {
                                    pairs.push((vec![out(a), out(b), out(c), out(d)], axis))
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    pairs
}
pub fn search(p: &Program, cfg: Config) -> Result<Outcome, String> {
    let mut rng = Rng(cfg.seed);
    let mut pairs = pairs(cfg);
    rng.shuffle(&mut pairs);
    let mut used = [false; 256];
    let mut solver = Solver::default();
    let mut q = p.clone();
    let mut total = 0;
    let mut wins = vec![];
    let mut count = 0;
    let mut tr = Trace::new(&q)?;
    let mut index = Index::new(&tr);
    for (pair, axis) in pairs {
        if count == cfg.limit {
            break;
        }
        if pair.iter().any(|&v| used[v]) {
            continue;
        }
        let Some(problem) = Problem::new(&tr, &index, &pair, axis, cfg) else {
            continue;
        };
        count += 1;
        if let Some(solution) = solver.search(
            &problem,
            Config {
                seed: rng.next(),
                ..cfg
            },
        ) {
            if solution.moved == 0 && solution.gain <= 0 {
                continue;
            }
            total += solution.gain;
            for &id in &pair {
                used[id] = true;
            }
            wins.push(problem.apply(&mut q, &solution));
            tr = Trace::new(&q)?;
            index = Index::new(&tr);
        }
    }
    let cost = q.verify()?;
    if cost as i32 + total != p.score() as i32 {
        return Err("paired output cost disagrees".into());
    }
    q.addresses()?;
    let data = json!({"checked":count,"selected":wins.len(),"gain":total,"expanded":solver.expanded,"generated":solver.generated,"limited":solver.limited,"finished":solver.finished});
    Ok(Outcome {
        q,
        changes: wins,
        data,
    })
}
