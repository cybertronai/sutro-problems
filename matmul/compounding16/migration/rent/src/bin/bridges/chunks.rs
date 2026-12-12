//! Permute contiguous instruction groups, keeping the order *inside*
//! each group. A group's available storage depends on its predecessor
//! set, including which entering values it can retire. Internal values
//! can be recolored independently, since none crosses a group boundary.
use super::{
    colour::Pool, engine::Chain, json, Code, Config, Engine, Index, Patch, Plan, Value, N, W, Z,
};
#[path = "chunks_chain.rs"]
mod chain;
#[path = "chunks_delete.rs"]
mod delete;
use delete::Edit;
#[path = "chunks_exits.rs"]
mod exits;
#[path = "chunks_inventory.rs"]
mod inventory;
#[path = "chunks_mobile.rs"]
mod mobile;
#[path = "chunks_price.rs"]
mod price;
pub use price::search;
#[path = "chunks_rate.rs"]
mod rate;
use std::collections::HashMap;
use sutro16::Op;

const KEEP_COPIES: usize = 1;
const BY_INSTRUCTION: usize = 2;
const JITTER: usize = 4;
const LOCK: usize = 8;
const FAR: usize = 16;
const ORIGINAL: usize = 32;
const SHUFFLE: usize = 64;
const PREFER_TURNS: usize = 512;
const NONE: i32 = i32::MIN;
#[derive(Clone, Copy)]
pub struct Params {
    pub count: usize,
    pub size: usize,
    pub stride: usize,
    pub debt: usize,
    pub mode: usize,
    pub slots: usize,
    pub cross: usize,
    pub width: usize,
    pub terms: usize,
    pub drop: usize,
    pub pick: usize,
    pub turn: usize,
    pub inventory: usize,
    pub local: usize,
    pub exits: usize,
    pub rescue: usize,
    pub price: usize,
    pub loss: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            count: 0,
            size: 3,
            stride: 0,
            debt: 4,
            mode: 0,
            slots: 0,
            cross: 1,
            width: 64,
            terms: 7,
            drop: 0,
            pick: 4,
            turn: 0,
            inventory: 0,
            local: 0,
            exits: 0,
            rescue: 0,
            price: 0,
            loss: 3,
        }
    }
}
impl Params {
    pub fn valid(self) -> bool {
        (self.count == 0 || (2..=14).contains(&self.count))
            && (1..=W).contains(&self.size)
            && self.stride <= 16384
            && self.debt <= 128
            && self.mode < 1024
            && (!self.enabled(PREFER_TURNS) || self.turn > 0 || self.inventory > 0)
            && self.inventory <= 1024
            && self.local <= 3
            && self.exits <= 64
            && (self.exits == 0 || self.inventory > 0)
            && (self.local == 0 || self.inventory > 0)
            && (self.inventory == 0 || self.turn == 0 && self.count > 0)
            && self.turn <= 3
            && self.rescue <= 3
            && self.price <= 3
            && (self.price == 0 || self.rescue > 0)
            && (self.rescue == 0 || self.count > 0)
            && self.loss <= 128
            && self.drop <= 3
            && (self.drop == 0 || self.count > 0)
            && (1..=64).contains(&self.pick)
            && (self.slots == 0 || self.count > 0 && (2..=7).contains(&self.slots))
            && (1..=3).contains(&self.cross)
            && (1..=4096).contains(&self.width)
            && (1..=7).contains(&self.terms)
    }
    fn enabled(self, b: usize) -> bool {
        self.mode & b != 0
    }
}
#[derive(Default)]
pub struct Results {
    pub windows: usize,
    pub states: usize,
    pub edges: usize,
    pub placements: usize,
    pub solves: usize,
    pub nodes: usize,
    pub clipped: usize,
    pub affordable: usize,
    pub reordered: usize,
    pub tied: usize,
    pub positive: usize,
    pub colors: usize,
    pub merged: usize,
    pub clipped_states: usize,
    pub variants: usize,
    chains: usize,
    bindings: usize,
    swapped: usize,
    remapped: usize,
    dynamic: bool,
    pooled: bool,
    inventory: bool,
    priced: bool,
    estimates: usize,
    encouraging: usize,
    exits: bool,
    proposed: usize,
    activated: usize,
    accepted: usize,
    matches: usize,
    clipped_matches: usize,
    trials: usize,
    recovered: usize,
    pub eliminated: usize,
    pub best: Option<Patch>,
    pub choice: Value,
}
impl Results {
    pub fn report(&self) -> Value {
        let mut data = json!([
            self.windows,
            self.states,
            self.edges,
            self.placements,
            self.solves,
            self.nodes,
            self.clipped,
            self.affordable,
            self.reordered,
            self.tied,
            self.positive,
            self.colors,
            self.merged,
            self.clipped_states
        ]);
        if self.variants > 0 || self.dynamic || self.pooled {
            data.as_array_mut()
                .unwrap()
                .extend([json!(self.variants), json!(self.eliminated)]);
        }
        if self.dynamic || self.pooled {
            data.as_array_mut().unwrap().extend([
                json!(self.chains),
                json!(self.bindings),
                json!(self.swapped),
                json!(self.remapped),
            ]);
        }
        if self.pooled || self.inventory {
            data.as_array_mut()
                .unwrap()
                .extend([json!(self.trials), json!(self.recovered)]);
        }
        if self.inventory || self.priced {
            data.as_array_mut()
                .unwrap()
                .extend([json!(self.matches), json!(self.clipped_matches)]);
        }
        if self.exits || self.priced {
            data.as_array_mut().unwrap().extend([
                json!(self.proposed),
                json!(self.activated),
                json!(self.accepted),
            ]);
        }
        if self.priced {
            data.as_array_mut()
                .unwrap()
                .extend([json!(self.estimates), json!(self.encouraging)]);
        }
        data
    }
}
fn reads(o: Op) -> impl Iterator<Item = usize> {
    [o.a, o.b]
        .into_iter()
        .take(if o.code == Code::Copy { 1 } else { 2 })
}
fn head(i: usize) -> Chain {
    Chain {
        ids: [i, 0, 0, 0],
        len: 1,
    }
}
fn random(x: u64) -> u64 {
    let a = x.wrapping_mul(0x9E3779B97F4A7C15);
    let b = (a ^ (a >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    (b ^ (b >> 27)).wrapping_mul(0x94D049BB133111EB)
}
#[derive(Clone, Copy)]
struct Assignment {
    gain: i32,
    tiers: [u8; W],
}
impl Default for Assignment {
    fn default() -> Self {
        Self {
            gain: NONE,
            tiers: [0; W],
        }
    }
}
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Profile {
    free: [i8; Z],
    release: u128,
    links: u128,
    credit: i32,
    phase: u128,
}
impl Profile {
    #[inline]
    fn tier(self, z: usize, channel: u8) -> usize {
        if channel == 0 {
            return z;
        }
        let actual = ((self.links >> (3 * (channel - 1))) & 7) as usize;
        debug_assert!(actual > 0);
        actual
    }
}
struct Expiry {
    current: usize,
    input: usize,
    channel: u8,
    at: usize,
    tier: usize,
    required: usize,
}
struct Piece {
    phase: u128,
    roles: Vec<chain::Role>,
    ports: inventory::Ports,
    exchange: Option<(usize, usize, Op)>,
    reward: usize,
    bound: u64,
    edit: Edit,
    lo: usize,
    hi: usize,
    needs: usize,
    cost: i32,
    out: [i8; Z],
    channels: [u8; W],
    internal: Vec<(usize, usize, usize)>,
    fixed: Vec<(usize, usize)>,
    incoming: Vec<Expiry>,
    base: Assignment,
    local: Vec<Vec<usize>>,
    cache: HashMap<Profile, Assignment>,
}
impl Piece {
    fn new(t: &Index<'_>, cut: &[usize], index: usize, masks: &[usize], edit: Edit) -> Self {
        let p = t.p;
        let (lo, hi) = (cut[index], cut[index + 1]);
        let mut out = Self {
            lo,
            hi,
            needs: 0,
            phase: 0,
            roles: vec![],
            ports: inventory::Ports::default(),
            exchange: None,
            reward: 0,
            bound: 0,
            edit,
            cost: 0,
            out: [0; Z],
            channels: [0; W],
            internal: vec![],
            fixed: vec![],
            incoming: vec![],
            base: Assignment {
                gain: 0,
                ..Default::default()
            },
            local: vec![vec![]; hi - lo],
            cache: HashMap::new(),
        };
        let end = *cut.last().unwrap();
        let mut earlier = vec![];
        for i in lo..hi {
            if edit.hidden(i) {
                continue;
            }
            for v in reads(edit.op(p.ops[i])) {
                if v >= N + lo {
                    continue;
                }
                if v >= N + cut[0] {
                    let k = cut.partition_point(|&x| x <= v - N) - 1;
                    out.needs |= 1 << k;
                }
                if edit.life(t, v).1 > end {
                    continue;
                }
                if let Some(at) = earlier.iter().position(|&x| x == v) {
                    out.incoming[at].at = i - lo;
                } else {
                    earlier.push(v);
                    out.incoming.push(Expiry {
                        at: i - lo,
                        input: v,
                        current: v,
                        channel: 0,
                        tier: p.tiers[v],
                        required: masks[v] & !(1 << index),
                    });
                }
            }
            let pos = i - lo;
            let id = i + N;
            let tier = p.tiers[id];
            out.base.tiers[pos] = tier as u8;
            let (_, last, w) = edit.life(t, id);
            if last > hi {
                out.out[tier] += 1;
                out.fixed.push((pos, tier));
            } else {
                let final_pos = last - 1 - lo;
                out.local[final_pos].push(tier);
                out.internal.push((pos, final_pos, w));
                out.cost += (tier * w) as i32;
            }
        }
        out.incoming.sort_unstable_by_key(|e| e.at);
        out
    }
    fn profile(&self, done: usize, free: [i8; Z]) -> (Profile, [i8; Z]) {
        let mut next = free;
        for (z, &w) in self.out.iter().enumerate() {
            next[z] -= w;
        }
        let mut release = 0u128;
        for (k, input) in self.incoming.iter().enumerate() {
            if input.required & !done == 0 {
                next[input.tier] += 1;
                release |= 1 << k;
            }
        }
        (
            Profile {
                free,
                release,
                links: 0,
                credit: 0,
                phase: self.phase,
            },
            next,
        )
    }
    fn fixed_fits(&self, profile: Profile) -> bool {
        let mut free = profile.free;
        let mut k = 0;
        for pos in 0..self.hi - self.lo {
            if self.edit.hidden(self.lo + pos) {
                continue;
            }
            while k < self.incoming.len() && self.incoming[k].at == pos {
                if profile.release >> k & 1 != 0 {
                    free[profile.tier(self.incoming[k].tier, self.incoming[k].channel)] += 1;
                }
                k += 1;
            }
            for &z in &self.local[pos] {
                free[z] += 1;
            }
            let z = profile.tier(self.base.tiers[pos] as usize, self.channels[pos]);
            free[z] -= 1;
            if free[z] < 0 {
                return false;
            }
        }
        true
    }
    fn assign(&mut self, profile: Profile, c: &Config, result: &mut Results) -> Assignment {
        if let Some(old) = self.cache.get(&profile) {
            return *old;
        }
        result.placements += 1;
        let mut best = if self.fixed_fits(profile) {
            let mut best = self.base;
            if profile.links != 0 {
                for &(pos, z) in &self.fixed {
                    best.tiers[pos] = profile.tier(z, self.channels[pos]) as u8;
                }
            }
            best
        } else {
            Assignment::default()
        };
        if !c.chunks.enabled(LOCK) && !self.internal.is_empty() {
            let mut bound = self.cost
                + if best.gain == 0 {
                    -1
                } else {
                    c.chunks.debt as i32 + profile.credit
                };
            let mut pool = Pool::default();
            pool.begin(&profile.free);
            for (k, input) in self.incoming.iter().enumerate() {
                if profile.release >> k & 1 != 0 {
                    pool.release(profile.tier(input.tier, input.channel), input.at);
                }
            }
            for &(pos, z) in &self.fixed {
                pool.reserve(profile.tier(z, self.channels[pos]), pos);
            }
            for &(pos, last, w) in &self.internal {
                pool.request(pos, last, w);
            }
            let len = self.hi - self.lo;
            while bound >= 0 {
                let mut trial = pool.clone();
                let found = trial.solve(len, c.nodes, bound);
                result.solves += 1;
                result.nodes += trial.nodes;
                result.clipped += usize::from(found.is_none() && trial.nodes >= c.nodes);
                let Some(left) = found else {
                    break;
                };
                let cost = bound - left;
                best.gain = self.cost - cost;
                for (i, &z) in trial.tiers[..len].iter().enumerate() {
                    best.tiers[i] = z as u8;
                }
                bound = cost - 1;
            }
        }
        if best.gain != NONE {
            best.gain += profile.credit;
            if best.gain < -(c.chunks.debt as i32) {
                best.gain = NONE;
            }
        }
        self.cache.insert(profile, best);
        best
    }
}
#[derive(Clone, Copy, Default)]
struct State {
    rank: [i32; 2],
    projected: i32,
    code: u128,
    gain: i32,
    moved: usize,
    reward: usize,
    priority: u64,
    free: [i8; Z],
    via: usize,
    assignment: Assignment,
}
impl State {
    fn key(&self, far: bool) -> ([i32; 2], i32, usize, usize, u64) {
        (
            self.rank,
            self.gain,
            self.reward,
            if far {
                self.moved
            } else {
                usize::from(self.moved > 0)
            },
            self.priority,
        )
    }
}
struct Slice {
    projected: i32,
    updates: Vec<(usize, Op)>,
    order: Vec<usize>,
    tiers: Vec<usize>,
    gain: i32,
    sequence: Vec<usize>,
    charges: Vec<i32>,
    travel: usize,
}
#[cfg(test)]
fn solve(
    t: &Index<'_>,
    cut: &[usize],
    c: &Config,
    masks: &mut [usize],
    results: &mut Results,
) -> Option<Slice> {
    solve_edit(t, cut, c, masks, results, Edit::default(), &[])
}
fn solve_edit(
    t: &Index<'_>,
    cut: &[usize],
    c: &Config,
    masks: &mut [usize],
    results: &mut Results,
    edit: Edit,
    fields: &[super::pricing::Prices],
) -> Option<Slice> {
    let n = cut.len() - 1;
    let end = *cut.last().unwrap();
    let p = t.p;
    for o in &p.ops[cut[0]..end] {
        for v in reads(*o) {
            masks[v] = 0;
        }
    }
    for k in 0..n {
        for i in cut[k]..cut[k + 1] {
            if edit.hidden(i) {
                continue;
            }
            for v in reads(edit.op(p.ops[i])) {
                masks[v] |= 1 << k;
            }
        }
    }
    let mut pieces = (0..n)
        .map(|k| Piece::new(t, cut, k, masks, edit))
        .collect::<Vec<_>>();
    if c.chunks.turn > 0 {
        chain::configure(t, &mut pieces, cut, c, results);
    }
    if c.chunks.slots > 0 || c.chunks.inventory > 0 || c.chunks.price > 0 {
        return mobile::solve(t, &mut pieces, cut, c, results, fields);
    }
    let mut paths = vec![
        State {
            gain: NONE,
            ..Default::default()
        };
        1 << n
    ];
    paths[0] = State {
        free: t.free[cut[0]],
        priority: c.stream.seed as u64,
        ..Default::default()
    };
    let full = (1 << n) - 1;
    let far = c.chunks.enabled(FAR);
    for done in 0usize..full {
        let current = paths[done];
        if current.gain == NONE {
            continue;
        }
        results.states += 1;
        let rank = done.count_ones() as usize;
        let mut remaining = if c.chunks.enabled(ORIGINAL) {
            1 << rank
        } else {
            full ^ done
        };
        while remaining != 0 {
            let k = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let piece = &mut pieces[k];
            if piece.needs & !done != 0 {
                continue;
            }
            if !piece.roles.is_empty() {
                chain::prepare(t, piece, done);
            }
            results.edges += 1;
            let (profile, free) = piece.profile(done, current.free);
            if free.iter().any(|&x| x < 0) {
                continue;
            }
            let assignment = piece.assign(profile, c, results);
            if assignment.gain == NONE {
                continue;
            }
            results.affordable += 1;
            let candidate = State {
                rank: [0, 0],
                projected: 0,
                code: 0,
                gain: current.gain + assignment.gain,
                moved: current.moved + k.abs_diff(rank),
                reward: current.reward
                    + if c.chunks.enabled(PREFER_TURNS) {
                        piece.reward
                    } else {
                        0
                    },
                priority: random(current.priority ^ (((done << 6) | (k + 1)) as u64)),
                free,
                via: k,
                assignment,
            };
            let prior = &mut paths[done | 1 << k];
            debug_assert!(prior.gain == NONE || prior.free == candidate.free);
            if candidate.key(far) > prior.key(far) {
                *prior = candidate;
            }
        }
    }
    let best = paths[full];
    if best.gain == NONE {
        return None;
    }
    debug_assert_eq!(best.free, t.free[end]);
    let mut visits = vec![];
    let mut done = full;
    while done != 0 {
        let entry = paths[done];
        visits.push(entry);
        done ^= 1 << entry.via;
    }
    Some(rebuild(
        &pieces,
        visits,
        best,
        &inventory::Inventory::default(),
    ))
}
fn rebuild(
    pieces: &[Piece],
    visits: Vec<State>,
    best: State,
    terms: &inventory::Inventory,
) -> Slice {
    let n = pieces.len();
    let len = pieces[n - 1].hi - pieces[0].lo;
    let mut out = Slice {
        projected: best.projected,
        updates: vec![],
        order: Vec::with_capacity(len),
        tiers: Vec::with_capacity(len),
        gain: best.gain + pieces[0].edit.gain,
        sequence: Vec::with_capacity(n),
        charges: Vec::with_capacity(n),
        travel: best.moved,
    };
    let mut done = 0;
    for entry in visits.into_iter().rev() {
        let part = &pieces[entry.via];
        out.sequence.push(entry.via);
        out.charges.push(entry.assignment.gain);
        for i in part.lo..part.hi {
            if !part.edit.hidden(i) {
                let change = part
                    .roles
                    .iter()
                    .find(|r| r.applies(i))
                    .and_then(|r| r.placed(done))
                    .or_else(|| terms.rewrite(part, i, entry.code));
                if let Some((_, name, op)) = part.exchange.filter(|&(at, _, _)| at == i) {
                    out.updates.push((
                        out.order.len(),
                        change.map_or(op, |(_, replacement)| replacement),
                    ));
                    out.order.push(name);
                } else if let Some((at, op)) = change {
                    out.updates.push((out.order.len(), op));
                    out.order.push(at);
                } else {
                    out.order.push(i);
                }
                out.tiers.push(entry.assignment.tiers[i - part.lo] as usize);
            }
        }
        done |= 1 << entry.via;
    }
    out
}
fn boundaries(t: &Index<'_>, cfg: Params) -> Vec<usize> {
    let p = t.p;
    if cfg.enabled(BY_INSTRUCTION) {
        return (0..=p.ops.len()).collect();
    }
    let mut cuts = vec![];
    for (i, o) in p.ops.iter().enumerate() {
        if o.code != Code::Mul {
            continue;
        }
        let mut start = i;
        if !cfg.enabled(KEEP_COPIES) {
            while start > 0 && p.ops[start - 1].code == Code::Copy {
                start -= 1;
            }
        }
        cuts.push(start);
    }
    cuts.push(p.ops.len());
    cuts
}
fn search_inner(
    t: &Index<'_>,
    physical: Option<&Index<'_>>,
    e: &mut Engine,
    c: &Config,
    mut target: i32,
) -> Results {
    let mut graph = physical
        .map(|original| original.p.ops.clone())
        .unwrap_or_default();
    let cfg = c.chunks;
    let mut r = Results {
        dynamic: cfg.turn > 0 || cfg.inventory > 0,
        inventory: cfg.inventory > 0,
        priced: cfg.price > 0,
        exits: cfg.exits > 0,
        pooled: physical.is_some(),
        ..Default::default()
    };
    let p = t.p;
    let boundaries = boundaries(t, cfg);
    let step = if cfg.stride == 0 {
        cfg.size
    } else {
        cfg.stride
    };
    let count = cfg.size * cfg.count;
    let mut masks = vec![0usize; p.tiers.len()];
    for base in (0..boundaries.len().saturating_sub(count)).step_by(step) {
        let lo = boundaries[base];
        let hi = boundaries[base + count];
        if physical.is_some() && hi - lo > W {
            continue;
        }
        if !(c.low..c.high).contains(&t.rank[lo]) || t.rank[lo] == t.rank[hi] {
            continue;
        }
        let mut cut = Vec::with_capacity(cfg.count + 1);
        for k in 0..=cfg.count {
            let mut x = base + k * cfg.size;
            if k > 0 && k < cfg.count && cfg.enabled(JITTER) && cfg.size > 1 {
                let y = random((c.stream.seed as u64).wrapping_add(x as u64));
                let offset = if cfg.size == 2 { y % 2 } else { y % 3 };
                x = x + offset as usize - 1;
            }
            cut.push(boundaries[x]);
        }
        if cut.windows(2).any(|w| w[1] - w[0] > W) {
            continue;
        }
        r.windows += 1;
        for edit in exits::choices(t, &cut, c) {
            r.proposed += usize::from(edit.exit.enabled());
            r.variants += usize::from(edit.count > 0);
            let Some(out) = solve_edit(t, &cut, c, &mut masks, &mut r, edit, &e.prices) else {
                continue;
            };
            r.reordered += usize::from(out.travel > 0);
            if cfg.price > 0 {
                r.estimates += 1;
                r.encouraging += usize::from(out.projected > 0);
            }
            if out.gain >= 0 && !out.updates.is_empty() {
                r.swapped += 1;
                r.remapped += out.updates.len();
            }
            r.positive += usize::from(out.gain > 0);
            r.tied += usize::from(
                (out.travel > 0 || edit.count > 0 || !out.updates.is_empty()) && out.gain == 0,
            );
            if out.gain >= 0 {
                r.accepted += usize::from(edit.exit.enabled());
                r.eliminated += edit.count;
            }
            if physical.is_some() {
                if out.gain < -(cfg.loss as i32) {
                    continue;
                }
            } else if out.gain < target && !(out.gain == 0 && e.bank.enabled()) {
                continue;
            }
            if out.gain == 0 && cfg.enabled(PREFER_TURNS) && out.updates.is_empty() {
                continue;
            }
            if out.travel == 0 && out.gain == 0 && edit.count == 0 && out.updates.is_empty() {
                continue;
            }
            let first = (lo..hi).find(|&i| p.ops[i].code == Code::Mul).unwrap();
            let last = (lo..hi).rfind(|&i| p.ops[i].code == Code::Mul).unwrap();
            let plan = Plan {
                left: head(first),
                right: head(last),
                extra: None,
                double: None,
                source: p.ops[first].a,
                plain: true,
                rotate: false,
                closed: true,
                split: 152 + usize::from(edit.count > 0) + 2 * usize::from(!out.updates.is_empty()),
                gap: lo,
                invert: false,
                offset: out.travel as i32,
            };
            let mut patch = Patch {
                plan,
                lo,
                hi,
                ops: out.order.iter().map(|&i| edit.op(p.ops[i])).collect(),
                order: out.order,
                tiers: out.tiers,
                saving: out.gain,
                remote: 0,
                flips: vec![],
                balanced: vec![],
            };
            for &(i, op) in &out.updates {
                patch.ops[i] = op;
            }
            if let Some(origin) = physical {
                #[cfg(test)]
                if cfg.price > 0 && r.trials < 48 {
                    rate::check(origin, &e.prices, &patch, out.projected);
                }
                for (&at, &op) in patch.order.iter().zip(&patch.ops) {
                    graph[at] = op;
                }
                r.trials += 1;
                let Some(candidate) = e.splice(
                    origin,
                    plan,
                    target,
                    c.nodes,
                    (lo, hi, &patch.order),
                    &graph,
                ) else {
                    continue;
                };
                r.recovered += 1;
                patch = candidate;
            }
            if patch.saving < target {
                e.bank.insert(p, patch);
            } else {
                r.choice = json!({"cuts":cut,"sequence":out.sequence,"savings":out.charges});
                if !out.updates.is_empty() {
                    r.choice["turns"] = json!(out
                        .updates
                        .iter()
                        .map(|(i, op)| [*i, op.a, op.b])
                        .collect::<Vec<_>>());
                }
                if edit.exit.enabled() {
                    r.choice["exits"] = json!([edit.exit.promote, edit.exit.replace]);
                }
                if edit.count > 0 {
                    r.choice["deleted"] = json!(edit.ids());
                    r.choice["rewiring"] = json!(edit.gain);
                }
                if physical.is_some() {
                    r.choice["physical"] = json!(patch.saving);
                    if cfg.price > 0 {
                        r.choice["projected"] = json!(out.projected);
                    }
                }
                target = patch.saving + 1;
                r.best = Some(patch);
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    fn fixed_valid(t: &Index<'_>, cut: &[usize], sequence: &[usize]) -> bool {
        valid_tiers(t, cut, sequence, &t.p.tiers)
    }
    fn valid_tiers(t: &Index<'_>, cut: &[usize], sequence: &[usize], tiers: &[usize]) -> bool {
        let begin = cut[0];
        let end = *cut.last().unwrap();
        let order = sequence
            .iter()
            .flat_map(|&k| cut[k]..cut[k + 1])
            .collect::<Vec<_>>();
        let mut last = vec![0; t.p.tiers.len()];
        let mut done = vec![false; end - begin];
        for (j, &i) in order.iter().enumerate() {
            for v in reads(t.p.ops[i]) {
                if v >= N + begin && !done[v - N - begin] {
                    return false;
                }
                last[v] = j;
            }
            done[i - begin] = true;
        }
        let mut room = t.free[begin];
        for (j, &i) in order.iter().enumerate() {
            for v in reads(t.p.ops[i]) {
                if t.lives[v].1 <= end && last[v] == j {
                    room[tiers[v]] += 1;
                }
            }
            let z = tiers[N + i];
            room[z] -= 1;
            if room[z] < 0 {
                return false;
            }
        }
        assert_eq!(room, t.free[end]);
        true
    }
    fn exhaustive(t: &Index<'_>, cut: &[usize], sequence: &mut [usize], i: usize) -> usize {
        if i == sequence.len() {
            if fixed_valid(t, cut, sequence) {
                return sequence
                    .iter()
                    .enumerate()
                    .map(|(j, &z)| j.abs_diff(z))
                    .sum();
            }
            return 0;
        }
        let mut far = 0;
        for j in i..sequence.len() {
            sequence.swap(i, j);
            far = far.max(exhaustive(t, cut, sequence, i + 1));
            sequence.swap(i, j);
        }
        far
    }
    #[test]
    fn fixed_masks_match_all_permutations() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let mut c = Config::default();
        c.chunks.mode = LOCK | FAR;
        let mut masks = vec![0; p.tiers.len()];
        let mut moved = 0;
        for i in 0..64 {
            let start = i * 161;
            let size = 1 + i % 7;
            let cut = (0..=5).map(|k| start + k * size).collect::<Vec<_>>();
            let expected = exhaustive(&t, &cut, &mut [0, 1, 2, 3, 4], 0);
            let outcome = solve(&t, &cut, &c, &mut masks, &mut Results::default()).unwrap();
            assert_eq!(outcome.travel, expected);
            assert!(fixed_valid(&t, &cut, &outcome.sequence));
            moved += usize::from(outcome.travel > 0);
        }
        assert!(moved > 0);
    }
    #[test]
    fn fixed_order_can_reassign_internal_lifetime() {
        let mut p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let v = (N..N + 20)
            .find(|&v| p.lives()[v].1 <= 20 && p.tiers[v] < 10)
            .unwrap();
        let prior = p.tiers[v];
        p.tiers[v] = 30;
        p.addresses().unwrap();
        let t = Index::new(&p).unwrap();
        let c = Config {
            chunks: Params {
                count: 4,
                size: 20,
                mode: BY_INSTRUCTION | ORIGINAL,
                ..Default::default()
            },
            high: 1,
            nodes: 4096,
            ..Default::default()
        };
        let mut bank = Engine::new(&p, c.loan);
        let results = search(&t, &mut bank, &c, 1);
        let q = results.best.unwrap().apply(&p).unwrap();
        assert!(p.score() - q.score() >= 30 - prior);
        assert_eq!(q.ops, p.ops);
    }

    #[test]
    fn mobile_masks_match_tiers_and_permutations() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let mut c = Config::default();
        c.chunks.mode = LOCK | FAR;
        c.chunks.slots = 2;
        c.chunks.cross = 3;
        c.chunks.debt = 128;
        c.chunks.width = 512;
        let mut masks = vec![0; p.tiers.len()];
        let mut examined = 0;
        for i in 0..40 {
            let start = 11 + i * 241;
            let size = 1 + i % 3;
            let cut = (0..=4).map(|k| start + k * size).collect::<Vec<_>>();
            let mut selected = vec![];
            for w in cut.windows(2) {
                for v in N + w[0]..N + w[1] {
                    if p.tiers[v] <= 2 && (w[1] + 1..=cut[4]).contains(&t.lives[v].1) {
                        selected.push(v);
                    }
                }
            }
            if selected.is_empty() {
                continue;
            }
            let mut results = Results::default();
            let out = solve(&t, &cut, &c, &mut masks, &mut results).unwrap();
            assert_eq!(results.clipped_states, 0);
            let mut best = (0, 0);
            let mut tiers = p.tiers.clone();
            for labels in 0..1usize << selected.len() {
                let mut gain = 0;
                for (j, &v) in selected.iter().enumerate() {
                    let z = 1 + ((labels >> j) & 1);
                    gain += (p.tiers[v] as i32 - z as i32) * t.lives[v].2 as i32;
                    tiers[v] = z;
                }
                for a in 0..4 {
                    for b in 0..4 {
                        if a == b {
                            continue;
                        }
                        for j in 0..4 {
                            if a == j || b == j {
                                continue;
                            }
                            let sequence = [a, b, j, 6 - a - b - j];
                            if valid_tiers(&t, &cut, &sequence, &tiers) {
                                let travel = sequence
                                    .iter()
                                    .enumerate()
                                    .map(|(r, &k)| r.abs_diff(k))
                                    .sum();
                                best = best.max((gain, travel));
                            }
                        }
                    }
                }
            }
            assert_eq!((out.gain, out.travel), best, "mask range {cut:?}");
            for (&op, &z) in out.order.iter().zip(&out.tiers) {
                tiers[op + N] = z;
            }
            assert!(valid_tiers(&t, &cut, &out.sequence, &tiers));
            examined += 1;
        }
        assert!(examined >= 10);
    }

    #[test]
    fn mobile_mask_can_reassign_crossing_lifetime_with_fixed_internal_tiers() {
        let mut p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let i = (0..p.ops.len() - 5)
            .find(|&i| {
                let v = N + i;
                let (_, last, _) = t.lives[v];
                p.tiers[v] == 1 && last <= i + 4 && (i + 1..last).all(|j| t.free[j][4] > 0)
            })
            .unwrap();
        let v = N + i;
        p.tiers[v] = 4;
        p.addresses().unwrap();
        let t = Index::new(&p).unwrap();
        let mut c = Config::default();
        c.chunks.mode = LOCK | ORIGINAL;
        c.chunks.slots = 4;
        let mut masks = vec![0; p.tiers.len()];
        let cut = (i..=i + 4).collect::<Vec<_>>();
        let out = solve(&t, &cut, &c, &mut masks, &mut Results::default()).unwrap();
        assert_eq!(out.travel, 0);
        assert!(out.gain >= 3 * t.lives[v].2 as i32);
    }

    #[test]
    fn remove_two_relays_in_series_at_fixed_positions() {
        let mut p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let lives = p.lives();
        let v = (N..N + 13).find(|&v| lives[v].1 <= 14).unwrap();
        let z = p.tiers[v];
        let pos = v - N + 1;
        for op in &mut p.ops[pos..] {
            if op.a >= v {
                op.a += 2;
            }
            if op.b >= v {
                op.b += 2;
            }
        }
        for u in &mut p.outputs {
            if *u >= v {
                *u += 2;
            }
        }
        for i in 0..2 {
            p.ops.insert(
                pos + i,
                Op {
                    code: Code::Copy,
                    a: v + i,
                    b: v + i,
                },
            );
            p.tiers.insert(v + 1 + i, z);
        }
        p.verify().unwrap();
        p.addresses().unwrap();
        let t = Index::new(&p).unwrap();
        for slots in [0, 3] {
            let c = Config {
                chunks: Params {
                    count: 4,
                    size: 4,
                    stride: 16384,
                    mode: BY_INSTRUCTION | ORIGINAL | LOCK,
                    slots,
                    drop: 2,
                    pick: 64,
                    ..Default::default()
                },
                ..Default::default()
            };
            let r = search(&t, &mut Engine::new(&p, c.loan), &c, 1);
            let out = r.best.unwrap().apply(&p).unwrap();
            assert_eq!(out.ops.len() + 2, p.ops.len());
            assert!(out.score() + 2 * z <= p.score());
        }
    }

    #[test]
    fn serial_dot_carries_follow_the_chosen_group_order() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for (slots, turn) in [(0, 1), (3, 2), (4, 3)] {
            let c = Config {
                chunks: Params {
                    count: 7,
                    size: 1,
                    stride: 2,
                    turn,
                    mode: FAR | PREFER_TURNS,
                    slots,
                    cross: 2,
                    ..Default::default()
                },
                high: 800,
                nodes: 112,
                ..Default::default()
            };
            let r = search(&t, &mut Engine::new(&p, c.loan), &c, 0);
            assert!(r.chains > 0 && r.swapped > 0);
            let patch = r.best.unwrap();
            let turns = r.choice["turns"].as_array().unwrap();
            assert!(turns.len() >= 2);
            let q = patch.apply(&p).unwrap();
            assert_eq!(q.ops.len(), p.ops.len());
            assert_ne!(q.ops, p.ops);
            let old = &t.tags;
            let new = q.tags().unwrap();
            assert_eq!(
                p.outputs.iter().map(|&v| old[v]).collect::<Vec<_>>(),
                q.outputs.iter().map(|&v| new[v]).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn nominal_packet_orders_receive_physical_assignment() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for rescue in [1, 2, 3] {
            let mut c = Config {
                chunks: Params {
                    count: 7,
                    size: 1,
                    stride: 2,
                    turn: 2,
                    mode: FAR,
                    slots: 3,
                    cross: 2,
                    rescue,
                    ..Default::default()
                },
                high: 420,
                nodes: 112,
                ..Default::default()
            };
            c.loan.tier = 1;
            c.loan.partner = 2;
            c.loan.pool = true;
            c.loan.limit = 12;
            c.loan.debt = 8;
            c.loan.reflow = 1;
            c.loan.smooth = 12;
            let mut e = Engine::new(&p, c.loan);
            e.costed = true;
            let r = search(&t, &mut e, &c, 0);
            assert!(r.trials > 0);
            let q = r.best.unwrap().apply(&p).unwrap();
            assert!(q.score() <= p.score());
            assert_eq!(q.ops.len(), p.ops.len());
        }
    }

    #[test]
    fn inventory_rebinds_crossing_terms_at_fixed_and_variable_group_order() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for (slots, order, drop) in [(0, ORIGINAL, 0), (3, 0, 0), (3, 0, 1)] {
            let c = Config {
                chunks: Params {
                    count: 7,
                    size: 1,
                    // The deletion witness starts at product 393.
                    stride: 3,
                    inventory: 16,
                    mode: FAR | PREFER_TURNS | order,
                    slots,
                    cross: 2,
                    drop,
                    ..Default::default()
                },
                high: 1250,
                nodes: 112,
                ..Default::default()
            };
            let r = search(&t, &mut Engine::new(&p, c.loan), &c, 0);
            assert!(
                r.matches > 0 && r.swapped > 0,
                "slots {slots}, order {order}, deletions {drop}"
            );
            let patch = r.best.unwrap();
            let q = patch.apply(&p).unwrap();
            assert_ne!(p.ops, q.ops);
            assert_eq!(q.ops.len() + drop, p.ops.len());
            if order == ORIGINAL {
                assert!(patch.order.is_sorted());
            }
            assert_eq!(q.tags().unwrap().len(), q.tiers.len());
        }
    }

    #[test]
    fn incremental_prices_against_complete_lifetime_reconstruction() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for (rescue, price, turn, inventory, local, drop, exits) in [
            (1, 1, 1, 0, 0, 0, 0),
            (2, 2, 2, 0, 0, 1, 0),
            (3, 3, 3, 0, 0, 2, 0),
            (1, 2, 0, 16, 0, 0, 0),
            (2, 1, 0, 16, 3, 1, 0),
            (3, 3, 0, 16, 3, 0, 3),
            (1, 2, 0, 16, 3, 1, 3),
        ] {
            let mut c = Config {
                chunks: Params {
                    count: 7,
                    size: 1,
                    stride: 2,
                    turn,
                    inventory,
                    local,
                    drop,
                    exits,
                    rescue,
                    price,
                    mode: FAR,
                    slots: 3,
                    cross: 2,
                    width: 24,
                    loss: 12,
                    ..Default::default()
                },
                high: 240,
                nodes: 112,
                ..Default::default()
            };
            c.loan.tier = 1;
            c.loan.partner = 2;
            c.loan.levels[0] = [4, 5];
            c.loan.pool = true;
            c.loan.limit = 12;
            c.loan.debt = 8;
            c.loan.reflow = 1;
            c.loan.smooth = 12;
            let mut e = Engine::new(&p, c.loan);
            e.costed = true;
            let r = search(&t, &mut e, &c, 0);
            assert!(
                r.trials > 0,
                "rescue {rescue}, price {price}, turn {turn}, drop {drop}, exits {exits}"
            );
            if let Some(q) = r.best {
                q.apply(&p).unwrap();
            }
        }
    }
}
