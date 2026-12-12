//! Pool up to six raw inputs and two complete reductions. Two sites can
//! exchange arbitrary products. Four sites span both contraction labels
//! of two outputs that share a row or column.
//! Unlike separate quotes for A, B and C, the state tracks simultaneous
//! demand for each tier at every original or inserted operation.
use super::{joint::Limits, mix, trees::Pair, Problem};
use crate::duplex::Edits;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use sutro16::{Code, Op, Program};

const N: usize = 512;
const NONE: u8 = 255;
mod carriers;
mod exterior;
pub mod flex;
use super::joint::{trellis::Prefix, Lift};
use carriers::{owner, tier, Live, Space};

#[derive(Clone, Copy, Debug, Default)]
pub struct Motion {
    pub slide: usize,
    pub dense: usize,
    pub corridor: usize,
    pub greedy: bool,
    pub either: bool,
    pub borrow: usize,
    pub distance: usize,
    pub premium: i32,
}
pub struct Sites<'a> {
    problem: &'a Problem,
    products: Vec<usize>,
}
impl<'a> Sites<'a> {
    pub fn new(problem: &'a Problem) -> Self {
        let mut products = vec![0; 4096];
        for (u, &rank) in problem.groups.ranks.iter().enumerate() {
            products[rank] = u;
        }
        Self { problem, products }
    }
    pub fn axes(&self, [x, y]: [usize; 2]) -> usize {
        let d = self.products[x] ^ self.products[y];
        [0, 4, 8].into_iter().filter(|&j| d >> j & 15 != 0).count()
    }
    pub fn legal(&self, [x, y]: [usize; 2]) -> bool {
        x < y && y < 4096 && self.products[x] / 16 != self.products[y] / 16
    }
    pub fn rectangles(&self, axis: &str, spread: usize, gap: usize) -> Vec<[usize; 4]> {
        let mut keys = Vec::new();
        let rank = |y: usize, k: usize| self.problem.groups.ranks[y * 16 + k];
        for a in 0..256 {
            for b in a + 1..256 {
                let rows = a % 16 == b % 16 && axis != "column";
                let cols = a / 16 == b / 16 && axis != "row";
                if !rows && !cols {
                    continue;
                }
                for h in 0..16 {
                    for k in h + 1..16 {
                        if spread == 0 && h / 2 != k / 2 || spread > 0 && k - h > spread {
                            continue;
                        }
                        let mut v = [rank(a, h), rank(a, k), rank(b, h), rank(b, k)];
                        v.sort_unstable();
                        if v[3] - v[0] <= gap {
                            keys.push(v);
                        }
                    }
                }
            }
        }
        keys
    }
    pub fn solve(
        &self,
        sites: &[usize],
        pattern: usize,
        c: Limits,
        motion: Motion,
    ) -> Result<(Option<Program>, Stats), String> {
        if !matches!(sites.len(), 2 | 4)
            || sites.windows(2).any(|q| q[0] >= q[1])
            || *sites.last().unwrap() >= 4096
            || c.width == 0
            || pattern >= if sites.len() == 2 { 2 } else { 24 }
        {
            return Err("invalid product selection or order".into());
        }
        let selected = sites.iter().map(|&i| self.products[i]).collect::<Vec<_>>();
        let mut outputs = selected.iter().map(|v| v / 16).collect::<Vec<_>>();
        outputs.sort_unstable();
        outputs.dedup();
        if outputs.len() != 2 {
            return Err("need exactly two output groups".into());
        }
        let mut free = (0..sites.len()).collect::<Vec<_>>();
        let mut order = Vec::new();
        let mut index = if c.hold { 0 } else { pattern };
        while !free.is_empty() {
            let stride = [1, 1, 2, 6][free.len() - 1];
            order.push(free.remove(index / stride));
            index %= stride;
        }
        let mut task = Task::new(self.problem, &selected, &order, c, motion)?;
        let mut info = Stats {
            steps: task.cuts.len(),
            source: selected
                .iter()
                .map(|&v| [v / 256, v / 16 % 16, v % 16])
                .collect(),
            positions: vec![(0, 0); sites.len()],
            order,
            ..Stats::default()
        };
        let Some(path) = task.explore(&mut info, !motion.greedy, None) else {
            return Ok((None, info));
        };
        let q = task.replay(&self.problem.trace.p, &path, &mut info, None)?;
        Ok((Some(q), info))
    }
}
#[derive(Default)]
pub struct Stats {
    pub source: Vec<[usize; 3]>,
    pub positions: Vec<(usize, usize)>,
    pub order: Vec<usize>,
    pub offers: usize,
    pub transfers: Vec<(usize, usize, usize, i32)>,
    pub steps: usize,
    pub states: usize,
    pub edges: usize,
    pub discarded: usize,
    pub peak: usize,
    pub delta: Option<i32>,
    pub fees: [i32; 2],
}
impl Stats {
    pub fn report(&self) -> Value {
        json!({"offers":self.offers,"transfers":self.transfers,"source":self.source,"order":self.order,"positions":self.positions,"steps":self.steps,"states":self.states,"edges":self.edges,"discarded":self.discarded,
            "peak":self.peak,"delta":self.delta,"fees":self.fees})
    }
}
#[derive(Clone, Copy, Default)]
enum Capture {
    #[default]
    None,
    Old(usize),
    Insert(usize),
}
#[derive(Clone, Copy)]
struct Cut {
    demand: [u8; 2],
    op: usize,
    capture: Capture,
    sum: Option<usize>,
    cap: [u8; 32],
    slots: Space,
    needed: u8,
    locked: Option<Live>,
    terms: u8,
    future: u8,
    at: (usize, usize),
    offers: [usize; 2],
    idle: u32,
}
impl Default for Cut {
    fn default() -> Self {
        Self {
            demand: [NONE; 2],
            op: 0,
            capture: Capture::None,
            sum: None,
            cap: [0; 32],
            slots: 0,
            needed: 0,
            locked: None,
            terms: 0,
            future: 0,
            at: (0, 0),
            offers: [0; 2],
            idle: 0,
        }
    }
}
#[derive(Clone, Copy, Default)]
struct State {
    live: Live,
    sums: u64,
    cost: i32,
    parent: usize,
    target: u8,
    pending: u8,
    shift: usize,
    prefix: Prefix,
}

impl Cut {
    fn available(&self, mut sums: u64) -> Option<Space> {
        let mut cap = self.cap;
        let mut word = self.slots;
        while sums != 0 {
            let z = ((sums >> 1) & 31) as usize;
            if cap[z] == 0 {
                return None;
            }
            cap[z] -= 1;
            if cap[z] < 6 {
                word -= 1u128 << (4 * z);
            }
            sums >>= 6;
        }
        Some(word)
    }
    #[inline]
    fn read(&self, live: Live) -> Option<i32> {
        let mut sum = 0;
        for owner in self.demand {
            if owner == NONE {
                continue;
            }
            let src = live.cheapest(owner);
            if src == NONE {
                return None;
            }
            sum += tier(src) as i32;
        }
        Some(sum)
    }
    fn routes(&self, live: Live, cap: Space, offer: impl FnMut(Live, u8, i32)) {
        live.routes(
            self.needed,
            !matches!(self.capture, Capture::None),
            cap,
            offer,
        )
    }
}
/// Future cost for each possible single carrier when other inputs do
/// not compete for slots. This guides beam ordering only. Multiple
/// existing aliases can do better and overlapping demands can do worse.
#[derive(Clone, Copy, Default)]
struct Guide {
    price: [[i32; 32]; 6],
}
impl Guide {
    fn suffix(cuts: &[Cut]) -> Vec<Self> {
        const INF: i32 = 1 << 18;
        let mut v = vec![Self::default(); cuts.len()];
        let mut future = Self::default();
        for (i, e) in cuts.iter().enumerate().rev() {
            v[i] = future;
            for s in 0..6 {
                let live = e.needed >> s & 1 != 0;
                let read = e.demand.contains(&(s as u8));
                if !live && !read {
                    continue;
                }
                let copy = if live && !matches!(e.capture, Capture::None) {
                    (1..32)
                        .filter(|&z| e.cap[z] > 0)
                        .map(|z| v[i].price[s][z])
                        .min()
                        .unwrap_or(INF)
                } else {
                    INF
                };
                for z in 1..32 {
                    let hold = if !live {
                        0
                    } else if e.cap[z] == 0 {
                        INF
                    } else {
                        v[i].price[s][z]
                    };
                    let cost = hold.min(copy + z as i32) + i32::from(read) * z as i32;
                    future.price[s][z] = cost.min(INF);
                }
            }
        }
        v
    }
    #[inline]
    fn value(&self, live: Live, role: u8) -> i32 {
        let mut bits = live.carriers(role);
        let mut low = i32::MAX;
        while bits != 0 {
            low = low.min(self.price[role as usize][bits.trailing_zeros() as usize / 4]);
            bits &= bits - 1;
        }
        low
    }
}
struct Task {
    raw: Vec<usize>,
    starts: Vec<State>,
    pair: Pair,
    original: i32,
    cuts: Vec<Cut>,
    change: u16,
    mobile: bool,
    choose: [u8; 16],
    owners: Vec<u8>,
    inputs: Vec<[u8; 2]>,
    required: [u8; 16],
    limits: Limits,
    offers: Vec<exterior::Offer>,
}
impl Task {
    fn new(
        problem: &Problem,
        selected: &[usize],
        order: &[usize],
        c: Limits,
        motion: Motion,
    ) -> Result<Self, String> {
        let Motion {
            slide,
            dense,
            corridor,
            either,
            ..
        } = motion;
        let mobile = slide > 0;
        let t = &problem.trace;
        let sites = selected
            .iter()
            .map(|&i| problem.groups.occurrences[i])
            .collect::<Vec<_>>();
        let labels = selected.iter().map(|u| u / 16).collect::<Vec<_>>();
        let outputs = [
            labels[0],
            *labels.iter().find(|&&q| q != labels[0]).unwrap(),
        ];
        let owners = labels
            .iter()
            .map(|&q| u8::from(q != outputs[0]))
            .collect::<Vec<_>>();
        let inputs = selected
            .iter()
            .map(|&u| [u / 256 * 16 + u % 16, 256 + u % 16 * 16 + u / 16 % 16])
            .collect::<Vec<_>>();
        let mut raw = inputs.iter().flatten().copied().collect::<Vec<_>>();
        raw.sort_unstable();
        raw.dedup();
        if raw.len() > 6 {
            return Err("expected at most six raw symbols".into());
        }
        let symbol = |id| raw.iter().position(|&v| v == id).unwrap() as u8;
        let mut original = 0;
        let mut events = BTreeMap::<(usize, usize), Cut>::new();
        let mut positions = [usize::MAX; 4];
        positions[..sites.len()].copy_from_slice(&sites);
        let mut pair = Pair::scoped(
            t,
            &problem.groups,
            outputs,
            positions,
            super::Settings {
                sum_free: 0,
                ..c.settings
            },
        );
        let mut additions = Vec::new();
        let mut copies = Vec::new();
        if dense > 0 {
            for &v in &sites {
                for at in v.saturating_sub(dense).max(N)..=(v + dense).min(t.p.tiers.len() - 1) {
                    additions.push(at);
                    copies.push(at);
                }
            }
        }
        for v in pair.positions() {
            if c.sites & 1 != 0 {
                copies.push(v + 1);
            }
            if c.sites & 2 != 0 {
                copies.push(v);
            }
        }
        for &id in &raw {
            for (cell, n) in t.reservations(id) {
                original += (cell.z * n) as i32;
            }
            for (v, side, multiply) in t.uses(id) {
                let e = events.entry((v - N + 1, 0)).or_default();
                if multiply {
                    let dst = sites
                        .iter()
                        .position(|&at| v == at)
                        .map_or(id, |i| inputs[order[i]][usize::from(id >= 256)]);
                    if !mobile || !sites.contains(&v) {
                        e.demand[side] = symbol(dst);
                    }
                    e.op = v;
                } else {
                    e.capture = Capture::Old(v);
                }
                if c.settings.slots >= 1 {
                    copies.push(v);
                }
                if c.settings.slots >= 2 {
                    copies.push(v + 1);
                }
                if c.sites & 4 != 0 {
                    additions.push(v);
                }
                if c.sites & 8 != 0 {
                    additions.push(v - 1);
                }
            }
        }
        let end = events.last_key_value().unwrap().0 .0;
        for v in copies {
            if v - N < end {
                events.entry((v - N, 3)).or_default().capture = Capture::Insert(v);
            }
        }
        if c.sites & 28 != 0 || dense > 0 {
            pair.sites(t, additions, 0, c.sites & 16 != 0);
        }
        let mut targets = vec![0; sites.len()];
        let mut change = 0;
        for (i, &which) in order.iter().enumerate() {
            targets[which] = sites[i];
            if !mobile && owners[i] != owners[which] {
                change |= 1 << i;
            }
        }
        let available = mobile.then(|| pair.mobilize(&targets, slide, c.settings.relays));
        for (i, key) in pair.slots().enumerate() {
            let e = events.entry(key).or_default();
            e.sum = Some(i);
            e.terms = available.as_ref().map_or(0, |v| v[i]);
        }
        let offers = exterior::offers(problem, &sites, &raw, outputs, motion, &mut events);
        let mut cuts = Vec::new();
        let mut needed = 0;
        let mut future = 0;
        let mut end = t.room.n;
        for ((at, rank), mut cut) in events.into_iter().rev() {
            cut.at = (at, rank);
            cut.future = future;
            future |= cut.terms;
            cut.needed = needed;
            for x in cut.demand {
                if x != NONE {
                    needed |= 1u8 << x;
                }
            }
            let mut required = Live::default();
            for (s, &id) in raw.iter().enumerate() {
                for (cell, _) in t.reservations(id) {
                    if (cell.a..cell.b).contains(&at) {
                        cut.cap[cell.z] += 1;
                        required.put(s, cell.z);
                    }
                }
            }
            if corridor != 0
                && (at + N - 1 + corridor < sites[0]
                    || at + N - 1 > sites[sites.len() - 1] + corridor)
            {
                cut.locked = Some(required);
            }
            for (z, v) in cut
                .cap
                .iter_mut()
                .enumerate()
                .take(c.free.min(t.room.k) + 1)
                .skip(1)
            {
                *v += t.room.minimum(z, at, end.max(at + 1), 2) as u8;
            }
            if motion.borrow > 0 {
                for z in c.free + 1..=t.room.k {
                    if t.room.end(z, at) >= end.max(at + 1) {
                        cut.idle |= 1 << z;
                    }
                }
            }
            cuts.push(cut);
            end = at + usize::from(rank > 0);
        }
        cuts.reverse();
        let mut held = [0; 32];
        for cut in &mut cuts {
            if let Some(i) = cut.sum {
                held = pair.held(i);
            }
            let mut tiers = 0u32;
            for (z, (v, n)) in cut.cap.iter_mut().zip(held).enumerate() {
                *v += n;
                if *v > 0 {
                    tiers |= 1 << z;
                }
                cut.slots |= ((*v).min(6) as u128) << (z * 4);
            }
            if let Some(i) = cut.sum {
                pair.enlarge(i, cut.cap, tiers);
            }
        }
        fn roots(raw: &[usize], tiers: &[usize], opened: u8, live: Live, out: &mut Vec<State>) {
            let next = opened.count_ones() as usize;
            if next == raw.len() {
                if !out.iter().any(|q| q.live == live) {
                    out.push(State {
                        live,
                        ..State::default()
                    });
                }
                return;
            }
            for (j, &id) in raw.iter().enumerate() {
                if opened >> j & 1 == 0 {
                    let mut q = live;
                    q.put(next, tiers[id]);
                    roots(raw, tiers, opened | 1 << j, q, out);
                }
            }
        }
        let mut starts = Vec::new();
        roots(&raw, &t.p.tiers, 0, Live::default(), &mut starts);
        let all = (1u8 << sites.len()) - 1;
        if mobile {
            for root in &mut starts {
                root.pending = all;
            }
        }
        let inputs = inputs
            .into_iter()
            .map(|v| v.map(symbol))
            .collect::<Vec<_>>();
        let mut required = [0u8; 16];
        let mut choose = [0u8; 16];
        for pending in 1..=all {
            for &term in order {
                let bit = 1 << term;
                if pending & bit == 0 {
                    continue;
                }
                let [a, b] = inputs[term];
                required[pending as usize] |= 1 << a | 1 << b;
                if either || choose[pending as usize] == 0 {
                    choose[pending as usize] |= bit;
                }
            }
        }
        Ok(Self {
            raw,
            starts,
            pair,
            original,
            cuts,
            change,
            mobile,
            choose,
            owners,
            inputs,
            required,
            limits: c,
            offers,
        })
    }
    fn explore(
        &mut self,
        stats: &mut Stats,
        guided: bool,
        flex: Option<&flex::Flex>,
    ) -> Option<Vec<State>> {
        let guides = if guided {
            Guide::suffix(&self.cuts)
        } else {
            Vec::new()
        };
        let mut layers = vec![std::mem::take(&mut self.starts)];
        stats.offers = self.offers.len() - 1;
        let mut key = HashMap::<(Live, u64, u8, usize, u128), usize>::new();
        for (t, e) in self.cuts.iter().enumerate() {
            key.clear();
            let mut next = Vec::<State>::new();
            for (parent, p) in layers.last().unwrap().iter().enumerate() {
                for flip in 0..=usize::from(flex.is_some()) {
                    let mut timed = *e;
                    let (prefix, signature, change) = if let Some(f) = flex {
                        let Some((prefix, signature)) =
                            f.branch(t, p.prefix, flip != 0, &mut timed)
                        else {
                            continue;
                        };
                        (prefix, signature, (prefix.mask >> 16) as u16)
                    } else {
                        (Prefix::default(), 0, self.change)
                    };
                    let e = &timed;
                    let allowed = e.terms & self.choose[p.pending as usize];
                    for term in [0, 1, 2, 4, 8] {
                        if term != 0 && allowed & term == 0 {
                            continue;
                        }
                        let pending = p.pending ^ term;
                        if pending & !e.future != 0 {
                            continue;
                        }
                        let [first, last] = e.offers;
                        let continuing = p.shift != 0 && e.at.0 < self.offers[p.shift].end;
                        let active = if continuing { p.shift } else { 0 };
                        let extra = if continuing { 0..0 } else { first..last };
                        for shift in std::iter::once(active).chain(extra) {
                            let mut tick = *e;
                            let trade = if shift == 0 {
                                [0; 2]
                            } else {
                                let Some(pair) = tick.trade(self.offers[shift]) else {
                                    continue;
                                };
                                pair
                            };
                            let fee = if continuing {
                                0
                            } else {
                                self.offers[shift].price
                            };
                            if term != 0 {
                                tick.demand = self.inputs[term.trailing_zeros() as usize];
                            }
                            tick.needed |= self.required[pending as usize];
                            let Some(read) = tick.read(p.live) else {
                                continue;
                            };
                            let mut transition = |sums, bill| {
                                let Some(cap) = tick.available(sums) else {
                                    return;
                                };
                                tick.routes(p.live, cap, |mut live, target, pay| {
                                    if let Some(lock) = tick.locked {
                                        if !live.includes(lock) {
                                            return;
                                        }
                                        if target != NONE && !lock.has(target) {
                                            return;
                                        }
                                        live = lock;
                                    }
                                    stats.edges += 1;
                                    let cost = p.cost + read + bill + pay + fee;
                                    let i = *key
                                        .entry((live, sums, pending, shift, signature))
                                        .or_insert(next.len());
                                    if i == next.len() {
                                        next.push(State {
                                            live,
                                            sums,
                                            cost,
                                            target,
                                            parent,
                                            pending,
                                            shift,
                                            prefix,
                                        });
                                    } else if cost < next[i].cost {
                                        next[i].cost = cost;
                                        next[i].target = target;
                                        next[i].parent = parent;
                                        next[i].prefix = prefix;
                                    }
                                })
                            };
                            self.pair.mobile(
                                tick.sum,
                                p.sums,
                                super::trees::Transfer {
                                    owner: (term != 0)
                                        .then(|| self.owners[term.trailing_zeros() as usize]),
                                    pending,
                                    mask: change,
                                    trade,
                                },
                                &mut transition,
                            );
                        }
                    }
                }
            }
            if next.is_empty() {
                return None;
            }
            stats.states += next.len();
            stats.peak = stats.peak.max(next.len());
            if next.len() > self.limits.width {
                let salt = mix(self.limits.seed ^ t as u64);
                let priority = |p: &State| {
                    let mut needed = e.needed | flex.map_or(0, |f| f.needed(t, p.prefix.mask));
                    let mut estimate = 0;
                    while needed != 0 {
                        let role = needed.trailing_zeros() as u8;
                        needed &= needed - 1;
                        estimate += if guided && flex.is_none_or(|f| !f.variable(role)) {
                            guides[t].value(p.live, role)
                        } else {
                            tier(p.live.cheapest(role)) as i32
                        };
                    }
                    let signature = mix(salt ^ p.live.signature() ^ p.sums.rotate_left(17));
                    let rank = if guided {
                        p.cost * 4 + estimate * 3 + (64 - p.sums.leading_zeros() as i32 + 5) / 6 * 4
                    } else {
                        p.cost * 3 + estimate * 2
                    };
                    (rank, signature, p.live, p.sums, p.shift, p.prefix.mask)
                };
                let mut prune = |pool: &mut Vec<State>| {
                    if pool.len() > self.limits.width {
                        pool.select_nth_unstable_by_key(self.limits.width, priority);
                        stats.discarded += pool.len() - self.limits.width;
                        pool.truncate(self.limits.width);
                    }
                };
                if self.mobile && next.iter().any(|q| q.pending != next[0].pending) {
                    let mut buckets: [Vec<State>; 16] = std::array::from_fn(|_| Vec::new());
                    for p in next.drain(..) {
                        buckets[p.pending as usize].push(p);
                    }
                    for pool in &mut buckets {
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
            .filter(|(_, p)| p.pending == 0 && self.pair.finish(p.sums))
            .min_by_key(|(_, p)| p.cost)?;
        let delta = best.cost - self.original - self.pair.price();
        stats.delta = Some(delta);
        if delta > self.limits.budget {
            return None;
        }
        let mut path = Vec::new();
        for layer in layers.iter().rev() {
            let p = layer[index];
            path.push(p);
            index = p.parent;
        }
        path.reverse();
        Some(path)
    }
    fn replay(
        &mut self,
        p: &Program,
        path: &[State],
        info: &mut Stats,
        lift: Option<Lift>,
    ) -> Result<Program, String> {
        let mut edits = Edits::new(p);
        let mut extra = 0;
        for window in path.windows(2) {
            let shift = window[1].shift;
            if shift != 0 && window[0].shift != shift {
                let offer = self.offers[shift];
                edits.q.tiers[offer.id] = offer.target;
                info.transfers
                    .push((offer.id, offer.source, offer.target, offer.price));
                extra += offer.price;
            }
        }
        let mut locations = vec![usize::MAX; self.cuts.len()];
        for (i, e) in self.cuts.iter().enumerate() {
            if let Some(at) = e.sum {
                let term = path[i].pending ^ path[i + 1].pending;
                if term != 0 {
                    let owner = term.trailing_zeros() as u8;
                    self.pair.commit(at, self.owners[owner as usize]);
                    info.positions[owner as usize] = e.at;
                }
                self.pair.reserve(at, path[i + 1].sums);
            }
        }
        if self.mobile {
            self.pair.finalize();
        }
        info.fees[1] = self
            .pair
            .emit(self.change, &mut edits, self.limits.seed, &mut locations)?;
        let mut slots = [usize::MAX; 256];
        for (i, &id) in self.raw.iter().enumerate() {
            let pos = path[0].live.cheapest(i as u8) as usize;
            slots[pos] = id;
            edits.q.tiers[id] = tier(pos as u8);
        }
        for (i, e) in self.cuts.iter().enumerate() {
            let live = path[i].live;
            let target = path[i + 1].target;
            let term = path[i].pending ^ path[i + 1].pending;
            if term != 0 {
                let [a, b] = self.inputs[term.trailing_zeros() as usize]
                    .map(|s| slots[live.cheapest(s) as usize]);
                let op = Op {
                    code: Code::Mul,
                    a,
                    b,
                };
                let id = locations[e.sum.unwrap()];
                if id == usize::MAX {
                    return Err("missing placement".into());
                }
                if id >= p.tiers.len() {
                    edits.inserted[id - p.tiers.len()].1 = op;
                } else {
                    edits.q.ops[id - N] = op;
                }
            }
            for (side, &symbol) in e.demand.iter().enumerate() {
                if symbol == NONE {
                    continue;
                }
                let src = slots[live.cheapest(symbol) as usize];
                let op = &mut edits.q.ops[e.op - N];
                if side == 0 {
                    op.a = src;
                } else {
                    op.b = src;
                }
            }
            if target == NONE {
                if let Capture::Old(v) = e.capture {
                    edits.drop[v] = true;
                }
                continue;
            }
            let src = slots[live.cheapest(owner(target)) as usize];
            let op = Op {
                code: Code::Copy,
                a: src,
                b: src,
            };
            let z = tier(target);
            slots[target as usize] = match e.capture {
                Capture::Old(v) => {
                    edits.q.ops[v - N] = op;
                    edits.q.tiers[v] = z;
                    v
                }
                Capture::Insert(at) => {
                    let id = edits.q.tiers.len() + edits.inserted.len();
                    edits.inserted.push((at, op, z));
                    id
                }
                Capture::None => return Err("unexpected capture".into()),
            };
        }
        extra += super::joint::complete(lift, &mut edits)?;
        let mut q = edits.build()?;
        let initial = q.verify()? as i32 - p.score() as i32;
        if initial > info.delta.unwrap() {
            return Err("joint six-value price mismatch".into());
        }
        // A beam may retain an alias that the winning suffix never reads.
        // Remove such dead copies before any follow-up is proposed.
        if q.lives().iter().any(|q| q.2 == 0) {
            let mut live = vec![false; q.tiers.len()];
            for &v in &q.outputs {
                live[v] = true;
            }
            let mut compact = Edits::new(&q);
            for (i, op) in q.ops.iter().enumerate().rev() {
                if live[i + N] {
                    live[op.a] = true;
                    live[op.b] = true;
                } else if op.code == Code::Copy {
                    compact.drop[i + N] = true;
                } else {
                    return Err("orphaned arithmetic".into());
                }
            }
            q = compact.build()?;
        }
        info.fees[0] = q.verify()? as i32 - p.score() as i32 - info.fees[1] - extra;
        q.addresses()?;
        Ok(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weave::Settings;
    use sutro16::sha256;
    fn seed() -> Problem {
        Problem::new(Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap()).unwrap()
    }
    fn config(key: &[usize]) -> Limits {
        let seed = key
            .chunks_exact(2)
            .fold(4883001u64, |a, q| a ^ ((q[0] as u64) << 16) ^ q[1] as u64);
        Limits {
            settings: Settings {
                slots: 1,
                folds: 1,
                relays: true,
                ..Settings::default()
            },
            width: 64,
            budget: 6,
            seed,
            hold: false,
            free: 3,
            sites: 5,
        }
    }
    #[test]
    fn four_product_reordering_preserves_every_monomial() {
        let t = seed();
        let sites = Sites::new(&t);
        let key = [3896, 3897, 3902, 3905];
        let motion = Motion {
            slide: 6,
            dense: 4,
            corridor: 24,
            either: true,
            ..Motion::default()
        };
        let (q, report) = sites.solve(&key, 0, config(&key), motion).unwrap();
        let q = q.unwrap();
        assert_eq!(report.fees, [0, 0]);
        assert!(report.positions[0] > report.positions[1]);
        assert_eq!(q.verify().unwrap(), 62036);
        let ir = q.emit().unwrap();
        assert_eq!(Program::parse(&ir).unwrap(), q);
        assert!(sha256(&ir).starts_with("c5c25cd6978ec29f"));
    }
    #[test]
    fn invalid_product_sets_are_rejected() {
        let t = seed();
        let sites = Sites::new(&t);
        let key = [3896, 3897, 3902, 3905];
        let c = config(&key);
        for bad in [&[0, 0][..], &[0, 4096], &[1, 2, 3], &[4, 3, 2, 1]] {
            assert!(sites.solve(bad, 0, c, Motion::default()).is_err());
        }
        assert!(sites.solve(&key, 24, c, Motion::default()).is_err());
    }
}
