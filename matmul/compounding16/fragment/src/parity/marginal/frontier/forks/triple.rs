//! Free all copy times and destinations on tiers 1, 2 and one of 3 or 4.
//! Each raw component can occupy up to three slots, at most one per tier.
//! State sets differ only in the number of active components. Cache
//! instruction transitions by the masks of the reads and last uses.
use super::super::{Allocation, Patch};
use super::{
    collapse,
    compose::{self, Engine},
    remove, sources, Assignment, Event, Trace, INF, N, NO, UNSET,
};
use std::collections::HashMap;
use sutro16::{Code, Op, Program};
const MOVE: u16 = 1 << 15;
pub mod loans;
pub mod shared;
pub mod slots;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct State([u16; 4], u8);
impl State {
    /// With a collection of exterior tiers, a nonempty fourth
    /// carrier has a physical home chosen at its birth. Keeping that
    /// home across cuts is free. Changing it needs a paid transfer.
    fn variants(mut self, homes: &[usize], mut emit: impl FnMut(Self)) {
        if self.0[3] == 0 {
            self.1 = 0;
        }
        if self.0[3] != 0 && self.1 == 0 && !homes.is_empty() {
            for &z in homes {
                self.1 = z as u8;
                emit(self);
            }
        } else {
            emit(self);
        }
    }
    fn price(self, prices: [usize; 4], z: usize) -> usize {
        if z == 3 && self.1 != 0 {
            self.1 as usize
        } else {
            prices[z]
        }
    }
    fn legal(self, quota: usize) -> bool {
        quota == 0
            || (self.0[2].count_ones() as usize <= ((quota - 1) & 15)
                && self.0[3].count_ones() as usize <= (((quota - 1) >> 4) & 15)
                && (self.1 == 0 || (quota - 1) & (1 << (8 + self.1)) != 0))
    }
    fn read(self, bit: u16) -> usize {
        if self.0[0] & bit != 0 {
            0
        } else if self.0[1] & bit != 0 {
            1
        } else if self.0[2] & bit != 0 {
            2
        } else {
            3
        }
    }
    fn charge(self, price: [usize; 4], bits: u16) -> usize {
        let [a, b, c, _] = self.0;
        (a & bits).count_ones() as usize
            + 2 * (b & bits & !a).count_ones() as usize
            + price[2] * (bits & !a & !b & c).count_ones() as usize
            + self.price(price, 3) * (bits & !a & !b & !c).count_ones() as usize
    }
    fn duplicates(self) -> u16 {
        let [a, b, c, d] = self.0;
        (a & b) | (b & c) | (a & c) | (d & (a | b | c))
    }
    fn erase(self, mut deaths: usize) -> Self {
        let mut v = self.0;
        while deaths != 0 {
            let k = deaths.ilog2() as usize;
            deaths ^= 1 << k;
            v = v.map(|x| remove(x as usize, k) as u16);
        }
        Self(v, if v[3] == 0 { 0 } else { self.1 })
    }
}
#[derive(Clone, Copy)]
struct Edge {
    fee: u16,
    to: u16,
    fork: u16,
}
struct Set {
    states: Vec<State>,
    ids: HashMap<State, u16>,
    edges: Vec<Vec<Edge>>,
}
impl Set {
    fn new(n: usize, tiers: [usize; 4], limits: [usize; 4], homes: &[usize]) -> Self {
        let mut states = vec![];
        let full = (1u16 << n) - 1;
        for a in std::iter::once(0).chain((0..n).map(|i| 1u16 << i)) {
            for b in 0..=full {
                if b.count_ones() > 3 {
                    continue;
                }
                for d in std::iter::once(0u16).chain((0..n * limits[3]).map(|i| 1u16 << i)) {
                    let mut missing = a | b | d;
                    loop {
                        let c = full ^ missing;
                        if c.count_ones() as usize <= limits[2] {
                            State([a, b, c, d], 0).variants(homes, |u| states.push(u));
                        }
                        if missing == 0 {
                            break;
                        }
                        missing = (missing - 1) & (a | b | d);
                    }
                }
            }
        }
        assert!(states.len() < MOVE as usize);
        let ids = states
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i as u16))
            .collect::<HashMap<_, _>>();
        let mut edges = Vec::with_capacity(states.len());
        for &s in &states {
            let mut list = vec![];
            let mut add = |q: State, z: usize, fork: u16| {
                q.variants(homes, |q| {
                    if let Some(&j) = ids.get(&q) {
                        list.push(Edge {
                            to: j,
                            fee: z as u16,
                            fork,
                        });
                    }
                });
            };
            for i in 0..n {
                let bit = 1 << i;
                for (to, &limit) in limits.iter().enumerate() {
                    if limit == 0 {
                        continue;
                    }
                    let mut q = s;
                    q.0[to] ^= bit;
                    if s.0[to] & bit != 0 {
                        if s.duplicates() & bit != 0 {
                            add(q, 0, 0);
                        }
                        continue;
                    }
                    for from in 0..4 {
                        let price = s.price(tiers, from);
                        if s.0[from] & bit == 0 {
                            continue;
                        }
                        let mut v = q;
                        v.0[from] ^= bit;
                        add(v, price, 0);
                    }
                    add(q, s.price(tiers, s.read(bit)), bit);
                }
            }
            if s.1 != 0 {
                // Retain the same component on a different physical
                // tier. A cheaper duplicate may pay for this copy.
                for &z in homes {
                    if z != s.1 as usize {
                        add(State(s.0, z as u8), s.price(tiers, s.read(s.0[3])), 0);
                    }
                }
            }
            edges.push(list);
        }
        Self { states, ids, edges }
    }
}

// One write can take any available tier. It may also replace a read
// whose cheaper copy dies on this instruction. Dropping non-cheapest
// duplicate carriers is already available in the pre-instruction closure.
struct Rule {
    cost: i32,
    to: [u16; 12],
}
fn table(
    sets: &[Set],
    tiers: [usize; 4],
    limits: [usize; 4],
    homes: &[usize],
    n: usize,
    e: Event,
) -> Vec<Rule> {
    let count = n + e.deaths.count_ones() as usize - usize::from(e.birth);
    sets[count]
        .states
        .iter()
        .map(|&s| {
            let mut to = [NO; 12];
            let mut len = 0;
            let mut offer = |v: State| {
                v.variants(homes, |v| {
                    if let Some(&j) = sets[n].ids.get(&v) {
                        to[len] = j;
                        len += 1;
                    }
                });
            };
            let next = s.erase(e.deaths);
            if e.birth {
                let bit = 1 << (n - 1);
                for (z, &limit) in limits.iter().enumerate() {
                    if (next.0[z].count_ones() as usize) < limit {
                        let mut q = next;
                        q.0[z] |= bit;
                        offer(q);
                    }
                }
                let mut reads = (e.reads & !e.deaths) as u16 & s.duplicates();
                while reads != 0 {
                    let last = reads & reads.wrapping_neg();
                    reads ^= last;
                    let z = s.read(last);
                    if (next.0[z].count_ones() as usize) == limits[z] {
                        let mut q = s;
                        q.0[z] ^= last;
                        q = q.erase(e.deaths);
                        q.0[z] |= bit;
                        offer(q);
                    }
                }
            } else {
                offer(next);
            }
            Rule {
                cost: s.charge(tiers, e.reads as u16) as i32,
                to,
            }
        })
        .collect()
}

#[derive(Default)]
struct Queue {
    buckets: Vec<Vec<u16>>,
}
impl Queue {
    fn close<const LINKS: bool>(
        &mut self,
        s: &Set,
        eligible: u16,
        cost: &mut [i32],
        path: &mut [u16],
        quota: usize,
    ) {
        if quota == 0 {
            self.expand::<LINKS, false>(s, eligible, cost, path, quota);
        } else {
            self.expand::<LINKS, true>(s, eligible, cost, path, quota);
            for (i, x) in cost.iter_mut().enumerate() {
                if !s.states[i].legal(quota) {
                    *x = INF;
                    if LINKS {
                        path[i] = NO;
                    }
                }
            }
        }
    }
    fn expand<const LINKS: bool, const SHARED: bool>(
        &mut self,
        s: &Set,
        eligible: u16,
        cost: &mut [i32],
        path: &mut [u16],
        quota: usize,
    ) {
        let base = *cost.iter().min().unwrap();
        if base == INF {
            return;
        }
        let mut end = 0;
        for (i, &v) in cost.iter().enumerate() {
            if v == INF {
                continue;
            }
            let key = (v - base) as usize;
            if self.buckets.len() <= key {
                self.buckets.resize_with(key + 1, Vec::new);
            }
            self.buckets[key].push(i as u16);
            end = end.max(key);
        }
        let mut at = 0;
        while at <= end {
            let now = base + at as i32;
            while let Some(i) = self.buckets[at].pop() {
                if cost[i as usize] < now {
                    continue;
                }
                // A just-read duplicate can be released at the
                // instruction boundary. No paid transfer can begin
                // until both physical tiers fit again.
                let fit = !SHARED || s.states[i as usize].legal(quota);
                for &Edge { fee, to, fork } in &s.edges[i as usize] {
                    let j = to as usize;
                    let better = now + fee as i32;
                    if better >= cost[j] || fork & !eligible != 0 {
                        continue;
                    }
                    if SHARED && (!fit && fee != 0 || !s.states[j].legal(quota)) {
                        continue;
                    }
                    cost[j] = better;
                    path[j] = if LINKS { path[i as usize] } else { i | MOVE };
                    let key = at + fee as usize;
                    if self.buckets.len() <= key {
                        self.buckets.resize_with(key + 1, Vec::new);
                    }
                    self.buckets[key].push(to);
                    end = end.max(key);
                }
            }
            at += 1;
        }
    }
}

struct Solver {
    homes: Vec<usize>,
    names: [usize; 4],
    limits: [usize; 4],
    tiers: [usize; 4],
    sets: Vec<Set>,
    tables: HashMap<(usize, usize, usize, bool), Vec<Rule>>,
    queue: Queue,
    quota: usize,
}
struct Step {
    cost: Vec<i32>,
    path: Vec<u16>,
}
impl Solver {
    fn new(last: usize) -> Result<Self, String> {
        if !matches!(last, 3 | 4) {
            return Err("triple assignment requires last tier 3 or 4".into());
        }
        Ok(Self::setup(
            [1, 2, last, 0],
            [1, 2, last, 0],
            [1, 3, 2 * last - 1, 0],
        ))
    }
    fn setup(names: [usize; 4], tiers: [usize; 4], limits: [usize; 4]) -> Self {
        Self::with_homes(names, tiers, limits, &[])
    }
    fn with_homes(
        names: [usize; 4],
        tiers: [usize; 4],
        limits: [usize; 4],
        homes: &[usize],
    ) -> Self {
        Self {
            homes: homes.to_vec(),
            names,
            tiers,
            limits,
            sets: (0..=limits.iter().sum::<usize>())
                .map(|n| Set::new(n, tiers, limits, homes))
                .collect(),
            tables: HashMap::new(),
            queue: Queue::default(),
            quota: 0,
        }
    }
    fn initial(&mut self, n: usize, raw: usize) -> Step {
        let s = &self.sets[n];
        let mut cost = s
            .states
            .iter()
            .map(|q| {
                if q.duplicates() == 0 && q.legal(self.quota) {
                    0
                } else {
                    INF
                }
            })
            .collect::<Vec<_>>();
        let mut path = vec![NO; cost.len()];
        if n + 1 != self.sets.len() {
            self.queue
                .close::<false>(s, raw as u16, &mut cost, &mut path, self.quota);
        }
        Step { cost, path }
    }
    fn apply<const LINKS: bool>(
        &mut self,
        e: Event,
        n: usize,
        raw: usize,
        old: &[i32],
        visits: &mut usize,
    ) -> Result<Step, String> {
        if n >= self.sets.len() {
            return Err("triple capacity exceeded".into());
        }
        let rules = self
            .tables
            .entry((n, e.reads, e.deaths, e.birth))
            .or_insert_with(|| table(&self.sets, self.tiers, self.limits, &self.homes, n, e));
        let s = &self.sets[n];
        let mut cost = vec![INF; s.states.len()];
        let mut path = vec![NO; cost.len()];
        debug_assert_eq!(rules.len(), old.len());
        for (i, (r, &base)) in rules.iter().zip(old).enumerate() {
            if base == INF {
                continue;
            }
            *visits += 1;
            let charge = base + r.cost + e.fixed;
            for &j in &r.to {
                if j == NO {
                    break;
                }
                let j = j as usize;
                if charge < cost[j] {
                    cost[j] = charge;
                    path[j] = i as u16;
                }
            }
        }
        if n + 1 != self.sets.len() || self.quota != 0 {
            self.queue
                .close::<LINKS>(s, raw as u16, &mut cost, &mut path, self.quota);
        }
        Ok(Step { cost, path })
    }
}
impl Engine for Solver {
    fn pressure(&mut self, free: &[i8; crate::T]) {
        if self.quota == 0 {
            return;
        }
        let vacant = |i: usize| self.limits[i].min(free[self.tiers[i]].max(0) as usize);
        self.quota = 1 + vacant(2) + (vacant(3) << 4);
        if !self.homes.is_empty() {
            self.quota |= 1 << 4;
            for &z in &self.homes {
                if free[z] > 0 {
                    self.quota |= 1 << (8 + z);
                }
            }
        }
    }
    fn pressure_code(&self) -> usize {
        self.quota
    }
    fn capacity(&self) -> usize {
        self.sets.len() - 1
    }
    fn members(&self) -> &[usize] {
        &self.names
    }
    fn start(&mut self, live: &[usize], raw: usize) -> Vec<i32> {
        self.initial(live.len(), raw).cost
    }
    fn advance(
        &mut self,
        event: Event,
        live: &[usize],
        raw: usize,
        old: &[i32],
        visits: &mut usize,
    ) -> Result<(Vec<i32>, Vec<usize>), String> {
        let next = self.apply::<true>(event, live.len(), raw, old, visits)?;
        Ok((
            next.cost,
            next.path
                .into_iter()
                .map(|i| if i == NO { UNSET } else { i as usize })
                .collect(),
        ))
    }
    fn remap(&self, n: usize, id: usize, permute: impl Fn(usize) -> usize) -> Option<usize> {
        let s = &self.sets[n];
        let v = State(
            s.states[id].0.map(|x| permute(x as usize) as u16),
            s.states[id].1,
        );
        s.ids.get(&v).map(|&j| j as usize)
    }
    fn final_price(&self, n: usize, id: usize, mask: usize) -> usize {
        self.sets[n].states[id].charge(self.tiers, mask as u16)
    }
}

/// Joint bill for compatible disjoint windows and internal copies.
/// The storage set is tiers 1, 2 and last. The second returned value
/// counts windows that change the boundary component partition.
pub fn select(
    t: &Trace<'_>,
    last: usize,
    patches: &[&Patch],
    seed: u64,
) -> Result<(Allocation, usize), String> {
    compose::select_using(&mut Solver::new(last)?, t, patches, seed)
}
struct Cut {
    at: usize,
    live: Vec<usize>,
    back: Vec<u16>,
    start: usize,
    stop: usize,
}
impl Cut {
    fn new(at: usize, live: Vec<usize>, back: Vec<u16>) -> Self {
        Self {
            at,
            live,
            back,
            start: UNSET,
            stop: UNSET,
        }
    }
    fn bit(&self, v: usize) -> Result<u16, String> {
        Ok(1 << self
            .live
            .binary_search(&v)
            .map_err(|_| "missing triple carrier")?)
    }
    fn state(&self, s: &Solver, i: usize) -> State {
        s.sets[self.live.len()].states[i]
    }
    fn backtrack(&mut self, mut i: usize) -> Result<usize, String> {
        self.stop = i;
        while self.back[i] & MOVE != 0 {
            if self.back[i] == NO {
                return Err("missing triple predecessor".into());
            }
            i = (self.back[i] ^ MOVE) as usize;
        }
        self.start = i;
        Ok(self.back[i] as usize)
    }
    fn restore(
        &self,
        s: &Solver,
        out: &mut Assignment,
        mapping: &mut [[usize; 4]],
    ) -> Result<(), String> {
        let mut i = self.stop;
        let mut changes = vec![];
        while i != self.start {
            let prev = (self.back[i] ^ MOVE) as usize;
            let u = self.state(s, prev);
            let v = self.state(s, i);
            let mut lost = None;
            let mut gained = None;
            for k in 0..4 {
                let x = v.0[k] ^ u.0[k];
                if x != 0 {
                    if x & v.0[k] != 0 {
                        gained = Some((k, x));
                    } else {
                        lost = Some(k);
                    }
                }
            }
            if u.1 != v.1 && u.1 != 0 && v.1 != 0 {
                let from = u.read(u.0[3]);
                let id = self.live[u.0[3].trailing_zeros() as usize];
                changes.push((id, from, 3, from != 3, v.1 as usize));
            }
            if let Some((to, bit)) = gained {
                let from = lost.unwrap_or_else(|| u.read(bit));
                changes.push((
                    self.live[bit.trailing_zeros() as usize],
                    from,
                    to,
                    lost.is_none(),
                    v.price(s.tiers, to),
                ));
            }
            i = prev;
        }
        let q = &mut out.program;
        for (v, from, to, fork, tier) in changes.into_iter().rev() {
            let src = mapping[v][from];
            if src == UNSET {
                return Err("missing triple predecessor operand".into());
            }
            mapping[v][to] = q.tiers.len();
            q.ops.push(Op {
                code: Code::Copy,
                a: src,
                b: src,
            });
            q.tiers.push(tier);
            out.copies += 1;
            out.forks += usize::from(fork);
        }
        Ok(())
    }
}
struct Solution {
    cuts: Vec<Cut>,
    price: usize,
    visits: usize,
}
impl Solver {
    fn run(&mut self, t: &Trace<'_>, forks: bool) -> Result<Solution, String> {
        let eligible = |values: &[usize]| -> usize {
            if !forks {
                return 0;
            }
            values.iter().enumerate().fold(0, |bits, (i, &v)| {
                bits | (usize::from(t.tags[v] >> 31 != 0) << i)
            })
        };
        let input = (0..N)
            .filter(|&v| self.names.contains(&t.p.tiers[v]))
            .collect::<Vec<_>>();
        self.pressure(&t.free[0]);
        let mut step = self.initial(input.len(), eligible(&input));
        let mut cuts = vec![Cut::new(0, input, step.path)];
        let mut fixed = 0;
        let mut visits = 0;
        for (at, &op) in t.p.ops.iter().enumerate() {
            let old = cuts.last().unwrap();
            let mut e = Event {
                birth: self.names.contains(&t.p.tiers[N + at]),
                ..Default::default()
            };
            for v in sources(op) {
                if self.names.contains(&t.p.tiers[v]) {
                    let bit = old.bit(v)? as usize;
                    e.reads |= bit;
                    if t.live[v].1 == at + 1 {
                        e.deaths |= bit;
                    }
                } else {
                    fixed += t.p.tiers[v];
                }
            }
            let old_quota = self.quota;
            self.pressure(&t.free[at + 1]);
            if e.reads == 0 && !e.birth && self.quota == old_quota {
                continue;
            }
            let mut live = old
                .live
                .iter()
                .enumerate()
                .filter_map(|(j, &v)| (e.deaths & (1 << j) == 0).then_some(v))
                .collect::<Vec<_>>();
            if e.birth {
                live.push(N + at);
            }
            step = self.apply::<false>(e, live.len(), eligible(&live), &step.cost, &mut visits)?;
            cuts.push(Cut::new(at + 1, live, step.path));
        }
        let tail = cuts.last().unwrap();
        let mut outputs = 0;
        for &v in &t.p.outputs {
            if self.names.contains(&t.p.tiers[v]) {
                outputs |= tail.bit(v)? as usize;
            } else {
                fixed += t.p.tiers[v];
            }
        }
        let (price, mut last) = step
            .cost
            .iter()
            .enumerate()
            .filter(|s| *s.1 != INF)
            .map(|(i, &v)| {
                (
                    v as usize + fixed + self.final_price(tail.live.len(), i, outputs),
                    i,
                )
            })
            .min()
            .ok_or("no triple schedule")?;
        for cut in cuts.iter_mut().rev() {
            if cut.at == 0 {
                cut.stop = last;
                while cut.back[last] != NO {
                    last = (cut.back[last] ^ MOVE) as usize;
                }
                cut.start = last;
            } else {
                last = cut.backtrack(last)?;
            }
        }
        Ok(Solution {
            cuts,
            price,
            visits,
        })
    }

    fn emit(&self, t: &Trace<'_>, sol: &Solution, removed: usize) -> Result<Assignment, String> {
        let mut out = Assignment {
            program: Program {
                tiers: t.p.tiers[..N].to_vec(),
                ops: Vec::with_capacity(t.p.ops.len() + removed),
                outputs: vec![],
            },
            removed,
            copies: 0,
            forks: 0,
            visits: sol.visits,
            ticks: sol.cuts.len() - 1,
        };
        let cuts = &sol.cuts;
        let head = &cuts[0];
        let mut map = vec![[UNSET; 4]; t.p.tiers.len()];
        for (v, slot) in map.iter_mut().enumerate().take(N) {
            let z = if self.names.contains(&t.p.tiers[v]) {
                let z = head.state(self, head.start).read(head.bit(v)?);
                out.program.tiers[v] = head.state(self, head.start).price(self.tiers, z);
                z
            } else {
                0
            };
            slot[z] = v;
        }
        head.restore(self, &mut out, &mut map)?;
        let source = |row: &Cut, v: usize, map: &[[usize; 4]]| -> Result<usize, String> {
            let z = if self.names.contains(&t.p.tiers[v]) {
                row.state(self, row.stop).read(row.bit(v)?)
            } else {
                0
            };
            let id = map[v][z];
            if id == UNSET {
                return Err("missing triple read".into());
            }
            Ok(id)
        };
        let mut k = 0;
        for (at, &op) in t.p.ops.iter().enumerate() {
            let row = &cuts[k];
            let q = &mut out.program;
            q.ops.push(Op {
                code: op.code,
                a: source(row, op.a, &map)?,
                b: source(row, op.b, &map)?,
            });
            let write = cuts.get(k + 1).filter(|r| r.at == at + 1);
            let price = t.p.tiers[N + at];
            let (z, tier) = if self.names.contains(&price) {
                let next = write.ok_or("missing triple write")?;
                let z = next.state(self, next.start).read(next.bit(N + at)?);
                (z, next.state(self, next.start).price(self.tiers, z))
            } else {
                (0, price)
            };
            map[N + at][z] = q.tiers.len();
            q.tiers.push(tier);
            if let Some(cut) = write {
                k += 1;
                cut.restore(self, &mut out, &mut map)?;
            }
        }
        out.program.outputs =
            t.p.outputs
                .iter()
                .map(|&v| source(&cuts[k], v, &map))
                .collect::<Result<_, String>>()?;
        Ok(out)
    }
}
/// Reconstruct the minimum-priced copy sequence internal to tiers
/// 1, 2 and last. With forks enabled a raw value can occupy one slot
/// on each of the three tiers simultaneously.
pub fn assign(t: &Trace<'_>, last: usize, forks: bool) -> Result<Assignment, String> {
    let mut s = Solver::new(last)?;
    restore(&mut s, t, forks, t.p.score())
}
fn restore(
    s: &mut Solver,
    t: &Trace<'_>,
    forks: bool,
    ceiling: usize,
) -> Result<Assignment, String> {
    let p = collapse(t, &s.names);
    let view = Trace::build(&p, false)?;
    let solution = s.run(&view, forks)?;
    let out = s.emit(&view, &solution, t.p.ops.len() - p.ops.len())?;
    if out.program.verify()? != solution.price {
        return Err(format!(
            "triple price mismatch {} vs {}",
            solution.price,
            out.program.score()
        ));
    }
    if forks && out.program.score() > ceiling {
        return Err("failed to cover existing triple order".into());
    }
    Trace::new(&out.program)?;
    out.program.addresses()?;
    Ok(out)
}

use super::order;
/// Also search every legal bounded displacement of the collapsed order.
pub fn reorder(t: &Trace<'_>, last: usize, c: order::Options) -> Result<order::Outcome, String> {
    reorder_with(t, last, c, order::Flexibility::default())
}
/// Also choose interchangeable arithmetic inputs from all selected slots.
pub fn reorder_terms(
    t: &Trace<'_>,
    last: usize,
    c: order::Options,
) -> Result<order::Outcome, String> {
    reorder_with(
        t,
        last,
        c,
        order::Flexibility {
            terms: true,
            ..Default::default()
        },
    )
}
/// Also exchange same-output arithmetic operands on nonoverlapping
/// pairs of consumers up to gap old instructions apart.
pub fn reorder_exchanges(
    t: &Trace<'_>,
    last: usize,
    c: order::Options,
    gap: usize,
) -> Result<order::Outcome, String> {
    reorder_with(
        t,
        last,
        c,
        order::Flexibility {
            terms: true,
            term_swaps: gap,
            ..Default::default()
        },
    )
}
pub fn reorder_with(
    t: &Trace<'_>,
    last: usize,
    c: order::Options,
    terms: order::Flexibility,
) -> Result<order::Outcome, String> {
    reorder_bands(t, last, c, terms, &[[c.lo, c.hi]])
}
pub fn reorder_bands(
    t: &Trace<'_>,
    last: usize,
    c: order::Options,
    terms: order::Flexibility,
    bands: &[[usize; 2]],
) -> Result<order::Outcome, String> {
    reorder_linked(t, last, c, terms, bands, order::jumps::Links::default())
}
/// Also admit explicit or generated sparse placements.
pub fn reorder_linked(
    t: &Trace<'_>,
    last: usize,
    c: order::Options,
    terms: order::Flexibility,
    bands: &[[usize; 2]],
    links: order::jumps::Links<'_>,
) -> Result<order::Outcome, String> {
    order::run(
        t,
        &mut Solver::new(last)?,
        [0; crate::T],
        (c, bands, links),
        terms,
        t.p.score(),
        |m, v, bill| restore(m, v, true, bill),
    )
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::program;
    use super::*;
    #[test]
    fn fixed_triples_and_slot_selection_preserve_full_addresses() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let q = assign(&t, 4, true).unwrap();
        assert_eq!(q.program.verify().unwrap(), 62032);
        assert_eq!((q.removed, q.copies, q.forks), (777, 677, 540));
        let slots = slots::Slots {
            start: [1, 6],
            width: 2,
            ..Default::default()
        };
        let projected = slots::assign(&t, slots, true).unwrap();
        assert_eq!(projected.program.verify().unwrap(), 62033);
        let held = slots::Slots {
            start: [1, 6],
            ..Default::default()
        };
        let q = slots::assign(&t, held, true).unwrap();
        assert_eq!(q.program.verify().unwrap(), 62034);
        let c = order::Options {
            lead: 0,
            lag: 0,
            ..Default::default()
        };
        let exact = slots::reorder(&t, held, c).unwrap();
        assert!(exact.changes.is_empty());
        assert_eq!(exact.assignment.program, q.program);
        assert!(slots::assign(
            &t,
            slots::Slots {
                start: [5, 0],
                ..Default::default()
            },
            true
        )
        .is_err());
    }
}
