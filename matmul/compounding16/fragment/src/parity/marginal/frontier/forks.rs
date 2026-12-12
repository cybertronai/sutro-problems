//! Free the number and timing of raw copies within two small tiers.
//! Erase internal copy instructions, obtaining one uninterrupted
//! lifetime per connected component. A value may have one carrier in
//! either tier, or one in each tier. Every actual copy pays for its
//! source. Extra carriers can be discarded after their last read.
//! Other instructions, including copies to or from a third tier, retain
//! their order and use the same components.
use super::{remove, sources, Trace, INF, N};
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use sutro16::{Code, Op, Program};
mod compose;
pub use compose::order;
pub mod triple;
pub use compose::select;

const NO: u16 = u16::MAX;
const UNSET: usize = usize::MAX;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct State {
    low: usize,
    both: usize,
}
impl State {
    fn has(self, bit: usize, z: usize) -> bool {
        if z == 0 {
            self.low & bit != 0
        } else {
            self.low & bit == 0 || self.both & bit != 0
        }
    }
    fn read(self, bit: usize) -> usize {
        usize::from(self.low & bit == 0)
    }
}

struct Edge {
    to: u16,
    fee: i32,
    fork: usize,
}
struct Set {
    states: Vec<State>,
    ids: Vec<u16>,
    n: usize,
    edges: Vec<Vec<Edge>>,
}
impl Set {
    fn id(&self, s: State) -> u16 {
        // A single cheap address allows a compact index even when
        // the other tier holds almost the whole live set.
        if self.ids.is_empty() {
            let full = self.states.len() == self.n;
            if s.low == 0 {
                return if full { NO } else { 0 };
            }
            if !s.low.is_power_of_two() {
                return NO;
            }
            let k = s.low.trailing_zeros() as u16;
            if full {
                return if s.both == 0 { k } else { NO };
            }
            return 1 + 2 * k + u16::from(s.both == 0);
        }
        self.ids
            .get(s.low | (s.both << self.n))
            .copied()
            .unwrap_or(NO)
    }
    fn new(n: usize, [a, b]: [usize; 2]) -> Self {
        let mut states = vec![];
        let mut ids = vec![];
        if a == 1 {
            let full = n == 2 * b;
            if !full {
                states.push(State { low: 0, both: 0 });
            }
            for i in 0..n {
                let low = 1 << i;
                if !full {
                    states.push(State { low, both: low });
                }
                states.push(State { low, both: 0 });
            }
        } else {
            ids.resize(1 << if n == 2 * (a + b) - 2 { n } else { n * 2 }, NO);
            for low in 0usize..1 << n {
                let cnt = low.count_ones() as usize;
                if cnt >= 2 * a || n - cnt >= 2 * b {
                    continue;
                }
                let mut both = low;
                loop {
                    if n - cnt + (both.count_ones() as usize) < 2 * b {
                        ids[low | (both << n)] = states.len() as u16;
                        states.push(State { low, both });
                    }
                    if both == 0 {
                        break;
                    }
                    both = (both - 1) & low;
                }
            }
        }
        let mut s = Self {
            states,
            ids,
            n,
            edges: vec![],
        };
        for &u in &s.states {
            let mut edges = vec![];
            let mut add = |low, both, fee, fork| {
                let to = s.id(State { low, both });
                if to != NO {
                    edges.push(Edge { to, fee, fork });
                }
            };
            for i in 0..n {
                let bit = 1 << i;
                if u.both & bit != 0 {
                    add(u.low, u.both ^ bit, 0, 0);
                    add(u.low ^ bit, u.both ^ bit, 0, 0);
                } else {
                    let fee = [a, b][u.read(bit)] as i32;
                    add(u.low ^ bit, u.both, fee, 0);
                    add(u.low | bit, u.both | bit, fee, bit);
                }
            }
            s.edges.push(edges);
        }
        s
    }
}
struct Catalog {
    sets: Vec<Set>,
    tiers: [usize; 2],
    heap: BinaryHeap<Reverse<(i32, usize)>>,
}
impl Catalog {
    fn new(tiers: [usize; 2]) -> Result<Self, String> {
        let [a, b] = tiers;
        if a == 0 || b <= a || b >= crate::T || a != 1 && !(a == 2 && b <= 4) {
            return Err("fork assignment requires tier 1 or pair 2/3 or 2/4".into());
        }
        let slots = 2 * (a + b) - 1;
        Ok(Self {
            sets: (0..slots).map(|n| Set::new(n, tiers)).collect(),
            tiers,
            heap: BinaryHeap::new(),
        })
    }
    fn close(&mut self, cut: &mut Cut, cost: &mut [i32], eligible: usize) {
        if cut.live.len() + 1 == self.sets.len() {
            return;
        }
        let set = &self.sets[cut.live.len()];
        self.heap.clear();
        self.heap.extend(
            cost.iter()
                .enumerate()
                .filter_map(|(i, &fee)| (fee < INF).then_some(Reverse((fee, i)))),
        );
        while let Some(Reverse((fee, i))) = self.heap.pop() {
            if fee != cost[i] {
                continue;
            }
            for e in &set.edges[i] {
                let j = e.to as usize;
                if fee + e.fee < cost[j] && e.fork & !eligible == 0 {
                    cost[j] = fee + e.fee;
                    cut.path[j] = Back {
                        index: i as u16,
                        transfer: true,
                    };
                    self.heap.push(Reverse((cost[j], j)));
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Back {
    index: u16,
    transfer: bool,
}
impl Default for Back {
    fn default() -> Self {
        Self {
            index: NO,
            transfer: false,
        }
    }
}

struct Cut {
    at: usize,
    live: Vec<usize>,
    path: Vec<Back>,
    start: usize,
    stop: usize,
}
impl Cut {
    fn new(c: &Catalog, at: usize, live: Vec<usize>) -> Self {
        let path = vec![Back::default(); c.sets[live.len()].states.len()];
        Self {
            at,
            live,
            path,
            start: UNSET,
            stop: UNSET,
        }
    }
    fn bits(&self, v: usize) -> Result<usize, String> {
        Ok(1 << self
            .live
            .binary_search(&v)
            .map_err(|_| "missing paired carrier")?)
    }
    fn raw(&self, t: &Trace<'_>) -> usize {
        self.live.iter().enumerate().fold(0, |bits, (i, &v)| {
            bits | (usize::from(t.tags[v] >> 31 != 0) << i)
        })
    }
    fn state(&self, c: &Catalog, id: usize) -> State {
        c.sets[self.live.len()].states[id]
    }
    fn backtrack(&mut self, mut j: usize) -> usize {
        self.stop = j;
        while self.path[j].transfer {
            j = self.path[j].index as usize;
        }
        self.start = j;
        self.path[j].index as usize
    }
}

fn collapse(t: &Trace<'_>, tiers: &[usize]) -> Program {
    let mut q = Program {
        tiers: t.p.tiers[..N].to_vec(),
        ops: Vec::with_capacity(t.p.ops.len()),
        outputs: vec![],
    };
    let mut next = (0..N).collect::<Vec<_>>();
    for (i, &op) in t.p.ops.iter().enumerate() {
        let z = t.p.tiers[N + i];
        if op.code == Code::Copy && tiers.contains(&z) && tiers.contains(&t.p.tiers[op.a]) {
            next.push(next[op.a]);
            continue;
        }
        next.push(q.tiers.len());
        q.ops.push(Op {
            code: op.code,
            a: next[op.a],
            b: next[op.b],
        });
        q.tiers.push(z);
    }
    q.outputs = t.p.outputs.iter().map(|&v| next[v]).collect();
    q
}

fn next_masks(mut u: State, mut deaths: usize) -> State {
    while deaths != 0 {
        let i = deaths.ilog2() as usize;
        deaths ^= 1 << i;
        u.low = remove(u.low, i);
        u.both = remove(u.both, i);
    }
    u
}

#[derive(Clone, Copy, Default)]
struct Event {
    reads: usize,
    deaths: usize,
    birth: bool,
    fixed: i32,
}
impl Event {
    fn advance(
        self,
        c: &Catalog,
        cost: &[i32],
        cut: &mut Cut,
        next: &mut Vec<i32>,
        visits: &mut usize,
    ) {
        let Self {
            reads,
            deaths,
            birth,
            fixed,
        } = self;
        let [a, b] = c.tiers;
        let left = cut.live.len() - usize::from(birth);
        let old_count = left + deaths.count_ones() as usize;
        let bit = 1 << left;
        let src = &c.sets[old_count];
        let dst = &c.sets[cut.live.len()];
        next.clear();
        next.resize(dst.states.len(), INF);
        for (u, &fee) in cost.iter().enumerate() {
            if fee == INF {
                continue;
            }
            *visits += 1;
            let state = src.states[u];
            let charge = fee
                + fixed
                + ((reads & state.low).count_ones() as usize * a
                    + (reads & !state.low).count_ones() as usize * b) as i32;
            let mut offer = |s: State| {
                let j = dst.id(s) as usize;
                if j != NO as usize && charge < next[j] {
                    next[j] = charge;
                    cut.path[j] = Back {
                        index: u as u16,
                        transfer: false,
                    };
                }
            };
            let after = next_masks(state, deaths);
            offer(after);
            if birth {
                offer(State {
                    low: after.low | bit,
                    ..after
                });
                // If the cheaper slot is full, this instruction can
                // release one of its last cheap reads while retaining
                // the other carrier for future users.
                if after.low.count_ones() as usize == 2 * a - 1 {
                    let mut finish = reads & state.both & !deaths;
                    while finish != 0 {
                        let p = finish & finish.wrapping_neg();
                        finish ^= p;
                        let mut last = next_masks(
                            State {
                                low: state.low ^ p,
                                both: state.both ^ p,
                            },
                            deaths,
                        );
                        last.low |= bit;
                        offer(last);
                    }
                }
            }
        }
    }
}
struct Search {
    cuts: Vec<Cut>,
    price: usize,
    visits: usize,
}

fn solve(c: &mut Catalog, t: &Trace<'_>, forks: bool) -> Result<Search, String> {
    let input = (0..N)
        .filter(|&v| c.tiers.contains(&t.p.tiers[v]))
        .collect::<Vec<_>>();
    let eligible = |cut: &Cut| if forks { cut.raw(t) } else { 0 };
    let mut head = Cut::new(c, 0, input);
    let mut cost = c.sets[head.live.len()]
        .states
        .iter()
        .map(|s| if s.both == 0 { 0 } else { INF })
        .collect::<Vec<_>>();
    let raw = eligible(&head);
    c.close(&mut head, &mut cost, raw);
    let mut cuts = vec![head];
    let mut visits = 0;
    let mut fixed = 0;
    let mut next = vec![];
    for (i, &op) in t.p.ops.iter().enumerate() {
        let old = cuts.last().unwrap();
        let mut reads = 0;
        let mut deaths = 0;
        for v in sources(op) {
            if c.tiers.contains(&t.p.tiers[v]) {
                let bit = old.bits(v)?;
                reads |= bit;
                if t.live[v].1 == i + 1 {
                    deaths |= bit;
                }
            } else {
                fixed += t.p.tiers[v];
            }
        }
        let birth = c.tiers.contains(&t.p.tiers[N + i]);
        if reads == 0 && !birth {
            continue;
        }
        let mut live = old
            .live
            .iter()
            .enumerate()
            .filter_map(|(k, &v)| (deaths & (1 << k) == 0).then_some(v))
            .collect::<Vec<_>>();
        if birth {
            live.push(N + i);
        }
        if live.len() >= c.sets.len() {
            return Err("combined carrier capacity exceeded".into());
        }
        let mut cut = Cut::new(c, i + 1, live);
        Event {
            reads,
            deaths,
            birth,
            fixed: 0,
        }
        .advance(c, &cost, &mut cut, &mut next, &mut visits);
        if next.iter().all(|&x| x == INF) {
            return Err("no feasible fork schedule".into());
        }
        let raw = eligible(&cut);
        c.close(&mut cut, &mut next, raw);
        cuts.push(cut);
        std::mem::swap(&mut cost, &mut next);
    }
    let tail = cuts.last().unwrap();
    for &v in &t.p.outputs {
        if c.tiers.contains(&t.p.tiers[v]) {
            let bit = tail.bits(v)?;
            for (k, z) in cost.iter_mut().enumerate() {
                *z += c.tiers[tail.state(c, k).read(bit)] as i32;
            }
        } else {
            fixed += t.p.tiers[v];
        }
    }
    let (price, mut last) = cost
        .iter()
        .enumerate()
        .map(|(i, &z)| (z, i))
        .min()
        .ok_or("no carrier completion")?;
    for row in cuts.iter_mut().rev() {
        last = row.backtrack(last);
    }
    Ok(Search {
        cuts,
        visits,
        price: fixed + price as usize,
    })
}
/// Number of paired copies that were removed, generated, or created
/// while retaining the other carrier, together with the decoded graph.
#[derive(Clone, Debug)]
pub struct Assignment {
    pub program: Program,
    pub removed: usize,
    pub copies: usize,
    pub forks: usize,
    pub visits: usize,
    pub ticks: usize,
}
impl Assignment {
    pub fn json(&self) -> Value {
        json!({"removed":self.removed,"copies":self.copies,"forks":self.forks,"visits":self.visits,
              "ticks":self.ticks,"score":self.program.score()})
    }
}

fn emit_moves(
    c: &Catalog,
    cut: &Cut,
    out: &mut Assignment,
    map: &mut [[usize; 2]],
) -> Result<(), String> {
    let mut changes = vec![];
    let mut j = cut.stop;
    while j != cut.start {
        let old = cut.path[j].index as usize;
        let s = cut.state(c, old);
        let d = cut.state(c, j);
        let bit = (s.low ^ d.low) | (s.both ^ d.both);
        if bit.count_ones() != 1 {
            return Err("invalid transfer".into());
        }
        let v = cut.live[bit.trailing_zeros() as usize];
        for z in 0..2 {
            if d.has(bit, z) && !s.has(bit, z) {
                changes.push((v, z, d.has(bit, 1 - z)));
            }
        }
        j = old;
    }
    let q = &mut out.program;
    for (v, z, fork) in changes.into_iter().rev() {
        let src = map[v][1 - z];
        if src == UNSET {
            return Err("missing carrier source".into());
        }
        map[v][z] = q.tiers.len();
        q.ops.push(Op {
            code: Code::Copy,
            a: src,
            b: src,
        });
        q.tiers.push(c.tiers[z]);
        out.copies += 1;
        out.forks += usize::from(fork);
    }
    Ok(())
}

fn emit(c: &Catalog, t: &Trace<'_>, s: &Search, removed: usize) -> Result<Assignment, String> {
    let mut out = Assignment {
        program: Program {
            ops: Vec::with_capacity(t.p.ops.len() + removed),
            tiers: t.p.tiers[..N].to_vec(),
            outputs: vec![],
        },
        removed,
        copies: 0,
        forks: 0,
        visits: s.visits,
        ticks: s.cuts.len() - 1,
    };
    let mut map = vec![[UNSET; 2]; t.p.tiers.len()];
    let head = &s.cuts[0];
    for (v, slot) in map.iter_mut().enumerate().take(N) {
        let z = if c.tiers.contains(&t.p.tiers[v]) {
            let z = head.state(c, head.start).read(head.bits(v)?);
            out.program.tiers[v] = c.tiers[z];
            z
        } else {
            0
        };
        slot[z] = v;
    }
    emit_moves(c, head, &mut out, &mut map)?;
    let source = |row: &Cut, v: usize, map: &[[usize; 2]]| -> Result<usize, String> {
        let z = if c.tiers.contains(&t.p.tiers[v]) {
            row.state(c, row.stop).read(row.bits(v)?)
        } else {
            0
        };
        let id = map[v][z];
        if id == UNSET {
            return Err("missing restored operand".into());
        }
        Ok(id)
    };
    let mut k = 0;
    for (i, &op) in t.p.ops.iter().enumerate() {
        let row = &s.cuts[k];
        let q = &mut out.program;
        q.ops.push(Op {
            code: op.code,
            a: source(row, op.a, &map)?,
            b: source(row, op.b, &map)?,
        });
        let write = if let Some(row) = s.cuts.get(k + 1).filter(|r| r.at == i + 1) {
            k += 1;
            Some(row)
        } else {
            None
        };
        let old = t.p.tiers[N + i];
        let (z, tier) = if c.tiers.contains(&old) {
            let next = write.ok_or("missing paired write")?;
            let z = next.state(c, next.start).read(next.bits(N + i)?);
            (z, c.tiers[z])
        } else {
            (0, old)
        };
        map[N + i][z] = q.tiers.len();
        q.tiers.push(tier);
        if let Some(cut) = write {
            emit_moves(c, cut, &mut out, &mut map)?;
        }
    }
    out.program.outputs =
        t.p.outputs
            .iter()
            .map(|&v| source(&s.cuts[k], v, &map))
            .collect::<Result<_, String>>()?;
    Ok(out)
}

/// Rebuild all copies internal to a pair of small tiers on a fixed
/// schedule. With forks enabled both tiers may contain the same input.
/// Otherwise the carrier must move as a unit at each transfer.
pub fn assign(t: &Trace<'_>, tiers: [usize; 2], forks: bool) -> Result<Assignment, String> {
    let mut c = Catalog::new(tiers)?;
    restore(&mut c, t, forks, t.p.score())
}
fn restore(
    c: &mut Catalog,
    t: &Trace<'_>,
    forks: bool,
    ceiling: usize,
) -> Result<Assignment, String> {
    let p = collapse(t, &c.tiers);
    let view = Trace::build(&p, false)?;
    let s = solve(c, &view, forks)?;
    let out = emit(c, &view, &s, t.p.ops.len() - p.ops.len())?;
    if out.program.verify()? != s.price {
        return Err(format!(
            "fork allocation mismatch {} vs {}",
            s.price,
            out.program.score()
        ));
    }
    if forks && out.program.score() > ceiling {
        return Err("failed to cover the existing copy schedule".into());
    }
    Trace::new(&out.program)?;
    out.program.addresses()?;
    Ok(out)
}
