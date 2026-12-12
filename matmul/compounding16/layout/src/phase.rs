//! Search a pair of full dot reductions with free product identities,
//! then pay for routing the input pair at every changed index. The entire
//! candidate must respect both the arithmetic and the address capacities.
use std::collections::BTreeMap;
use sutro16::{Code, Program};
use sutro_copy_search::{Cell, Mt, Room};
const N: usize = 512;
const TIERS: usize = 32;
const MAX_TOKENS: usize = 10;
const NONE: usize = usize::MAX;
const EMPTY: u8 = 0xff;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Row,
    Column,
}
impl Axis {
    pub fn out(self, index: usize, other: usize) -> usize {
        match self {
            Self::Row => index * 16 + other,
            Self::Column => other * 16 + index,
        }
    }
    pub fn input(self, index: usize, k: usize) -> usize {
        match self {
            Self::Row => index * 16 + k,
            Self::Column => 256 + k * 16 + index,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Row => "row",
            Self::Column => "column",
        }
    }
}

/// All operands with the same color and tier are interchangeable. The
/// 6-bit token stores five bits of tier and a single output-identity bit.
/// At most ten simultaneously live terms of the two reductions are allowed.
#[inline]
fn take(key: u64, i: usize) -> u64 {
    let mask = (1u64 << (6 * i)) - 1;
    (key & mask) | ((key >> 6) & !mask)
}
#[inline]
fn token(key: u64, i: usize) -> u8 {
    ((key >> (6 * i)) & 63) as u8
}
#[inline]
fn insert(key: u64, i: usize, v: u8) -> u64 {
    let mask = (1u64 << (6 * i)) - 1;
    (key & mask) | ((key & !mask) << 6) | ((v as u64) << (6 * i))
}
#[derive(Clone, Copy, Debug)]
struct Action {
    first: u8,
    second: u8,
    dest: u8,
}
pub struct Model {
    pub p: Program,
    room: Room,
    groups: Vec<Vec<usize>>,
    tags: Vec<u32>,
    cells: Vec<Cell>,
}
impl Model {
    pub fn new(p: Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let k = p.tiers.iter().copied().max().unwrap();
        if k >= 31 {
            return Err("unsupported tier count".into());
        }
        let mut room = Room::new(k, p.ops.len() + 1);
        let mut groups = vec![vec![]; 256];
        let mut cells = Vec::with_capacity(tags.len());
        for (v, (a, b, reads)) in p.lives().into_iter().enumerate() {
            if reads == 0 {
                return Err("dead operation".into());
            }
            let cell = Cell {
                z: p.tiers[v],
                a,
                b,
            };
            cells.push(cell);
            room.change(cell, false);
            if tags[v] >> 31 == 0 {
                if reads != 1 || p.ops[v - N].code == Code::Copy {
                    return Err("unsupported reduction".into());
                }
                groups[(tags[v] >> 16) as usize].push(v);
            }
        }
        if groups.iter().any(|g| g.len() != 31) {
            return Err("incomplete dot product".into());
        }
        Ok(Self {
            p,
            room,
            groups,
            tags,
            cells,
        })
    }
    fn book(&mut self, outs: [usize; 2], release: bool) {
        for &g in &outs {
            for &v in &self.groups[g] {
                self.room.change(self.cells[v], release)
            }
        }
    }
}
#[derive(Clone, Copy)]
pub struct Options {
    pub beam: usize,
    pub choices: usize,
    pub allowance: i32,
    pub slots: usize,
}
pub fn pairs(axis: Axis) -> Vec<[usize; 2]> {
    let bands: &[usize] = match axis {
        Axis::Row => &[0, 5, 10, 16],
        Axis::Column => &[0, 8, 16],
    };
    let mut out = vec![];
    for w in bands.windows(2) {
        for a in w[0]..w[1] {
            for b in a + 1..w[1] {
                out.push([a, b])
            }
        }
    }
    out
}
pub fn shuffled(axis: Axis, rng: &mut Mt) -> Vec<[usize; 2]> {
    let mut entries = pairs(axis);
    rng.shuffle(&mut entries);
    entries
}

#[derive(Clone, Copy, Debug)]
struct OpenEvent {
    id: usize,
    owner: u8,
    k: Option<u8>,
    tier: u8,
    cap: [u8; TIERS],
    first: bool,
    open: u16,
    future: usize,
    spare: usize,
}
#[derive(Clone, Copy, Debug)]
struct State {
    key: u64,
    mask: u16,
    n: usize,
    cost: i32,
    prior: usize,
    action: Action,
}
/// One complete pair of output reductions. A nonzero phase mask still
/// needs corresponding rematches of all operand trees before execution.
pub struct Change {
    pub mask: u16,
    pub delta: i32,
    pub visits: usize,
    pub pruned: usize,
    steps: Vec<(usize, Action)>,
}
impl Model {
    /// Track live summands and unresolved choices at each event. Once both
    /// products at a given k have appeared, their orientation no longer
    /// affects future arithmetic feasibility. Keep the cheaper history.
    pub fn explore(
        &mut self,
        axis: Axis,
        pair: [usize; 2],
        other: usize,
        opts: Options,
        force: Option<u16>,
    ) -> Option<Change> {
        let outs = pair.map(|x| axis.out(x, other));
        let slots = opts.slots;
        let mut ids = Vec::with_capacity(62);
        for (i, &g) in outs.iter().enumerate() {
            for &v in &self.groups[g] {
                ids.push((v, i as u8))
            }
        }
        ids.sort_unstable();
        let base = ids
            .iter()
            .map(|&(v, _)| self.p.tiers[v] as i32)
            .sum::<i32>();
        self.book(outs, true);
        let mut events = vec![];
        let mut seen = 0;
        let mut open = 0;
        for (id, owner) in ids {
            let k = (self.p.ops[id - N].code == Code::Mul)
                .then(|| self.tags[id].trailing_zeros() as u8);
            let bit = k.map_or(0, |x| 1u16 << x);
            let first = bit & seen == 0;
            seen |= bit;
            open ^= bit;
            let act = OpenEvent {
                id,
                owner,
                k,
                tier: self.p.tiers[id] as u8,
                cap: [0; TIERS],
                first,
                open,
                future: 0,
                spare: 0,
            };
            events.push(act);
            if k.is_some() {
                for _ in 0..slots {
                    events.push(OpenEvent {
                        k: None,
                        tier: 0,
                        ..act
                    })
                }
            }
        }
        let mut future = 0;
        let mut spare = 0;
        let mut end = self.room.n;
        for e in events.iter_mut().rev() {
            let t = self.cells[e.id].a;
            for z in 1..=self.room.k {
                e.cap[z] = self.room.minimum(z, t, end.max(t + 1), 10) as u8
            }
            e.future = future;
            e.spare = spare;
            future += usize::from(e.k.is_some());
            spare += usize::from(e.k.is_none());
            end = t
        }
        self.book(outs, false);
        let nil = Action {
            first: EMPTY,
            second: EMPTY,
            dest: EMPTY,
        };
        let mut pool = vec![State {
            key: 0,
            mask: force.unwrap_or(0),
            n: 0,
            cost: 0,
            prior: 0,
            action: nil,
        }];
        let mut begin = 0;
        let mut next = std::collections::HashMap::<(u64, u16), State>::new();
        let mut shortlist = Vec::new();
        let mut pruned = 0;
        for e in &events {
            next.clear();
            for (at, &old) in pool.iter().enumerate().skip(begin) {
                let mut offer =
                    |key: u64, n: usize, first: u8, second: u8, target: Option<u8>, mask: u16| {
                        let live = n + usize::from(target.is_some());
                        if live > MAX_TOKENS || live + e.future > e.spare + 2 || live + e.future < 2
                        {
                            return;
                        }
                        let limit =
                            base + opts.allowance - old.cost - (2 * e.future + live - 2) as i32;
                        if limit < i32::from(target.is_some()) {
                            return;
                        }
                        let mut avail = e.cap;
                        for i in 0..n {
                            let z = (token(key, i) >> 1) as usize;
                            if avail[z] == 0 {
                                return;
                            }
                            avail[z] -= 1;
                        }
                        let mut save = |key: u64, cost: i32, dest: u8| {
                            let state = State {
                                key,
                                mask,
                                n: live,
                                cost,
                                prior: at,
                                action: Action {
                                    first,
                                    second,
                                    dest,
                                },
                            };
                            let cur = next.entry((key, mask & e.open)).or_insert(state);
                            if (cost, mask) < (cur.cost, cur.mask) {
                                *cur = state
                            }
                        };
                        if let Some(owner) = target {
                            let mut tried = 0;
                            let mut pos = 0;
                            for (z, &free) in avail
                                .iter()
                                .enumerate()
                                .take(self.room.k.min(limit as usize) + 1)
                                .skip(1)
                            {
                                if free == 0 {
                                    continue;
                                }
                                if tried >= opts.choices && z != e.tier as usize {
                                    continue;
                                }
                                tried += 1;
                                let dest = (z * 2) as u8 + owner;
                                while pos < n && token(key, pos) < dest {
                                    pos += 1
                                }
                                save(insert(key, pos, dest), old.cost + z as i32, dest);
                            }
                        } else {
                            save(key, old.cost, EMPTY)
                        }
                    };
                if let Some(k) = e.k {
                    let bit = 1u16 << k;
                    let flag = ((old.mask >> k) & 1) as u8;
                    offer(old.key, old.n, EMPTY, EMPTY, Some(e.owner ^ flag), old.mask);
                    if force.is_none() && e.first && k != 15 {
                        offer(
                            old.key,
                            old.n,
                            EMPTY,
                            EMPTY,
                            Some(e.owner ^ 1),
                            old.mask | bit,
                        );
                    }
                } else {
                    if slots > 0 {
                        offer(old.key, old.n, EMPTY, EMPTY, None, old.mask)
                    }
                    for i in 0..old.n.saturating_sub(1) {
                        let a = token(old.key, i);
                        if i > 0 && token(old.key, i - 1) == a {
                            continue;
                        }
                        for j in i + 1..old.n {
                            let b = token(old.key, j);
                            if (a ^ b) & 1 != 0 || (j > i + 1 && token(old.key, j - 1) == b) {
                                continue;
                            }
                            offer(
                                take(take(old.key, j), i),
                                old.n - 2,
                                a,
                                b,
                                Some(a & 1),
                                old.mask,
                            );
                        }
                    }
                }
            }
            if next.is_empty() {
                return None;
            }
            shortlist.clear();
            shortlist.extend(next.values().copied());
            shortlist.sort_unstable_by_key(|s| (s.cost + s.n as i32, s.n, s.mask, s.key));
            pruned += shortlist.len().saturating_sub(opts.beam);
            shortlist.truncate(opts.beam);
            begin = pool.len();
            pool.extend_from_slice(&shortlist);
        }
        let mut at = (begin..pool.len())
            .filter(|&j| pool[j].n == 2 && (token(pool[j].key, 0) ^ token(pool[j].key, 1)) & 1 != 0)
            .min_by_key(|&j| (pool[j].cost, pool[j].mask))?;
        let mut q = Change {
            mask: pool[at].mask,
            delta: pool[at].cost - base,
            visits: pool.len(),
            pruned,
            steps: vec![],
        };
        for e in events.iter().rev() {
            q.steps.push((e.id, pool[at].action));
            at = pool[at].prior;
        }
        q.steps.reverse();
        Some(q)
    }
}
impl Model {
    /// Try the same contraction mask on any subset of the 16 lines,
    /// charging separately for the paired input routes required by that
    /// rectangle. Only fully assembled candidates can be submitted.
    pub fn reconcile(
        &mut self,
        trace: &crate::duplex::Trace,
        axis: Axis,
        pair: [usize; 2],
        other: usize,
        focus: Change,
        mut cfg: Options,
    ) -> Result<(Option<Program>, serde_json::Value), String> {
        use serde_json::json;
        let mask = focus.mask;
        let mut info = json!({"axis":axis.name(),"pair":pair,"other":other,"mask":mask,"delta":focus.delta,"pruned":focus.pruned,"visits":focus.visits});
        cfg.allowance = cfg.allowance.max(-focus.delta);
        let mut plans = (0..16)
            .map(|j| {
                if j == other {
                    None
                } else {
                    self.explore(axis, pair, j, cfg, Some(mask))
                }
            })
            .collect::<Vec<_>>();
        plans[other] = Some(focus);
        let bound = plans
            .iter()
            .flatten()
            .map(|p| (-p.delta).max(0))
            .sum::<i32>();
        let bill = crate::duplex::rectangle(trace, axis, pair, mask, bound);
        info["lines"] = json!(plans
            .iter()
            .map(|q| q.as_ref().map(|p| p.delta))
            .collect::<Vec<_>>());
        info["single"] = json!((bill[1 << other] <= bound).then_some(bill[1 << other]));
        let mut choices = vec![];
        for (m, &fee) in bill.iter().enumerate() {
            if m >> other & 1 == 0 || fee > bound {
                continue;
            }
            let cost = plans
                .iter()
                .enumerate()
                .filter(|(j, _)| m >> j & 1 == 1)
                .try_fold(fee, |sum, (_, q)| q.as_ref().map(|x| sum + x.delta));
            if let Some(cost) = cost {
                choices.push((cost, m))
            }
        }
        choices.sort_unstable();
        info["best"] = json!(choices.first());
        for (cost, lines) in choices.into_iter().take_while(|x| x.0 <= 0).take(16) {
            let (q, dead) = crate::duplex::relink(trace, axis, pair, mask, lines)?;
            let mut schedule = BTreeMap::<usize, Vec<(usize, Action)>>::new();
            for (j, plan) in plans.iter().enumerate() {
                if lines >> j & 1 == 0 {
                    continue;
                }
                for &(id, act) in &plan.as_ref().unwrap().steps {
                    schedule.entry(id).or_default().push((j, act))
                }
            }
            let mut stack = vec![vec![Vec::<usize>::new(); 64]; 16];
            let mut ids = vec![NONE; q.tiers.len()];
            for (i, s) in ids[..N].iter_mut().enumerate() {
                *s = i
            }
            let mut out = Program {
                ops: vec![],
                tiers: q.tiers[..N].to_vec(),
                outputs: vec![],
            };
            for (i, &op) in q.ops.iter().enumerate() {
                let v = i + N;
                if dead[v] {
                    continue;
                }
                if let Some(steps) = schedule.get(&v) {
                    for &(j, act) in steps {
                        if act.dest == EMPTY {
                            continue;
                        }
                        let operation = if act.first == EMPTY {
                            sutro16::Op {
                                code: Code::Mul,
                                a: ids[op.a],
                                b: ids[op.b],
                            }
                        } else {
                            let a = stack[j][act.first as usize]
                                .pop()
                                .ok_or("lost first argument")?;
                            let b = stack[j][act.second as usize]
                                .pop()
                                .ok_or("lost second argument")?;
                            sutro16::Op {
                                code: Code::Add,
                                a,
                                b,
                            }
                        };
                        stack[j][act.dest as usize].push(out.tiers.len());
                        out.ops.push(operation);
                        out.tiers.push((act.dest >> 1) as usize)
                    }
                } else {
                    ids[v] = out.tiers.len();
                    out.tiers.push(q.tiers[v]);
                    out.ops.push(sutro16::Op {
                        code: op.code,
                        a: ids[op.a],
                        b: ids[op.b],
                    })
                }
            }
            out.outputs = q.outputs.iter().map(|&v| ids[v]).collect();
            for (j, values) in stack.iter().enumerate() {
                for (id, group) in values.iter().enumerate() {
                    for &v in group {
                        out.outputs[axis.out(pair[id & 1], j)] = v
                    }
                }
            }
            let score = out.verify()?;
            if score as i32 != self.p.score() as i32 + cost {
                return Err("reconciled sum price mismatch".into());
            }
            if out.addresses().is_err() {
                continue;
            }
            info["selected"] = json!(lines);
            info["score"] = json!(score);
            return Ok((Some(out), info));
        }
        Ok((None, info))
    }
}
