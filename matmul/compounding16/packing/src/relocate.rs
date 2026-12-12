//! Retiming nearby products while replacing whole input trees. Each
//! affected arithmetic interval is a separate participant. Replan an
//! input against true capacity using the raw tree DP on compressed time.
//! Resolve collisions by forbidding one participant at one tier and
//! time. An expansion cap affects completeness, never a program score.
use crate::forest::{self, Group, Stats};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::rc::Rc;
use sutro16::{Code, Program};
use sutro_copy_search::{Ban, Cell, Room};

mod packets;
mod passage;
mod pool;
use passage::Passage;
use pool::Pool;
mod reduction;
use reduction::Block;

#[derive(Clone, Copy, Hash, Eq, PartialEq, Ord, PartialOrd, Debug)]
struct Rule {
    ban: Ban,
    cap: u8,
}

const N: usize = 512;
const SCALE: usize = 16;
const FORBID: i64 = 1 << 20;
const Z: usize = 30;
#[derive(Clone, Debug)]
pub struct Move {
    pub from: usize,
    pub target: usize,
    pub changes: Vec<(usize, usize)>, // original time, expanded tick
}
impl Move {
    fn tick(&self, t: usize) -> usize {
        self.changes
            .iter()
            .find(|r| r.0 == t)
            .map_or(t * SCALE, |r| r.1)
    }
}
pub struct Frame<'a> {
    p: &'a Program,
    life: Vec<(usize, usize, usize)>,
    pub groups: Vec<Group>,
    raw: Vec<usize>,
    room: Room,
    pub products: Vec<usize>,
    follows: Vec<bool>,
    owner: Vec<usize>,
    dot: Vec<Vec<usize>>,
    staged: [bool; 256],
    index: std::cell::OnceCell<pool::Index>,
}
#[derive(Default)]
pub struct Counters {
    pub tried: usize,
    pub possible: usize,
    pub capped: usize,
    pub reprice: usize,
    pub nodes: usize,
    pub hits: usize,
    pub tree: Stats,
    pub promising: usize,
}
#[derive(Default, Debug)]
struct Plan {
    /// Transfer time, symbolic value, new tier.
    copies: Vec<(usize, usize, usize)>,
    cells: Vec<Cell>,
    tiers: Vec<(usize, usize)>,
    links: Vec<(usize, usize, usize)>,
    cost: usize,
}
#[derive(Debug)]
pub struct Solution {
    pub delta: i32,
    pub movement: Move,
    roots: Vec<usize>,
    picks: Vec<Rc<Plan>>,
}
struct Input {
    group: Group,
    ids: Vec<usize>, // operation identities in new order
    ticks: Vec<usize>,
    blocked: Vec<Vec<i64>>,
}
impl Input {
    fn new(g: &Group, m: &Move, room: &Room, insert: &[usize]) -> Self {
        let mut group = g.clone();
        let mut ev = g.events.clone();
        for &idx in insert {
            ev.push(forest::Event {
                time: idx,
                copy: true,
                input: g.root,
                port: 0,
            });
        }
        ev.sort_unstable_by_key(|e| m.tick(e.time));
        while ev.last().unwrap().copy {
            ev.pop();
        }
        let mut ticks = vec![0];
        let mut ids = vec![];
        for (i, e) in ev.iter_mut().enumerate() {
            ids.push(e.time);
            ticks.push(m.tick(e.time));
            e.time = i + 1;
        }
        let mut blocked = vec![vec![0; ticks.len()]; Z + 1];
        for (z, row) in blocked.iter_mut().enumerate().skip(1) {
            let mut end = room.end(z, 0);
            for i in 1..ticks.len() {
                if end < ticks[i - 1] {
                    end = room.end(z, ticks[i - 1]);
                }
                row[i] = row[i - 1] + if end < ticks[i] { FORBID } else { 0 };
            }
        }
        group.events = ev;
        Self {
            group,
            ids,
            ticks,
            blocked,
        }
    }
    fn plan(&mut self, limit: usize, ban: &[Rule], stats: &mut Counters) -> Option<Plan> {
        // One identical copy per tier suffices, even at finite capacity.
        // Merging two overlapping instances shortens or removes a read
        // and can only reduce the occupied space at any cut.
        let alter = |this: &mut Self, d: i64| {
            for rule in ban {
                debug_assert_eq!(rule.cap, 0);
                let rule = rule.ban;
                let i = this.ticks.partition_point(|&t| t <= rule.t);
                for f in &mut this.blocked[rule.z][i..] {
                    *f += d
                }
            }
        };
        alter(self, FORBID);
        let plan = self
            .group
            .price(&self.blocked, 1, limit as i64, &mut stats.tree);
        alter(self, -FORBID);
        let a = plan?;
        let mut out = Plan::default();
        let mut owner = [(usize::MAX, 0); Z + 1];
        owner[a.initial] = (self.group.root, 0);
        out.tiers.push((self.group.root, a.initial));
        for (i, x) in a.actions.iter().enumerate() {
            if x.source == 0 {
                continue;
            }
            let (v, start) = owner[x.source];
            let t = self.ticks[i + 1];
            assert_ne!(v, usize::MAX);
            out.links.push((self.ids[i], self.group.events[i].port, v));
            out.cost += x.source;
            if x.last {
                out.cells.push(Cell {
                    z: x.source,
                    a: start,
                    b: t,
                });
                owner[x.source].0 = usize::MAX;
            }
            if x.new_tier > 0 {
                let id = self.ids[i] + 511;
                owner[x.new_tier] = (id, t);
                out.tiers.push((id, x.new_tier));
            }
        }
        assert_eq!(a.fee, out.cost as i64);
        Some(out)
    }
}
enum Actor {
    Pool(Pool),
    Pass(Passage),
    Raw(Input),
    Block(Block),
    Single {
        v: usize,
        a: usize,
        b: usize,
        available: u64,
        weight: usize,
    },
}
impl Actor {
    fn plan(
        &mut self,
        room: &Room,
        limit: usize,
        ban: &[Rule],
        stats: &mut Counters,
    ) -> Option<Plan> {
        if limit < 2 {
            return None;
        }
        stats.reprice += 1;
        match self {
            Actor::Pool(p) => p.plan(limit, ban),
            Actor::Pass(pass) => pass.plan(room, limit, ban),
            Actor::Raw(r) => r.plan(limit, ban, stats),
            Actor::Block(b) => b.plan(limit, ban),
            Actor::Single {
                v,
                a,
                b,
                available,
                weight,
            } => {
                let mut options = *available;
                for rule in ban {
                    options &= !(1 << rule.ban.z)
                }
                let z = options.trailing_zeros() as usize;
                if z > Z || z * *weight >= limit {
                    return None;
                }
                Some(Plan {
                    copies: vec![],
                    cells: vec![Cell { z, a: *a, b: *b }],
                    tiers: vec![(*v, z)],
                    cost: z * *weight,
                    links: vec![],
                })
            }
        }
    }
    fn normalize(&self, t: usize) -> usize {
        match self {
            Actor::Pool(p) => p.normalize(t),
            Actor::Pass(pass) => pass.normalize(t),
            Actor::Raw(r) => r.ticks[r.ticks.partition_point(|&s| s <= t) - 1],
            Actor::Block(b) => b.normalize(t),
            Actor::Single { a, .. } => *a,
        }
    }
}
#[derive(Clone)]
struct Node {
    plans: Vec<Rc<Plan>>,
    rules: Vec<Vec<Rule>>,
    cost: usize,
}
fn clash(
    plans: &[Rc<Plan>],
    room: &Room,
    events: &mut Vec<(usize, usize, i8, usize)>,
) -> Option<(Ban, usize, [u8; usize::BITS as usize])> {
    events.clear();
    for (j, p) in plans.iter().enumerate() {
        for c in &p.cells {
            events.push((c.z, c.a, 1, 1 << j));
            events.push((c.z, c.b, -1, 1 << j));
        }
    }
    events.sort_unstable();
    let mut mask = 0usize;
    let mut prev = 0;
    let mut counts = [0u8; usize::BITS as usize];
    let mut need = 0usize;
    for &(z, t, delta, bit) in events.iter() {
        if t > prev && need > 1 {
            if let Some((_, cut)) = room.deficit(z, prev, t, need, 0) {
                let cap = room.count(z, cut);
                // A reduction may occupy several slots of a tier. Take
                // a set whose combined use violates this cut. At least
                // one of them must release a slot in any feasible plan.
                let mut scan = mask;
                while scan != 0 {
                    let j = scan.trailing_zeros() as usize;
                    if need - counts[j] as usize > cap {
                        need -= counts[j] as usize;
                        mask &= !(1 << j);
                    }
                    scan &= scan - 1;
                }
                return Some((Ban { t: cut, z }, mask, counts));
            }
        }
        let j = bit.trailing_zeros() as usize;
        if delta > 0 {
            counts[j] += 1;
            need += 1;
            mask |= bit
        } else {
            assert_ne!(mask & bit, 0);
            counts[j] -= 1;
            need -= 1;
            if counts[j] == 0 {
                mask ^= bit;
            }
        }
        prev = t;
    }
    assert_eq!(mask, 0);
    None
}
fn schedule(
    room: &Room,
    actors: &mut [Actor],
    limit: usize,
    budget: usize,
    stats: &mut Counters,
) -> Option<Node> {
    let mut root = Node {
        cost: 0,
        plans: vec![],
        rules: vec![vec![]; actors.len()],
    };
    for actor in actors.iter_mut() {
        let plan = actor.plan(room, limit - root.cost, &[], stats)?;
        root.cost += plan.cost;
        root.plans.push(Rc::new(plan));
    }
    stats.promising += 1;
    let mut queue = BinaryHeap::from([Reverse((root.cost, 0))]);
    let mut nodes = vec![root];
    let mut seen = HashSet::new();
    let mut events = vec![];
    let mut visits = 0;
    while let Some(Reverse((_, idx))) = queue.pop() {
        visits += 1;
        stats.nodes += 1;
        let node = nodes[idx].clone();
        let Some((ban, mut owners, counts)) = clash(&node.plans, room, &mut events) else {
            return Some(node);
        };
        if visits >= budget {
            stats.capped += 1;
            return None;
        }
        while owners != 0 {
            let j = owners.trailing_zeros() as usize;
            owners &= owners - 1;
            let mut next = node.clone();
            let rule = Rule {
                ban: Ban {
                    t: actors[j].normalize(ban.t),
                    z: ban.z,
                },
                cap: counts[j] - 1,
            };
            let pos = next.rules[j].binary_search(&rule).unwrap_err();
            next.rules[j].insert(pos, rule);
            if !seen.insert(next.rules.clone()) {
                continue;
            }
            let other = node.cost - node.plans[j].cost;
            let Some(plan) = actors[j].plan(room, limit - other, &next.rules[j], stats) else {
                continue;
            };
            next.cost = other + plan.cost;
            next.plans[j] = Rc::new(plan);
            assert!(next.cost >= node.cost);
            queue.push(Reverse((next.cost, nodes.len())));
            nodes.push(next);
        }
    }
    None
}

impl<'a> Frame<'a> {
    pub fn new(p: &'a Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let mut staged = [false; 256];
        let skip = p
            .ops
            .iter()
            .enumerate()
            .map(|(i, op)| {
                let tag = tags[i + 512];
                if op.code == Code::Copy && tag >> 31 == 0 {
                    staged[(tag >> 16) as usize] = true;
                    true
                } else {
                    false
                }
            })
            .collect::<Vec<_>>();
        let groups = forest::groups_skipping(p, &skip)?;
        let mut raw = vec![usize::MAX; p.tiers.len()];
        for g in &groups {
            for &v in &g.members {
                raw[v] = g.root
            }
        }
        let life = p.lives();
        let mut room = Room::new(Z, (p.ops.len() + 1) * SCALE);
        for (v, &(a, b, w)) in life.iter().enumerate() {
            if a >= b || w == 0 || p.tiers[v] > Z || (raw[v] == usize::MAX && w != 1) {
                return Err("unsupported lifetime in product schedule".into());
            }
            room.change(
                Cell {
                    z: p.tiers[v],
                    a: a * SCALE,
                    b: b * SCALE,
                },
                false,
            );
        }
        let products = p
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| (op.code == Code::Mul).then_some(i + 1))
            .collect::<Vec<_>>();
        let follows = products
            .iter()
            .map(|&t| {
                p.ops
                    .get(t)
                    .is_some_and(|op| op.code == Code::Add && (op.a == t + 511 || op.b == t + 511))
            })
            .collect();
        let mut owner = vec![usize::MAX; p.ops.len() + 1];
        let mut dot = vec![vec![]; 256];
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Copy {
                let g = (tags[i + 512] >> 16) as usize;
                owner[i + 1] = g;
                dot[g].push(i + 1);
            }
        }
        Ok(Self {
            index: Default::default(),
            staged,
            owner,
            dot,
            p,
            life,
            room,
            groups,
            raw,
            products,
            follows,
        })
    }
    /// Product indices are zero based. For relocation the offset counts
    /// individual instructions crossed. For exchanges it counts products.
    pub fn movement(&self, rank: usize, d: i32, kind: &str) -> Option<Move> {
        if d == 0 {
            return None;
        }
        if matches!(kind, "window" | "rotate" | "shuffle" | "orbit" | "slide") {
            return self.group_movement(rank, d, kind);
        }
        let &t = self.products.get(rank)?;
        let pair = matches!(kind, "coupled" | "exchange");
        if pair && !self.follows[rank] {
            return None;
        }
        let count = 1 + usize::from(pair);
        let mut changes = vec![];
        let target = if matches!(kind, "exchange" | "swap") {
            let j = rank.checked_add_signed(d as isize)?;
            let &u = self.products.get(j)?;
            if pair && !self.follows[j] {
                return None;
            }
            for h in 0..count {
                changes.push((t + h, (u + h) * SCALE));
                changes.push((u + h, (t + h) * SCALE));
            }
            u
        } else {
            let start = match kind {
                "add" if self.follows[rank] => t + 1,
                "coupled" | "product" => t,
                _ => return None,
            };
            let pos = if d < 0 { start - 1 } else { start + count - 1 };
            let slot = pos.checked_add_signed(d as isize)?;
            if slot > self.p.ops.len() {
                return None;
            }
            for h in 0..count {
                changes.push((start + h, slot * SCALE + 8 + h))
            }
            slot
        };
        Some(Move {
            from: t,
            target,
            changes,
        })
    }
    pub fn solve(
        &mut self,
        m: &Move,
        delta: i32,
        budget: usize,
        stats: &mut Counters,
    ) -> Option<Solution> {
        self.flex(m, delta, budget, stats, 0, 0)
    }
    pub fn flex(
        &mut self,
        m: &Move,
        delta: i32,
        budget: usize,
        stats: &mut Counters,
        sites: usize,
        extra: usize,
    ) -> Option<Solution> {
        self.adjust(m, delta, budget, stats, sites, extra, false, 0, &[], 0)
    }
    /// Shift a product, its immediate accumulation, or a pair of updates,
    /// reassigning the affected single-use terms to compatible addition slots.
    pub fn regroup(
        &mut self,
        m: &Move,
        delta: i32,
        budget: usize,
        stats: &mut Counters,
        sites: usize,
        extra: usize,
    ) -> Option<Solution> {
        self.adjust(m, delta, budget, stats, sites, extra, true, 0, &[], 0)
    }
    /// Keep the wiring of the sums but allow transfers during their
    /// lifetimes. Reserve a different private slot for each such value.
    #[allow(clippy::too_many_arguments)]
    pub fn transfer(
        &mut self,
        m: &Move,
        delta: i32,
        budget: usize,
        stats: &mut Counters,
        sites: usize,
        extra: usize,
        passes: usize,
    ) -> Option<Solution> {
        self.adjust(m, delta, budget, stats, sites, extra, false, passes, &[], 0)
    }
    /// Permit exterior lifetimes to exchange tiers. Each disjoint pair
    /// is solved by an independent exact flow when capacity changes.
    #[allow(clippy::too_many_arguments)]
    pub fn exchange(
        &mut self,
        m: &Move,
        delta: i32,
        budget: usize,
        stats: &mut Counters,
        sites: usize,
        extra: usize,
        regroup: bool,
        passes: usize,
        pairs: &[[usize; 2]],
        span: usize,
    ) -> Option<Solution> {
        self.adjust(
            m, delta, budget, stats, sites, extra, regroup, passes, pairs, span,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn adjust(
        &mut self,
        m: &Move,
        delta: i32,
        budget: usize,
        stats: &mut Counters,
        sites: usize,
        extra: usize,
        regroup: bool,
        passes: usize,
        pairs: &[[usize; 2]],
        span: usize,
    ) -> Option<Solution> {
        assert!(sites <= 8 && extra <= 20);
        stats.tried += 1;
        let mut roots = vec![];
        let mut partials = vec![];
        for &(t, _) in &m.changes {
            let op = self.p.ops[t - 1];
            match op.code {
                Code::Mul => {
                    partials.push(t + 511);
                    roots.extend([self.raw[op.a], self.raw[op.b]]);
                }
                Code::Add => partials.extend([t + 511, op.a, op.b]),
                Code::Copy if !regroup && self.raw[op.a] != usize::MAX => {
                    roots.push(self.raw[op.a])
                }
                Code::Copy if !regroup => partials.extend([t + 511, op.a]),
                Code::Copy => return None,
            }
        }
        let mut terms = vec![];
        let mut blocks = vec![];
        if regroup {
            if m.changes.iter().any(|&(t, _)| self.staged[self.owner[t]]) {
                return None;
            }
            (blocks, partials) = self.reductions(m)?;
            terms.extend(blocks.iter().flat_map(|b| reduction::births(b)));
        }
        roots.sort_unstable();
        roots.dedup();
        if extra > 0 {
            let mut candidates = vec![];
            for &t in &[m.target, m.from] {
                for i in t.saturating_sub(6)..=(t + 6).min(self.p.ops.len()) {
                    if i == 0 {
                        continue;
                    }
                    let op = self.p.ops[i - 1];
                    for v in [i + 511, op.a, op.b] {
                        if partials.contains(&v)
                            || terms.contains(&v)
                            || roots.contains(&self.raw[v])
                        {
                            continue;
                        }
                        let (a, b, _) = self.life[v];
                        let distance = a
                            .abs_diff(m.target)
                            .min(b.abs_diff(m.target))
                            .min(a.abs_diff(m.from))
                            .min(b.abs_diff(m.from));
                        candidates.push((distance, self.p.tiers[v], b - a, v));
                    }
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            partials.extend(candidates.iter().take(extra).map(|p| p.3));
        }
        partials.sort_unstable();
        partials.dedup();
        let mut intervals = Vec::new();
        for &v in &partials {
            let (a, b, _) = self.life[v];
            let (a, b) = (m.tick(a), m.tick(b));
            if a >= b {
                return None;
            }
            intervals.push((v, a, b));
        }
        let pools = if pairs.is_empty() {
            vec![]
        } else {
            self.exchange_groups(m, pairs, span, &partials, &roots, &terms)
        };
        if partials.len() + roots.len() + blocks.len() + pools.len() >= usize::BITS as usize {
            return None;
        }
        stats.possible += 1;
        let mut old = 0;
        let mut removed = vec![];
        for &v in partials
            .iter()
            .chain(&terms)
            .chain(pools.iter().flat_map(|x| &x.1))
            .chain(roots.iter().flat_map(|&r| &self.groups[r].members))
        {
            let (a, b, w) = self.life[v];
            let z = self.p.tiers[v];
            old += z * w;
            removed.push(Cell {
                z,
                a: a * SCALE,
                b: b * SCALE,
            });
        }
        self.room.book(&removed, true);
        let mut actors = vec![];
        let mut fixed = vec![];
        for (pair, ids) in pools {
            let pool = Pool::new(pair, &ids, &self.life, &self.room);
            pool.fixed(&mut fixed);
            actors.push(Actor::Pool(pool));
        }
        self.room.book(&fixed, false);
        // The shifted arithmetic uses 8 and 9. Copies of the four possible
        // raw operands use 1..=4 and 11..=14. Preserve strict serialization.
        let mut available_slots = [6, 10, 15, 5, 7, 1, 2, 3, 4, 11, 12, 13, 14]
            .into_iter()
            .take(passes.min(if sites > 0 { 5 } else { 13 }));
        for (v, a, b) in intervals {
            if self.raw[v] == usize::MAX && b > a + 1 {
                if let Some(slot) = available_slots.next() {
                    actors.push(Actor::Pass(Passage { v, a, b, slot }));
                    continue;
                }
            }
            let mut available = 0;
            for z in 1..=Z {
                if self.room.end(z, a) >= b {
                    available |= 1 << z
                }
            }
            actors.push(Actor::Single {
                v,
                a,
                b,
                available,
                weight: self.life[v].2,
            });
        }
        for b in blocks {
            actors.push(Actor::Block(Block::new(b, &self.room)));
        }
        let mut movement = m.clone();
        let size = self.p.ops.len();
        for (port, &r) in roots.iter().enumerate() {
            let mut insert = vec![];
            if sites > 0 && port < 4 {
                let mut options = vec![];
                let g = &self.groups[r];
                for e in &g.events {
                    if e.copy {
                        continue;
                    }
                    let tick = m.tick(e.time);
                    let gap = tick / SCALE;
                    let moved = tick != SCALE * e.time;
                    let dist = if moved {
                        0
                    } else {
                        gap.abs_diff(m.target).min(gap.abs_diff(m.from)) + 1
                    };
                    let before = if tick % SCALE == 0 { gap - 1 } else { gap };
                    options.push((dist, 0, before * SCALE + 1 + port));
                    options.push((dist, 1, gap * SCALE + 11 + port));
                }
                options.sort_unstable();
                let mut used = vec![];
                for (_, _, tick) in options {
                    if used.contains(&tick) {
                        continue;
                    }
                    let t = size + 1 + r * 8 + insert.len();
                    movement.changes.push((t, tick));
                    insert.push(t);
                    used.push(tick);
                    if insert.len() == sites {
                        break;
                    }
                }
            }
            actors.push(Actor::Raw(Input::new(
                &self.groups[r],
                &movement,
                &self.room,
                &insert,
            )));
        }
        let limit = (old as i32 + delta + 1).max(0) as usize;
        assert!(limit < FORBID as usize && actors.len() < usize::BITS as usize);
        let result = schedule(&self.room, &mut actors, limit, budget, stats);
        self.room.book(&fixed, true);
        self.room.book(&removed, false);
        let mut node = result?;
        if !fixed.is_empty() {
            node.plans.push(Rc::new(Plan {
                cells: fixed,
                ..Default::default()
            }))
        }
        stats.hits += 1;
        Some(Solution {
            delta: node.cost as i32 - old as i32,
            movement,
            roots,
            picks: node.plans,
        })
    }
    pub fn apply(&self, hit: &Solution) -> Result<Program, String> {
        let mut p = self.p.clone();
        let last = hit.movement.changes.iter().map(|r| r.0).max().unwrap_or(0);
        if last > p.ops.len() {
            p.ops.resize(
                last,
                sutro16::Op {
                    code: Code::Copy,
                    a: 0,
                    b: 0,
                },
            );
            p.tiers.resize(last + 512, 0);
        }
        for &r in &hit.roots {
            for &v in &self.groups[r].members {
                p.tiers[v] = 0
            }
        }
        for plan in &hit.picks {
            for &(v, z) in &plan.tiers {
                p.tiers[v] = z
            }
            for &(t, port, v) in &plan.links {
                let op = &mut p.ops[t - 1];
                if port == 0 {
                    op.a = v
                } else {
                    op.b = v
                }
                if op.code == Code::Copy {
                    op.b = op.a
                }
            }
        }
        let mut clock = (0..=p.ops.len()).map(|i| i * SCALE).collect::<Vec<_>>();
        for &(t, at) in &hit.movement.changes {
            clock[t] = at
        }
        let mut times = (1..=p.ops.len())
            .filter(|&t| p.tiers[t + 511] != 0)
            .map(|t| (clock[t], t, 0))
            .collect::<Vec<_>>();
        for plan in &hit.picks {
            times.extend(plan.copies.iter().copied());
        }
        times.sort_unstable();
        if times.windows(2).any(|p| p[0].0 == p[1].0) {
            return Err("instruction collision".into());
        }
        let mut map = vec![usize::MAX; p.tiers.len()];
        for (i, key) in map.iter_mut().take(N).enumerate() {
            *key = i
        }
        let mut out = Program {
            tiers: p.tiers[..N].to_vec(),
            ops: vec![],
            outputs: vec![],
        };
        for (_, t, dest) in times {
            if dest > 0 {
                let v = map[t];
                if v == usize::MAX {
                    return Err("transfer before birth".into());
                }
                out.ops.push(sutro16::Op {
                    code: Code::Copy,
                    a: v,
                    b: v,
                });
                map[t] = out.tiers.len();
                out.tiers.push(dest);
                continue;
            }
            let mut op = p.ops[t - 1];
            op.a = map[op.a];
            op.b = map[op.b];
            map[t + 511] = out.tiers.len();
            out.tiers.push(p.tiers[t + 511]);
            out.ops.push(op)
        }
        out.outputs = p.outputs.iter().map(|&v| map[v]).collect();
        if out.verify()? as i32 != self.p.score() as i32 + hit.delta {
            return Err("relocation accounting mismatch".into());
        }
        out.addresses()?;
        Ok(out)
    }
}

impl Frame<'_> {
    /// Greedily pack individually feasible edits. All owners are disjoint.
    /// Even when owners differ, their new intervals can conflict, so test
    /// aggregate capacity and private operation times before accepting.
    pub fn pack(
        &self,
        mut hits: Vec<Solution>,
        loss: i32,
        max: usize,
    ) -> Result<(Program, usize), String> {
        let mut room = self.room.clone();
        let mut reserved = vec![false; self.life.len()];
        let mut times = HashSet::new();
        let mut joint = Solution {
            delta: 0,
            movement: Move {
                from: 0,
                target: 0,
                changes: vec![],
            },
            roots: vec![],
            picks: vec![],
        };
        let mut accepted = 0;
        hits.sort_by_key(|h| h.delta);
        for hit in hits {
            if accepted >= max {
                break;
            }
            if joint.delta + hit.delta > loss {
                continue;
            }
            let mut ids = hit
                .roots
                .iter()
                .flat_map(|&r| self.groups[r].members.iter().copied())
                .collect::<Vec<_>>();
            let mut added = vec![];
            for &(v, _) in hit.picks.iter().flat_map(|p| &p.tiers) {
                if v >= self.life.len() {
                    added.push(v - 511)
                } else {
                    ids.push(v)
                }
            }
            if ids.iter().any(|&v| reserved[v]) {
                continue;
            }
            let changes = hit
                .movement
                .changes
                .into_iter()
                .filter(|(t, _)| *t <= self.p.ops.len() || added.contains(t))
                .collect::<Vec<_>>();
            let copies = hit
                .picks
                .iter()
                .flat_map(|p| p.copies.iter().map(|x| x.0))
                .collect::<Vec<_>>();
            if changes.iter().any(|(_, t)| times.contains(t))
                || copies.iter().any(|t| times.contains(t))
            {
                continue;
            }
            ids.sort_unstable();
            ids.dedup();
            let freed = ids
                .iter()
                .map(|&v| {
                    let (a, b, _) = self.life[v];
                    Cell {
                        z: self.p.tiers[v],
                        a: a * SCALE,
                        b: b * SCALE,
                    }
                })
                .collect::<Vec<_>>();
            room.book(&freed, true);
            let mut booked = vec![];
            let ok = hit.picks.iter().flat_map(|p| &p.cells).all(|&c| {
                if room.end(c.z, c.a) < c.b {
                    return false;
                }
                room.change(c, false);
                booked.push(c);
                true
            });
            if !ok {
                room.book(&booked, true);
                room.book(&freed, false);
                continue;
            }
            for v in ids {
                reserved[v] = true
            }
            for &(_, t) in &changes {
                assert!(times.insert(t))
            }
            for t in copies {
                assert!(times.insert(t));
            }
            joint.delta += hit.delta;
            joint.movement.changes.extend(changes);
            joint.roots.extend(hit.roots);
            joint.picks.extend(hit.picks);
            accepted += 1;
        }
        Ok((
            if accepted == 0 {
                self.p.clone()
            } else {
                self.apply(&joint)?
            },
            accepted,
        ))
    }
}
