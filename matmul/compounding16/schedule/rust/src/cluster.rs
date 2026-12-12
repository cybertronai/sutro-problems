//! Exchange several products using the same matrix entry, reroute the other
//! operands, and jointly reschedule all affected reduction trees.
mod joint;
mod relay;
use crate::assemble::{compact, INPUTS};
use crate::gaps::{self, Claim, Counters, Plan, Slots, K};
use crate::ties::Ties;
use serde_json::{json, Value};
use std::rc::Rc;
use std::time::Instant;
use sutro16::{Code, Op, Program};

const EMPTY: usize = usize::MAX;

#[derive(Clone, Debug)]
pub struct Config {
    pub seed: u32,
    pub top: usize,
    pub sample: usize,
    pub span: usize,
    pub arity: usize,
    pub axes: usize,
    pub pair_gap: usize,
    pub inner_parity: usize,
    pub shift_min: usize,
    pub crossing: usize,
    pub chase: usize,
    pub neutral: usize,
    pub maxloss: i32,
    pub orders: usize,
    pub routes: usize,
    pub extra: i32,
    pub seconds: f64,
    pub branches: usize,
    pub guard: usize,
    pub ban: usize,
    pub relay: usize,
    pub motion: usize,
    pub twins: usize,
    pub rectangle: usize,
    pub spend: i32,
    pub min_gap: usize,
    pub visits: usize,
    pub distance: usize,
    pub coupled: usize,
    pub conflict: usize,
    pub loan: usize,
    pub radius: usize,
    pub pref: i32,
    pub live: usize,
    pub add: usize,
    pub joint: usize,
    pub timing: usize,
    pub choices: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 72537,
            top: 26,
            sample: 1200,
            span: 160,
            arity: 2,
            axes: 3,
            pair_gap: 0,
            inner_parity: 0,
            shift_min: 0,
            crossing: 0,
            chase: 0,
            neutral: 0,
            maxloss: 2,
            orders: 2,
            routes: 1,
            extra: 3,
            seconds: 0.,
            branches: 0,
            guard: 0,
            ban: 0,
            relay: 0,
            motion: 0,
            twins: 0,
            rectangle: 0,
            spend: 0,
            min_gap: 0,
            visits: 1,
            distance: 0,
            coupled: 0,
            conflict: 0,
            loan: 0,
            radius: 20,
            pref: 1,
            live: 4,
            add: 4,
            joint: 0,
            timing: 0,
            choices: 5,
        }
    }
}
#[derive(Default)]
pub struct Stats {
    pub considered: usize,
    pub eligible: usize,
    pub routed: usize,
    pub visited: usize,
    pub accepted: usize,
    pub strict: usize,
    pub gain: i32,
    pub spent: i32,
    pub raw_gain: i32,
    pub reduced: i32,
    pub conflicts: usize,
    pub contested: usize,
    pub resource_nodes: usize,
    pub resource_success: usize,
    pub resource_limit: usize,
    pub trees: usize,
    pub raw_states: u64,
    pub raw_wins: usize,
    pub pursued: usize,
    pub recovered: usize,
    pub joint_calls: usize,
    pub joint_states: u64,
    pub joint_moves: u64,
    pub joint_pruned: u64,
    pub joint_success: usize,
    pub promising: usize,
    pub split: usize,
    pub dp: Counters,
    pub events: Vec<Value>,
}
impl Stats {
    pub fn json(&self) -> Value {
        json!({"considered":self.considered,"eligible":self.eligible,"routed":self.routed,
           "visited":self.visited,"accepted":self.accepted,"strict":self.strict,
           "gain":self.gain,"spent":self.spent,"input_gain":self.raw_gain,"arithmetic_gain":self.reduced,
           "joint_calls":self.joint_calls,"joint_states":self.joint_states,
           "joint_moves":self.joint_moves,"joint_pruned":self.joint_pruned,"joint_success":self.joint_success,
           "conflicts":self.conflicts,"contested":self.contested,"resource_nodes":self.resource_nodes,
           "resource_success":self.resource_success,"resource_limit":self.resource_limit,"input_trees":self.trees,"input_states":self.raw_states,"cheaper_inputs":self.raw_wins,"promising":self.promising,"split":self.split,"dp_calls":self.dp.calls,"dp_gaps":self.dp.gaps,
           "pursued": self.pursued, "recovered": self.recovered,
           "dp_states":self.dp.states,"dp_transitions":self.dp.transitions,
           "dp_compressed":self.dp.compressed,"events":self.events})
    }
}
#[derive(Clone, Copy, Debug, Default)]
struct Port {
    time: usize,
    common: usize,
    other: usize,
    dot: usize,
}

#[derive(Clone, Default)]
struct Dot {
    products: Vec<usize>,
    nodes: Vec<usize>,
    cost: i32,
}

#[derive(Clone, Copy, Debug)]
struct Group {
    raw: usize,
    jobs: [usize; 4],
    step: usize,
}

struct Timeline {
    scale: usize,
    p: Program,
    room: Vec<Slots>,
    lives: Vec<(usize, usize, usize)>,
    penultimate: Vec<usize>,
    dots: Vec<Dot>,

    ports: Vec<[Port; 16]>,
    order: Vec<usize>,
    aliases: Vec<Vec<usize>>,
    input: Vec<usize>,
}

fn book(room: &mut [Slots], start: usize, stop: usize, k: usize, amount: i8) {
    for row in &mut room[start..stop] {
        row[k] += amount;
    }
}
fn fits(room: &[Slots], start: usize, stop: usize, k: usize) -> bool {
    start >= stop || room[start..stop].iter().all(|r| r[k] > 0)
}
fn claim(room: &mut [Slots], claims: &[Claim], sign: i8) {
    for x in claims {
        book(room, x.start, x.end, x.tier, x.amount * sign);
    }
}

impl Timeline {
    fn new(p: Program, scale: usize) -> Result<Self, String> {
        let n = p.tiers.len();
        if n > u16::MAX as usize || p.tiers.iter().any(|&v| v == 0 || v >= K) {
            return Err("cluster program exceeds supported dimensions".into());
        }
        let mut lives = p.lives();
        let end = scale * p.ops.len() + 1;
        if end > u16::MAX as usize {
            return Err("cluster clock exceeds 16-bit range".into());
        }
        if scale > 1 {
            for (s, e, _) in &mut lives {
                *s *= scale;
                *e = (*e * scale).min(end);
            }
        }
        let mut delta = vec![[0i8; K]; end + 1];
        for (k, cell) in delta[0].iter_mut().enumerate().skip(1) {
            *cell = (2 * k - 1) as i8;
        }
        for (v, &(a, b, reads)) in lives.iter().enumerate() {
            if reads == 0 {
                return Err("remove dead copies before scheduling".into());
            }
            let k = p.tiers[v];
            delta[a][k] -= 1;
            delta[b][k] += 1;
        }
        delta.pop();
        let mut available = delta[0];
        for row in &mut delta[1..] {
            for (cell, prior) in row.iter_mut().zip(available) {
                *cell += prior;
            }
            available = *row;
        }
        if delta.iter().any(|row| row.iter().any(|&q| q < 0)) {
            return Err("parent exceeds tier capacity".into());
        }
        let mut owner = vec![EMPTY; n];
        let mut dots = vec![Dot::default(); 256];
        for (g, &v) in p.outputs.iter().enumerate() {
            owner[v] = g;
        }
        for (i, &op) in p.ops.iter().enumerate().rev() {
            if op.code == Code::Copy {
                continue;
            }
            let v = INPUTS + i;
            let g = owner[v];
            if g == EMPTY || lives[v].2 != 1 {
                return Err("arithmetic must be single-use".into());
            }
            dots[g].cost += p.tiers[v] as i32;
            dots[g].nodes.push(v);
            if op.code == Code::Add {
                owner[op.a] = g;
                owner[op.b] = g;
            }
        }
        let mut penultimate: Vec<usize> = lives.iter().map(|q| q.0).collect();
        let mut input = vec![EMPTY; n];
        let mut ports = vec![[Port::default(); 16]; INPUTS];
        let mut order = Vec::with_capacity(4096);
        let mut aliases = vec![vec![]; INPUTS];
        for i in 0..INPUTS {
            input[i] = i;
            aliases[i].push(i);
        }
        for (i, &op) in p.ops.iter().enumerate() {
            let v = INPUTS + i;
            if op.code == Code::Add {
                continue;
            }
            let tick = (i + 1) * scale;
            for u in [op.a, op.b] {
                if tick < lives[u].1 {
                    penultimate[u] = tick;
                }
            }
            if op.code == Code::Copy {
                let r = input[op.a];
                if r == EMPTY {
                    return Err("non-input copy".into());
                }
                input[v] = r;
                aliases[r].push(v);
                continue;
            }
            let dot = owner[v];
            dots[dot].products.push(tick);
            order.push(tick);
            for (common, other) in [(op.a, op.b), (op.b, op.a)] {
                let r = input[common];
                let lane = if r < 256 { dot % 16 } else { dot / 16 };
                ports[r][lane] = Port {
                    time: tick,
                    common,
                    other,
                    dot,
                };
            }
        }
        if dots
            .iter()
            .any(|q| q.products.len() != 16 || q.nodes.len() != 31)
            || ports.iter().flatten().any(|q| q.time == 0)
        {
            return Err("not a full classical product".into());
        }
        Ok(Self {
            scale,
            order,
            p,
            room: delta,
            lives,
            penultimate,
            dots,
            ports,
            aliases,
            input,
        })
    }
    fn distance(&self, positions: &[Port], targets: &[usize]) -> usize {
        let mut value = 0;
        for (q, &t) in positions.iter().zip(targets) {
            let before = self.order.partition_point(|&x| x < q.time);
            let after = self.order.partition_point(|&x| x < t)
                - positions.iter().filter(|x| x.time < t).count()
                + targets.iter().filter(|&&x| x < t).count();
            value += before.abs_diff(after);
        }
        value
    }
    fn crosses(&self, positions: &[Port], targets: &[usize], kind: usize) -> bool {
        positions.iter().zip(targets).any(|(q, &b)| {
            let first = q.time.min(b) / self.scale + 1;
            let last = (q.time.max(b) - 1) / self.scale;
            (first..=last).any(|pos| {
                let id = INPUTS + pos - 1;
                let tier = self.p.tiers[id];
                let code = self.p.ops[pos - 1].code;
                match kind {
                    1 => code == Code::Add && tier == 1,
                    2 => code == Code::Add,
                    3 => code == Code::Add && tier <= 2,
                    4 => code == Code::Copy,
                    5 => code == Code::Mul,
                    6 => code == Code::Add && tier == 1 && self.dots[q.dot].nodes.contains(&id),
                    7 => code == Code::Add && tier == 1 && !self.dots[q.dot].nodes.contains(&id),
                    _ => false,
                }
            })
        })
    }
    /// Three corners or a full 2 by 2 block at one inner index. The
    /// order around the block keeps consecutive product operands shared.
    fn corners(&self, g: &Group) -> [Port; 4] {
        let [a, b, d, _] = g.jobs;
        let pivot = self.ports[g.raw][a];
        let peer = self.ports[g.raw][b];
        [
            peer,
            pivot,
            self.ports[self.input[pivot.other]][d],
            self.ports[self.input[peer.other]][d],
        ]
    }
    fn rectangles(&self, cfg: &Config) -> Vec<Group> {
        let mut out = vec![];
        let radius = if cfg.span == 0 {
            usize::MAX
        } else {
            cfg.span * self.scale
        };
        for raw in 0..INPUTS {
            if cfg.axes & (1usize << (raw / 256)) == 0 {
                continue;
            }
            let origin = if raw < 256 { raw / 16 } else { raw % 16 };
            for a in 0..16 {
                let pivot = self.ports[raw][a].time;
                for b in 0..16 {
                    if b == a
                        || (cfg.arity == 4 && b < a)
                        || self.ports[raw][b].time.abs_diff(pivot) > radius
                    {
                        continue;
                    }
                    for d in 0..16 {
                        if d == origin || (cfg.arity == 4 && d < origin) {
                            continue;
                        }
                        let mut g = Group {
                            raw,
                            jobs: [a, b, d, 0],
                            step: 1,
                        };
                        let all = self.corners(&g);
                        let select = &all[..cfg.arity];
                        let low = select.iter().map(|q| q.time).min().unwrap();
                        let high = select.iter().map(|q| q.time).max().unwrap();
                        if high - low > radius || high - low < cfg.min_gap * self.scale {
                            continue;
                        }
                        out.push(g);
                        if cfg.motion == 0 {
                            g.step = cfg.arity - 1;
                            out.push(g);
                        }
                    }
                }
            }
        }
        out
    }
    fn groups(&self, cfg: &Config) -> Vec<Group> {
        if cfg.rectangle > 0 {
            return self.rectangles(cfg);
        }
        let mut out = Vec::new();
        for raw in 0..INPUTS {
            if cfg.axes & (1usize << (raw / 256)) == 0 {
                continue;
            }
            let mut ids: Vec<_> = (0..16).collect();
            ids.sort_by_key(|&i| self.ports[raw][i].time);
            let near = |a: usize, b: usize| {
                cfg.span == 0
                    || self.ports[raw][ids[b]].time - self.ports[raw][ids[a]].time
                        <= cfg.span * self.scale
            };
            for a in 0..15 {
                for b in a + 1..16 {
                    if !near(a, b) {
                        break;
                    }
                    if cfg.arity == 2 {
                        out.push(Group {
                            raw,
                            jobs: [ids[a], ids[b], 0, 0],
                            step: 1,
                        });
                        continue;
                    }
                    for c in b + 1..16 {
                        if !near(a, c) {
                            break;
                        }
                        if cfg.arity == 3 {
                            for step in [1, 2] {
                                out.push(Group {
                                    raw,
                                    jobs: [ids[a], ids[b], ids[c], 0],
                                    step,
                                });
                            }
                            continue;
                        }
                        for d in c + 1..16 {
                            if !near(a, d) {
                                break;
                            }
                            for step in [1, 2, 3] {
                                out.push(Group {
                                    raw,
                                    jobs: [ids[a], ids[b], ids[c], ids[d]],
                                    step,
                                });
                            }
                        }
                    }
                }
            }
        }
        out
    }
    fn dot_room(&self, room: &mut [Slots], g: usize, sign: i8) {
        for &v in &self.dots[g].nodes {
            let (s, e, _) = self.lives[v];
            book(room, s, e, self.p.tiers[v], sign);
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Route {
    new: usize,
    start: usize,
    stop: usize,
    tier: usize,
    gain: i32,
}
struct Problem {
    raw: usize,
    positions: Vec<Port>,
    targets: Vec<usize>,
    products: Vec<Vec<usize>>,
    old: Vec<i32>,
    room: Vec<Slots>,
    routes: Vec<Vec<Route>>,
    guard: Vec<Vec<Claim>>,
}
impl Problem {
    fn new(c: &Timeline, g: &Group, cfg: &Config) -> Option<Self> {
        let m = cfg.arity;
        let positions: Vec<_> = g.jobs[..m].iter().map(|&i| c.ports[g.raw][i]).collect();
        let targets: Vec<_> = (0..m).map(|j| positions[(j + g.step) % m].time).collect();
        if cfg.distance > 0 && c.distance(&positions, &targets) < cfg.distance {
            return None;
        }
        let mut room = c.room.clone();
        let mut products = Vec::with_capacity(m);
        let mut old = Vec::with_capacity(m);
        let mut ends = Vec::with_capacity(m);
        for (&q, &dest) in positions.iter().zip(&targets) {
            c.dot_room(&mut room, q.dot, 1);
            let mut terms = c.dots[q.dot].products.clone();
            *terms.iter_mut().find(|t| **t == q.time).unwrap() = dest;
            terms.sort_unstable();
            products.push(terms);
            old.push(c.dots[q.dot].cost);
            let (_, e, _) = c.lives[q.other];
            let after = if q.time == e {
                c.penultimate[q.other]
            } else {
                e
            };
            book(&mut room, after, e, c.p.tiers[q.other], 1);
            ends.push(after);
        }
        let mut routes = Vec::with_capacity(m);
        let mut floor = 0;
        for (j, &q) in positions.iter().enumerate() {
            let dest = targets[j];
            let r = c.input[q.other];
            let previous = c.p.tiers[q.other] as i32;
            let mut offers = vec![];
            for &u in &c.aliases[r] {
                let (s, e, _) = c.lives[u];
                if s >= dest {
                    continue;
                }
                let tier = c.p.tiers[u];
                let start = if u == q.other { ends[j] } else { e };
                if !fits(&room, start, dest, tier) {
                    continue;
                }
                let refund = if u != q.other && q.other >= INPUTS && c.lives[q.other].2 == 1 {
                    c.p.tiers[c.p.ops[q.other - INPUTS].a] as i32
                } else {
                    0
                };
                offers.push(Route {
                    new: u,
                    start,
                    stop: dest.max(start),
                    tier,
                    gain: previous + refund - tier as i32,
                });
            }
            offers.sort_by_key(|q| (-q.gain, q.stop - q.start));
            if offers.is_empty() {
                return None;
            }
            floor += offers[0].gain;
            routes.push(offers);
        }
        if floor < -cfg.maxloss {
            return None;
        }
        let guard = Self::guards(c, &positions, &targets, cfg);
        Some(Self {
            raw: g.raw,
            positions,
            targets,
            products,
            old,
            room,
            routes,
            guard,
        })
    }
    fn guards(
        c: &Timeline,
        positions: &[Port],
        targets: &[usize],
        cfg: &Config,
    ) -> Vec<Vec<Claim>> {
        let mut guard = vec![vec![]; positions.len()];
        if cfg.guard > 0 {
            // Reserve the original arithmetic of still-unsolved neighbors
            // outside the product exchange. This is a heuristic restriction.
            let lo = (*targets.iter().min().unwrap()).saturating_sub(cfg.guard);
            let hi = (*targets.iter().max().unwrap() + cfg.guard).min(c.room.len());
            for (i, q) in positions.iter().enumerate() {
                for &v in &c.dots[q.dot].nodes {
                    let (a, b, _) = c.lives[v];
                    let tier = c.p.tiers[v];
                    if a < lo {
                        guard[i].push(Claim {
                            start: a,
                            end: b.min(lo),
                            tier,
                            amount: 1,
                        });
                    }
                    if b > hi {
                        guard[i].push(Claim {
                            start: a.max(hi),
                            end: b,
                            tier,
                            amount: 1,
                        });
                    }
                }
            }
        }
        guard
    }
    fn transfers(&self, cfg: &Config) -> Vec<Vec<Route>> {
        let mut plans = vec![Vec::<Route>::new()];
        for offers in &self.routes {
            let mut next = vec![];
            for selected in plans {
                for &q in offers {
                    if selected
                        .iter()
                        .any(|z| z.tier == q.tier && z.stop > q.start && q.stop > z.start)
                    {
                        let mut valid = true;
                        for t in q.start..q.stop {
                            let count = selected
                                .iter()
                                .filter(|z| z.tier == q.tier && z.start <= t && t < z.stop)
                                .count();
                            if count >= self.room[t][q.tier] as usize {
                                valid = false;
                                break;
                            }
                        }
                        if !valid {
                            continue;
                        }
                    }
                    let mut alt = selected.clone();
                    alt.push(q);
                    next.push(alt);
                }
            }
            next.sort_by_key(|plan| {
                (
                    -plan.iter().map(|q| q.gain).sum::<i32>(),
                    plan.iter().map(|q| q.stop - q.start).sum::<usize>(),
                )
            });
            next.truncate(cfg.routes.max(1) * 4);
            plans = next;
        }
        plans.retain(|p| p.iter().map(|q| q.gain).sum::<i32>() >= -cfg.maxloss);
        plans.truncate(cfg.routes);
        plans
    }
    fn solve(
        &self,
        c: &Timeline,
        room: &[Slots],
        budget: i32,
        cfg: &Config,
        rng: &mut Ties,
        stats: &mut Stats,
    ) -> Option<Vec<Plan>> {
        let planned = if cfg.orders > 0 {
            self.sequential(room, budget, cfg, rng, stats)
        } else {
            None
        };
        planned
            .or_else(|| {
                if cfg.joint > 0 {
                    joint::solve(c, self, room, budget, cfg, rng, stats)
                } else {
                    None
                }
            })
            .or_else(|| self.split(room, budget, cfg, stats))
    }
    /// A cheaper input plan is rare. Try to preserve its savings by changing
    /// the event timing before trying independent gap DPs and conflict splits.
    fn chase(
        &self,
        c: &Timeline,
        budget: i32,
        cfg: &Config,
        stats: &mut Stats,
    ) -> Option<Vec<Plan>> {
        let mut rng = Ties::new(cfg.seed ^ stats.considered as u32);
        let mut trial = cfg.clone();
        trial.joint = cfg.joint.max(58);
        trial.choices = cfg.choices.max(5);
        for timing in [10, 8, 1, 0, 9] {
            trial.timing = timing;
            if let Some(q) = joint::solve(c, self, &self.room, budget, &trial, &mut rng, stats) {
                return Some(q);
            }
        }
        if cfg.chase >= 2 {
            trial.orders = 2;
            if let Some(q) = self.sequential(&self.room, budget, &trial, &mut rng, stats) {
                return Some(q);
            }
        }
        if cfg.chase >= 3 {
            trial.branches = 10;
            return self.split(&self.room, budget, &trial, stats);
        }
        None
    }
    fn sequential(
        &self,
        room: &[Slots],
        budget: i32,
        cfg: &Config,
        rng: &mut Ties,
        stats: &mut Stats,
    ) -> Option<Vec<Plan>> {
        let n = self.positions.len();
        let mut order: Vec<_> = (0..n).collect();
        rng.shuffle(&mut order);
        for pass in 0..cfg.orders {
            if pass > 0 {
                if pass == 1 {
                    order.reverse();
                } else {
                    rng.shuffle(&mut order);
                }
            }
            let mut plans = vec![None; n];
            let mut available = room.to_vec();
            let mut remaining = budget;
            for (j, &i) in order.iter().enumerate() {
                let later = n - j - 1;
                let bound = if later == 0 {
                    remaining
                } else {
                    (remaining - 31 * later as i32).min(self.old[i] + cfg.extra)
                };
                let mut restricted;
                let slots = if cfg.guard == 0 || later == 0 {
                    &available
                } else {
                    restricted = available.clone();
                    for &other in &order[j + 1..] {
                        for x in &self.guard[other] {
                            for row in &mut restricted[x.start..x.end] {
                                row[x.tier] = (row[x.tier] - x.amount).max(0);
                            }
                        }
                    }
                    &restricted
                };
                let Some(q) = gaps::solve(slots, &self.products[i], cfg.top, bound, &mut stats.dp)
                else {
                    break;
                };
                if later > 0 {
                    claim(&mut available, &q.claims(room.len()), -1);
                }
                remaining -= q.cost;
                plans[i] = Some(q);
            }
            if plans.iter().all(Option::is_some) {
                return Some(plans.into_iter().map(Option::unwrap).collect());
            }
        }
        None
    }
    /// Replan both sides of each conflict. At least one competing output
    /// must reduce the contested occupancy at this cut. Additional banned
    /// cuts are an optional heuristic when many equivalent timings exist.
    fn split(
        &self,
        room: &[Slots],
        budget: i32,
        cfg: &Config,
        stats: &mut Stats,
    ) -> Option<Vec<Plan>> {
        if cfg.branches == 0 {
            return None;
        }
        #[derive(Clone)]
        struct State {
            plans: Vec<Rc<Plan>>,
            cells: Vec<Rc<Vec<Claim>>>,
            bans: Vec<(usize, usize, usize, i8)>,
            total: i32,
        }
        let n = self.positions.len();
        let mut root = State {
            plans: vec![],
            cells: vec![],
            bans: vec![],
            total: 0,
        };
        for i in 0..n {
            let limit = budget - root.total - (n - i - 1) as i32 * 31;
            let plan = gaps::solve(room, &self.products[i], cfg.top, limit, &mut stats.dp)?;
            root.total += plan.cost;
            root.cells.push(Rc::new(plan.claims(room.len())));
            root.plans.push(Rc::new(plan));
        }
        stats.promising += 1;
        let mut queue = vec![root];
        for _ in 0..cfg.branches {
            let best = (0..queue.len()).min_by_key(|&j| (queue[j].total, queue[j].bans.len()))?;
            let state = queue.swap_remove(best);
            let mut free = room.to_vec();
            let mut conflict = None;
            'scan: for claims in &state.cells {
                for x in claims.iter() {
                    for (t, row) in free.iter_mut().enumerate().take(x.end).skip(x.start) {
                        let f = &mut row[x.tier];
                        *f -= x.amount;
                        if *f < 0 {
                            conflict = Some((t, x.tier));
                            break 'scan;
                        }
                    }
                }
            }
            let Some((t, k)) = conflict else {
                stats.split += 1;
                return Some(state.plans.into_iter().map(|q| (*q).clone()).collect());
            };
            stats.conflicts += 1;
            for i in 0..n {
                let Some(x) = state.cells[i]
                    .iter()
                    .find(|x| x.tier == k && x.start <= t && t < x.end)
                else {
                    continue;
                };
                let mut child = state.clone();
                child.bans.push((i, t, k, x.amount - 1));
                let mut restricted = room.to_vec();
                for &(who, cut, tier, limit) in &child.bans {
                    if who != i {
                        continue;
                    }
                    for row in &mut restricted
                        [cut.saturating_sub(cfg.ban)..(cut + cfg.ban + 1).min(room.len())]
                    {
                        row[tier] = row[tier].min(limit);
                    }
                }
                let base = state.total - state.plans[i].cost;
                let Some(q) = gaps::solve(
                    &restricted,
                    &self.products[i],
                    cfg.top,
                    budget - base,
                    &mut stats.dp,
                ) else {
                    continue;
                };
                child.total = base + q.cost;
                child.cells[i] = Rc::new(q.claims(room.len()));
                child.plans[i] = Rc::new(q);
                queue.push(child);
            }
        }
        None
    }
    fn render(&self, c: &Timeline, plans: &[Plan], route: &[Route]) -> Result<Program, String> {
        let mut wiring = Wiring::new(c);
        for (j, &slot) in self.targets.iter().enumerate() {
            let common = self
                .positions
                .iter()
                .find(|q| q.time == slot)
                .unwrap()
                .common;
            let other = route[j].new;
            let (a, b) = if self.raw < 256 {
                (common, other)
            } else {
                (other, common)
            };
            wiring.original[slot - 1] = Op {
                code: Code::Mul,
                a,
                b,
            };
        }
        self.render_with(c, plans, wiring)
    }
    fn render_with(&self, c: &Timeline, plans: &[Plan], wiring: Wiring) -> Result<Program, String> {
        let Wiring {
            mut tiers,
            mut added,
            original,
            mut omit,
            inserted,
        } = wiring;
        let mut outputs = c.p.outputs.clone();
        for pos in &self.positions {
            for &id in &c.dots[pos.dot].nodes {
                omit[id - INPUTS] = true;
            }
        }
        for (j, pos) in self.positions.iter().enumerate() {
            let dot = pos.dot;
            let mut live = Vec::with_capacity(6);
            for e in &plans[j].events {
                let id = if e.left == 0 {
                    if e.at % c.scale == 0 {
                        let id = INPUTS - 1 + e.at / c.scale;
                        tiers[id] = e.tier as usize;
                        if original[id - INPUTS].code != Code::Mul {
                            return Err("missing product after a group move".into());
                        }
                        omit[id - INPUTS] = false;
                        id
                    } else {
                        let &(_, op) = inserted
                            .iter()
                            .find(|q| q.0 == e.at)
                            .ok_or("missing inserted product")?;
                        let id = tiers.len();
                        tiers.push(e.tier as usize);
                        added.push((e.at, id, op));
                        id
                    }
                } else {
                    let mut take = |z: u8| -> Result<usize, String> {
                        let index = live
                            .iter()
                            .position(|&(k, _)| k == z)
                            .ok_or("lost arithmetic operand")?;
                        Ok(live.swap_remove(index).1)
                    };
                    let op = Op {
                        code: Code::Add,
                        a: take(e.left)?,
                        b: take(e.right)?,
                    };
                    let id = tiers.len();
                    added.push((e.at, id, op));
                    tiers.push(e.tier as usize);
                    id
                };
                live.push((e.tier, id));
            }
            if live.len() != 1 {
                return Err("incomplete reduction".into());
            }
            outputs[dot] = live[0].1;
        }
        // Each cut follows a product. Captures at that cut then occupy
        // their slots for the additions inserted immediately afterwards.
        added.sort_by_key(|&(t, _, op)| (t, op.code != Code::Mul));
        let mut cursor = added.into_iter().peekable();
        let mut stream = Vec::with_capacity(original.len());
        for (i, op) in original.into_iter().enumerate() {
            let id = INPUTS + i;
            while cursor.peek().is_some_and(|q| q.0 < (i + 1) * c.scale) {
                let (_, v, op) = cursor.next().unwrap();
                stream.push((v, op));
            }
            if !omit[i] {
                stream.push((id, op));
            }
        }
        for (t, v, op) in cursor {
            if t >= c.room.len() {
                return Err("late addition".into());
            }
            stream.push((v, op));
        }
        compact(stream, &tiers, &outputs)
    }
}

struct Wiring {
    original: Vec<Op>,
    tiers: Vec<usize>,
    added: Vec<(usize, usize, Op)>,
    omit: Vec<bool>,
    inserted: Vec<(usize, Op)>,
}
impl Wiring {
    fn place(&mut self, c: &Timeline, time: usize, op: Op) {
        if time.is_multiple_of(c.scale) {
            self.original[time / c.scale - 1] = op;
        } else {
            self.inserted.push((time, op));
        }
    }
    fn at(&mut self, c: &Timeline, time: usize) -> Result<&mut Op, String> {
        if time.is_multiple_of(c.scale) {
            return Ok(&mut self.original[time / c.scale - 1]);
        }
        self.inserted
            .iter_mut()
            .find(|p| p.0 == time)
            .map(|p| &mut p.1)
            .ok_or_else(|| "lost a moved demand".into())
    }
    fn new(c: &Timeline) -> Self {
        Self {
            inserted: vec![],
            original: c.p.ops.clone(),
            tiers: c.p.tiers.clone(),
            added: vec![],
            omit: vec![false; c.p.ops.len()],
        }
    }
}
struct Solved {
    out: Program,
    raw: i32,
    reduction: i32,
    times: Vec<usize>,
    dots: Vec<usize>,
    partner: Option<usize>,
}
fn direct(
    c: &Timeline,
    g: &Group,
    cfg: &Config,
    rng: &mut Ties,
    stats: &mut Stats,
    allowance: i32,
) -> Result<Option<Solved>, String> {
    let Some(p) = Problem::new(c, g, cfg) else {
        return Ok(None);
    };
    stats.eligible += 1;
    for route in p.transfers(cfg) {
        stats.routed += 1;
        let mut room = p.room.clone();
        for q in &route {
            book(&mut room, q.start, q.stop, q.tier, -1);
        }
        let raw = route.iter().map(|q| q.gain).sum::<i32>();
        let old = p.old.iter().sum::<i32>();
        let budget = old + raw + allowance;
        let Some(plans) = p.solve(c, &room, budget, cfg, rng, stats) else {
            continue;
        };
        let out = p.render(c, &plans, &route)?;
        let reduction = old - plans.iter().map(|q| q.cost).sum::<i32>();
        return Ok(Some(Solved {
            out,
            raw,
            reduction,
            partner: None,
            times: p.targets,
            dots: p.positions.iter().map(|q| q.dot).collect(),
        }));
    }
    Ok(None)
}
fn input_bills(p: &Program) -> [usize; INPUTS] {
    let mut owner = (0..p.tiers.len()).collect::<Vec<_>>();
    let mut bill = [0; INPUTS];
    for (i, op) in p.ops.iter().enumerate() {
        match op.code {
            Code::Copy => {
                owner[i + INPUTS] = owner[op.a];
                bill[owner[op.a]] += p.tiers[op.a];
            }
            Code::Mul => {
                bill[owner[op.a]] += p.tiers[op.a];
                bill[owner[op.b]] += p.tiers[op.b];
            }
            Code::Add => (),
        }
    }
    bill
}

pub fn sweep(p: Program, cfg: &Config) -> Result<(Program, Stats), String> {
    let clock = Instant::now();
    if !(0..=100).contains(&cfg.spend) {
        return Err("invalid spending allowance".into());
    }
    if !(1..K).contains(&cfg.top) || !(2..=4).contains(&cfg.arity) || cfg.routes == 0 {
        return Err("invalid cluster dimensions".into());
    }
    if cfg.rectangle > 0 && (cfg.arity < 3 || cfg.relay != 2 || cfg.twins != 0 || cfg.rectangle > 2)
    {
        return Err("rectangle search requires 3 or 4 products and --relay 2".into());
    }
    if cfg.twins > 0 && (cfg.twins > 17 || cfg.relay == 0 || cfg.motion != 0) {
        return Err(
            "paired inner indices require --twins 1..17, --relay 1 or 2 and --motion 0".into(),
        );
    }
    if cfg.coupled > 0 && (cfg.joint == 0 || cfg.relay == 0 || cfg.conflict > 3) {
        return Err("coupled search requires a joint beam, relay and conflict mode 0..3".into());
    }
    if cfg.motion > 20 || (cfg.motion > 0 && cfg.relay == 0) || cfg.visits == 0 || cfg.radius > 1000
    {
        return Err("unsupported motion, radius or visits".into());
    }
    if cfg.pair_gap >= 16
        || cfg.inner_parity > 2
        || (cfg.pair_gap > 0 || cfg.motion >= 18) && cfg.arity != 2
        || cfg.motion >= 18 && !(1..=64).contains(&cfg.radius)
    {
        return Err("use --pair-gap 0..15 and --inner-parity 0..2. Pair scans require arity 2 and width 1..64".into());
    }
    if cfg.shift_min > 0 && (cfg.motion < 18 || cfg.shift_min >= cfg.radius) {
        return Err("--shift-min requires a pair scan with a larger width".into());
    }
    if cfg.crossing > 7 || cfg.crossing > 0 && cfg.motion < 5 {
        return Err("--crossing 1..7 requires motion 5 or higher".into());
    }
    if cfg.chase > 3 || cfg.chase > 0 && (cfg.relay == 0 || cfg.coupled > 0) {
        return Err("--chase 1..3 requires serial input planning with --relay 1 or 2".into());
    }
    let scale = if cfg.motion >= 5 { 2 } else { 1 };
    let mut c = Timeline::new(p, scale)?;
    let mut stats = Stats::default();
    let mut rng = Ties::new(cfg.seed);
    let mut menu = c.groups(cfg);
    if cfg.min_gap > 0 && cfg.rectangle == 0 {
        menu.retain(|g| {
            c.ports[g.raw][g.jobs[cfg.arity - 1]].time - c.ports[g.raw][g.jobs[0]].time
                >= cfg.min_gap * scale
        });
    }
    if cfg.pair_gap != 0 {
        menu.retain(|g| g.jobs[0].abs_diff(g.jobs[1]) == cfg.pair_gap);
    }
    if cfg.inner_parity != 0 {
        menu.retain(|g| {
            let k = if g.raw < 256 {
                g.raw % 16
            } else {
                (g.raw - 256) / 16
            };
            (k % 2 == 0) == (cfg.inner_parity == 2)
        });
    }
    // Enumerate the chosen product, distance and direction as indices into
    // the small group menu. This avoids copying every pair up to 256 times.
    let variants = match cfg.motion {
        18 | 19 => 2 * (cfg.radius - cfg.shift_min),
        20 => 4 * (cfg.radius - cfg.shift_min),
        _ => 1,
    };
    let mut ids = (0..menu.len() * variants).collect::<Vec<_>>();
    rng.shuffle(&mut ids);
    if cfg.sample > 0 {
        ids.truncate(cfg.sample);
    }
    let mut taken = [0usize; 256];
    let mut ties = 0;
    let mut engine = if cfg.relay == 0 {
        None
    } else {
        Some(relay::Store::new(&c, cfg)?)
    };
    for id in ids {
        let mut g = menu[id / variants];
        if variants > 1 {
            g.step = id % variants;
        }
        if cfg.seconds > 0. && clock.elapsed().as_secs_f64() >= cfg.seconds {
            break;
        }
        stats.considered += 1;
        let saturated = if cfg.rectangle > 0 {
            c.corners(&g)[..cfg.arity]
                .iter()
                .any(|q| taken[q.dot] >= cfg.visits)
        } else {
            g.jobs[..cfg.arity]
                .iter()
                .any(|&i| taken[c.ports[g.raw][i].dot] >= cfg.visits)
        };
        if saturated {
            continue;
        }
        let allowance = if stats.spent < cfg.spend {
            cfg.spend - stats.spent
        } else if ties < cfg.neutral {
            0
        } else {
            -1
        };
        let chosen = if let Some(store) = &mut engine {
            store.attempt(&c, &g, cfg, &mut rng, &mut stats, allowance)?
        } else {
            direct(&c, &g, cfg, &mut rng, &mut stats, allowance)?
        };
        let Some(Solved {
            out,
            raw,
            reduction,
            times,
            dots,
            partner,
        }) = chosen
        else {
            continue;
        };
        stats.visited += 1;
        let gain = c.p.score() as i32 - out.verify()? as i32;
        if gain < raw + reduction || gain < -allowance {
            return Err(format!("gain mismatch {gain} vs {}", raw + reduction));
        }
        if gain == 0 && ties >= cfg.neutral {
            continue;
        }
        for &dot in &dots {
            taken[dot] += 1;
        }
        let roots = if cfg.rectangle > 0 {
            c.corners(&g)[..cfg.arity]
                .iter()
                .map(|q| c.input[q.common])
                .collect::<Vec<_>>()
        } else {
            vec![]
        };
        stats.events.push(json!({"roots":roots,"shared":g.raw,"partner":partner,"scale":scale,"dots":dots,"times":times,"gain":gain,
                                "input_gain":gain-reduction,"arithmetic_gain":reduction}));
        if gain > 0 && cfg.rectangle == 0 && cfg.twins == 0 {
            let previous = g.jobs[..cfg.arity]
                .iter()
                .map(|&j| c.ports[g.raw][j].time)
                .collect::<Vec<_>>();
            let event = stats.events.last_mut().unwrap();
            event["previous"] = json!(previous);
            event["proposal"] = json!(stats.considered);
            let old = input_bills(&c.p);
            let new = input_bills(&out);
            event["changed_inputs"] = json!((0..INPUTS)
                .filter(|&j| old[j] != new[j])
                .map(|j| (j, old[j], new[j]))
                .collect::<Vec<_>>());
            let mut crossed = Vec::new();
            let tags = c.p.tags()?;
            for (&a, &b) in previous.iter().zip(&times) {
                let first = a.min(b) / scale + 1;
                let last = (a.max(b) - 1) / scale;
                for pos in first..=last {
                    let op = c.p.ops[pos - 1];
                    let id = INPUTS + pos - 1;
                    let dot = (op.code != Code::Copy).then_some(tags[id] >> 16);
                    crossed.push((pos, format!("{:?}", op.code), c.p.tiers[id], dot));
                }
            }
            event["crossed"] = json!(crossed);
        }
        stats.accepted += 1;
        if gain > 0 {
            stats.strict += 1;
        } else if gain < 0 {
            stats.spent -= gain;
        } else {
            ties += 1;
        }
        stats.gain += gain;
        stats.raw_gain += gain - reduction;
        stats.reduced += reduction;
        if cfg.spend > 0 && stats.spent >= cfg.spend && ties >= cfg.neutral {
            return Ok((out, stats));
        }
        c = Timeline::new(out, scale)?;
        if engine.is_some() {
            engine = Some(relay::Store::new(&c, cfg)?);
        }
    }
    Ok((c.p, stats))
}

/// Inspect the cap on simultaneous terms without moving any products.
pub fn profile(p: Program, top: usize) -> Result<Value, String> {
    let c = Timeline::new(p, 1)?;
    let mut counts = [0usize; 17];
    let mut success = [0usize; 17];
    let mut cheaper = Vec::new();
    let mut losses = Vec::new();
    let mut stats = Counters::default();
    let mut room = c.room.clone();
    for g in 0..256 {
        let d = &c.dots[g];
        let mut active = 0usize;
        let mut peak = 0usize;
        for &v in d.nodes.iter().rev() {
            if c.p.ops[v - INPUTS].code == Code::Mul {
                active += 1;
            } else {
                active -= 1;
            }
            peak = peak.max(active);
        }
        counts[peak] += 1;
        c.dot_room(&mut room, g, 1);
        let q = gaps::solve(&room, &d.products, top, d.cost + 100, &mut stats);
        if let Some(q) = q {
            if q.cost <= d.cost {
                success[peak] += 1;
            } else if peak <= 3 {
                return Err(format!("lost a feasible parent assignment for output {g}"));
            } else {
                losses.push((g, peak, d.cost, q.cost));
            }
            if q.cost < d.cost {
                cheaper.push((g, d.cost, q.cost));
            }
        } else if peak <= 3 && d.nodes.iter().all(|&v| c.p.tiers[v] <= top) {
            return Err(format!("missed original output {g}"));
        } else {
            losses.push((g, peak, d.cost, gaps::INF));
        }
        c.dot_room(&mut room, g, -1);
    }
    Ok(
        json!({"score":c.p.score(),"peak_histogram":counts,"at_least_as_good":success,
              "improvements":cheaper,"misses":losses,"transitions":stats.transitions}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Program {
        Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap()
    }
    fn basic() -> Config {
        Config {
            seed: 573169,
            sample: 380,
            span: 60,
            orders: 0,
            joint: 22,
            choices: 4,
            timing: 1,
            maxloss: 0,
            neutral: 12,
            radius: 3,
            visits: 2,
            ..Config::default()
        }
    }
    fn check(cfg: &Config) -> Stats {
        let p = seed();
        let before = p.verify().unwrap();
        let (q, stats) = sweep(p, cfg).unwrap();
        assert_eq!(q.verify().unwrap() as i32 + stats.gain, before as i32);
        assert!(stats.spent <= cfg.spend);
        assert_eq!(Program::parse(&q.emit().unwrap()).unwrap(), q);
        assert_eq!(stats.accepted, stats.events.len());
        stats
    }
    #[test]
    fn product_order_and_scaled_clock() {
        let c = Timeline::new(seed(), 2).unwrap();
        assert_eq!(c.order.len(), 4096);
        for x in c.ports.iter().flatten() {
            assert_eq!(x.time % 2, 0);
        }
        let q = [c.ports[0][0], c.ports[0][1]];
        assert_eq!(c.distance(&q, &[q[0].time + 1, q[1].time + 1]), 0);
        assert!(c.distance(&q, &[q[1].time, q[0].time]) >= 2);
        let mut room = c.room.clone();
        c.dot_room(&mut room, 204, 1);
        c.dot_room(&mut room, 204, -1);
        assert_eq!(room, c.room);
        let data = profile(seed(), 30).unwrap();
        assert_eq!(data["score"], 62036);
    }
    #[test]
    fn direct_and_retimed_pairs() {
        let direct = check(&basic());
        assert_eq!(direct.considered, 380);
        let moved = check(&Config {
            relay: 2,
            motion: 7,
            loan: 1,
            ..basic()
        });
        assert!(moved.accepted > 0);
        assert!(moved.trees > 0);
        assert_eq!(moved.joint_success, moved.accepted);
    }
    #[test]
    fn retry_after_cheaper_inputs() {
        let stats = check(&Config {
            relay: 2,
            motion: 7,
            loan: 2,
            chase: 3,
            sample: 100,
            ..basic()
        });
        assert!(stats.pursued > 0);
        assert!(stats.pursued <= stats.raw_wins);
        assert!(stats.recovered <= stats.pursued.min(stats.strict));
    }
    #[test]
    fn identify_crossed_addition() {
        let c = Timeline::new(seed(), 2).unwrap();
        let i =
            c.p.ops
                .iter()
                .enumerate()
                .position(|(i, op)| i > 0 && c.p.tiers[INPUTS + i] == 1 && op.code == Code::Add)
                .unwrap();
        let dot = (c.p.tags().unwrap()[INPUTS + i] >> 16) as usize;
        let mut pivot = Port {
            time: 2 * i,
            dot,
            ..Port::default()
        };
        let target = [pivot.time + 3];
        assert!(c.crosses(&[pivot], &target, 1));
        assert!(c.crosses(&[pivot], &target, 6));
        assert!(!c.crosses(&[pivot], &target, 7));
        assert!(!c.crosses(&[pivot], &[pivot.time + 1], 1));
        pivot.dot ^= 1;
        assert!(c.crosses(&[pivot], &target, 7));
    }
    #[test]
    fn scan_both_directions() {
        let c = Timeline::new(seed(), 2).unwrap();
        let mut rng = Ties::new(221);
        let mut cfg = Config {
            relay: 2,
            motion: 20,
            radius: 3,
            shift_min: 1,
            axes: 2,
            pair_gap: 2,
            inner_parity: 2,
            loan: 1,
            ..basic()
        };
        let mut g = Group {
            raw: 301,
            jobs: [11, 13, 0, 0],
            step: 0,
        };
        let ports = [c.ports[g.raw][11], c.ports[g.raw][13]];
        let mut seen = std::collections::BTreeSet::new();
        for step in 0..8 {
            g.step = step;
            let t = relay::targets(&c, &g, &ports, &cfg, &mut rng).unwrap();
            let j = step % 2;
            assert_eq!(t[1 - j], ports[1 - j].time);
            assert!([3, 5].contains(&t[j].abs_diff(ports[j].time)));
            assert!(seen.insert(t));
        }
        let stats = check(&cfg);
        assert!(stats.accepted > 0);
        for event in &stats.events {
            let raw = event["shared"].as_u64().unwrap();
            let dots = event["dots"].as_array().unwrap();
            assert!(raw >= 256 && (raw / 16) % 2 == 0);
            assert_eq!(
                dots[0]
                    .as_u64()
                    .unwrap()
                    .abs_diff(dots[1].as_u64().unwrap()),
                32
            );
        }
        cfg.shift_min = 3;
        assert!(sweep(seed(), &cfg).is_err());
    }
    #[test]
    fn grouped_retiming() {
        let mut accepted = 0;
        for motion in [1, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17] {
            let stats = check(&Config {
                relay: 2,
                motion,
                loan: 1,
                neutral: 2,
                sample: 60,
                spend: 2,
                maxloss: 3,
                ..basic()
            });
            accepted += stats.accepted;
        }
        assert!(accepted >= 5);
    }
    #[test]
    fn simultaneous_inner_indices() {
        let paired = check(&Config {
            relay: 1,
            twins: 1,
            spend: 6,
            maxloss: 6,
            extra: 6,
            neutral: 1,
            sample: 500,
            ..basic()
        });
        assert!(paired.accepted > 0);
        assert!(paired
            .events
            .iter()
            .all(|e| e["times"].as_array().unwrap().len() == 4 && e["partner"].is_u64()));
        let invalid = Config {
            twins: 1,
            ..basic()
        };
        assert!(sweep(seed(), &invalid).is_err());
    }
    #[test]
    fn three_and_four_corner_groups() {
        for arity in [3, 4] {
            let cfg = Config {
                relay: 2,
                motion: 7,
                loan: 1,
                rectangle: 1,
                arity,
                span: 36,
                sample: 120,
                neutral: 4,
                timing: 10,
                ..basic()
            };
            let c = Timeline::new(seed(), 2).unwrap();
            let groups = c.groups(&cfg);
            assert!(!groups.is_empty());
            for g in groups.iter().step_by(101) {
                let all = c.corners(g);
                let mut ids = all.map(|p| p.dot);
                ids.sort_unstable();
                assert!(ids.windows(2).all(|x| x[0] != x[1]));
                assert_eq!(ids[0] / 16, ids[1] / 16);
                assert_eq!(ids[2] / 16, ids[3] / 16);
                assert_eq!(ids[0] % 16, ids[2] % 16);
                assert_eq!(ids[1] % 16, ids[3] % 16);
                assert!(all
                    .iter()
                    .all(|p| c.input[p.common].min(c.input[p.other]) % 16
                        == c.input[all[0].common].min(c.input[all[0].other]) % 16));
            }
            let stats = check(&cfg);
            assert!(stats.accepted > 0);
            assert!(stats
                .events
                .iter()
                .all(|q| q["roots"].as_array().unwrap().len() == arity));
        }
    }

    #[test]
    fn shared_capacity_conflicts() {
        let mut nodes = 0;
        for (loan, conflict) in [(0, 2), (1, 3), (3, 0)] {
            let q = check(&Config {
                relay: 2,
                motion: 6,
                loan,
                conflict,
                coupled: 5,
                sample: 50,
                ..basic()
            });
            nodes += q.resource_nodes;
            assert_eq!(q.resource_success, q.accepted);
        }
        assert!(nodes > 0);
    }
}
