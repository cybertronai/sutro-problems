use crate::disjoint::BARRIER;
use crate::reserve::{Credit, JOINT_BOUND, MODES, OCCUPIED};
use crate::{input::Route, Fragment, Patch, Slots, State, NIL};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
mod pricing;
mod sums;
mod ties;
pub use ties::VARIED;

#[derive(Clone, Copy, Debug, Hash)]
pub struct Config {
    pub width: usize,
    pub span: usize,
    pub choices: usize,
    pub jitter: i32,
    pub seed: u64,
    pub extra: i32,
    pub guide: i32,
    pub pressure: i32,
    pub mode: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            width: 512,
            span: 12,
            choices: 3,
            jitter: 15,
            seed: 1,
            extra: -1,
            guide: 90,
            pressure: 15,
            mode: 0,
        }
    }
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub expanded: usize,
    pub generated: usize,
    pub retained: usize,
    pub limited: usize,
    pub completed: usize,
    pub peak: usize,
}
impl Stats {
    pub fn add(&mut self, other: Self) {
        self.expanded += other.expanded;
        self.generated += other.generated;
        self.retained += other.retained;
        self.limited += other.limited;
        self.completed += other.completed;
        self.peak = self.peak.max(other.peak);
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Move {
    pub job: usize,
    pub x: Route,
    pub y: Route,
    pub reverse: bool,
    pub merge: usize,
    pub prod: u8,
    pub dst: u8,
    pub hold: bool,
}
#[derive(Clone, Copy)]
struct Step {
    parent: usize,
    action: Move,
}
#[derive(Clone, Copy)]
struct Node {
    key: State,
    free: Slots,
    cost: i32,
    guide: i32,
    rank: i32,
    quote: i32,
    tick: usize,
    tie: i32,
    step: Step,
}
impl Node {
    #[inline]
    fn improves(&self, incumbent: &Self) -> bool {
        let a = self.cost * 100 + self.quote;
        let b = incumbent.cost * 100 + incumbent.quote;
        a < b || a == b && self.tie > incumbent.tie
    }
}
#[derive(Default)]
struct Identity(u64);
impl Hasher for Identity {
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
#[inline]
fn avalanche(x: u64) -> u64 {
    let y = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    (y ^ (y >> 27)).wrapping_mul(0x94d049bb133111eb)
}
impl State {
    #[inline]
    fn signature(&self) -> u64 {
        let mut x = self.todo as u64 | (self.pool as u64) << 32;
        let mut y = 0u64;
        for b in self.mobile.chunks_exact(8) {
            x = x.rotate_left(21)
                ^ u64::from_ne_bytes(b.try_into().unwrap()).wrapping_mul(0x9e3779b97f4a7c15);
        }
        for b in self.parts.chunks_exact(8) {
            y = y.rotate_left(29)
                ^ u64::from_ne_bytes(b.try_into().unwrap()).wrapping_mul(0x9e3779b97f4a7c15);
        }
        avalanche(x ^ y.rotate_left(11))
    }
}
struct Frontier {
    gap_plans: crate::disjoint::Assignments,
    nodes: Vec<Node>,
    ids: HashMap<u64, usize, BuildHasherDefault<Identity>>,
    limit: i32,
    cfg: Config,
    cap: i32,
    stats: Stats,
    cuts: usize,
    products: usize,
    exact: Option<i32>,
    pricing: Option<Box<pricing::Guide>>,
}
impl Frontier {
    fn new(cfg: Config, cap: i32, products: usize) -> Self {
        Self {
            gap_plans: Default::default(),
            nodes: Vec::with_capacity(cfg.width * 3),
            ids: HashMap::with_capacity_and_hasher(cfg.width * 3, Default::default()),
            limit: i32::MAX,
            cfg,
            cap,
            stats: Stats::default(),
            cuts: 0,
            products,
            exact: None,
            pricing: None,
        }
    }
    fn index(&self, node: &Node) -> (u64, Option<usize>) {
        let mut h = node.key.signature();
        if self.exact.is_some() {
            h ^= avalanche(node.cost as u64);
        }
        if self.pricing.is_some() {
            h ^= avalanche(node.tick as u64);
        }
        while let Some(&j) = self.ids.get(&h) {
            if node.key == self.nodes[j].key
                && (self.exact.is_none() || node.cost == self.nodes[j].cost)
                && node.tick == self.nodes[j].tick
            {
                return (h, Some(j));
            }
            h = h.wrapping_add(1)
        }
        (h, None)
    }
    fn trim(&mut self) {
        if self.nodes.len() <= self.cfg.width {
            return;
        }
        self.cuts += 1;
        let width = self.cfg.width;
        let (_, pivot, _) = self.nodes.select_nth_unstable_by_key(width, |v| v.rank);
        self.limit = pivot.rank;
        self.nodes.truncate(width);
        self.ids.clear();
        for i in 0..width {
            let (h, id) = self.index(&self.nodes[i]);
            debug_assert!(id.is_none());
            self.ids.insert(h, i);
        }
    }
    #[inline(always)]
    fn add(&mut self, mut node: Node) {
        self.stats.generated += 1;
        if node.cost > self.cap {
            return;
        }
        if self.pricing.as_ref().is_some_and(|p| !p.quote(&mut node)) {
            return;
        }
        if self.cfg.mode & VARIED != 0 {
            node.tie += ties::value(&node, self.products, self.cfg.seed);
        }
        if node.key.todo == 0 && node.key.tails == 0 {
            if self.exact.is_some_and(|cost| node.cost != cost) {
                return;
            }
            self.stats.completed += 1;
            if let Some(g) = &self.pricing {
                if g.limit > 1 {
                    let k = self.nodes.partition_point(|v| !node.improves(v));
                    if k < g.limit {
                        if self.nodes.len() >= g.limit {
                            self.nodes.pop();
                        }
                        self.nodes.insert(k, node);
                    }
                    return;
                }
            }
            if self.nodes.is_empty() || node.improves(&self.nodes[0]) {
                self.nodes.clear();
                self.nodes.push(node);
            }
            return;
        }
        let pressure = if self.cfg.pressure == 0 {
            0
        } else {
            let f = node.free;
            self.cfg.pressure * (3 - 2 * f[1] as i32 - f[2] as i32)
        };
        node.rank = node.cost * 100 + node.quote - node.guide + pressure;
        if node.rank > self.limit {
            return;
        }
        let (h, id) = self.index(&node);
        if self.cfg.jitter != 0 {
            node.rank += (avalanche(h ^ self.cfg.seed) % (self.cfg.jitter as u64 + 1)) as i32;
            if node.rank > self.limit {
                return;
            }
        }
        if let Some(i) = id {
            if node.improves(&self.nodes[i]) {
                self.nodes[i] = node
            }
            return;
        }
        self.ids.insert(h, self.nodes.len());
        self.nodes.push(node);
        if self.nodes.len() >= self.cfg.width * 3 {
            self.trim()
        }
    }
}
#[inline]
fn cheapest(free: &Slots) -> u8 {
    free.iter()
        .enumerate()
        .skip(1)
        .find(|(_, s)| **s > 0)
        .map(|(i, _)| i as u8)
        .unwrap_or(0)
}
fn arithmetic<const WEIGHTED: bool>(
    f: &Fragment,
    j: usize,
    n: Node,
    q: &mut Frontier,
    track: bool,
) {
    let g = &f.groups[f.products[j].g];
    let ready = n.key.todo & g.jobs == 0;
    let last = ready && n.key.tails & (1 << f.products[j].g) == 0;
    let k = g.start;
    // Every nonterminal product and every product consumed by a local
    // reduction needs a scratch read. At zero slack only tier one fits.
    if n.cost == q.cap && n.free[1] == 0 && (!last || n.key.parts[k] != 0) {
        return;
    }
    // The final product must consume every partial of its group.
    // Avoid copying and enumerating subsets in this common case.
    if last {
        let first = if n.key.parts[k] == 0 {
            1
        } else {
            cheapest(&n.free)
        };
        if first == 0 {
            return;
        }
        let mut v = n;
        let mut consume = first;
        let mut m = 0;
        while k + m < v.key.parts.len() {
            let z = v.key.parts[k + m];
            if z == 0 {
                break;
            }
            v.cost += consume as i32 - 1;
            if v.cost > q.cap {
                return;
            }
            consume = consume.min(z);
            v.free[z as usize] += 1;
            v.key.parts[k + m] = 0;
            m += 1;
        }
        v.step.action.prod = first;
        v.step.action.merge = (1 << m) - 1;
        return sums::commit(f, f.products[j].g, v, q, m == 0);
    }
    if n.key.parts[k] == 0 {
        if ready {
            return;
        }
        let mut count = 0;
        for z in 1..n.free.len().min((q.cap - n.cost + 2) as usize) {
            if n.free[z] <= 0 {
                continue;
            }
            let mut a = n;
            a.free[z] -= 1;
            a.step.action.prod = z as u8;
            a.step.action.dst = z as u8;
            a.key.parts[k] = z as u8;
            a.cost += z as i32 - 1 + i32::from(WEIGHTED && track && z == 1);
            q.add(a);
            count += 1;
            if count >= q.cfg.choices {
                break;
            }
        }
        return;
    }
    let mut m = 1;
    while k + m < n.key.parts.len() && n.key.parts[k + m] > 0 {
        m += 1
    }
    let old = &n.key.parts[k..k + m];
    let first = cheapest(&n.free);
    if first == 0 {
        return;
    }
    let all = (1usize << m) - 1;
    let mut merge = all;
    loop {
        let mut v = n;
        let mut left = 0;
        let mut consume = first;
        let mut cost = 0;
        let mut good = !ready || merge != all;
        for (i, &z) in old[..m].iter().enumerate() {
            if merge & (1 << i) != 0 {
                if i > 0 && z == old[i - 1] && merge & (1 << (i - 1)) == 0 {
                    good = false;
                    break;
                }
                // The product and all but the last add are transient.
                // Reuse the cheapest already-released address at each step.
                cost += consume as i32 - 1;
                consume = consume.min(z);
                v.free[z as usize] += 1;
            } else {
                v.key.parts[k + left] = z;
                left += 1;
            }
        }
        if good && n.cost + cost <= q.cap {
            v.step.action.merge = merge;
            v.cost += cost;
            v.key.parts[k + left..k + m].fill(0);
            {
                let mut count = 0;
                for z in 1..v.free.len().min((q.cap - v.cost + 2) as usize) {
                    if v.free[z] == 0 {
                        continue;
                    }
                    let price = v.cost + z as i32 - 1;
                    let mut a = v;
                    a.cost = price;
                    a.free[z] -= 1;
                    a.step.action.prod = if merge == 0 { z as u8 } else { first };
                    a.step.action.dst = z as u8;
                    let mut pos = k + left;
                    while pos > k && a.key.parts[pos - 1] > z as u8 {
                        a.key.parts[pos] = a.key.parts[pos - 1];
                        pos -= 1;
                    }
                    a.key.parts[pos] = z as u8;
                    if WEIGHTED && track && !ready && a.key.parts[k] == 1 {
                        a.cost += 1
                    }
                    q.add(a);
                    count += 1;
                    if count >= q.cfg.choices {
                        break;
                    }
                }
            }
        }
        if merge == 0 {
            break;
        }
        merge -= 1;
    }
}
// One optional pair of old partials can be added between arbitrary
// multiplications. Consume the event with an empty move if the ordinary
// multiplication transitions already completed this output.
fn partial(f: &Fragment, node: Node, prior: usize, q: &mut Frontier, credit: &Credit, i: usize) {
    let group = f.partials[i - f.groups.len() - f.events.len()];
    let g = &f.groups[group];
    let pending = g.jobs & node.key.todo != 0;
    let mut v = node;
    v.key.tails ^= 1 << i;
    v.step = Step {
        parent: prior,
        action: Move {
            job: f.size() + i,
            ..Default::default()
        },
    };
    if !pending {
        // Consume skipped events in a fixed order after all products.
        // Repeating a no-op at many positions would expand duplicate paths.
        if node.key.todo == 0 && node.key.tails.trailing_zeros() as usize == i {
            q.add(v)
        }
        return;
    }
    let k = g.start;
    let limit = g.inputs.len() + g.jobs.count_ones() as usize;
    let old = &node.key.parts[k..k + limit];
    let count = old.iter().take_while(|&&z| z != 0).count();
    for l in 0..count {
        if l > 0 && old[l - 1] == old[l] {
            continue;
        }
        for r in l + 1..count {
            if r > l + 1 && old[r - 1] == old[r] {
                continue;
            }
            let mut a = v;
            a.free[old[l] as usize] += 1;
            a.free[old[r] as usize] += 1;
            let mut n = 0;
            for (p, &tier) in old[..count].iter().enumerate() {
                if p != l && p != r {
                    a.key.parts[k + n] = tier;
                    n += 1
                }
            }
            a.key.parts[k + n..k + count].fill(0);
            let mut tried = 0;
            for z in 1..a.free.len() {
                if a.free[z] == 0 {
                    continue;
                }
                let mut b = a;
                let mut u = k + n;
                while u > k && b.key.parts[u - 1] > z as u8 {
                    b.key.parts[u] = b.key.parts[u - 1];
                    u -= 1;
                }
                b.key.parts[u] = z as u8;
                b.free[z] -= 1;
                b.cost += z as i32 - 1;
                if credit.track {
                    b.cost += i32::from(b.key.parts[k] == 1) - i32::from(old[0] == 1);
                }
                b.step.action.merge = (1 << l) | (1 << r);
                b.step.action.dst = z as u8;
                q.add(b);
                tried += 1;
                if tried >= q.cfg.choices {
                    break;
                }
            }
        }
    }
}
// A delayed reduction consumes the two cheapest remaining summands
// first. Every transient can reuse the cheapest slot released so far.
fn finish<const WEIGHTED: bool>(
    f: &Fragment,
    node: Node,
    prior: usize,
    q: &mut Frontier,
    credit: &Credit,
    mut mask: u32,
) {
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if i >= f.move_start() {
            sums::relay(f, node, prior, q, credit, i);
            continue;
        }
        let start = f.groups.len() + f.events.len() + f.partials.len();
        if i >= start {
            let id = f.relays[i - start];
            let r = &f.raw[id];
            let n = (r.jobs & node.key.todo).count_ones() as usize;
            let code = node.key.mobile[id];
            let mut v = node;
            v.key.tails ^= 1 << i;
            v.step = Step {
                parent: prior,
                action: Move {
                    job: f.size() + i,
                    ..Default::default()
                },
            };
            if n == 0 {
                if node.key.todo == 0 && node.key.tails.trailing_zeros() as usize == i {
                    q.add(v);
                }
                continue;
            }
            for z in 1..=3 {
                if v.free[z as usize] <= 0 {
                    continue;
                }
                let Some(x) = r.relay(n, code, z) else {
                    continue;
                };
                let delta = x.extra
                    + if WEIGHTED {
                        credit.at(id, n, x.next) - credit.at(id, n, code)
                    } else {
                        0
                    };
                if delta < 0 || v.cost + delta > q.cap {
                    continue;
                }
                let mut a = v;
                if !x.load(&mut a.free) {
                    continue;
                }
                a.free[0] = 0;
                a.cost += delta;
                a.key.mobile[id] = x.next;
                a.step.action.x = x;
                q.add(a)
            }
            continue;
        }
        if i >= f.groups.len() + f.events.len() {
            partial(f, node, prior, q, credit, i);
            continue;
        }
        if i >= f.groups.len() {
            let id = f.events[i - f.groups.len()];
            let r = &f.raw[id];
            let n = (r.jobs & node.key.todo).count_ones() as usize;
            let code = node.key.mobile[id];
            let cost = node.cost - if WEIGHTED { credit.at(id, n, code) } else { 0 };
            for &x in r.exported(n, code) {
                if cost + x.extra > q.cap {
                    break;
                }
                let mut v = node;
                if !x.load(&mut v.free) {
                    continue;
                }
                if x.release != 0 {
                    v.free[x.release as usize] += 1
                }
                v.free[0] = 0;
                v.key.tails ^= 1 << i;
                v.key.mobile[id] = x.next;
                v.cost = cost
                    + x.extra
                    + if WEIGHTED {
                        credit.at(id, n, x.next)
                    } else {
                        0
                    };
                v.step = Step {
                    parent: prior,
                    action: Move {
                        job: f.size() + i,
                        x,
                        ..Default::default()
                    },
                };
                q.add(v);
            }
            continue;
        }
        let g = &f.groups[i];
        if g.jobs & node.key.todo != 0 {
            continue;
        }
        let mut v = node;
        let mut m = 0;
        let limit = g.inputs.len() + g.jobs.count_ones() as usize;
        let mut lowest = cheapest(&v.free);
        if lowest == 0 {
            lowest = 255
        }
        let initial = lowest;
        while m < limit && v.key.parts[g.start + m] != 0 {
            let z = v.key.parts[g.start + m];
            v.free[z as usize] += 1;
            v.key.parts[g.start + m] = 0;
            lowest = lowest.min(z);
            if m >= 2 {
                v.cost += lowest as i32 - 1
            }
            m += 1;
        }
        debug_assert!(m >= 1);
        if m == 1 {
            // A standalone unary copy costs one more than the nominal
            // zero-addition reduction of its single input.
            v.cost += 1;
        }
        if v.cost > q.cap {
            continue;
        }
        v.key.tails ^= 1 << i;
        v.step = Step {
            parent: prior,
            action: Move {
                job: f.size() + i,
                prod: initial,
                dst: g.tier,
                ..Move::default()
            },
        };
        sums::commit(f, i, v, q, false)
    }
}
fn expand<const WEIGHTED: bool>(
    f: &Fragment,
    node: Node,
    prior: usize,
    bonuses: &[i32],
    q: &mut Frontier,
    credit: &Credit,
) {
    let mut mask = node.key.todo;
    let mut tails = node.key.tails;
    if tails & BARRIER != 0 {
        if let Some(gap) = &f.frozen {
            let mut v = node;
            if let Some((cost, id)) = gap.cross(f, &node.key, &mut v.free, &mut q.gap_plans) {
                v.key.tails ^= BARRIER;
                v.cost += cost;
                v.step = Step {
                    parent: prior,
                    action: Move {
                        job: f.size() + crate::M - 1,
                        merge: id,
                        ..Default::default()
                    },
                };
                if v.cost <= q.cap - gap.allowance() {
                    q.add(v);
                }
            }
            let (jobs, allowed) = gap.allowed(f);
            mask &= jobs;
            tails &= allowed;
        }
    }
    if tails != 0 {
        finish::<WEIGHTED>(f, node, prior, q, credit, tails)
    }
    if q.cfg.span != 0 {
        let top = mask.trailing_zeros() as usize + q.cfg.span;
        if top < 32 {
            mask &= (1 << top) - 1
        }
    }
    while mask != 0 {
        let j = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let p = f.products[j];
        let rawx = &f.raw[p.x];
        let rawy = &f.raw[p.y];
        let dx = (rawx.jobs & node.key.todo).count_ones() as usize;
        let dy = (rawy.jobs & node.key.todo).count_ones() as usize;
        let xx = rawx.options(dx, node.key.mobile[p.x]);
        let yy = rawy.options(dy, node.key.mobile[p.y]);
        let todo = node.key.todo ^ (1 << j);
        let mut start = node.cost;
        if WEIGHTED {
            let g = &f.groups[p.g];
            start += credit.take(j, g.jobs, todo, node.key.parts[g.start] == 1)
                - credit.at(p.x, dx, node.key.mobile[p.x])
                - credit.at(p.y, dy, node.key.mobile[p.y]);
        }
        for &x in xx {
            let mut first = start + x.extra;
            if first > q.cap {
                break;
            }
            if WEIGHTED {
                first += credit.at(p.x, dx - 1, x.next);
                if first > q.cap {
                    continue;
                }
            }
            // The first input is common to every possible second route.
            // Loads release their initial slot before allocating any copies.
            // All other releases happen after both loads. If x fits and y
            // then runs out of space, total demand already exceeds supply.
            // Only a failed first load can benefit from switching the order.
            let mut first_free = node.free;
            let fit = x.load(&mut first_free);
            for &y in yy {
                let mut fee = first + y.extra;
                if fee > q.cap {
                    break;
                }
                if WEIGHTED {
                    fee += credit.at(p.y, dy - 1, y.next);
                    if fee > q.cap {
                        continue;
                    }
                }
                let mut free;
                if fit {
                    free = first_free;
                    if !y.load(&mut free) {
                        continue;
                    }
                } else {
                    if y.take == 0 {
                        continue;
                    }
                    free = node.free;
                    if !y.load(&mut free) || !x.load(&mut free) {
                        continue;
                    }
                }
                let reverse = !fit;
                if x.release != 0 {
                    free[x.release as usize] += 1
                }
                if y.release != 0 {
                    free[y.release as usize] += 1
                }
                free[0] = 0;
                let mut key = node.key;
                key.todo = todo;
                key.mobile[p.x] = x.next;
                key.mobile[p.y] = y.next;
                let guide = node.guide + bonuses[j];
                let action = Move {
                    job: j,
                    x,
                    y,
                    reverse,
                    ..Move::default()
                };
                let step = Step {
                    parent: prior,
                    action,
                };
                let child = Node {
                    key,
                    free,
                    cost: fee,
                    guide,
                    quote: node.quote,
                    tick: node.tick,
                    rank: 0,
                    tie: node.tie,
                    step,
                };
                arithmetic::<WEIGHTED>(f, j, child, q, credit.track);
            }
        }
    }
}

pub fn solve(f: &Fragment, cfg: Config) -> Result<(Option<Patch>, Stats), String> {
    solve_with_cost(f, cfg, false)
}

/// Search for a schedule whose local read bill differs from the original
/// by exactly cfg.extra. The beam retains a separate state at each cost.
pub fn solve_at(f: &Fragment, cfg: Config) -> Result<(Option<Patch>, Stats), String> {
    solve_with_cost(f, cfg, true)
}

fn solve_with_cost(
    f: &Fragment,
    cfg: Config,
    exact: bool,
) -> Result<(Option<Patch>, Stats), String> {
    let (mut best, mut stats) = solve_one(f, cfg, exact)?;
    if f.bindings.is_some() {
        for variant in f.partitions(cfg.seed) {
            let (proposal, counters) = solve_one(&variant, cfg, exact)?;
            stats.add(counters);
            if let Some(patch) = proposal {
                if best.as_ref().is_none_or(|p| patch.gain > p.gain) {
                    best = Some(patch);
                }
            }
        }
    }
    Ok((best, stats))
}
fn solve_one(f: &Fragment, cfg: Config, exact: bool) -> Result<(Option<Patch>, Stats), String> {
    let converted = f.timed(cfg);
    let f = converted.as_ref().unwrap_or(f);
    if cfg.mode & MODES != 0 {
        engine::<true>(f, cfg, exact, None, None)
    } else {
        engine::<false>(f, cfg, exact, None, None)
    }
}
pub(crate) fn priced(
    t: &crate::Trace<'_>,
    mut f: Fragment,
    p: &crate::parity::marginal::Prices,
    c: crate::parity::marginal::Options,
) -> Result<(Vec<Patch>, Stats), String> {
    let crate::parity::marginal::Options {
        slack, scale, cfg, ..
    } = c;
    if !(0..=8).contains(&slack)
        || !(-400..=400).contains(&scale)
        || f.frozen.is_some()
        || !(1..=256).contains(&c.completions)
        || cfg.width == 0
        || c.radius > 512
    {
        return Err("unsupported guidance settings".into());
    }
    for z in p.tier {
        f.free[z] += slack
    }
    let mut guide = Box::new(pricing::Guide::new(t, &f, p, slack, scale));
    guide.limit = c.completions.min(cfg.width);
    let converted = f.timed(cfg);
    let f = converted.as_ref().unwrap_or(&f);
    guide.configure(f);
    let mut list = vec![];
    let (best, stats) = if cfg.mode & MODES != 0 {
        engine::<true>(f, cfg, false, Some(guide), Some(&mut list))
    } else {
        engine::<false>(f, cfg, false, Some(guide), Some(&mut list))
    }?;
    if let Some(patch) = best {
        list.insert(0, patch);
    }
    Ok((list, stats))
}

fn engine<const WEIGHTED: bool>(
    f: &Fragment,
    cfg: Config,
    exact: bool,
    pricing: Option<Box<pricing::Guide>>,
    alternatives: Option<&mut Vec<Patch>>,
) -> Result<(Option<Patch>, Stats), String> {
    let cap = f.bill + cfg.extra - f.base;
    let rebate = f.frozen.as_ref().map_or(0, |x| x.allowance());
    if cap + rebate < 0 {
        return Ok((None, Stats::default()));
    }
    if cfg.width == 0 || cfg.choices == 0 || cfg.jitter < 0 {
        return Err("invalid beam settings".into());
    }
    let credit = if WEIGHTED {
        Credit::strongest(f, cfg.mode & (JOINT_BOUND | OCCUPIED) != 0)
    } else {
        Credit::default()
    };
    if credit.total > cap + rebate {
        return Ok((None, Stats::default()));
    }
    let mut bonuses = Vec::new();
    for (j, p) in f.products.iter().enumerate() {
        let mut reward = 0;
        for id in [p.x, p.y] {
            let r = &f.raw[id];
            let uses = r.jobs.count_ones() as usize;
            let reserved = if WEIGHTED {
                credit.at(id, uses, f.initial.mobile[id])
            } else {
                0
            };
            reward += cfg.guide * (r.bill - r.minimum - reserved) / uses as i32;
        }
        reward += cfg.guide * credit.premium(j);
        bonuses.push(reward);
    }
    let mut q = Frontier::new(cfg, cap, f.size());
    q.pricing = pricing;
    q.exact = exact.then_some(cap);
    let tails = f.tails();
    let mut pool = 0;
    if let Some(d) = &f.destinations {
        pool = d.slots();
    } else if cfg.mode & crate::timing::POOL_OUTPUTS != 0 {
        for (i, g) in f.groups.iter().enumerate() {
            if g.output {
                pool |= 1 << i
            }
        }
    }
    let mut prev = Vec::with_capacity(cfg.width * 3);
    prev.push(Node {
        key: State {
            tails,
            pool,
            ..f.initial
        },
        free: f.free,
        cost: credit.total,
        guide: 0,
        quote: 0,
        tick: 0,
        rank: 0,
        tie: 0,
        step: Step {
            parent: NIL,
            action: Move::default(),
        },
    });
    let mut steps = Vec::<Step>::new();
    for depth in 0..f.size() + tails.count_ones() as usize {
        q.limit = i32::MAX;
        q.cuts = 0;
        for v in prev.drain(..) {
            if rebate > 0 {
                q.cap = if v.key.tails & BARRIER != 0 {
                    cap + rebate
                } else {
                    cap
                };
            }
            if WEIGHTED
                && cfg.mode & OCCUPIED != 0
                && (v.key.tails & BARRIER == 0 || f.frozen.is_none())
                && v.free[1] == 0
                && v.cost + credit.locked(f, &v.key) > cap
            {
                continue;
            }
            let prior = if depth == 0 {
                NIL
            } else {
                steps.push(v.step);
                steps.len() - 1
            };
            q.stats.expanded += 1;
            if let Some(g) = q.pricing.as_mut() {
                g.begin(&v)
            }
            expand::<WEIGHTED>(f, v, prior, &bonuses, &mut q, &credit);
        }
        q.trim();
        if q.cuts > 0 {
            q.stats.limited += 1
        }
        if q.nodes.is_empty() {
            return Ok((None, q.stats));
        }
        q.stats.peak = q.stats.peak.max(q.nodes.len());
        q.stats.retained += q.nodes.len();
        std::mem::swap(&mut q.nodes, &mut prev);
        q.ids.clear();
    }
    let replay = |v: &Node| {
        let mut step = v.step;
        let mut actions = vec![];
        loop {
            actions.push(step.action);
            if step.parent == NIL {
                break;
            }
            step = steps[step.parent];
        }
        actions.reverse();
        Patch::new(f, actions, v.cost + f.base, &q.gap_plans)
    };
    let patch = replay(&prev[0])?;
    if let Some(other) = alternatives {
        for n in &prev[1..] {
            let p = replay(n)?;
            let differs = |q: &Patch| p.ops != q.ops || p.exports != q.exports;
            if differs(&patch) && other.iter().all(differs) {
                other.push(p);
            }
        }
    }
    Ok((Some(patch), q.stats))
}
