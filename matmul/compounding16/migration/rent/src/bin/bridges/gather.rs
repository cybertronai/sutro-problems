//! Merge a raw alias or move its complete demand group. Product and
//! addition packets from any participating dot can cross one another
//! and the other operations in the slice. The beam estimates a slot
//! allocation, then the common splice solver prices each retained order.
use super::{engine::Chain, Code, Config, Engine, Index, Patch, Plan, N, W, Z};
use sutro16::Op;
#[path = "gather_share.rs"]
mod gather_share;
use gather_share::Share;

const MERGE: usize = 1;
const MOVE: usize = 2;
const DOUBLE: usize = 4;
const OPEN: usize = 8;
const PHYSICAL: usize = 16;
const PARTIALS: usize = 32;
#[derive(Clone, Copy)]
pub struct Params {
    pub width: usize,
    pub modes: usize,
    pub keep: usize,
    pub pad: usize,
    pub slots: usize,
    pub loss: usize,
    pub turn: usize,
    pub join: bool,
    pub share: usize,
    pub reach: usize,
    pub channels: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            width: 0,
            modes: MERGE,
            keep: 6,
            pad: 2,
            slots: 2,
            loss: 3,
            turn: 0,
            join: false,
            share: 0,
            reach: 24,
            channels: 3,
        }
    }
}
impl Params {
    pub fn valid(self) -> bool {
        self.width <= 4096
            && self.modes < 64
            && self.modes & 7 != 0
            && (1..=128).contains(&self.keep)
            && self.pad <= 32
            && (1..=6).contains(&self.slots)
            && self.loss <= 128
            && self.turn <= 64
            && self.share <= 64
            && self.channels < 16
            && self.channels & 3 != 0
            && (1..=62).contains(&self.reach)
            && (!self.join || self.turn > 0)
    }
    fn enabled(self, flag: usize) -> bool {
        self.modes & flag != 0
    }
}
#[derive(Default)]
pub struct Results {
    pub pairs: usize,
    pub graphs: usize,
    pub expanded: usize,
    pub finished: usize,
    pub tried: usize,
    pub best: Option<Patch>,
}
#[derive(Clone, Copy)]
struct Input {
    readers: u64,
    original: usize,
    internal: usize,
}
#[derive(Clone)]
struct Step {
    pos: usize,
    required: u64,
    releases: Vec<Input>,
    fixed: usize,
    weight: usize,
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
fn token(j: usize, z: usize) -> u64 {
    let x = (j * Z + z) as u64 + 1;
    let a = x.wrapping_mul(0x9E3779B97F4A7C15);
    let b = (a ^ (a >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    (b ^ (b >> 27)).wrapping_mul(0x94D049BB133111EB)
}
#[derive(Clone)]
struct Label {
    done: u64,
    allocation: u64,
    priority: u64,
    fee: i32,
    pressure: i32,
    occupancy: i32,
    free: [i8; Z],
    tier: [u8; W],
    birth: [u8; W],
    path: [u8; W],
}
impl Label {
    fn key(&self) -> (i32, i32, u64) {
        (
            4 * (self.fee + self.pressure) + self.occupancy,
            self.fee,
            self.priority,
        )
    }
}
/// Reassociate two additions with a private intermediate. Swapping
/// a grandchild and its uncle preserves the aggregate output and every
/// read count. A consumer outside the slice still sees the same sum.
#[derive(Clone, Copy)]
struct Turn {
    inner: usize,
    outer: usize,
    inner_b: bool,
    outer_b: bool,
}
impl Turn {
    fn execute(self, g: &mut [Op]) -> u64 {
        let x = if self.inner_b {
            g[self.inner].b
        } else {
            g[self.inner].a
        };
        let y = if self.outer_b {
            g[self.outer].b
        } else {
            g[self.outer].a
        };
        if self.inner_b {
            g[self.inner].b = y;
        } else {
            g[self.inner].a = y;
        }
        if self.outer_b {
            g[self.outer].b = x;
        } else {
            g[self.outer].a = x;
        }
        // Return the two touched operation IDs relative to the inner one.
        1 | (1u64 << (self.outer - self.inner))
    }
    fn variants(t: &Index<'_>, c: &Config, p: &Packet) -> Vec<Vec<Self>> {
        let cfg = c.gather;
        if cfg.turn == 0 {
            return vec![];
        }
        let mut list = vec![];
        let mut labels = vec![];
        for i in p.lo..p.hi {
            let o = t.p.ops[i];
            if o.code == Code::Mul && reads(o).any(|v| t.tags[v] == t.tags[p.plan.source]) {
                labels.push(t.tags[N + i] >> 16);
            }
        }
        for j in p.lo..p.hi {
            let o = t.p.ops[j];
            if o.code != Code::Add {
                continue;
            }
            for (v, outer_b) in [(o.a, true), (o.b, false)] {
                if v < N + p.lo || t.p.ops[v - N].code != Code::Add || t.lives[v].2 != 1 {
                    continue;
                }
                let i = v - N;
                for inner_b in [false, true] {
                    let turn = Turn {
                        inner: i,
                        outer: j,
                        inner_b,
                        outer_b,
                    };
                    let cold = !labels.contains(&(t.tags[N + i] >> 16));
                    let salt = token(i + (c.stream.seed % 65536), 2 * j + usize::from(inner_b));
                    list.push(((cold, salt), turn));
                }
            }
        }
        list.sort_unstable_by_key(|x| x.0);
        let mut out = vec![];
        for (j, &(_, turn)) in list.iter().enumerate() {
            out.push(vec![turn]);
            if cfg.join && out.len() < cfg.turn {
                if let Some((_, other)) = list[j + 1..].iter().find(|(_, x)| {
                    x.inner != turn.inner
                        && x.outer != turn.inner
                        && x.inner != turn.outer
                        && x.outer != turn.outer
                }) {
                    out.push(vec![turn, *other]);
                }
            }
            if out.len() >= cfg.turn {
                break;
            }
        }
        out
    }
}

struct Packet {
    lo: usize,
    hi: usize,
    steps: Vec<Step>,
    free: [i8; Z],
    ceiling: i32,
    plan: Plan,
}
impl Packet {
    fn layout(
        t: &Index<'_>,
        c: &Config,
        anchor: usize,
        remove: &[usize],
        share: Option<Share>,
        turns: &[Turn],
        g: &mut [Op],
    ) -> Option<Self> {
        let p = t.p;
        let cfg = c.gather;
        let source = p.ops[anchor].a;
        let side = if t.tags[source] >> 31 == 0 {
            3
        } else {
            1 + usize::from(t.tags[source] as usize % N >= 256)
        };
        let mut lo = anchor;
        let mut hi = t.lives[anchor + N].1;
        for &cut in remove {
            lo = lo.min(cut);
            hi = hi.max(t.lives[cut + N].1);
        }
        let capacity = W - usize::from(share.is_some());
        if let Some(s) = share {
            lo = lo.min(s.uses()[0]);
            hi = hi.max(*s.uses().last().unwrap() + 1);
        }
        if hi > p.ops.len() || hi - lo > capacity {
            return None;
        }
        // Include the predecessor when its own alias can be reassigned.
        if source >= N
            && source - N < lo
            && hi - (source - N) <= capacity
            && lo - (source - N) <= 24
        {
            lo = source - N;
        }
        if t.lives[source].1 <= p.ops.len()
            && t.lives[source].1 <= lo + capacity
            && t.lives[source].1 <= hi + 8
        {
            hi = hi.max(t.lives[source].1);
        }
        let left = cfg.pad.min(lo).min((capacity - (hi - lo)) / 2);
        lo -= left;
        hi = (hi + cfg.pad).min(lo + capacity).min(p.ops.len());
        g[lo..hi].copy_from_slice(&p.ops[lo..hi]);
        let mut mobile = 0u64;
        for &turn in turns {
            mobile |= turn.execute(g) << (turn.inner - lo);
        }
        let mut dots = Vec::new();
        let mut kept = Vec::new();
        let mut minimum = 0;
        let mut focus = Vec::new();
        let mut names = vec![t.tags[source]];
        for &cut in remove {
            names.push(t.tags[cut + N]);
        }
        let limit = hi + usize::from(share.is_some());
        if let Some(s) = share {
            names.push(t.tags[s.source]);
            g[hi] = Op {
                code: Code::Copy,
                a: s.source,
                b: s.source,
            };
        }
        let mut mask = [0u64; W];
        for (i, o) in g.iter_mut().enumerate().take(limit).skip(lo) {
            if i < hi {
                for id in reads(p.ops[i]) {
                    minimum += p.tiers[id] as i32;
                }
            }
            if remove.contains(&i) {
                continue;
            }
            kept.push(i);
            for v in [&mut o.a, &mut o.b] {
                while *v >= N && remove.contains(&(*v - N)) {
                    *v = p.ops[*v - N].a;
                }
                if share.is_some_and(|s| s.source == *v && s.uses().contains(&i)) {
                    *v = N + hi;
                }
            }
            let bit = 1u64 << (i - lo);
            let mut seen = false;
            for v in reads(*o) {
                seen |= v >= N + hi || names.contains(&t.tags[v]);
                if v >= N + lo {
                    mask[v - N - lo] |= bit;
                }
                if v < N + lo || v < N + hi && t.lives[v].1 > hi {
                    minimum -= p.tiers[v] as i32;
                } else {
                    minimum -= 1;
                }
            }
            if i >= hi || seen || names.contains(&t.tags[i + N]) {
                mobile |= bit;
                if o.code == Code::Mul || o.code == Code::Add {
                    dots.push(t.tags[i + N] >> 16);
                    focus.push(i);
                }
            }
        }
        if minimum < -(c.loan.debt as i32) && (!c.loan.pool || c.loan.debt > 0) {
            return None;
        }
        let first = *focus.first()?;
        let last = *focus.last()?;
        let mut free = t.free[lo];
        let mut map: [usize; Z] = std::array::from_fn(|z| z);
        if c.loan.pool && !cfg.enabled(PHYSICAL) {
            for (z, w) in c.loan.pairs() {
                map[w] = z;
                free[z] += free[w];
                free[w] = 0;
            }
        }
        let mut previous = 0u64;
        let mut steps = Vec::with_capacity(kept.len());
        for &i in &kept {
            let pos = i - lo;
            let mut required = 0;
            let mut releases = vec![];
            for v in reads(g[i]) {
                if v >= N + lo {
                    required |= 1u64 << (v - N - lo);
                }
                if v < N + hi && t.lives[v].1 > hi {
                    continue;
                }
                let internal = v.checked_sub(N + lo).unwrap_or(W);
                let readers = if internal < W {
                    mask[internal]
                } else {
                    kept.iter()
                        .filter(|&&j| reads(g[j]).any(|x| x == v))
                        .fold(0u64, |m, &j| m | 1 << (j - lo))
                };
                releases.push(Input {
                    readers,
                    original: if v < N + hi { map[p.tiers[v]] } else { 0 },
                    internal,
                });
            }
            if !cfg.enabled(OPEN)
                && mobile >> pos & 1 == 0
                && !dots.contains(&(t.tags[N + i] >> 16))
            {
                required |= previous;
                previous = 1u64 << pos;
            }
            let fixed = if i < hi && t.lives[N + i].1 > hi {
                map[p.tiers[N + i]]
            } else {
                0
            };
            let weight = mask[pos].count_ones() as usize;
            if weight == 0 && fixed == 0 {
                return None;
            }
            steps.push(Step {
                pos,
                required,
                releases,
                fixed,
                weight,
            });
        }
        Some(Self {
            lo,
            hi,
            steps,
            free,
            ceiling: if c.loan.pool && c.loan.debt == 0 {
                1 << 26
            } else {
                minimum + c.loan.debt as i32
            },
            plan: Plan {
                left: head(first),
                right: head(last),
                extra: None,
                double: None,
                source,
                plain: share.is_none(),
                rotate: false,
                closed: true,
                split: 148 + side,
                gap: anchor,
                invert: false,
                offset: remove.len() as i32,
            },
        })
    }
    fn orders(&self, c: &Config, e: &Engine, stats: &mut Results) -> Vec<Vec<usize>> {
        let cfg = c.gather;
        let mut labels = vec![Label {
            done: 0,
            allocation: 0,
            priority: c.stream.seed as u64,
            fee: 0,
            pressure: 0,
            occupancy: 0,
            free: self.free,
            tier: [0; W],
            birth: [0; W],
            path: [0; W],
        }];
        let mut next = vec![];
        let mut candidates = vec![];
        let use_fields = c.costed && !cfg.enabled(PHYSICAL);
        for d in 0..self.steps.len() {
            next.clear();
            let last = d + 1 == self.steps.len();
            for prior in &labels {
                for s in &self.steps {
                    let bit = 1u64 << s.pos;
                    if prior.done & bit != 0 || s.required & !prior.done != 0 {
                        continue;
                    }
                    let mut middle = prior.clone();
                    middle.path[d] = s.pos as u8;
                    middle.done |= bit;
                    for input in &s.releases {
                        if input.readers & !middle.done != 0 {
                            continue;
                        }
                        let a = input.internal;
                        let z = if a < W {
                            let z = middle.tier[a] as usize;
                            middle.allocation ^= token(a, z);
                            middle.occupancy -= 1;
                            if use_fields {
                                let end = if last { self.hi } else { self.lo + d + 1 };
                                let start = self.lo + middle.birth[a] as usize + 1;
                                let w = input.readers.count_ones() as usize;
                                for r in &e.prices {
                                    middle.pressure += r.extra(z, start, end, w);
                                }
                            }
                            z
                        } else {
                            input.original
                        };
                        middle.free[z] += 1;
                    }
                    let mut remaining = cfg.slots;
                    for z in 1..Z {
                        if middle.free[z] == 0 || s.fixed != 0 && s.fixed != z {
                            continue;
                        }
                        let mut child = middle.clone();
                        child.free[z] -= 1;
                        child.priority = prior.priority.rotate_left(11) ^ token(s.pos, z);
                        if s.fixed == 0 {
                            child.fee += ((z - 1) * s.weight) as i32;
                            if child.fee > self.ceiling {
                                break;
                            }
                            child.allocation ^= token(s.pos, z);
                            child.occupancy += 1;
                            child.tier[s.pos] = z as u8;
                            child.birth[s.pos] = d as u8;
                        }
                        next.push(child);
                        remaining -= 1;
                        if remaining == 0 || s.fixed != 0 {
                            break;
                        }
                    }
                }
            }
            stats.expanded += next.len();
            if next.is_empty() {
                break;
            }
            if last {
                next.sort_unstable_by_key(Label::key);
                for state in &next {
                    let order = state.path[..self.steps.len()]
                        .iter()
                        .map(|&v| self.lo + v as usize)
                        .collect::<Vec<_>>();
                    if !candidates.contains(&order) {
                        candidates.push(order);
                    }
                    if candidates.len() >= cfg.keep {
                        break;
                    }
                }
                break;
            }
            next.sort_unstable_by_key(|s| (s.done, s.allocation, s.key()));
            next.dedup_by_key(|s| (s.done, s.allocation));
            if next.len() > cfg.width {
                next.select_nth_unstable_by_key(cfg.width, Label::key);
                next.truncate(cfg.width);
            }
            std::mem::swap(&mut labels, &mut next);
        }
        candidates
    }
}
/// Exercise orders of one complete demand group. For two deletions
/// both aliases and all their direct users must fit inside the slice.
pub fn search(t: &Index<'_>, e: &mut Engine, c: &Config, mut target: i32) -> Results {
    let p = t.p;
    let cfg = c.gather;
    let mut result = Results::default();
    let mut g = p.ops.clone();
    g.push(p.ops[0]);
    let mut roots = vec![];
    e.activate(p, None);
    for (i, o) in p.ops.iter().enumerate() {
        if o.code != Code::Copy || t.rank[i] < c.low || t.rank[i] >= c.high {
            continue;
        }
        let src = o.a;
        let axis = if t.tags[src] >> 31 == 0 {
            if !cfg.enabled(PARTIALS) {
                continue;
            }
            3
        } else {
            1 + usize::from(t.tags[src] as usize % N >= 256)
        };
        let (_, last, count) = t.lives[N + i];
        if axis & c.axis == 0 || last > p.ops.len() || last - i > W {
            continue;
        }
        let loss = (p.tiers[src] * (count - 1)) as i32 - (p.tiers[N + i] * count) as i32;
        let local = src >= N && last - (src - N) <= W;
        let affordable = local || loss <= cfg.loss as i32;
        roots.push((i, affordable));
    }
    for (k, &(a, affordable)) in roots.iter().enumerate() {
        let mut variants = vec![];
        if affordable && cfg.enabled(MERGE) {
            variants.push(vec![a]);
        }
        if cfg.enabled(MOVE) {
            variants.push(vec![]);
        }
        if affordable && cfg.enabled(DOUBLE) {
            for &(b, ok) in &roots[k + 1..] {
                if b > a + 24 {
                    break;
                }
                if ok && t.lives[b + N].1 <= a + W {
                    variants.push(vec![a, b]);
                }
            }
        }
        if variants.is_empty() {
            continue;
        }
        result.pairs += 1;
        for remove in variants {
            let offerings = Share::candidates(t, c, a, &remove);
            let unchanged = (cfg.share == 0 || cfg.channels & 8 == 0).then_some(None);
            for share in unchanged.into_iter().chain(offerings.into_iter().map(Some)) {
                let Some(mut graph) = Packet::layout(t, c, a, &remove, share, &[], &mut g) else {
                    continue;
                };
                let options = Turn::variants(t, c, &graph);
                for choice in std::iter::once(None).chain(options.iter().map(Some)) {
                    if let Some(turns) = choice {
                        let Some(other) = Packet::layout(t, c, a, &remove, share, turns, &mut g)
                        else {
                            continue;
                        };
                        graph = other;
                    }
                    result.graphs += 1;
                    let orders = graph.orders(c, e, &mut result);
                    result.finished += usize::from(!orders.is_empty());
                    for order in orders {
                        result.tried += 1;
                        if let Some(q) = e.splice(
                            t,
                            graph.plan,
                            target,
                            c.nodes,
                            (graph.lo, graph.hi, &order),
                            &g,
                        ) {
                            target = q.saving + 1;
                            result.best = Some(q);
                        }
                    }
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    #[test]
    fn eliminated_aliases_feed_only_later_reads() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let mut c = Config {
            axis: 3,
            high: 512,
            nodes: 128,
            ..Default::default()
        };
        c.gather = Params {
            width: 24,
            modes: MERGE | DOUBLE,
            ..Default::default()
        };
        let mut e = Engine::new(&p, c.loan);
        let mut g = p.ops.clone();
        let mut ok = 0;
        let mut seen = 0;
        for (i, o) in p.ops.iter().enumerate() {
            if t.rank[i] >= 512 {
                break;
            }
            if o.code != Code::Copy {
                continue;
            }
            let Some(graph) = Packet::layout(&t, &c, i, &[i], None, &[], &mut g) else {
                continue;
            };
            let mut stats = Results::default();
            for order in graph.orders(&c, &e, &mut stats) {
                seen += 1;
                assert!(!order.contains(&i));
                assert_eq!(order.len() + 1, graph.hi - graph.lo);
                let mut done = vec![false; graph.hi - graph.lo];
                for &j in &order {
                    assert!(!done[j - graph.lo]);
                    for v in reads(g[j]) {
                        if v >= N + graph.lo {
                            assert!(done[v - N - graph.lo]);
                        }
                    }
                    done[j - graph.lo] = true;
                }
                if ok < 5 {
                    if let Some(q) =
                        e.splice(&t, graph.plan, 0, c.nodes, (graph.lo, graph.hi, &order), &g)
                    {
                        assert_eq!(q.apply(&p).unwrap().ops.len() + 1, p.ops.len());
                        ok += 1;
                    }
                }
            }
        }
        assert!(seen > 0 && ok > 0);
    }
}
