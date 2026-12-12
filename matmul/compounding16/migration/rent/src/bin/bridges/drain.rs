//! A narrow raw alias supplies a group of rows just before new expensive
//! inputs are captured and immediately copied into longer-lived storage.
//! Choose which row releases the narrow alias, which additions can wait
//! for the first capture and when to activate each new shared input.
use super::{engine::Chain, Code, Config, Engine, Index, Patch, Plan, N, W};
use sutro16::Op;
#[path = "turn.rs"]
mod turn;
use turn::Turn;

fn axis(t: &Index<'_>, v: usize) -> usize {
    let name = t.tags[v] as usize;
    if name >> 31 == 0 {
        0
    } else {
        1 + usize::from(name % N >= 256)
    }
}
fn term(t: &Index<'_>, j: usize) -> usize {
    t.tags[N + j] as usize >> 16
}
fn packet(t: &Index<'_>, i: usize) -> Chain {
    let s = t.chain(i, t.p.ops.len());
    let n = s
        .slice()
        .iter()
        .enumerate()
        .take_while(|(k, x)| **x == i + k)
        .count();
    s.prefix(n)
}
fn reads(o: Op, v: usize) -> bool {
    o.a == v || o.b == v
}
#[derive(Clone, Copy)]
struct Capture {
    load: usize,
    op: Chain,
}
struct Group {
    b: usize,
    axis: usize,
    head: Vec<Chain>,
    captures: Vec<Capture>,
    births: Vec<usize>,
    turn: Option<Turn>,
}
impl Group {
    fn gather(t: &Index<'_>, b: usize, c: &Config) -> Option<Self> {
        let p = t.p;
        let id = N + b;
        let a = axis(t, id);
        if a & c.axis == 0 || p.tiers[id] > c.collapse_tier || !(3..=9).contains(&t.lives[id].2) {
            return None;
        }
        let mut g = Self {
            b,
            axis: a,
            head: vec![],
            captures: vec![],
            births: vec![],
            turn: None,
        };
        let mut i = b + 1;
        while i < t.lives[id].1 {
            if i >= p.ops.len() || i - b > W {
                return None;
            }
            let o = p.ops[i];
            if o.code == Code::Copy && axis(t, N + i) == a && o.a != id {
                g.births.push(i);
                i += 1;
            } else if o.code == Code::Mul && reads(o, id) {
                let item = packet(t, i);
                g.head.push(item);
                i = item.last() + 1;
            } else {
                return None;
            }
        }
        let stop = p.ops.len().min(b + W);
        while i + 2 < stop && g.captures.len() < 7 {
            if p.ops[i].code != Code::Copy || axis(t, N + i) != 3 - a {
                break;
            }
            let load = i;
            let mut j = i + 1;
            if p.ops[j].code == Code::Copy && p.ops[j].a == N + load {
                j += 1
            }
            let initial = g.births.len();
            while j < stop && p.ops[j].code == Code::Copy && axis(t, N + j) == a {
                g.births.push(j);
                j += 1;
            }
            if j == stop || p.ops[j].code != Code::Mul || !reads(p.ops[j], N + load) {
                g.births.truncate(initial);
                break;
            }
            let op = packet(t, j);
            if op.last() >= stop {
                g.births.truncate(initial);
                break;
            }
            g.captures.push(Capture { load, op });
            i = op.last() + 1;
        }
        if g.captures.is_empty() {
            return None;
        }
        if c.drain_turn > 0 {
            g.turn = Some(Turn::gather(t, &g, c)?);
        }
        Some(g)
    }
}
struct Reduction {
    lo: usize,
    hi: usize,
    head: usize,
    adds: Vec<usize>,
    prior: Vec<usize>,
    hits: Vec<usize>,
    count: usize,
}
impl Reduction {
    fn gather(t: &Index<'_>, g: &Group, c: &Config, head: usize, count: usize) -> Option<Self> {
        let label = term(t, g.head[head].head());
        let mut ops = vec![g.head[head]];
        let mut hits = vec![];
        for (i, p) in g.captures[..count].iter().enumerate() {
            if term(t, p.op.head()) == label {
                ops.push(p.op);
                hits.push(i)
            }
        }
        if hits.is_empty() || hits.last() != Some(&(count - 1)) {
            return None;
        }
        let hi = g.captures[count - 1].op.last() + 1;
        let mut adds = vec![];
        let mut prior = vec![];
        for op in &ops {
            for &i in op.slice().iter().skip(1) {
                adds.push(i);
                let r = t.p.ops[i];
                for v in [r.a, r.b] {
                    if v < N + g.b {
                        prior.push(v)
                    }
                }
            }
        }
        if adds.len() + 1 != prior.len() + ops.len() || prior.is_empty() {
            return None;
        }
        let out = *adds.last()?;
        for op in &ops {
            for &i in op.slice() {
                if t.lives[N + i].2 != 1 || (t.lives[N + i].1 > hi) != (i == out) {
                    return None;
                }
            }
        }
        prior.sort_unstable_by_key(|&id| std::cmp::Reverse(id));
        let lo = prior
            .iter()
            .filter_map(|id| id.checked_sub(N))
            .filter(|&j| j >= g.b.saturating_sub(c.prior))
            .min()
            .unwrap_or(g.b);
        let lo = g.turn.as_ref().map_or(lo, |t| lo.min(t.start));
        (hi - lo <= W).then_some(Self {
            lo,
            hi,
            head,
            adds,
            prior,
            hits,
            count,
        })
    }
}

struct Run<'a, 'b> {
    t: &'a Index<'b>,
    c: &'a Config,
    e: &'a mut Engine,
    g: Vec<Op>,
    target: i32,
    out: Work,
}
pub(super) struct Work {
    pub best: Option<Patch>,
    pub pairs: usize,
    pub tried: usize,
}

impl Run<'_, '_> {
    fn attempt(&mut self, g: &Group, r: &Reduction, pivot: usize, first: usize, style: usize) {
        let t = self.t;
        let (lo, hi) = (r.lo, r.hi);
        self.g[lo..hi].copy_from_slice(&t.p.ops[lo..hi]);
        let mut ids = Vec::with_capacity(W);
        ids.extend(lo..=g.b);
        let x = g.head[r.head].head();
        for (i, p) in g.head.iter().enumerate() {
            if i != r.head && i != pivot && p.len > 1 {
                ids.extend_from_slice(p.slice())
            }
        }
        if style & 1 == 0 {
            ids.push(x)
        }
        for k in 0..g.head.len() {
            let i = if style & 2 == 0 {
                g.head.len() - k - 1
            } else {
                k
            };
            if i != r.head && i != pivot && g.head[i].len == 1 {
                ids.push(g.head[i].head())
            }
        }
        if style & 1 != 0 {
            ids.push(x)
        }
        ids.extend_from_slice(g.head[pivot].slice());
        let mut order = vec![first];
        order.extend((0..r.count).filter(|&j| !r.hits.contains(&j)));
        order.extend(r.hits.iter().copied().filter(|&j| j != first));
        let mut sum = N + x;
        let mut done = 0;
        let mut prior = r.prior.clone();
        if style & 4 != 0 {
            prior.reverse()
        }
        let mut pending = g
            .births
            .iter()
            .copied()
            .filter(|&i| i < hi)
            .collect::<Vec<_>>();
        let mut joins = 0;
        for i in order {
            let u = g.captures[i];
            ids.push(u.load);
            if t.p.ops[u.load + 1].code == Code::Copy && t.p.ops[u.load + 1].a == N + u.load {
                ids.push(u.load + 1)
            }
            pending.retain(|&b| {
                if reads(t.p.ops[u.op.head()], N + b) {
                    ids.push(b);
                    false
                } else {
                    true
                }
            });
            if !r.hits.contains(&i) {
                ids.extend_from_slice(u.op.slice());
                continue;
            }
            joins += 1;
            ids.push(u.op.head());
            let mut add = |v: usize| {
                let j = r.adds[done];
                self.g[j] = Op {
                    code: Code::Add,
                    a: sum,
                    b: v,
                };
                ids.push(j);
                sum = N + j;
                done += 1;
            };
            add(N + u.op.head());
            if joins == if style & 8 == 0 { 1 } else { r.hits.len() } {
                for &v in &prior {
                    add(v)
                }
            }
        }
        ids.extend(pending);
        debug_assert_eq!(done, r.adds.len());
        if ids.len() != hi - lo {
            return;
        }
        let mut plan = Plan {
            left: g.head[r.head],
            right: g.captures[first].op,
            extra: Some(g.head[pivot]),
            double: None,
            source: t.p.ops[g.b].a,
            plain: true,
            rotate: false,
            closed: true,
            split: 136 + g.axis,
            gap: g.b,
            invert: false,
            offset: 0,
        };
        let orders = g
            .turn
            .as_ref()
            .map_or(&[][..], |turn| turn.prefixes.as_slice());
        if let Some(turn) = &g.turn {
            if self.c.drain_mode & 1 == 0 {
                turn.exchange(g.b, &mut self.g);
            }
            plan.split = 140 + g.axis + (self.c.drain_mode & 1) * 4;
        }
        for order in orders
            .iter()
            .map(Vec::as_slice)
            .chain(g.turn.is_none().then_some(&[][..]))
        {
            if let Some(turn) = &g.turn {
                ids[turn.start + 1 - lo..g.b - lo].copy_from_slice(order);
            }
            self.out.tried += 1;
            if let Some(q) =
                self.e
                    .splice(t, plan, self.target, self.c.nodes, (lo, hi, &ids), &self.g)
            {
                self.target = q.saving + 1;
                self.out.best = Some(q);
            }
        }
    }
    fn probe(&mut self, g: &Group, r: &Reduction) {
        self.out.pairs += 1;
        let start = self.out.tried;
        let budget = self.c.drain * g.turn.as_ref().map_or(1, |t| t.prefixes.len());
        for style in 0..16 {
            if style & 8 != 0 && r.hits.len() == 1 || style & 4 != 0 && r.prior.len() == 1 {
                continue;
            }
            for &first in r.hits.iter().rev() {
                for add in [true, false] {
                    for i in 0..g.head.len() {
                        if i == r.head || (g.head[i].len > 1) != add {
                            continue;
                        }
                        self.attempt(g, r, i, first, style);
                        if self.out.tried - start >= budget {
                            return;
                        }
                    }
                }
            }
        }
    }
}
pub(super) fn search(t: &Index<'_>, e: &mut Engine, c: &Config, target: i32) -> Work {
    let p = t.p;
    e.activate(p, None);
    let mut run = Run {
        t,
        e,
        c,
        g: p.ops.clone(),
        target,
        out: Work {
            pairs: 0,
            tried: 0,
            best: None,
        },
    };
    for (b, o) in p.ops.iter().enumerate() {
        if o.code != Code::Copy || !(c.low..c.high).contains(&t.rank[b]) {
            continue;
        }
        let Some(g) = Group::gather(t, b, c) else {
            continue;
        };
        for n in (1..=g.captures.len()).rev() {
            for j in 0..g.head.len() {
                if let Some(r) = Reduction::gather(t, &g, c, j, n) {
                    run.probe(&g, &r)
                }
            }
        }
    }
    run.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    #[test]
    fn captured_inputs_can_trade_places_without_changing_the_output() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let c = Config {
            axis: 3,
            drain: 8,
            collapse_tier: 4,
            ..Config::default()
        };
        let r = search(&t, &mut Engine::new(&p, c.loan), &c, -24);
        assert!(r.tried > 0);
        let q = r.best.unwrap().apply(&p).unwrap();
        assert_eq!(q.ops.len(), p.ops.len());
        assert!(q.verify().unwrap() <= p.score() + 24);
    }
}
