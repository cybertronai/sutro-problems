//! Swap products without exchanging every other operation of both rows.
//! The selected products trade raw operands and output identities.
//! A separate inventory for each output chooses the add and copy events
//! to consume its terms. The final inventory is bijected to the original
//! outgoing identities, so no later instruction needs to change.
use super::{classify, Code, Config, Engine, Index, Op, Plan, Role, Scratch, Work, N, W};
#[path = "share.rs"]
mod share;
#[derive(Clone, Copy)]
struct Event {
    pos: usize,
    op: Op,
    old: usize,
}
struct Inventory {
    start: [Vec<usize>; 2],
    stop: [Vec<usize>; 2],
    free: Vec<usize>,
    jobs: Vec<Event>,
    adds: [usize; 2],
    options: Vec<[u8; W]>,
}
impl Inventory {
    fn new(t: &Index<'_>, role: Role, lo: usize, hi: usize) -> Option<Self> {
        let p = t.p;
        let mut r = Self {
            start: Default::default(),
            stop: Default::default(),
            free: vec![],
            jobs: vec![],
            adds: [0; 2],
            options: vec![],
        };
        for i in lo..hi {
            let tag = t.tags[N + i];
            if tag >> 31 != 0 {
                continue;
            }
            let Some((old, _)) = role.key(tag) else {
                continue;
            };
            let op = p.ops[i];
            if t.lives[N + i].2 != 1 {
                return None;
            }
            if t.lives[N + i].1 > hi {
                r.stop[old].push(N + i)
            } else {
                r.free.push(N + i)
            }
            if op.code != Code::Mul {
                if op.code == Code::Add {
                    r.adds[old] += 1;
                }
                for v in [op.a, op.b]
                    .into_iter()
                    .take(if op.code == Code::Copy { 1 } else { 2 })
                {
                    if v < N + lo {
                        if t.lives[v].2 != 1 {
                            return None;
                        }
                        r.start[old].push(v);
                    }
                }
            }
            r.jobs.push(Event { pos: i, op, old });
        }
        Some(r)
    }
    fn enumerate(&mut self, changed: u64, lo: usize, limit: usize) {
        self.options.clear();
        let mut order = [0u8; W];
        let counts = [self.start[0].len(), self.start[1].len()];
        let mut solver = Orders {
            jobs: &self.jobs,
            changed,
            lo,
            limit,
            budget: limit * W * 8,
            found: &mut self.options,
        };
        solver.visit(0, counts, self.adds, &mut order);
    }
}
struct Orders<'a> {
    jobs: &'a [Event],
    changed: u64,
    lo: usize,
    limit: usize,
    budget: usize,
    found: &'a mut Vec<[u8; W]>,
}
impl Orders<'_> {
    fn visit(
        &mut self,
        at: usize,
        mut counts: [usize; 2],
        remaining: [usize; 2],
        order: &mut [u8; W],
    ) {
        if self.budget == 0 {
            return;
        }
        self.budget -= 1;
        if at == self.jobs.len() {
            if remaining == [0, 0] {
                self.found.push(*order);
            }
            return;
        }
        let event = self.jobs[at];
        if event.op.code == Code::Mul {
            let d = event.old ^ ((self.changed >> (event.pos - self.lo)) as usize & 1);
            counts[d] += 1;
            order[at] = d as u8;
            self.visit(at + 1, counts, remaining, order);
            return;
        }
        let k = usize::from(event.op.code == Code::Add);
        for d in [event.old ^ 1, event.old] {
            if self.found.len() >= self.limit {
                break;
            }
            if counts[d] <= k || remaining[d] < k {
                continue;
            }
            let mut next = counts;
            let mut left = remaining;
            next[d] -= k;
            left[d] -= k;
            order[at] = d as u8;
            self.visit(at + 1, next, left, order);
        }
    }
}
fn source(t: &Index<'_>, axis: usize, i: usize) -> usize {
    let o = t.p.ops[i];
    if classify(t.tags[o.a], axis).is_some() {
        o.a
    } else {
        o.b
    }
}
fn consume(t: &Index<'_>, values: &mut Vec<usize>, lo: usize, mode: usize) -> usize {
    let key = |v: usize| {
        let incoming = v < N + lo;
        let when = if incoming { t.lives[v].1 } else { v - N };
        let group = match mode % 4 {
            0 | 3 => usize::from(!incoming),
            1 => usize::from(incoming),
            _ => 0,
        };
        let rank = if mode % 4 == 3 || (mode % 4 == 1 && !incoming) {
            usize::MAX - when
        } else {
            when
        };
        (group, rank, v)
    };
    let best = (0..values.len()).min_by_key(|&j| key(values[j])).unwrap();
    values.swap_remove(best)
}
struct Span {
    role: Role,
    lo: usize,
    hi: usize,
    x: usize,
    y: usize,
}
impl Span {
    fn wire(
        &self,
        t: &Index<'_>,
        s: &mut Scratch,
        data: &Inventory,
        swap: &[usize; W],
        order: &[u8; W],
        mode: usize,
    ) -> Option<u64> {
        let (lo, hi) = (self.lo, self.hi);
        let mut live = data.start.clone();
        let mut ops = Vec::with_capacity(data.jobs.len());
        for (j, e) in data.jobs.iter().enumerate() {
            let d = order[j] as usize;
            let mut op = e.op;
            if op.code == Code::Mul {
                let v = swap[e.pos - lo];
                if v != usize::MAX {
                    if classify(t.tags[op.a], self.role.axis).is_some() {
                        op.a = v;
                    } else {
                        op.b = v;
                    }
                }
            } else {
                op.a = consume(t, &mut live[d], lo, mode);
                op.b = if op.code == Code::Copy {
                    op.a
                } else {
                    consume(t, &mut live[d], lo, mode)
                };
            }
            live[d].push(N + e.pos);
            ops.push(op);
        }
        for (d, out) in live.iter_mut().enumerate() {
            if out.len() != data.stop[d].len() || out.iter().any(|&v| v < N + lo) {
                return None;
            }
            out.sort_unstable();
            if mode & 4 != 0 {
                out.reverse();
            }
        }
        // Give every live result an old outgoing id of the correct dot.
        // All other arithmetic ids here have just one local reader.
        let mut taken = 0u64;
        for (out, slots) in live.iter().zip(&data.stop) {
            for (&v, &id) in out.iter().zip(slots) {
                s.map[v] = id;
                taken |= 1u64 << (v - N - lo);
            }
        }
        let mut unused = data.free.iter();
        for e in &data.jobs {
            if taken >> (e.pos - lo) & 1 == 0 {
                s.map[N + e.pos] = *unused.next().unwrap();
            }
        }
        s.order.clear();
        s.order.extend((lo..hi).map(|i| s.map[N + i] - N));
        s.graph[lo..hi].copy_from_slice(&t.p.ops[lo..hi]);
        let mut hash = 0u64;
        for (e, mut op) in data.jobs.iter().zip(ops) {
            let pos = s.map[N + e.pos] - N;
            if op.code != Code::Mul {
                op.a = s.map[op.a];
                op.b = s.map[op.b];
            }
            s.graph[pos] = op;
            hash = hash
                .wrapping_mul(0x100000001b3)
                .wrapping_add(pos as u64 | (op.a as u64) << 16 | (op.b as u64) << 32);
        }
        for e in &data.jobs {
            s.map[N + e.pos] = N + e.pos;
        }
        Some(hash)
    }
}
impl Span {
    fn run(&self, t: &Index<'_>, c: &Config, search: &mut Scanner<'_>) {
        let (lo, hi) = (self.lo, self.hi);
        if hi - lo + usize::from(c.roles.relay > 0) > W {
            return;
        }
        search.work.closed += 1;
        let mut role = self.role;
        let Some(mut data) = Inventory::new(t, role, lo, hi) else {
            return;
        };
        let mut pairs = vec![(self.x, self.y)];
        if c.roles.width > 1 {
            let mut first = [usize::MAX; 16];
            for e in &data.jobs {
                if e.op.code != Code::Mul || e.pos == self.x || e.pos == self.y {
                    continue;
                }
                let k = (t.tags[N + e.pos] as u16).trailing_zeros() as usize;
                if first[k] == usize::MAX {
                    first[k] = e.pos;
                } else {
                    pairs.push((first[k], e.pos));
                }
            }
        }
        let mut changed = 0u64;
        let mut swap = [usize::MAX; W];
        for &(x, y) in pairs.iter().take(c.roles.width) {
            let donor = source(t, role.axis, y);
            if t.lives[donor].0 > x {
                continue;
            }
            changed |= (1u64 << (x - lo)) | (1u64 << (y - lo));
            swap[x - lo] = donor;
            swap[y - lo] = source(t, role.axis, x);
            role.mask |= t.tags[N + x] & 0xffff;
            data.enumerate(changed, lo, c.roles.weave);
            if data.options.is_empty() {
                continue;
            }
            search.work.paired += 1;
            let plan = Plan {
                left: t.chain(self.x, 0),
                right: t.chain(self.y, 0),
                source: donor,
                gap: lo,
                plain: true,
                rotate: false,
                closed: true,
                split: 16 + role.axis,
                extra: None,
                double: None,
                invert: false,
                offset: 0,
            };
            let mut seen = vec![];
            'mode: for mode in 0..8 {
                for labels in &data.options {
                    let Some(hash) = self.wire(t, &mut search.scratch, &data, &swap, labels, mode)
                    else {
                        continue;
                    };
                    if seen.contains(&hash) {
                        continue;
                    }
                    seen.push(hash);
                    if c.roles.relay > 0 {
                        search.scratch.extend(
                            (t, search.engine, c),
                            role,
                            plan,
                            (lo, hi),
                            &mut search.work,
                            &mut search.target,
                        );
                    } else {
                        search.scratch.place(
                            (t, search.engine, c),
                            role,
                            plan,
                            (lo, hi),
                            &mut search.work,
                            &mut search.target,
                        );
                    }
                    if seen.len() >= c.roles.weave {
                        break 'mode;
                    }
                }
            }
        }
    }
}
struct Scanner<'a> {
    scratch: Scratch,
    engine: &'a mut Engine,
    work: Work,
    target: i32,
}
pub(super) fn search(t: &Index<'_>, e: &mut Engine, c: &Config, target: i32) -> Work {
    if c.roles.share > 0 {
        return share::search(t, e, c, target);
    }
    e.activate(t.p, None);
    let mut search = Scanner {
        scratch: Scratch::new(t),
        engine: e,
        work: Work::default(),
        target,
    };
    let p = t.p;
    let n = p.ops.len();
    let relay = c.roles.relay;
    let mate = |v: usize, j: usize| {
        let o = p.ops[j];
        o.code == Code::Mul && (o.a == v || o.b == v)
    };
    for axis in 1..=2 {
        if c.roles.axis & axis == 0 {
            continue;
        }
        for x in 0..n {
            if p.ops[x].code != Code::Mul || t.rank[x] < c.low || t.rank[x] >= c.high {
                continue;
            }
            let tx = t.tags[N + x];
            let (a, col) = classify(tx, axis).unwrap();
            let u = source(t, axis, x);
            for y in x + 1..(x + W).min(n) {
                if p.ops[y].code != Code::Mul {
                    continue;
                }
                let ty = t.tags[N + y];
                if tx as u16 != ty as u16 {
                    continue;
                }
                let (b, other) = classify(ty, axis).unwrap();
                if col != other || a == b {
                    continue;
                }
                let v = source(t, axis, y);
                if t.lives[v].0 > x {
                    continue;
                }
                let left = relay == 0
                    || p.tiers[v] >= 3 && (x.saturating_sub(relay)..x).any(|j| mate(v, j));
                let right = relay == 0
                    || p.tiers[u] >= 3 && (y + 1..(y + 1 + relay).min(n)).any(|j| mate(u, j));
                if !left && !right {
                    continue;
                }
                let role = Role {
                    axis,
                    lines: [a, b, 16],
                    n: 2,
                    step: 1,
                    mask: 1 << col,
                };
                let mut span = Span {
                    role,
                    lo: x,
                    hi: y + 1,
                    x,
                    y,
                };
                span.run(t, c, &mut search);
                let belongs = |i: usize| role.key(t.tags[N + i]).is_some();
                if left {
                    for j in (y + 1..(x + W).min(n))
                        .filter(|&j| belongs(j))
                        .take(c.roles.edges)
                    {
                        span.hi = j + 1;
                        span.run(t, c, &mut search);
                    }
                }
                if right {
                    span.hi = y + 1;
                    for j in ((y + 1).saturating_sub(W)..x)
                        .rev()
                        .filter(|&j| belongs(j))
                        .take(c.roles.edges)
                    {
                        span.lo = j;
                        span.run(t, c, &mut search);
                    }
                }
            }
        }
    }
    search.work
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    #[test]
    fn varying_the_reduction_labels_preserves_all_terms() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let trace = Index::new(&p).unwrap();
        let mut c = Config {
            high: 256,
            ..Config::default()
        };
        c.roles.weave = 6;
        c.roles.width = 2;
        c.roles.edges = 3;
        c.roles.axis = 3;
        let mut count = 0;
        for relay in [0, 4, 8] {
            c.roles.relay = relay;
            let r = search(&trace, &mut Engine::new(&p, c.loan), &c, 0);
            assert!(r.tried > 0);
            if let Some(q) = r.best {
                let next = q.apply(&p).unwrap();
                assert!(next.verify().unwrap() <= p.score());
                assert_ne!(next.ops, p.ops);
                count += 1;
            }
        }
        assert!(count > 0);
    }
}
