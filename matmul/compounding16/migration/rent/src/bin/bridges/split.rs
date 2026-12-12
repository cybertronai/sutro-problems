//! Split a B lifetime into an inexpensive prefix serving three rows
//! and a later copy carrying the remaining reads. Reassociate the
//! neighboring reductions jointly, optionally reversing the adjacent
//! A crossing into this column.
use super::{Code, Config, Engine, Index, Patch, Plan, N, W};
use sutro16::Op;

#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
    pub(super) x: usize, // multiplication reading the prospective split
    pub(super) y: usize, // other multiplication in this reduction
    pub(super) inner: Option<(usize, usize)>, // first sum and old partial
    pub(super) out: usize,
}

pub(super) fn row(t: &Index<'_>, x: usize, base: usize) -> Option<Row> {
    let p = t.p;
    let near = |v: usize| v >= N + base;
    let product = |v: usize| near(v) && p.ops[v - N].code == Code::Mul;
    let mut simple = None;
    let chain = t.chain(x, (x + 32).min(p.ops.len()));
    for &out in chain.slice().iter().skip(1).take(2) {
        let op = p.ops[out];
        for (u, v) in [(op.a, op.b), (op.b, op.a)] {
            if u == N + x && product(v) {
                simple = Some(Row {
                    x,
                    y: v - N,
                    inner: None,
                    out,
                });
            }
            if !near(u) || p.ops[u - N].code != Code::Add || t.lives[u].2 != 1 {
                continue;
            }
            let n = p.ops[u - N];
            let terms = [n.a, n.b, v];
            let mut other = terms.into_iter().filter(|&id| id != N + x);
            let a = other.next()?;
            let b = other.next()?;
            if other.next().is_some() {
                continue;
            }
            for (w, old) in [(a, b), (b, a)] {
                if product(w) && !product(old) && t.lives[w].2 == 1 {
                    return Some(Row {
                        x,
                        y: w - N,
                        inner: Some((u - N, old)),
                        out,
                    });
                }
            }
        }
    }
    simple
}
struct Group {
    lo: usize,
    hi: usize,
    entry: usize,
    data: [Row; 3],
    /// Leading chain ending just before the broad B copy.
    swap: Option<(usize, usize)>,
    head: Vec<usize>,
    tail: Vec<usize>,
}
fn locate(t: &Index<'_>, entry: usize, c: &Config) -> Option<Group> {
    let p = t.p;
    let source = N + entry;
    let raw = |v: usize| t.tags[v] as usize % N;
    if t.tags[source] >> 31 == 0
        || raw(source) < 256
        || p.tiers[source] < 2
        || p.tiers[source] > c.split_tier
        || t.lives[source].2 <= 3
    {
        return None;
    }
    let mut early = (entry + 1..(entry + c.reach + 1).min(p.ops.len())).filter(|&s| {
        let op = p.ops[s];
        op.code == Code::Mul && [op.a, op.b].contains(&source)
    });
    let base = entry.saturating_sub(c.prior);
    let mut data = [
        row(t, early.next()?, base)?,
        row(t, early.next()?, base)?,
        row(t, early.next()?, base)?,
    ];
    data.sort_unstable_by_key(|r| r.y);
    let prior = data[0].y;
    if prior >= entry || data[1].y <= entry {
        return None;
    }
    let mut lo = prior;
    let mut hi = entry + 1;
    let mut held = vec![entry];
    for r in data {
        held.extend([r.x, r.y, r.out]);
        if let Some((a, _)) = r.inner {
            held.push(a);
        }
        hi = hi.max(r.out + 1);
    }
    let a = p.ops[prior];
    let (a, b) = if raw(a.a) < 256 {
        (a.a, a.b)
    } else {
        (a.b, a.a)
    };
    let intro = t.lives[b].0.saturating_sub(1);
    let mut swap = None;
    if p.tiers[a] == 1
        && t.lives[a].0 < intro
        && intro < prior
        && intro >= base
        && p.ops[intro].code == Code::Copy
    {
        if let Some(prev) = (t.lives[a].0.max(base)..intro).rev().find(|&v| {
            let op = p.ops[v];
            op.code == Code::Mul && [op.a, op.b].contains(&a)
        }) {
            if (prev + 1..intro).all(|k| {
                p.ops[k].code == Code::Add && [p.ops[k].a, p.ops[k].b].contains(&(N + k - 1))
            }) {
                swap = Some((prev, intro));
                lo = prev;
                held.extend(prev..=intro);
            }
        }
    }
    held.sort_unstable();
    if held.windows(2).any(|p| p[0] == p[1]) || held[0] < lo || hi - lo + 1 > W {
        return None;
    }
    let mut head = vec![];
    let mut tail = vec![];
    for x in lo..hi {
        if !held.contains(&x) {
            if x < entry {
                head.push(x);
            } else {
                tail.push(x);
            }
        }
    }
    Some(Group {
        lo,
        hi,
        entry,
        data,
        swap,
        head,
        tail,
    })
}
fn add(a: usize, b: usize) -> Op {
    Op {
        code: Code::Add,
        a,
        b,
    }
}
impl Row {
    // Orientation 0 joins products first. Orientations 1 and 2 add
    // the old partial to x or y first respectively.
    pub(super) fn rewrite(self, graph: &mut [Op], mode: usize, alias: usize, source: usize) {
        let op = &mut graph[self.x];
        if op.a == source {
            op.a = alias;
        } else {
            debug_assert_eq!(op.b, source);
            op.b = alias;
        }
        if let Some((inner, old)) = self.inner {
            let x = N + self.x;
            let y = N + self.y;
            let (a, b, last) = match mode {
                1 => (x, old, y),
                2 => (y, old, x),
                _ => (x, y, old),
            };
            graph[inner] = add(a, b);
            graph[self.out] = add(N + inner, last);
        }
    }
    pub(super) fn first(self, order: &mut Vec<usize>, mode: usize, x: bool) {
        order.push(if x { self.x } else { self.y });
        if let Some((a, _)) = self.inner {
            if mode == if x { 1 } else { 2 } {
                order.push(a);
            }
        }
    }
    pub(super) fn finish(self, order: &mut Vec<usize>, mode: usize, x: bool) {
        order.push(if x { self.x } else { self.y });
        if let Some((a, _)) = self.inner {
            if mode != if x { 2 } else { 1 } {
                order.push(a);
            }
        }
        order.push(self.out);
    }
}
impl Group {
    fn emit(
        &self,
        order: &mut Vec<usize>,
        rows: [Row; 3],
        modes: [usize; 3],
        invert: bool,
        place: usize,
    ) {
        order.clear();
        let [h, y, z] = rows;
        let [a, b, d] = modes;
        if let Some((prev, intro)) = self.swap {
            if invert {
                order.push(intro);
                h.first(order, a, false);
                order.extend(prev..intro);
            } else {
                order.extend(prev..=intro);
                h.first(order, a, false);
            }
        } else {
            h.first(order, a, false);
        }
        order.extend_from_slice(&self.head);
        y.first(order, b, false);
        order.push(self.hi);
        if place == 0 {
            order.push(self.entry);
        }
        y.finish(order, b, true);
        if place == 1 {
            order.push(self.entry);
        }
        z.first(order, d, true);
        if place == 2 {
            order.push(self.entry);
        }
        h.finish(order, a, true);
        if place == 3 {
            order.push(self.entry);
        }
        z.finish(order, d, false);
        order.extend_from_slice(&self.tail);
    }
}
pub struct Work {
    pub best: Option<Patch>,
    pub pairs: usize,
    pub tried: usize,
    pub offers: usize,
}
pub fn search(t: &Index<'_>, e: &mut Engine, c: &Config, mut target: i32) -> Result<Work, String> {
    let p = t.p;
    let mut groups = vec![];
    for (entry, op) in p.ops.iter().enumerate() {
        if op.code != Code::Copy || t.rank[entry] < c.low || t.rank[entry] >= c.high {
            continue;
        }
        if let Some(g) = locate(t, entry, c) {
            groups.push(g);
        }
    }
    let routes = super::remote::collect(p, c, groups.iter().map(|g| (g.lo, g.hi)).collect())?;
    let mut work = Work {
        pairs: groups.len(),
        tried: 0,
        offers: routes.values().map(Vec::len).sum(),
        best: None,
    };
    let mut graph = p.ops.clone();
    graph.push(p.ops[0]);
    let mut order = Vec::with_capacity(W);
    for g in groups {
        let mut count = 0;
        let source = N + g.entry;
        let alias = N + g.hi;
        let offers = routes.get(&(g.lo, g.hi));
        'variants: for &a in &[0, 2, 1] {
            for &b in &[2, 0, 1] {
                for &d in &[0, 1, 2] {
                    let modes = [a, b, d];
                    for permute in [false, true] {
                        let mut rows = g.data;
                        if permute {
                            rows.swap(1, 2);
                        }
                        if rows
                            .iter()
                            .zip(modes)
                            .any(|(r, m)| r.inner.is_none() && m != 0)
                        {
                            continue;
                        }
                        let plan = Plan {
                            left: t.chain(rows[1].x, 0),
                            right: t.chain(rows[0].x, 0),
                            extra: Some(t.chain(rows[2].x, 0)),
                            double: None,
                            source,
                            plain: false,
                            rotate: false,
                            closed: false,
                            split: 3,
                            gap: g.entry,
                            invert: false,
                            offset: 0,
                        };
                        graph[g.lo..g.hi].copy_from_slice(&p.ops[g.lo..g.hi]);
                        graph[g.hi] = p.ops[g.entry];
                        graph[g.entry] = Op {
                            code: Code::Copy,
                            a: alias,
                            b: alias,
                        };
                        for (r, mode) in rows.iter().zip(modes) {
                            r.rewrite(&mut graph, mode, alias, source);
                        }
                        for invert in [true, false] {
                            if invert && g.swap.is_none() {
                                continue;
                            }
                            for place in [2, 1, 0, 3] {
                                g.emit(&mut order, rows, modes, invert, place);
                                if order.len() != g.hi - g.lo + 1 {
                                    continue;
                                }
                                for offer in std::iter::once(None)
                                    .chain(offers.into_iter().flatten().map(Some))
                                {
                                    e.activate(p, offer);
                                    work.tried += 1;
                                    if let Some(q) = e.schedule_graph(
                                        t,
                                        plan,
                                        target,
                                        c.nodes,
                                        (g.lo, &order),
                                        &graph,
                                    ) {
                                        target = q.saving + 1;
                                        work.best = Some(q);
                                    }
                                }
                                count += 1;
                                if count == c.split {
                                    break 'variants;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(work)
}
