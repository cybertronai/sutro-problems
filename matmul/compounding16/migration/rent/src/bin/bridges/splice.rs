//! Replace a chain of local B copies by a single cheap carrier. A
//! newly shared A input straddles the transition from the preceding
//! column. Existing shared A reads and neighboring reductions may
//! reverse order to release a slot for each new incoming product.
use super::{
    engine::Chain,
    split::{self, Row},
    Code, Config, Engine, Index, Patch, Plan, N, W,
};
use sutro16::Op;

fn inputs(t: &Index<'_>, i: usize) -> (usize, usize) {
    let op = t.p.ops[i];
    if t.tags[op.a] as usize % N < 256 {
        (op.a, op.b)
    } else {
        (op.b, op.a)
    }
}
struct Link {
    alias: usize,
    prev: Chain,
    row: Row,
}
struct Body {
    lo: usize,
    hi: usize,
    entry: usize,
    broad: usize,
    source: usize,
    new: Link,
    old: Vec<Link>,
    paired: Vec<Row>,
    open: Vec<usize>,
    prefix: Vec<usize>,
    rest: Vec<usize>,
}
fn locate(t: &Index<'_>, c: &Config, entry: usize, pick: usize) -> Option<Body> {
    let p = t.p;
    let src = N + entry;
    if t.tags[src] >> 31 == 0 || t.tags[src] as usize % N < 256 || p.tiers[src] > c.reverse_tier {
        return None;
    }
    let base = entry.saturating_sub(c.prior);
    let mut aliases = vec![src];
    let mut users = vec![];
    let mut hi = t.lives[src].1;
    let mut i = entry + 1;
    while i < hi {
        if hi > p.ops.len() || hi - entry > 36 {
            return None;
        }
        let op = p.ops[i];
        if aliases.contains(&op.a) || aliases.contains(&op.b) {
            if op.code == Code::Copy {
                aliases.push(N + i);
                hi = hi.max(t.lives[N + i].1);
            } else if op.code == Code::Mul {
                users.push(i);
            } else {
                return None;
            }
        }
        i += 1;
    }
    if aliases.len() < 2 && c.relax & 1 == 0 || users.len() < 2 || users.len() > 8 {
        return None;
    }
    if c.relax & 2 != 0 {
        while hi < p.ops.len()
            && p.ops[hi].code == Code::Add
            && users
                .iter()
                .any(|&v| t.tags[N + v] >> 16 == t.tags[N + hi] >> 16)
        {
            hi += 1;
        }
    }
    let mut open = vec![];
    let mut rows = vec![];
    for &x in &users {
        if t.lives[N + x].1 > hi {
            open.push(x);
            continue;
        }
        let row = split::row(t, x, base)?;
        if row.out >= hi || row.y < base || users.contains(&row.y) {
            return None;
        }
        rows.push(row);
    }
    if rows.is_empty() || rows.len() < 2 && c.relax & 4 == 0 || rows.len() > 5 {
        return None;
    }
    let fresh = rows
        .iter()
        .filter(|r| r.y >= entry || c.relax & 4 != 0)
        .nth(pick)?;
    let (a, b) = inputs(t, fresh.y);
    let broad = b.checked_sub(N)?;
    if broad < base
        || broad >= entry
        || p.ops[broad].code != Code::Copy
        || p.tiers[a] < c.splice_tier
    {
        return None;
    }
    let previous = |a: usize, stop: usize, skip: usize| -> Option<Chain> {
        let id = (base..stop)
            .rev()
            .find(|&v| v != skip && p.ops[v].code == Code::Mul && inputs(t, v).0 == a)?;
        let prior = t.chain(id, stop);
        let mut len = 1;
        while len < prior.len && prior.ids[len] == id + len {
            len += 1;
        }
        Some(prior.prefix(len))
    };
    let other = previous(a, if c.relax & 4 != 0 { entry } else { broad }, fresh.y)?;
    let mut lo = other.head();
    let mut old = vec![];
    let mut paired = vec![];
    let mut held = aliases.iter().map(|x| *x - N).collect::<Vec<_>>();
    held.push(broad);
    held.extend_from_slice(other.slice());
    for r in &rows {
        let (carrier, second) = inputs(t, r.y);
        if second != b {
            return None;
        }
        held.extend([r.x, r.y, r.out]);
        if let Some((sum, _)) = r.inner {
            held.push(sum);
        }
        if r.y == fresh.y {
            continue;
        }
        if r.y < entry {
            let alias = carrier.checked_sub(N)?;
            if alias < base || p.ops[alias].code != Code::Copy || t.lives[carrier].2 != 2 {
                return None;
            }
            let prev = previous(carrier, entry, r.y)?;
            held.push(alias);
            held.extend_from_slice(prev.slice());
            old.push(Link {
                alias,
                prev,
                row: *r,
            });
            lo = lo.min(alias);
        } else {
            paired.push(*r);
        }
    }
    held.extend_from_slice(&open);
    held.sort_unstable();
    if c.relax & 4 != 0 {
        lo = lo.min(*held.first()?);
    }
    if hi - lo + 1 > W || held[0] < lo || held.windows(2).any(|s| s[0] == s[1]) {
        return None;
    }
    let (prefix, rest): (Vec<_>, Vec<_>) = (lo..hi)
        .filter(|k| !held.contains(k))
        .partition(|&x| x < entry);
    if c.relax & 8 == 0 && (!prefix.is_empty() || !rest.is_empty()) {
        return None;
    }
    old.sort_by_key(|r| r.alias);
    let new = Link {
        alias: hi,
        prev: other,
        row: *fresh,
    };
    Some(Body {
        lo,
        hi,
        entry,
        broad,
        source: a,
        new,
        old,
        paired,
        open,
        prefix,
        rest,
    })
}
impl Body {
    fn connect(&self, t: &Index<'_>, graph: &mut [Op], modes: [usize; 3]) {
        let mut rewrite =
            |r: Row, mode: usize| r.rewrite(graph, mode, N + self.entry, inputs(t, r.x).1);
        rewrite(self.new.row, modes[0]);
        for x in &self.old {
            rewrite(x.row, modes[1]);
        }
        for &r in &self.paired {
            rewrite(r, modes[2]);
        }
        for &i in &self.open {
            let v = inputs(t, i).1;
            if graph[i].a == v {
                graph[i].a = N + self.entry;
            } else {
                graph[i].b = N + self.entry;
            }
        }
        graph[self.hi] = Op {
            code: Code::Copy,
            a: self.source,
            b: self.source,
        };
        for id in [self.new.prev.head(), self.new.row.y] {
            let v = &mut graph[id];
            if v.a == self.source {
                v.a = N + self.hi;
            } else {
                debug_assert_eq!(v.b, self.source);
                v.b = N + self.hi;
            }
        }
    }
    fn order(&self, ids: &mut Vec<usize>, modes: [usize; 3], style: usize) {
        ids.clear();
        ids.extend_from_slice(&self.prefix);
        let mut first = |r: &Link, mode: usize, invert: bool, load: bool| {
            ids.push(r.alias);
            if load {
                ids.push(self.broad);
            }
            if !invert {
                ids.extend_from_slice(r.prev.slice());
            }
            r.row.first(ids, mode, false);
            if invert {
                ids.extend_from_slice(r.prev.slice());
            }
        };
        first(&self.new, modes[0], style & 1 == 0, true);
        for x in &self.old {
            first(x, modes[1], style & 2 != 0, false);
        }
        ids.push(self.entry);
        ids.extend_from_slice(&self.rest);
        if style & 4 != 0 {
            ids.extend_from_slice(&self.open);
        }
        for x in &self.old {
            x.row.finish(ids, modes[1], true);
        }
        if style & 4 == 0 && style & 8 == 0 {
            ids.extend_from_slice(&self.open);
        }
        for &r in &self.paired {
            r.first(ids, modes[2], true);
        }
        if style & 4 == 0 && style & 8 != 0 {
            ids.extend_from_slice(&self.open);
        }
        self.new.row.finish(ids, modes[0], true);
        for &r in &self.paired {
            r.finish(ids, modes[2], false);
        }
    }
}
pub struct Work {
    pub best: Option<Patch>,
    pub pairs: usize,
    pub tried: usize,
}
pub fn search(t: &Index<'_>, e: &mut Engine, c: &Config, mut target: i32) -> Work {
    let p = t.p;
    let mut work = Work {
        best: None,
        pairs: 0,
        tried: 0,
    };
    e.activate(p, None);
    let mut graph = p.ops.clone();
    graph.push(p.ops[0]);
    let mut order = Vec::with_capacity(W);
    for (entry, op) in p.ops.iter().enumerate() {
        if op.code != Code::Copy || t.rank[entry] < c.low || t.rank[entry] >= c.high {
            continue;
        }
        for pick in 0..5 {
            let Some(g) = locate(t, c, entry, pick) else {
                continue;
            };
            work.pairs += 1;
            let mut count = 0;
            'layout: for style in 0..12 {
                if style & 2 != 0 && g.old.is_empty()
                    || style & 4 != 0 && g.open.is_empty()
                    || style & 8 != 0 && (g.paired.is_empty() || g.open.is_empty())
                {
                    continue;
                }
                for a in [1, 0, 2] {
                    if a != 0 && g.new.row.inner.is_none() {
                        continue;
                    }
                    for b in [2, 0, 1] {
                        if b != 0 && g.old.iter().all(|l| l.row.inner.is_none()) {
                            continue;
                        }
                        for d in [0, 1, 2] {
                            if d != 0 && g.paired.iter().all(|r| r.inner.is_none()) {
                                continue;
                            }
                            graph[g.lo..g.hi].copy_from_slice(&p.ops[g.lo..g.hi]);
                            g.connect(t, &mut graph, [a, b, d]);
                            g.order(&mut order, [a, b, d], style);
                            let plan = Plan {
                                left: g.new.prev,
                                right: t.chain(g.new.row.y, 0),
                                extra: Some(t.chain(g.entry, 0)),
                                double: None,
                                source: g.source,
                                plain: false,
                                closed: true,
                                rotate: false,
                                split: 0,
                                gap: g.broad,
                                invert: style & 1 == 0,
                                offset: style as i32,
                            };
                            work.tried += 1;
                            if let Some(q) =
                                e.splice(t, plan, target, c.nodes, (g.lo, g.hi, &order), &graph)
                            {
                                target = q.saving + 1;
                                work.best = Some(q);
                            }
                            count += 1;
                            if count == c.splice {
                                break 'layout;
                            }
                        }
                    }
                }
            }
        }
    }
    work
}
