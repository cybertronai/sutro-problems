//! Reconstruct complete short B columns. A row is either closed by an
//! incoming product, paired with a second local contraction, or left
//! open for a future crossing. Reserve the last B read for one row,
//! and delay selected partners until that tier can be overwritten.
use super::{split::Row, Code, Config, Engine, Index, Patch, Plan, N, W};
use sutro16::Op;

struct Body {
    source: usize,
    lo: usize,
    hi: usize,
    ready: Vec<Vec<usize>>,
    paired: Vec<Row>,
    open: Vec<usize>,
}
fn locate(t: &Index<'_>, entry: usize) -> Option<Body> {
    let p = t.p;
    let source = N + entry;
    let raw = t.tags[source];
    if p.tiers[source] != 1 || raw >> 31 == 0 || raw as usize % N < 256 {
        return None;
    }
    let (_, end, w) = t.lives[source];
    if !(3..=9).contains(&w) || end > p.ops.len() || end - entry > 40 {
        return None;
    }
    let mut ids = vec![];
    let mut labels = vec![];
    for i in entry + 1..end {
        let op = p.ops[i];
        if op.code == Code::Mul && [op.a, op.b].contains(&source) {
            ids.push(i);
            labels.push(t.tags[N + i] >> 16);
        }
    }
    let lo = *ids.first()?;
    if ids.len() < 3 || ids.last() != Some(&(end - 1)) {
        return None;
    }
    let mut hi = end;
    while hi < p.ops.len()
        && p.ops[hi].code != Code::Copy
        && labels.contains(&(t.tags[N + hi] >> 16))
    {
        hi += 1;
    }
    if hi - lo > W {
        return None;
    }
    let mut ready = vec![];
    let mut paired = vec![];
    let mut open = vec![];
    let mut count = 0;
    for (x, lab) in ids.into_iter().zip(labels) {
        let members = (lo..hi)
            .filter(|&i| t.tags[N + i] >> 16 == lab)
            .collect::<Vec<_>>();
        count += members.len();
        if members.len() == 1 {
            open.push(x);
            continue;
        }
        let other = members
            .iter()
            .copied()
            .find(|&v| v != x && p.ops[v].code == Code::Mul);
        let Some(y) = other else {
            if members[0] != x || members.iter().skip(1).any(|&v| p.ops[v].code != Code::Add) {
                return None;
            }
            ready.push(members);
            continue;
        };
        let adds = members
            .iter()
            .copied()
            .filter(|&v| p.ops[v].code == Code::Add)
            .collect::<Vec<_>>();
        let out = *adds.last()?;
        if members.len() != adds.len() + 2 || adds.len() > 2 {
            return None;
        }
        let mut leaves = adds
            .iter()
            .flat_map(|&v| [p.ops[v].a, p.ops[v].b])
            .filter(|&v| v != N + x && v != N + y && !adds.contains(&v.saturating_sub(N)));
        let inner = if adds.len() == 2 {
            let old = leaves.next()?;
            if leaves.next().is_some()
                || t.lives[N + adds[0]].1 != out + 1
                || t.lives[N + adds[0]].2 != 1
            {
                return None;
            }
            Some((adds[0], old))
        } else {
            if leaves.next().is_some() {
                return None;
            }
            None
        };
        paired.push(Row { x, y, inner, out });
    }
    if count != hi - lo || ready.is_empty() || paired.len() > 5 {
        return None;
    }
    ready.sort_by_key(|r| std::cmp::Reverse(r.len()));
    Some(Body {
        source,
        lo,
        hi,
        ready,
        paired,
        open,
    })
}
impl Body {
    fn emit(
        &self,
        order: &mut Vec<usize>,
        graph: &mut [Op],
        last: usize,
        bits: usize,
        style: usize,
    ) {
        order.clear();
        for (i, r) in self.ready.iter().enumerate() {
            if i != last {
                order.extend_from_slice(r);
            }
        }
        let shift = |row: usize| bits >> row & 1 != 0;
        for (i, r) in self.paired.iter().enumerate() {
            let wait = shift(i);
            let mode = if r.inner.is_none() {
                0
            } else if wait {
                usize::from(style & 4 != 0)
            } else {
                [2, 0, 1, 0][style % 4]
            };
            r.rewrite(graph, mode, self.source, self.source);
            if !wait {
                let first_x = style % 4 >= 2;
                r.first(order, mode, first_x);
                r.finish(order, mode, !first_x);
            }
        }
        order.extend_from_slice(&self.open);
        for (i, r) in self.paired.iter().enumerate() {
            if shift(i) {
                r.first(order, usize::from(style & 4 != 0), true);
            }
        }
        order.extend_from_slice(&self.ready[last]);
        for i in 0..self.paired.len() {
            let index = if style & 8 == 0 {
                i
            } else {
                self.paired.len() - 1 - i
            };
            if shift(index) {
                self.paired[index].finish(order, usize::from(style & 4 != 0), false);
            }
        }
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
    for (i, op) in p.ops.iter().enumerate() {
        if op.code != Code::Copy || t.rank[i] < c.low || t.rank[i] >= c.high {
            continue;
        }
        if let Some(g) = locate(t, i) {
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
    let mut order = Vec::with_capacity(W);
    for g in groups {
        let mut count = 0;
        let offers = routes.get(&(g.lo, g.hi));
        graph[g.lo..g.hi].copy_from_slice(&p.ops[g.lo..g.hi]);
        let active = g.paired.iter().any(|r| r.inner.is_some());
        let styles = if g.paired.is_empty() {
            vec![0]
        } else if active {
            (0..16).collect()
        } else {
            vec![0, 2, 8, 10]
        };
        'variants: for style in styles {
            for bits in 0..(1usize << g.paired.len()) {
                if style & 8 != 0 && bits.count_ones() < 2 {
                    continue;
                }
                for last in 0..g.ready.len() {
                    let plan = Plan {
                        left: t.chain(g.ready[last][0], 0),
                        right: t.chain(t.lives[g.source].1 - 1, 0),
                        extra: None,
                        double: None,
                        source: g.source,
                        gap: g.hi,
                        plain: true,
                        rotate: false,
                        closed: true,
                        split: 0,
                        invert: false,
                        offset: 0,
                    };
                    g.emit(&mut order, &mut graph, last, bits, style);
                    if order.len() != g.hi - g.lo {
                        continue;
                    }
                    for offer in std::iter::once(None).chain(offers.into_iter().flatten().map(Some))
                    {
                        e.activate(p, offer);
                        work.tried += 1;
                        if let Some(q) =
                            e.schedule_graph(t, plan, target, c.nodes, (g.lo, &order), &graph)
                        {
                            target = q.saving + 1;
                            work.best = Some(q);
                        }
                    }
                    count += 1;
                    if count == c.settle {
                        break 'variants;
                    }
                }
            }
        }
    }
    Ok(work)
}
