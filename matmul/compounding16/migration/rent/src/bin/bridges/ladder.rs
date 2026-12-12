//! Rebuild a B column with zero, one or two local copies after the
//! entering B load. A closing row may consume the cheap prefix, a
//! carrier crosses several reductions and the suffix can retire on a
//! different row. All neighboring dot-product sums may reassociate.
use super::{
    split::{self, Row},
    Code, Config, Engine, Index, Patch, Plan, N, W,
};
use sutro16::Op;

struct Body {
    start: usize,
    end: usize,
    old: usize,
    ready: Vec<Vec<usize>>,
    paired: Vec<Row>,
    open: Vec<usize>,
}
fn locate(t: &Index<'_>, c: &Config, start: usize) -> Option<Body> {
    let p = t.p;
    let src = N + start;
    if t.tags[src] >> 31 == 0 || t.tags[src] as usize % N < 256 || p.tiers[src] > c.reverse_tier {
        return None;
    }
    let mut end = t.lives[src].1;
    let mut aliases = vec![src];
    let mut users = vec![];
    let mut i = start + 1;
    while i < end {
        if end > p.ops.len() || end - start > 40 {
            return None;
        }
        let op = p.ops[i];
        if aliases.contains(&op.a) || aliases.contains(&op.b) {
            if op.code == Code::Copy {
                aliases.push(N + i);
                end = end.max(t.lives[N + i].1);
            } else if op.code == Code::Mul {
                users.push(i);
            } else {
                return None;
            }
        }
        i += 1;
    }
    if users.len() < 3 || users.len() > 8 {
        return None;
    }
    let label = |i: usize| t.tags[N + i] >> 16;
    while end < p.ops.len()
        && p.ops[end].code == Code::Add
        && users.iter().any(|&v| label(v) == label(end))
    {
        end += 1;
    }
    if end - start + 2 > W {
        return None;
    }
    let mut ready = vec![];
    let mut paired = vec![];
    let mut open = vec![];
    let mut held = aliases.iter().map(|x| x - N).collect::<Vec<_>>();
    for x in users {
        if let Some(r) = split::row(t, x, start + 1).filter(|r| r.out < end) {
            held.extend([r.x, r.y, r.out]);
            if let Some((s, _)) = r.inner {
                held.push(s);
            }
            paired.push(r);
        } else {
            let ids = (start + 1..end)
                .filter(|&j| label(j) == label(x))
                .collect::<Vec<_>>();
            if ids[0] != x || ids[1..].iter().any(|&v| p.ops[v].code != Code::Add) {
                return None;
            }
            held.extend_from_slice(&ids);
            if ids.len() == 1 {
                open.push(x);
            } else {
                ready.push(ids);
            }
        }
    }
    held.sort_unstable();
    if ready.is_empty()
        || paired.is_empty()
        || paired.len() > 5
        || !held.iter().copied().eq(start..end)
    {
        return None;
    }
    ready.sort_by_key(|r| std::cmp::Reverse(r.len()));
    Some(Body {
        start,
        end,
        old: aliases.len() - 1,
        ready,
        paired,
        open,
    })
}
#[derive(Clone, Copy)]
struct Layout {
    copies: usize,
    prefix: usize,
    middle: usize,
    last: usize,
    style: usize,
}
impl Body {
    fn emit(&self, t: &Index<'_>, m: Layout, graph: &mut [Op], order: &mut Vec<usize>) {
        order.clear();
        let base = N + self.start;
        let mid = if m.copies > 0 { N + self.end } else { base };
        let late = if m.copies == 2 { mid + 1 } else { mid };
        graph[self.start..self.end].copy_from_slice(&t.p.ops[self.start..self.end]);
        graph[self.end] = Op {
            code: Code::Copy,
            a: base,
            b: base,
        };
        graph[self.end + 1] = Op {
            code: Code::Copy,
            a: mid,
            b: mid,
        };
        let point = |graph: &mut [Op], i: usize, id: usize| {
            let v = &mut graph[i];
            if t.tags[v.a] == t.tags[base] {
                v.a = id;
            } else {
                debug_assert_eq!(t.tags[v.b], t.tags[base]);
                v.b = id;
            }
        };
        let early = |r: usize| m.middle >> r & 1 != 0;
        let mode = |i: usize| [2, 0, 1, 0][(m.style / 2 + usize::from(early(i))) % 4];
        let first = |r: &Row, graph: &mut [Op], i: usize| {
            let op = t.p.ops[r.x];
            let prev = if t.tags[op.a] == t.tags[base] {
                op.a
            } else {
                op.b
            };
            r.rewrite(graph, mode(i), if early(i) { mid } else { late }, prev);
        };
        order.push(self.start);
        if m.copies > 0 && m.style & 8 == 0 {
            order.push(self.end);
        }
        for (i, r) in self.ready.iter().enumerate() {
            if i == m.prefix {
                point(graph, r[0], base);
                order.extend_from_slice(r);
            }
        }
        if m.copies > 0 && m.style & 8 != 0 {
            order.push(self.end);
        }
        for (i, r) in self.ready.iter().enumerate() {
            if i != m.prefix {
                point(graph, r[0], mid);
                order.extend_from_slice(r);
            }
        }
        for (i, r) in self.paired.iter().enumerate() {
            first(r, graph, i);
            if early(i) {
                let x = m.style & 1 == 0;
                r.first(order, mode(i), x);
                r.finish(order, mode(i), !x);
            }
        }
        for (i, r) in self.paired.iter().enumerate() {
            if !early(i) {
                r.first(order, mode(i), false);
            }
        }
        if m.copies == 2 {
            order.push(self.end + 1);
        }
        for &i in &self.open {
            point(graph, i, late);
            order.push(i);
        }
        for (i, r) in self.paired.iter().enumerate() {
            if !early(i) && i != m.last {
                r.finish(order, mode(i), true);
            }
        }
        if !early(m.last) {
            self.paired[m.last].finish(order, mode(m.last), true);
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
    let mut graph = p.ops.clone();
    graph.extend_from_slice(&p.ops[..2]);
    let mut order = Vec::with_capacity(W);
    let mut work = Work {
        best: None,
        pairs: 0,
        tried: 0,
    };
    e.activate(p, None);
    for (i, op) in p.ops.iter().enumerate() {
        if op.code != Code::Copy || t.rank[i] < c.low || t.rank[i] >= c.high {
            continue;
        }
        let Some(g) = locate(t, c, i) else {
            continue;
        };
        let n = g.paired.len();
        work.pairs += 1;
        let mut count = 0;
        'variants: for style in 0..16 {
            for copies in [2, 0, 1] {
                if c.stages != 3 && c.stages != copies || copies == 0 && style >= 8 {
                    continue;
                }
                for middle in 0..1usize << n {
                    let shifted = n - middle.count_ones() as usize;
                    if copies == 2
                        && (shifted + g.open.len() == 0 || middle == 0 && g.ready.len() == 1)
                    {
                        continue;
                    }
                    for last in 0..n {
                        if middle >> last & 1 != 0 && (shifted > 0 || last != 0) {
                            continue;
                        }
                        for prefix in 0..g.ready.len() {
                            let m = Layout {
                                copies,
                                prefix,
                                middle,
                                last,
                                style,
                            };
                            g.emit(t, m, &mut graph, &mut order);
                            debug_assert_eq!(order.len(), g.end - g.start + copies - g.old);
                            let carrier = t.chain(g.start, 0);
                            let plan = Plan {
                                left: t.chain(g.ready[prefix][0], 0),
                                right: t.chain(g.paired[last].x, 0),
                                extra: Some(carrier),
                                double: (copies == 2).then_some((N + g.start, carrier, false)),
                                source: N + g.start,
                                plain: copies == 0,
                                closed: true,
                                rotate: false,
                                split: 0,
                                gap: g.end,
                                invert: style & 1 != 0,
                                offset: style as i32,
                            };
                            work.tried += 1;
                            if let Some(q) =
                                e.splice(t, plan, target, c.nodes, (g.start, g.end, &order), &graph)
                            {
                                target = q.saving + 1;
                                work.best = Some(q);
                            }
                            count += 1;
                            if count == c.ladder {
                                break 'variants;
                            }
                        }
                    }
                }
            }
        }
    }
    work
}
