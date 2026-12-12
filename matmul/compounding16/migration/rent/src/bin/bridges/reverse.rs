//! Reverse a previously shared A read across two B columns. Delay the
//! entering contraction, optionally reassociate its sum with another
//! product and give a different row the last read of the next carrier.
use super::{
    engine::Chain,
    split::{self, Row},
    Code, Config, Engine, Index, Patch, Plan, N, W,
};
use sutro16::Op;

struct Crossing {
    row: Row,
    start: usize,
    chain: Option<Chain>,
    intro: Option<usize>,
    relay: Option<usize>,
}
impl Crossing {
    fn gather(t: &Index<'_>, row: Row, entry: usize, base: usize, forge: usize) -> Self {
        let y = row.y;
        let p = t.p;
        let op = p.ops[y];
        let (a, b) = if t.tags[op.a] as usize % N < 256 {
            (op.a, op.b)
        } else {
            (op.b, op.a)
        };
        let mut r = Self {
            row,
            start: y,
            chain: None,
            intro: None,
            relay: None,
        };
        let (first, last, w) = t.lives[a];
        let fresh = forge > 0 && p.tiers[a] >= forge && w >= 2;
        if !fresh && (w != 2 || first == 0 || first < base || last > entry || p.tiers[a] > 3) {
            return r;
        }
        let Some(i) = (first.max(base)..last.min(entry))
            .filter(|&v| {
                v != y && p.ops[v].code == Code::Mul && [p.ops[v].a, p.ops[v].b].contains(&a)
            })
            .min_by_key(|v| v.abs_diff(y))
        else {
            return r;
        };
        let prior = t.chain(i, entry);
        let mut len = 1;
        while len < prior.len && prior.ids[len] == i + len {
            len += 1;
        }
        r.start = i.min(y);
        r.chain = Some(prior.prefix(len));
        if fresh {
            r.relay = Some(a);
        }
        if let Some(birth) = t.lives[b].0.checked_sub(1) {
            if r.start < birth && birth < y && p.ops[birth].code == Code::Copy {
                r.intro = Some(birth);
            }
        }
        r
    }
}
struct Table {
    lo: usize,
    hi: usize,
    entry: usize,
    rows: Vec<Crossing>,
    held: Vec<usize>,
    tail: Vec<usize>,
    relay: Option<(usize, usize, usize)>,
}
fn locate(t: &Index<'_>, entry: usize, c: &Config, pick: usize) -> Option<Table> {
    let p = t.p;
    let src = N + entry;
    if t.tags[src] >> 31 == 0 || t.tags[src] as usize % N < 256 || p.tiers[src] > c.reverse_tier {
        return None;
    }
    let (_, end, w) = t.lives[src];
    if !(2..=10).contains(&w) || end > p.ops.len() || end - entry > 40 {
        return None;
    }
    let base = entry.saturating_sub(c.prior);
    let mut rows = vec![];
    for i in entry + 1..end {
        let op = p.ops[i];
        if op.code != Code::Mul || ![op.a, op.b].contains(&src) {
            continue;
        }
        if let Some(row) = split::row(t, i, base).filter(|r| r.y < entry && r.out < entry + 38) {
            let forge = if rows.len() == pick { c.forge } else { 0 };
            rows.push(Crossing::gather(t, row, entry, base, forge));
        }
    }
    if rows.len() > 5 || rows.is_empty() || !rows.iter().any(|r| r.chain.is_some()) {
        return None;
    }
    let relay = if c.forge > 0 {
        let x = rows.get(pick)?;
        Some((x.relay?, x.row.y, x.chain?.head()))
    } else {
        None
    };
    let mut lo = entry;
    let mut hi = end;
    let mut held = vec![];
    for x in &rows {
        lo = lo.min(x.start);
        hi = hi.max(x.row.out + 1);
        held.extend([x.row.x, x.row.y, x.row.out]);
        if let Some((a, _)) = x.row.inner {
            held.push(a);
        }
        if let Some(a) = x.chain {
            held.extend_from_slice(a.slice());
        }
        if let Some(b) = x.intro {
            held.push(b);
        }
    }
    held.sort_unstable();
    lo = lo.min(*held.first()?).saturating_sub(c.pad);
    hi = (hi + c.extend).min(p.ops.len());
    if hi - lo + usize::from(relay.is_some()) > W || held.windows(2).any(|p| p[0] == p[1]) {
        return None;
    }
    let tail = (entry + 1..hi).filter(|k| !held.contains(k)).collect();
    Some(Table {
        lo,
        hi,
        entry,
        rows,
        held,
        tail,
        relay,
    })
}
impl Table {
    fn prefix(&self, graph: &mut [Op], order: &mut Vec<usize>, bits: usize, style: usize) {
        order.clear();
        let src = N + self.entry;
        for (i, cross) in self.rows.iter().enumerate() {
            cross.row.rewrite(graph, mode(style, i), src, src);
        }
        for i in self.lo..self.entry {
            if !self.held.contains(&i) {
                order.push(i);
                continue;
            }
            if let Some((r, x)) = self.rows.iter().enumerate().find(|(_, x)| x.start == i) {
                if let Some(b) = x.intro {
                    order.push(b);
                }
                if x.relay.is_some() {
                    order.push(self.hi);
                }
                let chain = x.chain.as_ref().map_or(&[][..], |c| c.slice());
                let reverse = bits >> r & 1 != 0;
                if !reverse {
                    order.extend_from_slice(chain);
                }
                x.row.first(order, mode(style, r), false);
                if reverse {
                    order.extend_from_slice(chain);
                }
            }
        }
        order.push(self.entry);
    }
}
fn mode(style: usize, row: usize) -> usize {
    match style {
        0 => 0,
        1 => 2,
        2 => 1,
        3..=7 => 2 * usize::from(row == style - 3),
        _ => usize::from(row == style - 8),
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
    let groups = p
        .ops
        .iter()
        .enumerate()
        .filter(|(i, op)| op.code == Code::Copy && t.rank[*i] >= c.low && t.rank[*i] < c.high)
        .flat_map(|(i, _)| {
            (0..if c.forge > 0 { 5 } else { 1 }).filter_map(move |pick| locate(t, i, c, pick))
        })
        .collect::<Vec<_>>();
    let routes = super::remote::collect(p, c, groups.iter().map(|g| (g.lo, g.hi)).collect())?;
    let mut result = Work {
        best: None,
        pairs: groups.len(),
        tried: 0,
        offers: routes.values().map(Vec::len).sum(),
    };
    let mut graph = p.ops.clone();
    graph.push(p.ops[0]);
    let mut order = Vec::with_capacity(W);
    for g in groups {
        let offers = routes.get(&(g.lo, g.hi));
        graph[g.lo..g.hi].copy_from_slice(&p.ops[g.lo..g.hi]);
        if let Some((source, i, j)) = g.relay {
            graph[g.hi] = Op {
                code: Code::Copy,
                a: source,
                b: source,
            };
            for slot in [i, j] {
                let x = &mut graph[slot];
                if x.a == source {
                    x.a = N + g.hi;
                } else {
                    debug_assert_eq!(x.b, source);
                    x.b = N + g.hi;
                }
            }
        }
        let n = g.rows.len();
        let mut mask = 0;
        for (i, x) in g.rows.iter().enumerate() {
            if x.chain.is_some() {
                mask |= 1usize << i;
            }
        }
        let mut seen = 0;
        let styles = if g.rows.iter().any(|x| x.row.inner.is_some()) {
            if n > 1 {
                13
            } else {
                3
            }
        } else {
            1
        };
        'variants: for style in 0..styles {
            if (3..8).contains(&style) && style - 3 >= n || style >= 8 && style - 8 >= n {
                continue;
            }
            for bits in (0..=mask).rev().filter(|x| x & !mask == 0) {
                g.prefix(&mut graph, &mut order, bits, style);
                let first = order.len();
                for last in 0..n {
                    for gap in 0..=g.tail.len() {
                        order.truncate(first);
                        order.extend_from_slice(&g.tail[..gap]);
                        for (i, x) in g.rows.iter().enumerate() {
                            if i != last {
                                x.row.finish(&mut order, mode(style, i), true);
                            }
                        }
                        if n > 1 {
                            order.extend_from_slice(&g.tail[gap..]);
                        }
                        g.rows[last].row.finish(&mut order, mode(style, last), true);
                        if n == 1 {
                            order.extend_from_slice(&g.tail[gap..]);
                        }
                        if order.len() != g.hi - g.lo + usize::from(g.relay.is_some()) {
                            continue;
                        }
                        let i = g.rows[last].row;
                        let plan = Plan {
                            left: t.chain(i.y, 0),
                            right: t.chain(i.x, 0),
                            source: g.relay.map_or(N + g.entry, |r| r.0),
                            extra: g.rows[last].chain,
                            double: None,
                            plain: g.relay.is_none(),
                            rotate: false,
                            closed: true,
                            split: 0,
                            gap: g.entry,
                            invert: bits >> last & 1 != 0,
                            offset: gap as i32,
                        };
                        for offer in
                            std::iter::once(None).chain(offers.into_iter().flatten().map(Some))
                        {
                            e.activate(p, offer);
                            result.tried += 1;
                            if let Some(q) =
                                e.schedule_graph(t, plan, target, c.nodes, (g.lo, &order), &graph)
                            {
                                target = q.saving + 1;
                                result.best = Some(q);
                            }
                        }
                        seen += 1;
                        if seen == c.reverse {
                            break 'variants;
                        }
                    }
                }
            }
        }
    }
    Ok(result)
}
