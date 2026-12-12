//! Rebuild a two-contraction column transition. Closing rows already
//! carry a product from the previous crossing. Middle rows are local.
//! Outgoing rows stage the same A for both B columns, retaining one
//! product for the next column. Every old instruction is emitted once.
use super::{engine::Chain, Code, Config, Engine, Index, Patch, Plan, N, W};

#[derive(Default, Clone)]
struct Row {
    first: Option<usize>,
    other: Option<usize>,
    adds: Vec<usize>,
    copy: Option<usize>,
    next: Option<usize>,
}
struct Layout {
    plan: Plan,
    lo: usize,
    hi: usize,
    entry: usize,
    prefix: Vec<usize>,
    post: Vec<usize>,
    rows: [Row; 16],
    closing: Vec<usize>,
    middle: Vec<usize>,
    crossing: Vec<usize>,
}
fn locate(
    t: &Index<'_>,
    left: Chain,
    right: Chain,
    source: usize,
    b: usize,
    b2: usize,
    c: &Config,
) -> Option<Layout> {
    let p = t.p;
    let i = left.head();
    let j = right.head();
    let raw = |v: usize| t.tags[v] as usize % N;
    if raw(source) >= 256 || p.tiers[b] > 3 || p.tiers[b2] > 3 || left.len < 2 || t.lives[b2].0 <= i
    {
        return None;
    }
    let add = p.ops[left.ids[1]];
    let q = if add.a == N + i { add.b } else { add.a };
    let op = p.ops[q.checked_sub(N)?];
    if op.code != Code::Mul {
        return None;
    }
    let b0 = if raw(op.a) >= 256 { op.a } else { op.b };
    if p.tiers[b0] > 2 || raw(b0) % 16 != raw(b) % 16 || raw(b0) == raw(b) {
        return None;
    }
    let lo = t.lives[b0].0;
    let entry = t.lives[b2].0 - 1;
    if lo > i || i - lo > 40 || entry < i {
        return None;
    }
    let adjacent = raw(b0) / 16 * 16 + raw(b2) % 16;
    let split = (entry + 1..(j + 32).min(p.ops.len())).find(|&v| {
        p.ops[v].code == Code::Copy && t.tags[N + v] >> 31 != 0 && raw(N + v) == adjacent
    })?;
    let hi = split.max(j + 1).saturating_add(c.extend).min(p.ops.len());
    if hi - lo + 1 > W {
        return None;
    }
    let mut rows: [Row; 16] = std::array::from_fn(|_| Row::default());
    let mut prefix = vec![];
    let mut post = vec![];
    let mut copies = vec![];
    let mut crossing = vec![];
    let mut middle = vec![];
    let mut closing = vec![];
    let current_col = raw(b) % 16;
    let next_col = raw(b2) % 16;
    for x in lo..split {
        let op = p.ops[x];
        let tag = t.tags[N + x] as usize;
        if x == entry {
            continue;
        }
        if op.code == Code::Copy {
            if tag >> 31 == 0 {
                return None;
            }
            copies.push(x);
            continue;
        }
        let row = (tag >> 20) & 15;
        let col = (tag >> 16) & 15;
        let r = &mut rows[row];
        if col == current_col {
            if op.code == Code::Add {
                r.adds.push(x);
            } else if [op.a, op.b].contains(&b0) {
                if r.first.replace(x).is_some() {
                    return None;
                }
            } else if [op.a, op.b].contains(&b) {
                if r.other.replace(x).is_some() {
                    return None;
                }
            } else {
                return None;
            }
        } else if col == next_col && op.code == Code::Mul && [op.a, op.b].contains(&b2) {
            if r.next.replace(x).is_some() {
                return None;
            }
        } else {
            return None;
        }
    }
    let chosen = raw(source) / 16;
    let selected = &mut rows[chosen];
    if selected.other != Some(i) {
        return None;
    }
    selected.next = Some(j);
    selected.copy = Some(hi);
    for (row, r) in rows.iter_mut().enumerate() {
        if let Some(next) = r.next {
            let other = r.other?;
            if row != chosen {
                let m = p.ops[other];
                let a = if m.a == b { m.b } else { m.a };
                let id = a.checked_sub(N)?;
                if !copies.contains(&id)
                    || ![p.ops[next].a, p.ops[next].b].contains(&a)
                    || t.lives[a].2 != 2
                {
                    return None;
                }
                r.copy = Some(id);
            }
            crossing.push(row);
        } else if r.other.is_some() {
            middle.push(row);
        } else if r.first.is_some() || !r.adds.is_empty() {
            closing.push(row);
        }
    }
    if crossing.is_empty() || crossing.len() > 5 || middle.len() > 6 {
        return None;
    }
    for x in copies {
        if crossing.iter().any(|&r| rows[r].copy == Some(x)) {
            continue;
        }
        if x < entry {
            prefix.push(x);
        } else {
            post.push(x);
        }
    }
    post.extend((split..hi).filter(|&x| x != j));
    let rank = |&r: &usize| rows[r].first.or(rows[r].other).unwrap_or(hi);
    closing.sort_by_key(rank);
    middle.sort_by_key(rank);
    crossing.sort_by_key(|&r| rows[r].other);
    let plan = Plan {
        left,
        right,
        source,
        gap: entry,
        extra: None,
        double: None,
        plain: false,
        rotate: false,
        closed: false,
        split: 0,
        invert: false,
        offset: 0,
    };
    Some(Layout {
        plan,
        lo,
        hi,
        entry,
        prefix,
        post,
        rows,
        closing,
        middle,
        crossing,
    })
}
impl Layout {
    fn order(&self, out: &mut Vec<usize>, late: usize, hold: usize, swap: usize, phase: usize) {
        out.clear();
        out.extend_from_slice(&self.prefix);
        for &r in &self.closing {
            if r == late {
                continue;
            }
            let row = &self.rows[r];
            out.extend(row.first);
            out.extend_from_slice(&row.adds);
        }
        let deferred = |r: usize| r == late || hold >> r & 1 != 0;
        for &r in &self.middle {
            if deferred(r) {
                continue;
            }
            let row = &self.rows[r];
            out.extend(row.first);
            out.extend(row.other);
            out.extend_from_slice(&row.adds);
        }
        for &r in self.middle.iter().chain(&self.crossing) {
            if r != late && (deferred(r) || self.rows[r].copy.is_some()) {
                out.extend(self.rows[r].first);
            }
        }
        let row = &self.rows[late];
        out.extend(row.first);
        if row.other.is_none() {
            out.extend_from_slice(&row.adds);
        }
        for &r in &self.middle {
            if !deferred(r) {
                continue;
            }
            let row = &self.rows[r];
            out.extend(row.other);
            out.extend_from_slice(&row.adds);
        }
        for offset in 0..self.crossing.len() {
            let index = (swap + offset) % self.crossing.len();
            let row = &self.rows[self.crossing[index]];
            out.extend(row.copy);
            let mode = if offset == 0 { phase % 3 } else { phase / 3 };
            if mode == 1 || mode == 2 {
                out.extend(row.other);
                if mode == 1 {
                    out.extend_from_slice(&row.adds);
                }
            }
            if offset == 0 {
                out.push(self.entry);
            }
            out.extend(row.next);
            if mode == 0 {
                out.extend(row.other);
            }
            if mode != 1 {
                out.extend_from_slice(&row.adds);
            }
        }
        out.extend_from_slice(&self.post);
    }
}
pub struct Work {
    pub best: Option<Patch>,
    pub tried: usize,
    pub layouts: usize,
}
pub fn search(
    t: &Index<'_>,
    e: &mut Engine,
    c: &Config,
    edges: &[(usize, usize, usize, usize, usize)],
    mut target: i32,
) -> Result<Work, String> {
    let mut layouts = vec![];
    for &(i, j, src, b, b2) in edges {
        let left = t.chain(i, (j + c.margin + 4).min(t.p.ops.len()));
        let right = t.chain(j, (j + c.margin + 4).min(t.p.ops.len()));
        if let Some(q) = locate(t, left, right, src, b, b2, c) {
            layouts.push(q);
        }
    }
    let mut work = Work {
        best: None,
        tried: 0,
        layouts: layouts.len(),
    };
    let mut order = Vec::with_capacity(W);
    e.activate(t.p, None);
    for l in &layouts {
        let mut count = 0;
        let variants = if l.crossing.len() == 1 { 3 } else { 9 };
        'variants: for bits in 0..1usize << l.middle.len() {
            let hold = l
                .middle
                .iter()
                .enumerate()
                .fold(0usize, |mask, (k, &r)| mask | ((bits >> k & 1) << r));
            for &r in l.closing.iter().chain(&l.middle).chain(&l.crossing) {
                if l.rows[r].first.is_none() || hold >> r & 1 != 0 {
                    continue;
                }
                for swap in 0..l.crossing.len() {
                    for phase in 0..variants {
                        l.order(&mut order, r, hold, swap, phase);
                        if order.len() != l.hi - l.lo + 1 {
                            continue;
                        }
                        count += 1;
                        work.tried += 1;
                        if let Some(q) = e.schedule(t, l.plan, target, c.nodes, l.lo, &order) {
                            target = q.saving + 1;
                            work.best = Some(q);
                        }
                        if count == c.columns {
                            break 'variants;
                        }
                    }
                }
            }
        }
    }
    Ok(work)
}
