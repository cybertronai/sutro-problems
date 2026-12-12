//! Merge a local raw copy tree into its first alias. To keep the one
//! inexpensive slot available, move one row's partner before the alias
//! and finish other selected rows after its terminal read. The row set
//! and every original external result are preserved.
use super::{split::Row, Code, Config, Engine, Index, Patch, Plan, N, W};
use sutro16::Op;
#[path = "crossing.rs"]
mod crossing;
#[path = "stage.rs"]
mod stage;

#[derive(Clone)]
pub(crate) struct Body {
    pub(crate) skips: Vec<usize>,
    rewrite: Option<(Row, usize)>,
    tail: Option<(usize, Row)>,
    entry: usize,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    aliases: Vec<usize>,
    users: Vec<usize>,
    pub(crate) ready: Vec<Vec<usize>>,
    pub(crate) paired: Vec<Row>,
    open: Vec<usize>,
}
impl Body {
    pub(crate) fn locate(t: &Index<'_>, entry: usize, c: &Config) -> Option<Self> {
        let p = t.p;
        let root = N + entry;
        let mut aliases = vec![root];
        let mut users = vec![];
        let mut hi = t.lives[root].1;
        let mut i = entry + 1;
        while i < hi {
            if hi > p.ops.len() || hi - entry > W {
                return None;
            }
            let op = p.ops[i];
            if aliases.contains(&op.a) || aliases.contains(&op.b) {
                match op.code {
                    Code::Copy => {
                        aliases.push(N + i);
                        hi = hi.max(t.lives[N + i].1);
                    }
                    Code::Mul => users.push(i),
                    Code::Add => return None,
                }
            }
            i += 1;
        }
        if aliases.len() < 2 && !c.collapse_single && c.inner_mode & 32 == 0
            || !(3..=9).contains(&users.len())
        {
            return None;
        }
        let dot = |j: usize| t.tags[N + j] >> 16;
        let labels = users.iter().map(|&j| dot(j)).collect::<Vec<_>>();
        let mut lo = entry;
        while lo > entry.saturating_sub(c.prior) && labels.contains(&dot(lo - 1)) {
            lo -= 1;
        }
        while hi < p.ops.len() && labels.contains(&dot(hi)) {
            hi += 1;
        }
        if hi - lo > W {
            return None;
        }
        let mut paired = vec![];
        let mut ready = vec![];
        let mut open = vec![];
        let mut count = aliases.len();
        for (&x, &label) in users.iter().zip(&labels) {
            let ids = (lo..hi).filter(|&j| dot(j) == label).collect::<Vec<_>>();
            if ids
                .iter()
                .any(|&j| p.ops[j].code == Code::Copy || t.lives[N + j].2 != 1)
            {
                return None;
            }
            count += ids.len();
            if ids.len() == 1 {
                open.push(x);
                continue;
            }
            let adds = ids
                .iter()
                .copied()
                .filter(|&j| p.ops[j].code == Code::Add)
                .collect::<Vec<_>>();
            if adds.is_empty() || adds.len() > 2 {
                return None;
            }
            let out = *adds.last()?;
            if t.lives[N + out].1 <= hi || ids.iter().any(|&j| j != out && t.lives[N + j].1 > hi) {
                return None;
            }
            if ids.len() == adds.len() + 1 {
                if ids[0] != x {
                    return None;
                }
                ready.push(ids);
                continue;
            }
            if ids.len() != adds.len() + 2 {
                return None;
            }
            let y = ids
                .iter()
                .copied()
                .find(|&j| j != x && p.ops[j].code == Code::Mul)?;
            let mut leaves = adds
                .iter()
                .flat_map(|&j| [p.ops[j].a, p.ops[j].b])
                .filter(|&v| v < N + lo);
            let inner = if adds.len() == 2 {
                let v = leaves.next()?;
                if t.lives[N + adds[0]].1 != out + 1 {
                    return None;
                }
                Some((adds[0], v))
            } else {
                None
            };
            if leaves.next().is_some() {
                return None;
            }
            paired.push(Row { x, y, inner, out });
        }
        let mut skips = vec![];
        if count != hi - lo && c.inner_merge > 0 {
            for k in lo..hi {
                if p.ops[k].code == Code::Copy
                    && t.tags[N + k] >> 31 != 0
                    && !aliases.contains(&(N + k))
                {
                    skips.push(k)
                }
            }
            count += skips.len();
        }
        if count != hi - lo || (ready.is_empty() && c.collapse_pivot == 0) || paired.len() > 6 {
            return None;
        }
        ready.sort_by_key(|row| std::cmp::Reverse(row.len()));
        Some(Self {
            skips,
            tail: None,
            rewrite: None,
            entry,
            lo,
            hi,
            aliases,
            users,
            ready,
            paired,
            open,
        })
    }
    // Delay the addition of an entering partial when a staged product
    // will be joined to it just after the rest of this group. Keep the
    // later partner's original position and perform both sums together.
    fn extend(&self, t: &Index<'_>, k: usize, c: &Config) -> Option<Self> {
        let n = c.collapse_tail;
        let row = &self.ready[k];
        if n == 0 || (self.ready.len() < 2 && c.collapse_pivot == 0) || row.len() != 2 {
            return None;
        }
        let (x, mid) = (row[0], row[1]);
        let out = t.lives[N + mid].1.checked_sub(1)?;
        if out < self.hi || out >= self.hi + n || out - self.lo >= W {
            return None;
        }
        let op = t.p.ops[mid];
        let last = *t.p.ops.get(out)?;
        if op.code != Code::Add || last.code != Code::Add {
            return None;
        }
        let old = if op.a == N + x {
            op.b
        } else if op.b == N + x {
            op.a
        } else {
            return None;
        };
        let partner = if last.a == N + mid {
            last.b
        } else if last.b == N + mid {
            last.a
        } else {
            return None;
        };
        if old >= N + self.lo || partner < N + self.hi || t.p.ops[partner - N].code != Code::Mul {
            return None;
        }
        let mut next = self.clone();
        next.hi = out + 1;
        next.tail = Some((
            self.hi,
            Row {
                x,
                y: partner - N,
                inner: Some((mid, old)),
                out,
            },
        ));
        next.ready.remove(k);
        next.open.push(x);
        Some(next)
    }
    // A row whose partner is inside the current interval can still read
    // the alias last. Join its products after that read, or add its old
    // sum before loading the partner. Also allow an unfinished row to
    // be last when no pre-existing reduction is ready for that role.
    fn promoted(&self, cap: usize) -> Vec<Self> {
        if cap == 0 {
            return vec![self.clone()];
        }
        let mut out = vec![];
        for mode in 0..=1 {
            for j in (0..self.paired.len()).rev() {
                let row = self.paired[j];
                if row.inner.is_none() && mode == 1 {
                    continue;
                }
                let mut next = self.clone();
                next.paired.remove(j);
                next.rewrite = Some((row, mode));
                let mut seq = vec![];
                row.first(&mut seq, mode, true);
                row.finish(&mut seq, mode, false);
                next.ready.push(seq);
                out.push(next);
                if out.len() == cap {
                    return out;
                }
            }
        }
        for j in (0..self.open.len()).rev() {
            let mut next = self.clone();
            let x = next.open.remove(j);
            next.ready.push(vec![x]);
            out.push(next);
            if out.len() == cap {
                break;
            }
        }
        out
    }
    fn reset(&self, t: &Index<'_>, graph: &mut [Op]) {
        graph[self.lo..self.hi].copy_from_slice(&t.p.ops[self.lo..self.hi]);
        self.rebind(graph);
    }
    pub(crate) fn rebind(&self, graph: &mut [Op]) {
        for &j in &self.users {
            let op = &mut graph[j];
            if self.aliases.contains(&op.a) {
                op.a = N + self.entry;
            } else {
                op.b = N + self.entry;
            }
        }
        if let Some((r, mode)) = self.rewrite {
            r.rewrite(graph, mode, N + self.entry, N + self.entry);
        }
    }
    pub(crate) fn order(&self, choice: Choice, graph: &mut [Op], order: &mut Vec<usize>) {
        order.clear();
        let Choice {
            leader,
            late,
            pivot,
            style,
        } = choice;
        let root = N + self.entry;
        let delay = |j: usize| late >> j & 1 != 0;
        let mode = |j: usize| {
            if self.paired[j].inner.is_none() {
                0
            } else if j == leader {
                if style & 2 == 0 {
                    2
                } else {
                    0
                }
            } else if delay(j) {
                style & 1
            } else {
                [0, 1, 2, 0][style / 4 % 4]
            }
        };
        for (j, &row) in self.paired.iter().enumerate() {
            row.rewrite(graph, mode(j), root, root);
        }
        if let Some(&row) = self.paired.get(leader) {
            row.first(order, mode(leader), false);
        }
        order.push(self.entry);
        if let Some(&row) = self.paired.get(leader) {
            row.finish(order, mode(leader), true);
        }
        for (i, p) in self.ready.iter().enumerate() {
            if i != pivot {
                order.extend_from_slice(p);
            }
        }
        for (j, &row) in self.paired.iter().enumerate() {
            if j == leader || delay(j) {
                continue;
            }
            let first_x = style / 4 % 4 == 3 || mode(j) == 1;
            row.first(order, mode(j), first_x);
            row.finish(order, mode(j), !first_x);
        }
        if style & 16 == 0 {
            order.extend_from_slice(&self.open);
        }
        for (j, &row) in self.paired.iter().enumerate() {
            if delay(j) {
                row.first(order, mode(j), true);
            }
        }
        if style & 16 != 0 {
            order.extend_from_slice(&self.open);
        }
        order.extend_from_slice(&self.ready[pivot]);
        for i in 0..self.paired.len() {
            let j = if style & 32 == 0 {
                i
            } else {
                self.paired.len() - 1 - i
            };
            if delay(j) {
                self.paired[j].finish(order, mode(j), false);
            }
        }
        if let Some((start, row)) = self.tail {
            order.extend(start..row.out);
            row.rewrite(graph, 0, root, root);
            order.push(row.inner.unwrap().0);
            order.push(row.out);
        }
        debug_assert_eq!(
            order.len(),
            self.hi - self.lo + 1 - self.aliases.len() - self.skips.len()
        );
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Choice {
    pub(crate) leader: usize,
    pub(crate) late: usize,
    pub(crate) pivot: usize,
    pub(crate) style: usize,
}
pub(super) struct Work {
    pub pairs: usize,
    pub tried: usize,
    pub best: Option<Patch>,
}
pub(super) fn search(t: &Index<'_>, e: &mut Engine, c: &Config, mut target: i32) -> Work {
    let p = t.p;
    let mut out = Work {
        pairs: 0,
        tried: 0,
        best: None,
    };
    let mut graph = p.ops.clone();
    graph.extend([p.ops[0]; 2]);
    let mut order = Vec::with_capacity(W);
    e.activate(p, None);
    for (i, o) in p.ops.iter().enumerate() {
        if o.code != Code::Copy
            || t.tags[N + i] >> 31 == 0
            || p.tiers[N + i] > c.collapse_tier
            || !(c.low..c.high).contains(&t.rank[i])
        {
            continue;
        }
        let axis = if t.tags[N + i] as usize % N < 256 {
            1
        } else {
            2
        };
        if c.axis & axis == 0 {
            continue;
        }
        let Some(g) = Body::locate(t, i, c) else {
            continue;
        };
        let tails = (0..g.ready.len()).filter_map(|k| g.extend(t, k, c));
        for g in std::iter::once(&g)
            .cloned()
            .chain(tails)
            .flat_map(|x| x.promoted(c.collapse_pivot))
        {
            out.pairs += 1;
            g.reset(t, &mut graph);
            let crossings = crossing::locate(t, c, &g, axis);
            if c.collapse_cross > 0 && crossings.is_empty() {
                continue;
            }
            let n = g.paired.len();
            let mut tested = 0;
            'styles: for style in 0..64 {
                for leader in 0..=n {
                    for late in 0..(1usize << n) {
                        if late >> leader & 1 != 0
                            || late == 0 && style & 17 != 0
                            || late.count_ones() < 2 && style & 32 != 0
                        {
                            continue;
                        }
                        if style & 16 != 0 && g.open.is_empty() || style & 2 != 0 && leader == n {
                            continue;
                        }
                        let start = if c.collapse_pivot > 0 {
                            g.ready.len() - 1
                        } else {
                            0
                        };
                        for pivot in start..g.ready.len() {
                            let choice = Choice {
                                leader,
                                late,
                                pivot,
                                style,
                            };
                            g.order(choice, &mut graph, &mut order);
                            let plan = Plan {
                                left: t.chain(g.users[0], 0),
                                right: t.chain(*g.users.last().unwrap(), 0),
                                source: o.a,
                                gap: i,
                                plain: true,
                                rotate: false,
                                closed: true,
                                split: 48 + axis + usize::from(g.tail.is_some()) * 4,
                                extra: None,
                                double: None,
                                invert: false,
                                offset: 0,
                            };
                            let mut run = stage::Run {
                                t,
                                e,
                                c,
                                out: &mut out,
                                target: &mut target,
                            };
                            if c.collapse_cross > 0 {
                                for x in &crossings {
                                    x.try_orders(&mut run, &g, plan, &order, &mut graph);
                                }
                            } else {
                                run.price(&g, plan, &order, &graph);
                                run.stages(&g, plan, pivot, &order, &mut graph);
                            }
                            tested += 1;
                            if tested >= c.collapse {
                                break 'styles;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    #[test]
    fn staged_and_promoted_roles_preserve_every_external_term() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for n in [0, 4] {
            let c = Config {
                axis: 3,
                collapse: 4,
                collapse_tier: 4,
                collapse_single: true,
                collapse_stage: 5,
                collapse_tail: 8,
                collapse_pivot: n,
                ..Config::default()
            };
            let mut e = Engine::new(&p, c.loan);
            let r = search(&t, &mut e, &c, -30);
            assert!(r.tried > 50);
            let q = r.best.unwrap().apply(&p).unwrap();
            assert!(q.verify().unwrap() <= p.score() + 30);
        }
    }
    #[test]
    fn merged_alias_tree_replays_exactly() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for tail in [0, 16] {
            let c = Config {
                axis: 3,
                collapse: 256,
                collapse_tier: 5,
                collapse_tail: tail,
                ..Config::default()
            };
            let r = search(&t, &mut Engine::new(&p, c.loan), &c, 0);
            let q = r.best.unwrap().apply(&p).unwrap();
            assert!(q.ops.len() < p.ops.len());
            assert!(q.verify().unwrap() <= p.score());
            assert!(r.tried >= 10);
        }
    }
}
