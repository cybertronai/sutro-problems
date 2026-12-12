//! Permute two contracted indices in one local copy tree pair. For a
//! fixed column, both B trees must feed exactly the same set of rows.
//! Swapping their entering values and each row's two A operands keeps
//! all output reductions correct. A previously shared A alias can then
//! switch to the other contracted index at the adjacent column too.
use super::{roles::tight, Code, Config, Engine, Index, Patch, Plan, N, W};
use sutro16::Op;
#[path = "duet.rs"]
mod duet;

pub(super) struct Work {
    pub pairs: usize,
    pub links: usize,
    pub shifts: usize,
    pub tried: usize,
    pub best: Option<Patch>,
}
struct Tree {
    start: usize,
    end: usize,
    axis: usize,
    key: usize,
    k: usize,
    mask: u16,
    user: [usize; 16],
}
fn raw(t: &Index<'_>, v: usize) -> usize {
    t.tags[v] as usize % N
}
fn side(t: &Index<'_>, i: usize, axis: usize) -> usize {
    let op = t.p.ops[i];
    if (raw(t, op.a) < 256) == (axis == 1) {
        op.a
    } else {
        op.b
    }
}
fn tree(t: &Index<'_>, start: usize) -> Option<Tree> {
    let id = N + start;
    let v = raw(t, id);
    let (axis, key, k) = if v < 256 {
        (1, v / 16, v % 16)
    } else {
        (2, v % 16, v / 16 % 16)
    };
    let mut group = Tree {
        start,
        end: t.lives[id].1,
        axis,
        key,
        k,
        mask: 0,
        user: [usize::MAX; 16],
    };
    let mut active = 1u64;
    let mut j = start + 1;
    while j < group.end {
        if group.end - start > W || group.end > t.p.ops.len() {
            return None;
        }
        let o = t.p.ops[j];
        let reads = |x: usize| x >= id && active >> (x - id) & 1 != 0;
        if reads(o.a) || reads(o.b) {
            if o.code == Code::Copy {
                active |= 1u64 << (j - start);
                group.end = group.end.max(t.lives[N + j].1);
            } else if o.code == Code::Mul {
                let term = t.tags[N + j] as usize;
                let port = if axis == 1 {
                    term >> 16 & 15
                } else {
                    term >> 20 & 15
                };
                group.user[port] = j;
                group.mask |= 1 << port;
            } else {
                return None;
            }
        }
        j += 1;
    }
    Some(group)
}

fn redirect(o: &mut Op, old: usize, new: usize) {
    if o.a == old {
        o.a = new
    } else {
        debug_assert_eq!(o.b, old);
        o.b = new
    }
}
fn intro(src: usize) -> Op {
    Op {
        code: Code::Copy,
        a: src,
        b: src,
    }
}
#[derive(Clone, Copy)]
struct Link {
    alias: usize,
    old: usize,
    new: usize,
    x: usize,
    y: usize,
    u: usize,
    w: Option<usize>,
}
impl Link {
    fn find(t: &Index<'_>, axis: usize, x: usize, y: usize, terms: &[usize]) -> Option<Self> {
        let id = side(t, x, 3 - axis);
        let new = side(t, y, 3 - axis);
        let alias = id.checked_sub(N)?;
        let p = t.p;
        if p.ops[alias].code != Code::Copy || t.lives[id].2 != 2 || t.lives[id].1 - alias > W {
            return None;
        }
        let old = p.ops[alias].a;
        let u = (alias + 1..t.lives[id].1).find(|&j| {
            j != x && p.ops[j].code == Code::Mul && [p.ops[j].a, p.ops[j].b].contains(&id)
        })?;
        let k = (t.tags[N + y] as u16).trailing_zeros() as usize;
        let w = terms[(t.tags[N + u] as usize >> 16) * 16 + k];
        let w = (side(t, w, 3 - axis) == new).then_some(w);
        Some(Self {
            alias,
            old,
            new,
            x,
            y,
            u,
            w,
        })
    }
    fn flip(self, g: &mut [Op]) {
        let Self {
            alias,
            old,
            new,
            x,
            y,
            u,
            w,
        } = self;
        g[alias] = intro(new);
        redirect(&mut g[x], new, N + alias);
        redirect(&mut g[y], N + alias, old);
        redirect(&mut g[u], N + alias, old);
        redirect(&mut g[w.unwrap()], new, N + alias);
    }
}
fn order(g: &[Op], lo: usize, hi: usize) -> Option<Vec<usize>> {
    if hi - lo > W {
        return None;
    }
    let mut ids = Vec::with_capacity(W);
    let mut todo = u64::MAX >> (64 - (hi - lo));
    while todo != 0 {
        let mut i = lo + todo.trailing_zeros() as usize;
        let mut path = 0u64;
        loop {
            if path >> (i - lo) & 1 != 0 {
                return None;
            }
            path |= 1u64 << (i - lo);
            let op = g[i];
            let j = op.a.max(op.b);
            if j >= N + hi {
                return None;
            }
            if let Some(v) = [op.a, op.b]
                .into_iter()
                .find(|&v| v >= N + lo && todo >> (v - N - lo) & 1 != 0)
            {
                let j = v - N;
                if g[j].code != Code::Copy || j == i {
                    return None;
                }
                i = j;
                continue;
            }
            todo &= !(1u64 << (i - lo));
            ids.push(i);
            break;
        }
    }
    Some(ids)
}

struct Run<'a, 'b> {
    t: &'a Index<'b>,
    e: &'a mut Engine,
    c: &'a Config,
    terms: Vec<usize>,
    g: Vec<Op>,
    result: Work,
    target: i32,
}
impl Run<'_, '_> {
    fn price(&mut self, plan: Plan, lo: usize, hi: usize, list: &[usize]) {
        self.result.tried += 1;
        if let Some(q) = self.e.splice(
            self.t,
            plan,
            self.target,
            self.c.nodes,
            (lo, hi, list),
            &self.g,
        ) {
            self.target = q.saving + 1;
            self.result.best = Some(q);
        }
    }
    // The exchanged k roles may now put a direct expensive read beside
    // an earlier or later use of the same entering raw variable.
    fn relay(&mut self, plan: Plan, lo: usize, hi: usize, ids: &[usize], ports: &[(usize, usize)]) {
        let t = self.t;
        let c = self.c;
        let p = t.p;
        let reach = c.inner_relay;
        let start = lo.saturating_sub(reach);
        let end = hi.saturating_add(reach).min(p.ops.len());
        self.g[start..lo].copy_from_slice(&p.ops[start..lo]);
        self.g[hi..end].copy_from_slice(&p.ops[hi..end]);
        let axis = plan.split % 4;
        for &(x, y) in ports {
            for j in [x, y] {
                let op = self.g[j];
                let v = if (raw(t, op.a) < 256) == (axis == 2) {
                    op.a
                } else {
                    op.b
                };
                if p.tiers[v] < c.splice_tier {
                    continue;
                }
                for k in j.saturating_sub(reach).max(start)..(j + reach + 1).min(end) {
                    if j == k {
                        continue;
                    }
                    let r = self.g[k];
                    if r.code != Code::Mul || !([r.a, r.b].contains(&v)) {
                        continue;
                    }
                    let (a, b) = (lo.min(k), hi.max(k + 1));
                    if b - a + 1 > W {
                        continue;
                    }
                    let mut list = Vec::with_capacity(W);
                    let mut first = true;
                    let mut next = plan;
                    for i in (a..lo).chain(ids.iter().copied()).chain(hi..b) {
                        if first && (i == j || i == k) {
                            list.push(b);
                            next.gap = i;
                            first = false;
                        }
                        list.push(i);
                    }
                    next.plain = false;
                    next.split = 124 + axis;
                    next.source = v;
                    next.left = t.chain(j, 0);
                    next.right = t.chain(k, 0);
                    let backup = self.g[b];
                    self.g[b] = intro(v);
                    redirect(&mut self.g[j], v, N + b);
                    redirect(&mut self.g[k], v, N + b);
                    self.price(next, a, b, &list);
                    for order in tight::orders(&self.g, &list, a, b, c.inner_tight) {
                        self.price(next, a, b, &order);
                    }
                    self.g[j] = op;
                    self.g[k] = r;
                    self.g[b] = backup;
                }
            }
        }
    }
    fn pair(&mut self, a: &Tree, b: &Tree) {
        let t = self.t;
        let c = self.c;
        let p = t.p;
        let mut lo = a.start;
        let mut hi = a.end.max(b.end);
        if hi - lo > W {
            return;
        }
        self.result.pairs += 1;
        let mut links = vec![];
        let mut exchange = vec![];
        let mut ports = vec![];
        for j in 0..16 {
            if a.mask >> j & 1 == 0 {
                continue;
            }
            let x = a.user[j];
            let y = b.user[j];
            ports.push((x, y));
            for (s, r) in [(x, y), (y, x)] {
                let Some(v) = Link::find(t, a.axis, s, r, &self.terms) else {
                    continue;
                };
                let mut start = lo.min(v.alias);
                let mut end = hi.max(v.u + 1);
                if end - start > W {
                    continue;
                }
                if let Some(w) = v.w {
                    let n = end.max(w + 1);
                    // The new partner may precede the old crossing.
                    if n - start.min(w) <= W {
                        start = start.min(w);
                        end = n;
                        exchange.push(v);
                    }
                }
                lo = start;
                hi = end;
                links.push(v);
            }
        }
        self.result.links += links.len();
        self.result.shifts += exchange.len();
        let original = Plan {
            left: t.chain(ports[0].0, 0),
            right: t.chain(ports[0].1, 0),
            extra: None,
            double: None,
            source: p.ops[b.start].a,
            plain: true,
            rotate: false,
            closed: true,
            split: 108 + a.axis,
            gap: b.start,
            invert: false,
            offset: 0,
        };
        let upper = 1usize << exchange.len().min(16);
        let mut count = 0;
        for mask in 0..upper {
            if mask == 0 && c.inner_mode & 1 != 0 {
                continue;
            }
            let flips = exchange
                .iter()
                .take(16)
                .enumerate()
                .filter_map(|(i, &r)| (mask >> i & 1 != 0).then_some(r))
                .collect::<Vec<_>>();
            if flips.iter().any(|a| flips.iter().any(|b| a.x == b.y)) {
                continue;
            }
            let gain = flips
                .iter()
                .map(|r| p.tiers[r.new] as i32 - p.tiers[r.old] as i32)
                .sum::<i32>();
            if c.inner_mode & 2 != 0 && gain <= 0 {
                continue;
            }
            if c.inner_mode & 4 != 0 && gain < 0 {
                continue;
            }
            self.g[lo..hi].copy_from_slice(&p.ops[lo..hi]);
            if c.inner_mode & 16 == 0 {
                self.g[a.start] = intro(p.ops[b.start].a);
                self.g[b.start] = intro(p.ops[a.start].a);
                for &(x, y) in &ports {
                    let u = side(t, x, 3 - a.axis);
                    let v = side(t, y, 3 - a.axis);
                    redirect(&mut self.g[x], u, v);
                    redirect(&mut self.g[y], v, u);
                }
                for link in &flips {
                    link.flip(&mut self.g)
                }
            } else {
                for &v in &flips {
                    self.g[v.alias] = intro(v.new);
                    redirect(&mut self.g[v.x], N + v.alias, v.old);
                    redirect(&mut self.g[v.u], N + v.alias, v.old);
                    redirect(&mut self.g[v.y], v.new, N + v.alias);
                    redirect(&mut self.g[v.w.unwrap()], v.new, N + v.alias);
                }
            }
            let Some(ids) = order(&self.g, lo, hi) else {
                continue;
            };
            let mut plan = original;
            if mask != 0 {
                plan.split += 4;
                plan.source = flips[0].new;
            }
            if c.inner_merge > 0 {
                self.merged(plan, (lo, hi), b.start, &flips);
                count += 1;
                if count >= c.inner {
                    break;
                }
                continue;
            }
            if c.inner_relay > 0 {
                self.relay(plan, lo, hi, &ids, &ports)
            }
            if c.inner_mode & 8 == 0 {
                self.price(plan, lo, hi, &ids);
            }
            if c.inner_tight > 0 && c.inner_mode & 8 == 0 {
                plan.split += 8;
                for link in &links {
                    let id = link.alias;
                    let reads = |i: usize| self.g[i].a == N + id || self.g[i].b == N + id;
                    if ids.iter().filter(|&&i| reads(i)).count() != 2 {
                        continue;
                    }
                    let mut list = ids.iter().copied().filter(|&j| j != id).collect::<Vec<_>>();
                    let pos = list.iter().position(|&i| reads(i)).unwrap();
                    list.insert(pos, id);
                    if ids != list {
                        self.price(plan, lo, hi, &list)
                    }
                    for layout in tight::orders(&self.g, &list, lo, id, c.inner_tight) {
                        self.price(plan, lo, hi, &layout);
                    }
                }
            }
            count += 1;
            if count >= c.inner {
                break;
            }
        }
    }
}
pub(super) fn search(t: &Index<'_>, e: &mut Engine, c: &Config, target: i32) -> Work {
    let p = t.p;
    e.activate(p, None);
    let mut families = vec![];
    let mut terms = vec![usize::MAX; 4096];
    for (i, &o) in p.ops.iter().enumerate() {
        let tag = t.tags[N + i] as usize;
        if o.code == Code::Mul {
            terms[(tag >> 16) * 16 + (tag as u16).trailing_zeros() as usize] = i;
        } else if o.code == Code::Copy && tag >> 31 != 0 {
            if let Some(a) = tree(t, i) {
                if a.axis & c.axis != 0 && a.mask.count_ones() >= 2 {
                    families.push(a)
                }
            }
        }
    }
    let mut run = Run {
        t,
        e,
        c,
        terms,
        g: p.ops
            .iter()
            .copied()
            .chain(std::iter::once(p.ops[0]))
            .collect(),
        result: Work {
            pairs: 0,
            links: 0,
            shifts: 0,
            tried: 0,
            best: None,
        },
        target,
    };
    for (i, a) in families.iter().enumerate() {
        if !(c.low..c.high).contains(&t.rank[a.start]) {
            continue;
        }
        for b in families
            .iter()
            .skip(i + 1)
            .take_while(|b| b.start - a.start < W)
        {
            if a.axis == b.axis && a.key == b.key && a.k != b.k && a.mask == b.mask {
                run.pair(a, b)
            }
        }
    }
    run.result
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    #[test]
    fn reorder_rejects_cyclic_copy_changes() {
        assert_eq!(order(&[intro(N + 1), intro(N)], 0, 2), None);
        assert_eq!(order(&[intro(N + 1), intro(0)], 0, 2), Some(vec![1, 0]));
    }
    #[test]
    fn merged_input_tree_does_not_change_any_dot() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let c = Config {
            axis: 3,
            inner: 4,
            inner_mode: 32,
            inner_merge: 12,
            ..Config::default()
        };
        let r = search(&t, &mut Engine::new(&p, c.loan), &c, -24);
        assert!(r.tried > 0);
        let q = r.best.unwrap().apply(&p).unwrap();
        assert!(q.verify().unwrap() <= p.score() + 24);
        assert!(q.ops.len() <= p.ops.len());
    }
    #[test]
    fn new_crossings_preserve_aggregate_terms() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for m in [8, 17, 24] {
            let c = Config {
                axis: 3,
                inner: 4,
                inner_mode: m,
                inner_tight: 2,
                inner_relay: if m == 17 { 0 } else { 8 },
                ..Config::default()
            };
            let r = search(&t, &mut Engine::new(&p, c.loan), &c, -24);
            assert!(r.tried > 0);
            let q = r.best.unwrap().apply(&p).unwrap();
            assert!(q.verify().unwrap() <= p.score() + 24);
            assert_eq!(q.ops.len(), p.ops.len() + usize::from(m != 17));
        }
    }
    #[test]
    fn both_raw_inputs_change_together() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for m in [0, 1] {
            let c = Config {
                axis: 3,
                inner: 4,
                inner_mode: m,
                inner_tight: 3,
                ..Config::default()
            };
            let r = search(&t, &mut Engine::new(&p, c.loan), &c, -24);
            assert!(r.tried > 0);
            let q = r.best.unwrap().apply(&p).unwrap();
            assert!(q.verify().unwrap() <= p.score() + 24);
            assert_eq!(q.ops.len(), p.ops.len());
        }
    }
}
