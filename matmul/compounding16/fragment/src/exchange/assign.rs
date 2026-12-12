//! Reconstruct both boundary inventories after a bundle exchange.
//! The last use of a matrix operand can move across any number of
//! intervening instructions. Price only reads inside the two rebuilt
//! arms. Every intervening use and its storage tier stay unchanged.
use super::{Dispatch, Index};
use crate::{bits, input::Raw, Fragment, Mask, Trace, M, N, NIL, P, T};

pub(super) struct Labels {
    symbols: Vec<Symbol>,
}
struct Symbol {
    x: usize,
    origin: [usize; 2],
    exits: [Vec<usize>; 2],
    all: Vec<usize>,
}
impl Labels {
    pub(super) fn new(t: &Trace<'_>, pair: [&Fragment; 2]) -> Self {
        let mut index = [NIL; N];
        let mut symbols = vec![];
        for (side, f) in pair.iter().enumerate() {
            for r in &f.raw {
                let x = (t.tags[r.origin] & 511) as usize;
                if index[x] == NIL {
                    index[x] = symbols.len();
                    symbols.push(Symbol {
                        x,
                        origin: [NIL; 2],
                        exits: [vec![], vec![]],
                        all: vec![],
                    });
                }
                let sym = &mut symbols[index[x]];
                // The exchange assigns one raw source per symbol and
                // arm. Preserve the union of every earlier alias's
                // exports, and account for every displaced last use.
                // Prefer an input whose last reader would disappear.
                let rank = |v: usize| {
                    let born = t.live[v].0;
                    let internal = pair[0].lo < born && born <= pair[0].hi;
                    (internal || last(t, pair, v) != 0, t.p.tiers[v], v)
                };
                let previous = sym.origin[side];
                if previous == NIL || rank(r.origin) < rank(previous) {
                    sym.origin[side] = r.origin;
                }
                sym.all.push(r.origin);
                for v in [r.exit, r.secondary] {
                    if v != NIL && !sym.exits[side].contains(&v) {
                        sym.exits[side].push(v);
                    }
                }
            }
        }
        Self { symbols }
    }
}
struct Gap {
    from: usize,
    stop: usize,
    since: usize,
    events: Vec<(usize, usize, i16)>,
}
impl Gap {
    fn new(pair: [&Fragment; 2]) -> Self {
        Self {
            from: pair[0].hi,
            stop: pair[1].lo + 1,
            since: pair[0].lo,
            events: vec![],
        }
    }
    fn change(&mut self, z: usize, a: usize, b: usize, d: i16) {
        let s = a.max(self.from);
        let e = b.min(self.stop);
        if s < e {
            self.events.push((z, s, d));
            self.events.push((z, e, -d));
        }
    }
    fn charge(&mut self, idx: &Index, right: &mut Fragment) -> bool {
        self.events.sort_unstable();
        let mut tier = 0;
        let mut delta = 0i16;
        let mut from = 0;
        for &(z, at, d) in &self.events {
            if z != tier {
                debug_assert_eq!(delta, 0);
                tier = z;
            }
            if delta != 0 && from < at {
                if delta < 0 && (idx.range.min(from, at, tier) as i16) + delta < 0 {
                    return false;
                }
                if at == self.stop {
                    right.free[z] += delta as i8;
                }
            }
            from = at;
            delta += d;
        }
        debug_assert_eq!(delta, 0);
        true
    }
}

fn last(t: &Trace<'_>, p: [&Fragment; 2], id: usize) -> usize {
    t.reads[id]
        .iter()
        .rev()
        .copied()
        .find(|&at| p.iter().all(|f| at < f.lo || at >= f.hi))
        .map_or(0, |v| v + 1)
}
fn finish(t: &Trace<'_>, q: &mut Fragment, map: &[usize; N]) -> Option<()> {
    let n = q.products.len();
    if n == 0
        || n > M
        || q.groups.len() + q.events.len() > M
        || q.raw.len() > M
        || q.free.iter().any(|&v| v < 0)
    {
        return None;
    }
    q.initial.todo = bits(n);
    q.initial.parts.fill(0);
    q.base = 2 * n as i32;
    let mut slot = 0;
    for g in &mut q.groups {
        let terms = g.inputs.len() + g.jobs.count_ones() as usize;
        if slot + terms > P
            || terms == 0
            || terms > 8
            || g.jobs == 0 && !g.copied && (q.delay == 0 || g.inputs.len() < 2)
        {
            return None;
        }
        g.start = slot;
        for (j, &id) in g.inputs.iter().enumerate() {
            q.initial.parts[slot + j] = t.p.tiers[id] as u8
        }
        q.base += g.inputs.len() as i32 + g.tier as i32 - 2;
        slot += terms;
    }
    for p in &mut q.products {
        p.x = map[p.x];
        p.y = map[p.y];
        debug_assert!(p.x != NIL && p.y != NIL);
    }
    for (i, r) in q.raw.iter_mut().enumerate() {
        q.base += if r.jobs == 0 {
            r.detach(q.initial.mobile[i] % T as u8)
        } else {
            r.prepare(q.initial.mobile[i])
        };
    }
    Some(())
}
type Alias = (usize, u8);

struct Builder<'a, 'b> {
    t: &'a Trace<'b>,
    pair: [&'a Fragment; 2],
    idx: &'a Index,
    q: [Fragment; 2],
    jobs: [[Mask; N]; 2],
    map: [[usize; N]; 2],
    gap: Gap,
    scratch: usize,
    staged: Vec<usize>,
}
impl Builder<'_, '_> {
    fn alias(&self, x: usize, side: usize, prior: &[usize]) -> Option<usize> {
        let p = self.pair;
        let t = self.t;
        self.idx.aliases[x]
            .iter()
            .copied()
            .filter(|&v| {
                let (s, e, _) = t.live[v];
                if s > p[side].lo || e <= p[0].lo {
                    return false;
                }
                // A value produced in the left arm has to be exported.
                if p[0].lo < s && s <= p[0].hi {
                    return prior.contains(&v);
                }
                true
            })
            .min_by_key(|&v| {
                let extend = t.live[v].1 <= p[side].lo;
                let unit = t.p.tiers[v];
                (if self.scratch == 1 { false } else { extend }, unit, v)
            })
    }
    fn entry(
        &mut self,
        side: usize,
        x: usize,
        origin: Alias,
        fixed: bool,
        exits: &[Alias],
    ) -> Option<()> {
        let q = &mut self.q[side];
        if q.raw.len() == M || exits.len() > 2 {
            return None;
        }
        let (id, tier) = origin;
        let (v, out) = exits.first().copied().unwrap_or((NIL, 0));
        let mut r = Raw::new(id, v, if fixed { tier } else { 0 }, out, 0);
        if let Some(&(id, z)) = exits.get(1) {
            r.secondary = id;
            r.second = z
        }
        r.forks = self.t.forks;
        r.late = self.t.late;
        r.jobs = self.jobs[side][x];
        let i = q.raw.len();
        self.map[side][x] = i;
        let mut mobile = if fixed { 0 } else { tier };
        if r.jobs == 0 {
            if exits.is_empty() || q.events.len() == 4 {
                return None;
            }
            q.events.push(i);
            mobile += T as u8;
        }
        q.initial.mobile[i] = mobile;
        q.raw.push(r);
        Some(())
    }
    fn symbol(&mut self, sym: &Symbol) -> Option<()> {
        let x = sym.x;
        let t = self.t;
        let p = self.pair;
        let synthetic = t.live.len() + x;
        let old_left = &sym.exits[0];
        let mut outgoing = [Vec::new(), Vec::new()];
        for &v in &sym.exits[1] {
            outgoing[1].push((v, t.p.tiers[v] as u8))
        }
        let mut origins = [NIL; 2];
        if self.jobs[1][x] != 0 || !outgoing[1].is_empty() {
            origins[1] = if sym.origin[1] != NIL {
                sym.origin[1]
            } else if self.scratch >= 2 {
                let tier = (self.scratch - 1) as u8;
                outgoing[0].push((synthetic, tier));
                self.staged.push(x);
                self.gap.change(tier as usize, 0, usize::MAX, -1);
                synthetic
            } else {
                self.alias(x, 1, old_left)?
            };
        }
        for &v in old_left {
            if v == origins[1] || last(t, p, v) != 0 {
                outgoing[0].push((v, t.p.tiers[v] as u8));
            }
        }
        outgoing[0].sort_unstable_by_key(|&(v, z)| (z, v));
        if self.jobs[0][x] != 0 || !outgoing[0].is_empty() {
            origins[0] = if sym.origin[0] != NIL {
                sym.origin[0]
            } else {
                self.alias(x, 0, &[])?
            };
        }
        let mut fixed = [false; 2];
        let mut all = [NIL; 4 * M + 2];
        let values = &mut all[..2 + sym.all.len() + old_left.len()];
        values[..2].copy_from_slice(&origins);
        values[2..2 + sym.all.len()].copy_from_slice(&sym.all);
        values[2 + sym.all.len()..].copy_from_slice(old_left);
        values.sort_unstable();
        let mut prev = NIL;
        for &v in values.iter() {
            if v == prev || v == NIL || v == synthetic {
                continue;
            }
            prev = v;
            let (born, before, _) = t.live[v];
            let mut end = last(t, p, v);
            for (j, &id) in origins.iter().enumerate() {
                if id == v {
                    end = end.max(p[j].hi)
                }
            }
            if end == 0 && !old_left.contains(&v) {
                return None;
            }
            for (j, &id) in origins.iter().enumerate() {
                if id == v {
                    fixed[j] = end > p[j].hi
                }
            }
            let z = t.p.tiers[v];
            if born <= p[0].lo && end <= p[0].lo && before > p[0].lo {
                self.q[0].free[z] += 1;
                self.gap.since = self.gap.since.min(end.saturating_sub(1));
            }
            if before < end {
                self.gap.change(z, before, end, -1)
            }
            if before > end {
                self.gap.change(z, end, before, 1)
            }
        }
        for (side, &v) in origins.iter().enumerate() {
            if v == NIL {
                continue;
            }
            let z = if v == synthetic {
                self.scratch - 1
            } else {
                t.p.tiers[v]
            };
            self.entry(side, x, (v, z as u8), fixed[side], &outgoing[side])?;
        }
        Some(())
    }
}
pub(super) fn plan(
    t: &Trace<'_>,
    idx: &Index,
    p: [&Fragment; 2],
    labels: &Labels,
    d: &Dispatch,
    scratch: usize,
) -> Option<([Fragment; 2], usize, Vec<usize>)> {
    let mut b = Builder {
        t,
        pair: p,
        idx,
        q: [p[0].clone(), p[1].clone()],
        jobs: [[0; N]; 2],
        map: [[NIL; N]; 2],
        gap: Gap::new(p),
        scratch,
        staged: vec![],
    };
    for side in 0..2 {
        let q = &mut b.q[side];
        q.raw.clear();
        q.bindings = None;
        q.events.clear();
        q.initial.mobile.fill(0);
        q.products.clone_from(&d.products[side]);
        q.groups.clone_from(&d.groups[side]);
        for (j, v) in q.products.iter().enumerate() {
            q.groups[v.g].jobs |= 1 << j;
            b.jobs[side][v.x] |= 1 << j;
            b.jobs[side][v.y] |= 1 << j;
        }
    }
    for z in 1..T {
        if d.change[z] != 0 {
            b.gap.change(z, 0, usize::MAX, d.change[z] as i16)
        }
    }
    for symbol in &labels.symbols {
        b.symbol(symbol)?;
    }
    if scratch >= 2 && b.staged.is_empty() || !b.gap.charge(idx, &mut b.q[1]) {
        return None;
    }
    for side in 0..2 {
        finish(t, &mut b.q[side], &b.map[side])?
    }
    Some((b.q, b.gap.since, b.staged))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        apply,
        exchange::{dispatch, Edit},
        solve, Config,
    };
    #[test]
    fn folding_two_entrances_retains_the_first_entrances_export() {
        let mut p = sutro16::Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        // Swap two independent copies of B[14,4] so that the later
        // copy must be exported by the right arm. This arm reads
        // different incoming versions at products 591 and 592.
        p.ops.swap(1515, 1516);
        p.tiers.swap(N + 1515, N + 1516);
        let swap = |x: usize| {
            if x == N + 1515 {
                N + 1516
            } else if x == N + 1516 {
                N + 1515
            } else {
                x
            }
        };
        for op in &mut p.ops {
            op.a = swap(op.a);
            op.b = swap(op.b);
        }
        p.emit().unwrap();
        let t = Trace::new(&p).unwrap().with_alias_slots(4);
        let l = t.slice(1512, 1514).unwrap();
        let r = t.slice(1516, 1521).unwrap();
        assert_eq!(
            r.raw
                .iter()
                .filter(|v| t.tags[v.origin] == t.tags[N + 1514])
                .count(),
            2
        );
        let pair = [&l, &r];
        let labels = Labels::new(&t, pair);
        let idx = Index::new(&t);
        let d = dispatch(
            &t,
            pair,
            Edit {
                select: [NIL; 2],
                terms: None,
                pooled: false,
            },
        )
        .unwrap();
        let (arms, _, _) = plan(&t, &idx, pair, &labels, &d, 0).unwrap();
        assert!(arms[1].raw.iter().any(|r| r.exit == N + 1516));
        let cfg = Config {
            extra: 24,
            ..Default::default()
        };
        let patches = arms
            .iter()
            .map(|f| solve(f, cfg).unwrap().0.unwrap())
            .collect::<Vec<_>>();
        let q = apply(&p, patches.iter().collect()).unwrap();
        assert_eq!(
            q.verify().unwrap() as i32,
            p.score() as i32 - patches.iter().map(|p| p.gain).sum::<i32>()
        );
    }
}
