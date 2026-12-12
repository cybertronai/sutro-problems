//! Combine the central alias merger with a fresh cheap copy at either
//! end. In the B-centred case the two consumers share one A(i,k), in
//! different columns. One of them is a product in a row being rebuilt,
//! or its mate just before/after that interval. Moving the earlier
//! product's followers and the later product's prerequisites together
//! permits a crossing even when both B lifetimes originally did not meet.
use super::{stage::Run, Body, Code, Config, Index, Op, Plan, N, W};
use crate::roles::tight;

#[derive(Clone, Copy)]
pub(super) struct Link {
    source: usize,
    a: usize,
    b: usize,
    lo: usize,
    hi: usize,
    axis: usize,
}
pub(super) fn locate(t: &Index<'_>, c: &Config, g: &Body, axis: usize) -> Vec<Link> {
    if c.collapse_cross == 0 {
        return vec![];
    }
    let p = t.p;
    let base = g.lo.saturating_sub(c.prior);
    let end = g.hi.saturating_add(c.reach).min(p.ops.len());
    let other = |i: usize| {
        let o = p.ops[i];
        if (t.tags[o.a] as usize % N < 256) == (axis == 2) {
            o.a
        } else {
            o.b
        }
    };
    let dot = |i: usize| t.tags[N + i] >> 16;
    let products = (base..end)
        .filter(|&i| p.ops[i].code == Code::Mul && p.tiers[other(i)] >= c.splice_tier)
        .collect::<Vec<_>>();
    let mut out = vec![];
    for &x in &products {
        if !g.users.iter().any(|&u| dot(u) == dot(x)) {
            continue;
        }
        let source = other(x);
        for &y in &products {
            if (g.lo..g.hi).contains(&y) || source != other(y) || x == y {
                continue;
            }
            // Include the second product's immediately following reductions,
            // so that delaying the other product has room to free a slot.
            let (a, b) = (x.min(y), x.max(y));
            let (lo, mut hi) = (g.lo.min(a), g.hi.max(b + 1));
            if b >= g.hi {
                let chain = t.chain(b, (b + 4).min(p.ops.len()));
                hi = chain.last() + 1;
            }
            if hi - lo + 1 > W {
                continue;
            }
            out.push(Link {
                source,
                a,
                b,
                lo,
                hi,
                axis,
            });
        }
    }
    out.sort_unstable_by_key(|x| (std::cmp::Reverse(p.tiers[x.source]), x.b - x.a, x.a));
    out.dedup_by_key(|x| (x.a, x.b));
    out
}
impl Link {
    pub(super) fn try_orders(
        self,
        r: &mut Run<'_, '_>,
        g: &Body,
        mut plan: Plan,
        order: &[usize],
        graph: &mut [Op],
    ) {
        let Self {
            source,
            a,
            b,
            lo,
            hi,
            axis,
        } = self;
        let p = r.t.p;
        graph[lo..g.lo].copy_from_slice(&p.ops[lo..g.lo]);
        graph[g.hi..hi].copy_from_slice(&p.ops[g.hi..hi]);
        let old = [graph[a], graph[b]];
        graph[hi] = Op {
            code: Code::Copy,
            a: source,
            b: source,
        };
        for id in [a, b] {
            let op = &mut graph[id];
            if op.a == source {
                op.a = N + hi
            } else {
                debug_assert_eq!(op.b, source);
                op.b = N + hi
            }
        }
        let mut list = Vec::with_capacity(W);
        for i in (lo..g.lo).chain(order.iter().copied()).chain(g.hi..hi) {
            if i == a {
                list.push(hi)
            }
            list.push(i);
        }
        plan.split = 104 + axis;
        plan.plain = false;
        plan.source = source;
        plan.gap = a;
        plan.left = r.t.chain(a, 0);
        plan.right = r.t.chain(b, 0);
        let moves = tight::orders(graph, &list, lo, hi, r.c.collapse_cross);
        for ids in moves
            .iter()
            .chain(std::iter::once(&list))
            .take(r.c.collapse_cross)
        {
            r.out.tried += 1;
            if let Some(q) =
                r.e.splice(r.t, plan, *r.target, r.c.nodes, (lo, hi, ids), graph)
            {
                *r.target = q.saving + 1;
                r.out.best = Some(q);
            }
        }
        graph[a] = old[0];
        graph[b] = old[1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, Program};
    #[test]
    fn pairs_from_neighboring_columns_recover_valid_programs() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for axis in [1, 2] {
            let c = Config {
                axis,
                collapse_single: true,
                collapse_tail: 4,
                collapse: 3,
                collapse_cross: 3,
                collapse_tier: 4,
                splice_tier: 2,
                ..Config::default()
            };
            let mut e = Engine::new(&p, c.loan);
            let r = super::super::search(&t, &mut e, &c, -30);
            if r.tried == 0 {
                assert_eq!(axis, 1);
                continue;
            }
            let q = r.best.unwrap().apply(&p).unwrap();
            assert!(q.verify().unwrap() <= p.score() + 30);
        }
    }
}
