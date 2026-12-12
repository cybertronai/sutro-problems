//! A broad panel may keep an input at its old tier until just after
//! computing the last partial sum in the previous column. Identify the
//! brief overlap where a temporary sum could wait for that exact slot.
use super::*;
use std::cmp::Reverse;
use targets::{intersects, Target};
pub(super) fn all(t: &Trace<'_>, ix: &Index, args: &Args, c: &Options) -> Vec<Target> {
    let mut list = vec![];
    if c.gap == 0 || c.depth == 0 {
        return list;
    }
    for (i, &tag) in t.tags[N..].iter().enumerate() {
        let v = N + i;
        let z = t.p.tiers[v];
        let (a, b, _) = t.live[v];
        let at = ix.rank[i];
        if tag >> 31 != 0 || z < c.min_tier || b - a < 3 || at < args.from || at >= args.to {
            continue;
        }
        let mut u = v;
        while t.p.ops[u - N].code != Code::Mul {
            let op = t.p.ops[u - N];
            u = op.a.max(op.b);
        }
        let source = t.p.ops[u - N].a;
        let label = (tag >> 16) as usize;
        let mut options = vec![];
        let mut offered = [false; K];
        let waiting = (1..=4).find(|&q| t.room[a][q] > 0).unwrap_or(5) as i32;
        // A more expensive old partial could fill the outgoing slot.
        let prior = (v.saturating_sub(42).max(N)..v)
            .filter(|&x| t.tags[x] >> 31 == 0 && t.live[x].1 > a && t.live[x].1.abs_diff(b) < 96)
            .map(|x| t.p.tiers[x])
            .max()
            .unwrap_or(z);
        for j in a + 1..=a.saturating_add(c.gap).min(b - 1).min(t.p.ops.len()) {
            let op = t.p.ops[j - 1];
            for x in [op.a, op.b] {
                let d = t.p.tiers[x];
                if t.live[x].1 != j
                    || offered[d]
                    || d == z
                    || d.abs_diff(z) > c.pool.reach
                    || t.room[a][d] > 0
                    || t.room[j][d] == 0
                {
                    continue;
                }
                offered[d] = true;
                let first = at.saturating_sub(usize::from(t.p.ops[i].code != Code::Mul));
                let stop = (ix.rank[j] + 1).min(4096);
                if first >= stop || intersects(first, stop, c) {
                    continue;
                }
                let saving = prior.max(z) as i32 - d as i32 - waiting;
                let right = (b - j).min(36) as i32;
                let benefit = 17 * saving - 5 * (j - a) as i32 + right + 12 * i32::from(d >= 4);
                options.push((Reverse(benefit), j - a, d, first, stop));
            }
        }
        options.sort_unstable();
        for (Reverse(benefit), near, d, first, last) in options.into_iter().take(c.depth) {
            list.push(Target {
                v: source,
                first,
                last,
                labels: vec![label],
                kind: "sum",
                near,
                benefit,
                gate: None,
                anchor: Some((v, d)),
                pattern: slab::Pattern::default(),
            })
        }
    }
    if c.shuffle {
        Rng(args.cfg.seed).shuffle(&mut list)
    } else {
        list.sort_by_key(|s| (Reverse(s.benefit), s.near, s.first))
    }
    list.truncate(args.count);
    list
}
