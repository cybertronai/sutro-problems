//! An expensive input can feed a low-tier alias used only by nearby
//! products. Removing that alias allows a long-lived sum to wait there
//! until its destination tier opens. Look for individual aliases and
//! pairs with overlapping reservations, even in unrelated columns.
use super::*;
use std::cmp::Reverse;
use targets::{intersects, Target};
struct Site {
    start: usize,
    stop: usize,
    source: usize,
    users: Vec<usize>,
    prior: i32,
}
pub(super) fn all(t: &Trace<'_>, ix: &Index, args: &Args, c: &Options) -> Vec<Target> {
    let mut list = vec![];
    let mut sites = vec![];
    for (i, op) in t.p.ops.iter().enumerate() {
        let v = N + i;
        let z = t.p.tiers[op.a];
        let q = t.p.tiers[v];
        if op.code != Code::Copy || t.tags[v] >> 31 == 0 || z < c.min_tier || z <= q {
            continue;
        }
        let n = ix.reads[v].len();
        if n < 2 || n > c.depth + 1 || ix.reads[v].iter().any(|&u| t.p.ops[u].code != Code::Mul) {
            continue;
        }
        let start = ix.rank[i];
        let stop = ix.rank[t.live[v].1];
        if start < args.from
            || start >= args.to
            || stop - start > c.gap
            || intersects(start, stop, c)
        {
            continue;
        }
        let users = ix.reads[v]
            .iter()
            .map(|&u| (t.tags[N + u] >> 16) as usize)
            .collect::<Vec<_>>();
        let mut largest = 0;
        let mut terms = 0;
        let mut target = 0;
        for j in i + 1..t.live[v].1 {
            let tag = t.tags[N + j];
            let d = t.p.tiers[N + j];
            if tag >> 31 != 0 || !users.contains(&((tag >> 16) as usize)) {
                continue;
            }
            if t.live[N + j].1 > t.live[v].1 {
                target = target.max(usize::from(d == z));
            } else if d > q {
                largest = largest.max(d - q);
                terms += 1;
            }
        }
        let direct = n as i32 * q as i32 - (n as i32 - 1) * z as i32;
        let pressure = usize::from(t.live[op.a].1 == i + 1);
        let prior = 12 * direct + (15 * target + 8 * largest + 3 * terms + 7 * pressure) as i32
            - (stop - start) as i32;
        sites.push(Site {
            start,
            stop,
            source: op.a,
            users,
            prior,
        });
    }
    let coupled = c.kind == "coupled";
    for (i, a) in sites.iter().enumerate() {
        let mut push = |b: &Site| {
            let first = a.start.min(b.start);
            let last = a.stop.max(b.stop);
            if last - first > c.gap || intersects(first, last, c) {
                return;
            }
            let mut labels = a.users.clone();
            labels.extend_from_slice(&b.users);
            labels.sort_unstable();
            labels.dedup();
            let shared = a.users.len() + b.users.len() - labels.len();
            list.push(Target {
                first,
                last,
                labels,
                v: a.source,
                benefit: if coupled {
                    a.prior + b.prior + 18 * shared as i32
                } else {
                    a.prior
                },
                kind: if coupled { "coupled" } else { "spill" },
                near: a.start.abs_diff(b.start),
                pattern: slab::Pattern::default(),
                gate: None,
                anchor: None,
            });
        };
        if !coupled {
            push(a);
            continue;
        }
        for b in &sites[..i] {
            if b.stop + c.edge >= a.start {
                push(b)
            }
        }
    }
    if c.shuffle {
        Rng(args.cfg.seed).shuffle(&mut list)
    } else {
        list.sort_by_key(|x| (Reverse(x.benefit), x.near, x.first))
    }
    list.truncate(args.count);
    list
}
