//! A single raw input can visit all eight columns of one strip. The
//! extreme columns often contain short cheap bursts, while an expensive
//! persistent name feeds the middle columns. Keep these transfers as
//! distinct movable definitions when rebuilding the surrounding bursts.
use super::*;
use std::cmp::Reverse;
use targets::{intersects, Target};
pub(super) fn all(t: &Trace<'_>, ix: &Index, args: &Args, c: &Options) -> Vec<Target> {
    let mut list = vec![];
    for (id, values) in ix.aliases.iter().enumerate() {
        if c.slab.axis & (1 << (id / 256)) == 0 {
            continue;
        }
        let mut uses = vec![];
        for &v in values {
            for &i in &ix.reads[v] {
                if t.p.ops[i].code == Code::Mul {
                    uses.push((ix.rank[i], v))
                }
            }
        }
        uses.sort_unstable();
        let mut begin = 0;
        while begin < uses.len() {
            let first = uses[begin].0;
            let mut end = begin + 1;
            while end < uses.len()
                && uses[end].0 - uses[end - 1].0 <= c.gap
                && uses[end].0 - first < 128
                && end - begin < c.active
            {
                end += 1
            }
            let region = &uses[begin..end];
            let last = region.last().unwrap().0 + 1;
            begin = end;
            if first < args.from
                || first >= args.to
                || intersects(first, last, c)
                || region.len() < c.depth.max(2)
            {
                continue;
            }
            let mut deep = 0;
            let mut raised = 0;
            let mut paid = 0;
            for &v in values {
                if v < N {
                    continue;
                }
                let u = t.p.ops[v - N].a;
                let rank = ix.rank[v - N];
                if rank >= first && rank < last {
                    let z = t.p.tiers[v];
                    deep = deep.max(z);
                    let n = ix.reads[u].partition_point(|&i| i < v - N);
                    if t.p.tiers[u] <= 2 && z >= 3 {
                        raised += n + 1
                    }
                    paid += t.p.tiers[u];
                }
            }
            if deep < c.min_tier {
                continue;
            }
            let mut labels = vec![];
            for &(i, v) in region {
                paid += t.p.tiers[v];
                labels.push((t.tags[N + t.slots[i]] >> 16) as usize)
            }
            labels.sort_unstable();
            let benefit = 50 * raised + paid;
            list.push(Target {
                first,
                last,
                labels,
                v: id,
                kind: "arch",
                near: raised,
                benefit: benefit as i32,
                gate: None,
                anchor: None,
                pattern: slab::Pattern::default(),
            });
        }
    }
    if c.shuffle {
        Rng(args.cfg.seed).shuffle(&mut list)
    } else {
        list.sort_by_key(|x| (Reverse(x.benefit), x.first))
    }
    list.truncate(args.count);
    list
}
pub(super) fn bridges(
    t: &Trace<'_>,
    ix: &Index,
    lo: usize,
    hi: usize,
    moving: &[bool],
    cfg: extract::Detach,
) -> Vec<usize> {
    if cfg.parks == 0 || cfg.focus >= N {
        return vec![];
    }
    let mut list = vec![];
    let mut rng = Rng(cfg.seed ^ 0x55afadeacaab5911);
    for &v in &ix.aliases[cfg.focus] {
        if v < lo + N || v >= hi + N {
            continue;
        }
        let u = t.p.ops[v - N].a;
        let z = t.p.tiers[u];
        let q = t.p.tiers[v];
        let mode = if u < lo + N {
            4
        } else if q > z {
            1
        } else {
            2
        };
        if cfg.park_mode & mode == 0 {
            continue;
        }
        let mut stack = vec![v];
        let mut jobs = 0;
        while let Some(w) = stack.pop() {
            for &i in &ix.reads[w] {
                if i >= hi {
                    continue;
                }
                if t.p.ops[i].code == Code::Copy {
                    stack.push(N + i)
                } else if moving[i - lo] {
                    jobs += 1
                }
            }
        }
        if jobs == 0 {
            continue;
        }
        let span = t.live[v].1 - t.live[v].0;
        let priority = 18 * usize::from(mode == 1) + jobs * 2 + span.min(50) / 3 + rng.draw(12);
        list.push((Reverse(priority), v));
    }
    list.sort_unstable();
    list.into_iter().take(cfg.parks).map(|p| p.1).collect()
}
