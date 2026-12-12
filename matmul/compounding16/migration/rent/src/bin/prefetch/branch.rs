//! Look for an expensive use just after a cheaper alias was retired.
//! Bring the k partner of that use before a nearby retirement of the
//! other raw operand. Include the two original raw carriers and the
//! output where both those carriers retire, if it is shared.
use super::{scramble, Code, Config, Index, Task, N};
use std::cmp::Reverse;
pub(super) fn tasks(t: &Index<'_>, c: &Config, seed: u64) -> Vec<Task> {
    let p = t.p;
    let label = |v: usize| t.tags[v] as usize % N;
    let cell = |i: usize| (t.tags[N + i] >> 16) as usize;
    let row = |i: usize, side: usize| {
        let o = p.ops[i];
        if label(o.a) / 256 == side {
            o.a
        } else {
            o.b
        }
    };
    let mut list = vec![];
    for (i, copy) in p.ops.iter().enumerate() {
        if copy.code != Code::Copy || t.tags[copy.a] >> 31 == 0 || p.tiers[N + i] >= p.tiers[copy.a]
        {
            continue;
        }
        let u = copy.a;
        let id = label(u);
        let side = id / 256;
        let retire = t.lives[N + i].1;
        if retire >= t.lives[u].1 || retire <= i + 1 {
            continue;
        }
        let limit = (retire + c.branch).min(t.lives[u].1);
        for at in retire..limit {
            if p.ops[at].code != Code::Mul || row(at, side) != u {
                continue;
            }
            let rank = t.products.partition_point(|&x| x < at);
            if rank < c.start || rank >= c.stop {
                continue;
            }
            for partner in
                at.saturating_sub(c.span + 2).max(retire)..(at + c.span + 3).min(p.ops.len())
            {
                if partner == at || p.ops[partner].code != Code::Mul || cell(partner) != cell(at) {
                    continue;
                }
                let peer = row(partner, side);
                let b = row(partner, 1 - side);
                let center = partner.min(at);
                let right = center.saturating_sub(c.span / 2);
                for lo in retire..right {
                    if p.ops[lo].code != Code::Mul {
                        continue;
                    }
                    let before = row(lo, 1 - side);
                    if label(before) != label(b)
                        || c.mode & 16777216 == 0 && p.tiers[before] >= p.tiers[b]
                    {
                        continue;
                    }
                    let left = lo + c.span;
                    if left >= right {
                        continue;
                    }
                    let hi = (partner.max(at) + 2).min(p.ops.len());
                    let mut movers = vec![id, label(b), label(peer), label(row(at, 1 - side))];
                    if !c.symbols.is_empty() {
                        movers = c.symbols.clone();
                    } else {
                        movers.truncate(c.movers);
                    }
                    movers.sort_unstable();
                    movers.dedup();
                    let mut outputs = vec![];
                    let mut push = |g: usize| {
                        if g < 256 && outputs.len() < c.dots && !outputs.contains(&g) {
                            outputs.push(g)
                        }
                    };
                    push(cell(at));
                    let end = [u, peer].map(|v| t.lives[v].1 - 1);
                    if cell(end[0]) == cell(end[1]) {
                        push(cell(end[0]));
                    }
                    for j in (right..center)
                        .rev()
                        .chain((lo..left).rev())
                        .chain(center..hi)
                    {
                        if p.ops[j].code == Code::Mul {
                            push(cell(j));
                        }
                    }
                    if !c.outputs.is_empty() {
                        outputs = c.outputs.clone();
                    }
                    let pick = scramble(
                        seed ^ ((i as u64) << 40)
                            ^ ((lo as u64) << 24)
                            ^ ((partner as u64) << 12)
                            ^ at as u64,
                    );
                    let weight = p.tiers[u].min(6) - p.tiers[N + i].min(6)
                        + 3 * usize::from(cell(end[0]) == cell(end[1]))
                        + usize::from(p.tiers[before] < p.tiers[b]);
                    list.push((
                        Reverse(weight),
                        pick,
                        Task {
                            lo,
                            hi,
                            names: movers,
                            outputs,
                            seam: Some([left, right]),
                            goal: None,
                        },
                    ));
                }
            }
        }
    }
    list.sort_unstable_by_key(|x| (x.0, x.1));
    list.into_iter()
        .step_by(c.stride)
        .take(if c.trials == 0 { usize::MAX } else { c.trials })
        .map(|x| x.2)
        .collect()
}
