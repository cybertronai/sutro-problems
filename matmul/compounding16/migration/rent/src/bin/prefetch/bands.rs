//! Pick two distant demand bands for the same raw value, or two
//! different products of a common output. The long interval between
//! them is traversed by the same transfer DP as each endpoint.
use super::{names, scramble, Config, Index, Task, N};

pub(super) fn tasks(
    t: &Index<'_>,
    c: &Config,
    seed: u64,
    cut: impl Fn(usize) -> usize,
) -> Vec<Task> {
    let p = t.p;
    let mut raw = vec![vec![]; N];
    let mut cells = vec![vec![]; 256];
    let inputs = |rank: usize| {
        let op = p.ops[t.products[rank]];
        let mut ids = [op.a, op.b].map(|v| t.tags[v] as usize % N);
        ids.sort_unstable();
        ids
    };
    let cell = |rank: usize| (t.tags[N + t.products[rank]] >> 16) as usize;
    for rank in 0..t.products.len() {
        for v in inputs(rank) {
            raw[v].push(rank);
        }
        cells[cell(rank)].push(rank);
    }
    let mut out = vec![];
    let same = c.mode & 131072 != 0;
    let minimum = if c.mode & 1048576 != 0 {
        (c.apart / 3).max(1)
    } else {
        1
    };
    for start in (c.start..c.stop).step_by(c.stride) {
        let end = start + c.span;
        if end + 1 + c.span > t.products.len() {
            break;
        }
        let mut options = vec![];
        for i in start..end {
            let ids = inputs(i);
            let mut visit = |g: usize, uses: &[usize]| {
                for &j in uses {
                    if j < end + minimum || j > end + c.apart {
                        continue;
                    }
                    let b = j
                        .saturating_sub(c.span / 2)
                        .max(end + 1)
                        .min(t.products.len() - c.span);
                    if b < end + minimum {
                        continue;
                    }
                    let salt =
                        scramble(seed ^ ((i as u64) << 32) ^ (j as u64) ^ ((g as u64) << 16));
                    let other = inputs(j);
                    let mut movers = if same {
                        let k = salt as usize % 2;
                        vec![ids[k], other[k], ids[1 - k], other[1 - k]]
                    } else {
                        let k = usize::from(ids[1] == g);
                        vec![g, ids[1 - k], other[1 - k]]
                    };
                    if salt & 4 != 0 && !same {
                        movers.swap(1, 2);
                    }
                    let common = if same {
                        0
                    } else {
                        let prior = |r: usize| {
                            let op = p.ops[t.products[r]];
                            if t.tags[op.a] as usize % N == g {
                                op.a
                            } else {
                                op.b
                            }
                        };
                        let (u, v) = (prior(i), prior(j));
                        6 * usize::from(u != v) + p.tiers[u].min(6) + p.tiers[v].min(6)
                    };
                    let edge = usize::from(i + 2 >= end) * 4;
                    options.push((common + edge + (salt % 31) as usize, salt, b, movers));
                }
            };
            if same {
                visit(cell(i), &cells[cell(i)]);
            } else {
                if c.mode & 524288 == 0 {
                    visit(ids[0], &raw[ids[0]]);
                }
                if c.mode & 262144 == 0 {
                    visit(ids[1], &raw[ids[1]]);
                }
            }
        }
        let Some((_, salt, b, mut picked)) = options.into_iter().max() else {
            continue;
        };
        let lo = cut(start);
        let hi = cut(b + c.span);
        let seam = [cut(end), cut(b)];
        if !c.symbols.is_empty() {
            picked = c.symbols.clone();
        } else {
            picked.truncate(c.movers);
            if picked.len() < c.movers {
                for v in names(t, c, lo, seam[0], salt)
                    .into_iter()
                    .chain(names(t, c, seam[1], hi, !salt))
                {
                    if picked.len() < c.movers && !picked.contains(&v) {
                        picked.push(v);
                    }
                }
            }
        }
        picked.sort_unstable();
        picked.dedup();
        out.push(Task {
            lo,
            hi,
            names: picked,
            goal: None,
            seam: Some(seam),
            outputs: vec![],
        });
    }
    if c.trials > 0 {
        out.sort_unstable_by_key(|x| scramble(seed ^ ((x.lo as u64) << 32) ^ x.hi as u64));
        out.truncate(c.trials);
    }
    out
}
