//! Introduce dormant raw copies as extra entries in the order windows.
//! The activation, input, uses, placement and tier of each copy are
//! solved jointly. Removing disabled entries at decode keeps the relative
//! order of all other operations, including reads at last use.
use crate::{Bounds, Config, Prices, N};
use sutro16::{Code, Op, Program};

pub struct Trial {
    pub p: Program,
    pub prices: Prices,
    pub requests: Vec<(usize, usize)>,
}

pub fn prepare(
    p: &Program,
    r: &Prices,
    windows: &mut [Bounds],
    c: &Config,
) -> Result<Trial, String> {
    let tags = p.tags()?;
    let mut plans = vec![];
    for (region, &(lo, hi)) in windows.iter().enumerate() {
        let mut use_at = [(0usize, 0usize, usize::MAX, 0usize); N];
        for (i, op) in p.ops[lo..hi].iter().enumerate() {
            for v in [op.a, op.b] {
                if tags[v] >> 31 != 0 {
                    let raw = tags[v] as usize % N;
                    let info = &mut use_at[raw];
                    info.0 += p.tiers[v];
                    info.1 += 1;
                    if lo + i < info.2 {
                        info.2 = lo + i;
                        info.3 = v;
                    }
                }
                if op.code == Code::Copy {
                    break;
                }
            }
        }
        let mut options = vec![];
        for (raw, (cost, count, pos, v)) in use_at.into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            let explicit = c.offer.contains(&raw);
            if !explicit && (c.extra == 0 || cost <= count) {
                continue;
            }
            // Rank by the old read burden beyond the cost of one
            // access per use. The solver still charges the copy itself.
            options.push((explicit, cost - count, count, raw, pos, v));
        }
        options.sort_by(|x, y| {
            y.0.cmp(&x.0)
                .then(y.1.cmp(&x.1))
                .then(y.2.cmp(&x.2))
                .then(x.3.cmp(&y.3))
        });
        let mut extra = 0;
        for (k, (explicit, _, _, raw, pos, v)) in options.into_iter().enumerate() {
            if hi - lo + k >= 32 || !explicit && extra == c.extra {
                break;
            }
            if !explicit {
                extra += 1;
            }
            plans.push((pos, region, v, raw));
        }
    }
    if c.carriers > 0 {
        crate::carriers::plans(p, r, windows, c, &mut plans);
    }
    plans.sort_unstable();
    let mut q = p.clone();
    let mut prices = r.clone();
    for &(pos, region, v, name) in plans.iter().rev() {
        let remap = |x: usize| {
            if name >= N && x == v {
                N + pos
            } else {
                x + usize::from(x >= N + pos)
            }
        };
        for op in &mut q.ops[pos..] {
            op.a = remap(op.a);
            op.b = remap(op.b);
        }
        for u in &mut q.outputs {
            *u = remap(*u);
        }
        q.ops.insert(
            pos,
            Op {
                code: Code::Copy,
                a: v,
                b: v,
            },
        );
        q.tiers
            .insert(N + pos, if name >= N { p.tiers[v] } else { 1 });
        prices = prices.split(pos, c.phase);
        windows[region].1 += 1;
        for pair in &mut windows[region + 1..] {
            pair.0 += 1;
            pair.1 += 1;
        }
    }
    q.tags()?;
    Ok(Trial {
        p: q,
        prices,
        requests: plans
            .into_iter()
            .enumerate()
            .map(|(k, (i, _, _, v))| (i + k, v))
            .collect(),
    })
}

/// Rebuild the graph without any disabled slots, using their indices
/// after topological reordering. No remaining operation can read one.
pub fn remove(q: &mut Program, idle: &[bool]) -> Result<(), String> {
    let mut next = vec![usize::MAX; q.tiers.len()];
    let mut n = 0;
    for (v, dst) in next.iter_mut().enumerate() {
        if v < N || !idle[v - N] {
            *dst = n;
            n += 1;
        } else if q.ops[v - N].code != Code::Copy {
            return Err("attempt to remove arithmetic".into());
        }
    }
    let mut w = 0;
    for (i, &skip) in idle.iter().enumerate() {
        if skip {
            continue;
        }
        let mut op = q.ops[i];
        op.a = next[op.a];
        op.b = next[op.b];
        if op.a == usize::MAX || op.b == usize::MAX {
            return Err("disabled source still in use".into());
        }
        q.ops[w] = op;
        q.tiers[N + w] = q.tiers[N + i];
        w += 1;
    }
    q.ops.truncate(w);
    q.tiers.truncate(w + N);
    for v in &mut q.outputs {
        *v = next[*v];
    }
    Ok(())
}
