//! Generate additional proposals on merged cheap and dear traces,
//! then restore physical boundary prices and compute the real nominal
//! cost for each alternative. Only lifetimes within the pair can change
//! tier. The DP will choose prices for these values independently.
use super::{sources, Options, Patch, Prices, Stats, Trace, START};
use crate::{
    pooled::{Merged, Pair},
    timing,
};

fn restore(t: &Trace<'_>, p: &mut Patch, pair: [usize; 2]) -> Result<(), String> {
    for &(id, y) in &p.exports {
        if y < START || y - START >= p.ops.len() || id >= t.p.tiers.len() {
            return Err("unsupported pooled frontier export".into());
        }
        let z = &mut p.ops[y - START].1;
        if *z != t.p.tiers[id] {
            if !pair.contains(z) || !pair.contains(&t.p.tiers[id]) {
                return Err("pooled export crosses a third tier".into());
            }
            *z = t.p.tiers[id];
        }
    }
    let old = t.p.ops[p.lo..p.hi]
        .iter()
        .flat_map(|&op| sources(op))
        .map(|x| t.p.tiers[x] as i32)
        .sum::<i32>();
    let new = p
        .ops
        .iter()
        .flat_map(|&(op, _)| sources(op))
        .map(|x| {
            if x < START {
                t.p.tiers[x] as i32
            } else {
                p.ops[x - START].1 as i32
            }
        })
        .sum::<i32>();
    p.gain = old - new;
    Ok(())
}

type Bank = (Vec<Patch>, Vec<[usize; 3]>, Stats);
pub(super) fn candidates(
    prices: &Prices,
    t: &Trace<'_>,
    c: Options,
    starts: &[usize],
    bases: usize,
) -> Result<Bank, String> {
    if bases == 0 || bases > 7 {
        return Err("frontier bases must be in 1..7".into());
    }
    let mut patches = vec![];
    let mut positions = vec![];
    let mut work = Stats::default();
    let [low, high] = prices.tier;
    for kind in [1, 2, 4] {
        if bases & kind == 0 {
            continue;
        }
        let (merged, trace);
        let mut o = c;
        let view = if kind == 1 {
            t
        } else {
            o.slack = 0;
            o.scale = 0;
            o.cfg.mode &= !timing::POOL_OUTPUTS;
            merged = Merged::new(
                t.p,
                &[Pair {
                    low,
                    high,
                    expensive: kind == 4,
                }],
            )?;
            trace = merged
                .trace()?
                .with_delay(t.delay)
                .with_forks(t.forks)
                .with_late_exports(t.late)
                .with_alias_slots(t.alias_slots);
            &trace
        };
        for &at in starts {
            let (choices, stats) = prices.alternatives(view, at, o)?;
            work.add(stats);
            for (rank, mut q) in choices.into_iter().enumerate() {
                if kind != 1 {
                    restore(t, &mut q, prices.tier)?
                }
                positions.push([at, rank, kind]);
                patches.push(q);
            }
        }
    }
    Ok((patches, positions, work))
}
