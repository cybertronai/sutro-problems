//! A paid local rearrangement can expose outside capacity even when
//! the best disjoint set of local savings has only matched the debt.
use super::{Counts, Program, Settings, Site, Trace, N, T};
use crate::parity::{aliases, marginal::frontier::forks::order};
use sutro16::Code;

pub(super) fn polish(
    p: &mut Program,
    c: Settings,
    sites: &[Site],
    seed: u64,
    n: &mut Counts,
) -> Result<(), String> {
    let before = p.score();
    n.polishes += 1;
    if c.finish & 4 != 0 {
        let t = Trace::new(p)?;
        let mut clock = vec![0; t.p.ops.len() + 1];
        for (i, op) in p.ops.iter().enumerate() {
            let removed = op.code == Code::Copy && p.tiers[op.a] <= 2 && p.tiers[N + i] <= 2;
            clock[i + 1] = clock[i] + usize::from(!removed);
        }
        let mut bands = Vec::<[usize; 2]>::new();
        for s in sites {
            let lo = clock[t.mul[s.start].at].saturating_sub(12);
            let hi = (clock[t.mul[s.end - 1].at + 1] + 12).min(*clock.last().unwrap());
            if let Some(last) = bands.last_mut().filter(|p| p[1] >= lo) {
                last[1] = last[1].max(hi);
            } else {
                bands.push([lo, hi])
            }
        }
        let options = order::Options {
            lead: c.shift,
            lag: c.shift,
            seed,
            ..Default::default()
        };
        let flex = order::Flexibility {
            local_terms: true,
            alias_reads: true,
            tie_mask: 257,
            ..Default::default()
        };
        let result = order::reorder_bands(&t, [1, 2], options, flex, &bands)?;
        n.visits += result.counts.visits;
        *p = result.assignment.program;
    }
    let [a, b] = c.tiers;
    if c.finish & 1 != 0 {
        aliases::assign(p, a, b, seed, 0)?;
    }
    if c.finish & 2 != 0 {
        for v in [a.saturating_sub(1), a, b - 1, b] {
            if v != 0 && v + 1 < T && [v, v + 1] != c.tiers {
                aliases::assign(p, v, v + 1, seed, 0)?;
            }
        }
    }
    let now = p.score();
    if now > before {
        return Err("finishing raised the bill".into());
    }
    n.recoveries += usize::from(now < before);
    Ok(())
}
