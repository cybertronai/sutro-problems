//! Joint product exchanges, sampled either as a mutation or as a
//! follow-up close to a product whose share of the bill increased.
use super::*;
use crate::{exchange as bundles, transfer::Hit};

fn option(c: Options, width: usize, cfg: Config, r: &mut Draw) -> bundles::Options {
    let gap = r.choose(&[0, 1, 1, 1, 2, 2, 3, 4, 5, 7]);
    let far = if r.number(3) == 0 {
        r.choose(&[8, 12, 16, 24, 40, 80])
    } else {
        gap
    };
    let mut mask = r.choose(&[2, 3, 4, 6, 7, 18, 19, 23, 23, 23]);
    if c.mask & BOTH_SIDES != 0 {
        mask |= bundles::STAGE | bundles::CHEAP
    }
    bundles::Options {
        width,
        right: (width + r.number(3) - 1).clamp(2, 10),
        gap,
        far,
        mask,
        steps: r.choose(&[1, 2, 2, 3]),
        cap: r.choose(&[2, 3, 5, 7]),
        slack: r.choose(&[1, 2, 3, 4, 5]),
        scratch: r.choose(&[2, 3, 4, 6]),
        cfg,
    }
}
fn select(hits: Vec<Hit>, cfg: Config) -> Vec<Hit> {
    transfer::select(
        hits.into_iter()
            .filter(|h| {
                h.gain > 0
                    || cfg.mode & TRIM == 0
                    || h.edits.iter().map(|p| p.operations()).sum::<usize>()
                        <= h.edits.iter().map(|p| p.hi - p.lo).sum::<usize>()
            })
            .collect(),
    )
}
pub(super) fn perturb(
    t: &Trace<'_>,
    c: Options,
    cfg: Config,
    w: usize,
    r: &mut Draw,
    direct: &mut Vec<(Value, Program)>,
) -> Result<Option<Program>, String> {
    let count = 100 + 340 / regions::divisor(cfg);
    let width = (w + r.number(3) - 1).clamp(3, 8);
    let mut starts = (0..count)
        .map(|_| regions::draw(cfg, r, t.mul.len() - width))
        .collect::<Vec<_>>();
    starts.sort_unstable();
    starts.dedup();
    let (hits, _) = bundles::sweep(t, option(c, width, cfg, r), &starts, 1)?;
    let keep = select(hits, cfg);
    if keep.is_empty() {
        return Ok(None);
    }
    for h in keep.iter().filter(|h| h.gain > 0) {
        direct.push(crate::isolate::check(
            t,
            h.edits.iter().collect(),
            cfg,
            width,
            EXCHANGE,
            h.details.clone(),
        )?);
    }
    apply(t.p, keep.iter().flat_map(|h| h.edits.iter()).collect()).map(Some)
}
pub(super) fn probe(
    t: &Trace<'_>,
    c: Options,
    r: &mut Draw,
    plan: &Plan,
) -> Result<(Vec<Patch>, usize), String> {
    let mut cfg = plan.cfg;
    if cfg.mode & chain::MODES != 0 {
        cfg.extra = 0
    }
    let width = (plan.width + 1).div_ceil(2).clamp(3, 9);
    let (hits, n) = bundles::sweep(t, option(c, width, cfg, r), &plan.starts, 1)?;
    Ok((
        select(hits, cfg)
            .into_iter()
            .flat_map(|h| h.edits)
            .collect(),
        n.windows,
    ))
}
