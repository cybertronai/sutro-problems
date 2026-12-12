//! Sample alternative reductions crossing one output cut.
use super::*;
use crate::{partition as cuts, transfer::Hit};

fn option(width: usize, cfg: Config, r: &mut Draw) -> cuts::Options {
    cuts::Options {
        width,
        mask: r.choose(&[7, 13, 14, 15, 15, 23, 29, 30, 31, 31]),
        cap: r.choose(&[2, 3, 5, 7, 9]),
        alternatives: r.choose(&[0, 1, 2, 3, 5]),
        cfg,
        ..Default::default()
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
    cfg: Config,
    w: usize,
    r: &mut Draw,
    direct: &mut Vec<(Value, Program)>,
) -> Result<Option<Program>, String> {
    let width = (w + r.number(4) - 1).clamp(3, 10);
    let count = 100 + 384 / regions::divisor(cfg);
    let mut starts = (0..count)
        .map(|_| regions::draw(cfg, r, t.mul.len() - width))
        .collect::<Vec<_>>();
    starts.sort_unstable();
    starts.dedup();
    let (hits, _) = cuts::sweep(t, option(width, cfg, r), &starts, 1)?;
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
            PARTITION,
            h.details.clone(),
        )?);
    }
    apply(t.p, keep.iter().flat_map(|h| h.edits.iter()).collect()).map(Some)
}
pub(super) fn probe(
    t: &Trace<'_>,
    r: &mut Draw,
    plan: &Plan,
) -> Result<(Vec<Patch>, usize), String> {
    let mut cfg = plan.cfg;
    if cfg.mode & chain::MODES != 0 {
        cfg.extra = 0
    }
    let width = plan.width.clamp(3, 10);
    let (hits, n) = cuts::sweep(t, option(width, cfg, r), &plan.starts, 1)?;
    Ok((
        select(hits, cfg)
            .into_iter()
            .flat_map(|h| h.edits)
            .collect(),
        n.windows,
    ))
}
