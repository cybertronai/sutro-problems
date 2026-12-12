//! Generate mutations by taking a residual path through the unchanged
//! prefix or suffix, then regenerate the local products and copies.
use super::*;
use crate::{routes, transfer::Hit};

fn option(c: Options, width: usize, cfg: Config, r: &mut Draw) -> routes::Options {
    let (first, last) = r.choose(&[(1, 6), (1, 9), (1, 16), (2, 8), (3, 12), (5, 23), (8, 20)]);
    routes::Options {
        width,
        first,
        last,
        delta: r.choose(&[1, 1, 1, 2, 2, 3]),
        slack: r.choose(&[0, 0, 0, 1, 1, 2]),
        budget: r.choose(&[40, 64, 100, 180, 300]),
        min_flips: r.choose(&[1, 1, 1, 2, 2, 3]),
        singles: r.choose(&[2, 3, 4, 5, 8]),
        doubles: if c.mask & BOTH_SIDES != 0 {
            r.choose(&[2, 4, 6, 9])
        } else {
            0
        },
        policy: r.number(6),
        cfg,
    }
}
fn select(hits: Vec<Hit>, cfg: Config) -> Vec<Hit> {
    let trim = cfg.mode & TRIM != 0;
    transfer::select(
        hits.into_iter()
            .filter(|h| {
                h.gain > 0
                    || !trim
                    || h.edits.iter().map(|e| e.operations()).sum::<usize>()
                        <= h.edits.iter().map(|e| e.hi - e.lo).sum::<usize>()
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
    let count = 40 + 170 / regions::divisor(cfg);
    let width = (w + r.number(3)).clamp(3, 10);
    let mut starts = (0..count)
        .map(|_| regions::draw(cfg, r, t.mul.len() - width))
        .collect::<Vec<_>>();
    starts.sort_unstable();
    starts.dedup();
    let run = if c.mask & CARRIERS != 0 {
        routes::carriers
    } else {
        routes::sweep
    };
    let (hits, _) = run(t, option(c, width, cfg, r), &starts, 1)?;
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
            ROUTES,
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
    let run = if c.mask & CARRIERS != 0 {
        routes::carriers
    } else {
        routes::sweep
    };
    let (hits, n) = run(t, option(c, plan.width, cfg, r), &plan.starts, 1)?;
    let patches = select(hits, cfg)
        .into_iter()
        .flat_map(|h| h.edits)
        .collect();
    Ok((patches, n.windows))
}

pub(super) fn unlock(
    t: &Trace<'_>,
    c: Options,
    cfg: Config,
    w: usize,
    r: &mut Draw,
    direct: &mut Vec<(Value, Program)>,
) -> Result<Option<Program>, String> {
    let both = c.mask & BOTH_SIDES != 0;
    let width = (w + r.number(3)).clamp(3, 10);
    let settings = routes::unlock::Options {
        first: r.choose(&[1, 1, 1, 2]),
        last: r.choose(&[5, 7, 9, 13, 16]),
        delta: r.choose(&[1, 1, 2]),
        budget: r.choose(&[28, 44, 64, 90]),
        length: 32,
        separation: if both { r.choose(&[1, 4, 8, 16]) } else { 1 },
        mask: if both { r.choose(&[2, 3, 3]) } else { 1 },
        min_flips: r.choose(&[1, 1, 2, 2, 3]),
        width,
        hops: if both {
            r.choose(&[1, 2, 3])
        } else {
            r.choose(&[1, 2, 4, 6])
        },
        steps: r.choose(&[1, 1, 2]),
        cfg,
    };
    let count = 100 + 340 / regions::divisor(cfg);
    let (mut hits, _) = routes::unlock::sweep(t, settings, None, 0, count, 1)?;
    if let Some((lo, hi)) = regions::interval(cfg) {
        hits.retain(|h| {
            let a = h.edits[0].lo;
            let b = h.edits.last().unwrap().hi;
            t.mul[lo].at < b && t.mul[hi - 1].at >= a
        });
    }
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
            UNLOCK,
            h.details.clone(),
        )?);
    }
    apply(t.p, keep.iter().flat_map(|h| h.edits.iter()).collect()).map(Some)
}

pub(super) fn displace(
    t: &Trace<'_>,
    c: Options,
    cfg: Config,
    w: usize,
    r: &mut Draw,
    direct: &mut Vec<(Value, Program)>,
) -> Result<Option<Program>, String> {
    let width = (w + r.number(3)).clamp(3, 8);
    let both = c.mask & BOTH_SIDES != 0;
    let anchor = routes::unlock::Options {
        first: r.choose(&[1, 1, 1, 2]),
        last: r.choose(&[5, 7, 9, 13, 16]),
        delta: r.choose(&[1, 2, 2, 3]),
        budget: r.choose(&[36, 64, 96]),
        length: 32,
        separation: 1,
        mask: if both {
            r.choose(&[7, 11, 15, 19, 23, 31])
        } else {
            r.choose(&[5, 9, 13, 17, 21])
        },
        min_flips: r.choose(&[1, 1, 1, 2]),
        width,
        hops: r.choose(&[1, 2, 2, 3]),
        steps: r.choose(&[1, 1, 2]),
        cfg,
    };
    let opt = routes::displace::Options {
        anchor,
        cap: r.choose(&[3, 4, 6]),
        depth: if both { r.choose(&[1, 1, 1, 2]) } else { 1 },
        slack: r.choose(&[0, 0, 1]),
    };
    let count = 60 + 210 / regions::divisor(cfg);
    let (hits, _) = routes::displace::sweep(t, opt, None, 0, count, 1)?;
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
            DISPLACE,
            h.details.clone(),
        )?);
    }
    apply(t.p, keep.iter().flat_map(|h| h.edits.iter()).collect()).map(Some)
}

pub(super) fn reroute(
    t: &Trace<'_>,
    c: Options,
    cfg: Config,
    w: usize,
    r: &mut Draw,
    direct: &mut Vec<(Value, Program)>,
) -> Result<Option<Program>, String> {
    let width = (w + r.number(3)).clamp(3, 9);
    let settings = crate::reroute::Options {
        width,
        mask: r.choose(&[1, 2, 4, 8, 15, 15, 17, 18, 20, 24, 31, 34, 36, 47, 63]),
        first: 1,
        last: r.choose(&[2, 3, 4]),
        length: 28,
        cap: r.choose(&[3, 4, 6]),
        slack: r.choose(&[0, 0, 1]),
        steps: r.choose(&[1, 1, 2]),
        reassign: if c.mask & BOTH_SIDES != 0 {
            r.choose(&[2, 3, 5, 8])
        } else {
            0
        },
        delta: r.choose(&[1, 2, 3]),
        cfg,
        ..Default::default()
    };
    let count = 45 + 180 / regions::divisor(cfg);
    let (hit, _) = crate::reroute::sweep(t, settings, None, 0, count, 1)?;
    let Some(h) = hit else { return Ok(None) };
    if h.gain > 0 {
        let details = json!({"edit":h.details,"before":sutro16::sha256(&t.p.emit()?),"isolated":sutro16::sha256(&h.program.emit()?),
            "score":h.program.score(),"mask":REROUTE,"width":width,"seed":cfg.seed,"jitter":cfg.jitter,"mode":cfg.mode,"pressure":cfg.pressure});
        direct.push((details, h.program.clone()));
    }
    Ok(Some(h.program))
}

pub(super) fn parity(
    t: &Trace<'_>,
    c: Options,
    cfg: Config,
    w: usize,
    r: &mut Draw,
    direct: &mut Vec<(Value, Program)>,
) -> Result<Option<Program>, String> {
    let Some((h, opt)) = choose_parity(t, c, cfg, w, r)? else {
        return Ok(None);
    };
    if h.gain > 0 {
        let details = json!({"edit":h.details,"before":sutro16::sha256(&t.p.emit()?),"isolated":sutro16::sha256(&h.program.emit()?),
            "score":h.program.score(),"mask":PARITY,"width":opt.width,"seed":cfg.seed,"jitter":cfg.jitter,"mode":cfg.mode,"pressure":cfg.pressure});
        direct.push((details, h.program.clone()));
    }
    Ok(Some(h.program))
}

pub(super) fn choose_parity(
    t: &Trace<'_>,
    c: Options,
    cfg: Config,
    w: usize,
    r: &mut Draw,
) -> Result<Option<(crate::parity::ResultProgram, crate::parity::Options)>, String> {
    use crate::parity;
    let width = w.clamp(3, 8);
    let both = c.mask & BOTH_SIDES != 0;
    if c.mask & HUNT != 0 {
        // A separate stream leaves the ordinary trajectory unchanged
        // until a direct saving is found.
        let mut picker = Draw(cfg.seed ^ 0xc85953abe2fa5c79);
        let mut ids = vec![];
        for i in 0..15 {
            for j in i + 1..16 {
                let id = i * 16 + j;
                let row = |i: usize| (i / 5).min(2);
                if row(i) == row(j) && picker.number(3) == 0 {
                    ids.push(id)
                }
                if i / 8 == j / 8 && picker.number(10) == 0 {
                    ids.push(id + 256)
                }
                if i / 2 == j / 2 && picker.number(3) == 0 {
                    ids.push(id + 512)
                }
            }
        }
        let mut mask = parity::INNER | 127 | parity::DIRECT;
        if c.mask & DOTS != 0 {
            mask |= parity::DOTS
        }
        if c.mask & ALIASES != 0 {
            mask |= parity::ALIASES
        }
        if c.mask & BRANCHED != 0 {
            mask |= parity::BRANCH
        }
        if c.mask & PICKS != 0 {
            mask |= parity::PICK
        }
        if c.mask & (STRANDS | UNSEEN | RETIRE | MATRIX) != 0 {
            mask |= parity::STRANDS;
            if c.mask & MATRIX != 0 {
                mask |= parity::MATRIX;
            }
            if c.mask & RETIRE != 0 {
                mask |= parity::RETIRE;
            }
            if c.mask & UNSEEN != 0 {
                mask |= parity::UNSEEN
            }
        }
        let glance = parity::Options {
            mask,
            width,
            cap: picker.choose(&[1, 2, 2, 3]),
            length: picker.choose(&[48, 64, 96, 128, 256]),
            slack: 0,
            steps: 1,
            bases: picker.choose(&[0, 1, 1, 2]),
            reassign: if both { 3 } else { 0 },
            cfg,
            ..Default::default()
        };
        if let Some(h) = parity::subset(t, glance, &ids)?.0 {
            return Ok(Some((h, glance)));
        }
    }
    let mut opt = parity::Options {
        width,
        mask: parity::INNER | r.choose(&[31, 63, 127, 575, 639, 639]),
        cap: r.choose(&[2, 3, 4, 6]),
        length: r.choose(&[32, 64, 128, 256, 1024]),
        slack: r.choose(&[0, 0, 1]),
        steps: r.choose(&[1, 2]),
        bases: r.choose(&[0, 1, 1, 2, 3]),
        reassign: if both { r.choose(&[0, 1, 2, 3]) } else { 0 },
        cfg,
        ..Default::default()
    };
    if c.mask & DOTS != 0 {
        opt.mask |= parity::DOTS
    }
    if c.mask & ALIASES != 0 {
        opt.mask |= parity::ALIASES
    }
    if c.mask & BRANCHED != 0 {
        opt.mask |= parity::BRANCH;
        if r.number(3) == 0 {
            opt.mask |= parity::BRANCH_ONLY;
        }
    }
    if c.mask & ROTATE_LINES != 0 && r.number(2) == 0 {
        opt.mask |= parity::ORBIT;
        opt.cap = opt.cap.max(6);
    }
    if c.mask & PICKS != 0 && opt.mask & parity::ORBIT == 0 {
        opt.mask |= parity::PICK;
        if r.number(3) == 0 {
            opt.mask |= parity::PICK_ONLY;
        }
    }
    if c.mask & FORESTS != 0 && opt.mask & parity::ORBIT == 0 {
        opt.mask |= parity::FOREST;
        if r.number(3) == 0 {
            opt.mask |= parity::FOREST_ONLY;
        }
    }
    if c.mask & (LINKS | PROJECT) != 0 {
        opt.mask &= !parity::ORBIT;
        opt.mask |= parity::LINKS | parity::NEUTRAL | parity::FOCUS;
        if c.mask & PROJECT != 0 {
            opt.mask |= parity::PROJECT;
        }
        opt.width = (width + 2).min(10);
        opt.budget = 6;
        opt.steps = 3;
    }
    if c.mask & (STRANDS | UNSEEN | RETIRE | MATRIX) != 0 {
        opt.mask &= !(parity::ORBIT | parity::PICK | parity::PICK_ONLY);
        opt.mask |= parity::STRANDS | parity::NEUTRAL;
        if c.mask & MATRIX != 0 {
            opt.mask = (opt.mask & !(parity::FOREST | parity::FOREST_ONLY)) | parity::MATRIX;
        }
        if c.mask & RETIRE != 0 {
            opt.mask |= parity::RETIRE;
            opt.cap = opt.cap.max(8);
        }
        if c.mask & UNSEEN != 0 {
            opt.mask |= parity::UNSEEN
        }
    }
    if c.mask & PACK != 0 {
        opt.mask |= parity::PACK | parity::FOCUS;
        opt.budget = opt.budget.clamp(6, 12);
    }
    // Choose a line touched by the nominated band. The second line
    // can be an arbitrary partner, most often from the same tile.
    for _ in 0..(2 + 8 / regions::divisor(cfg)) {
        let axis = r.choose(&[0, 0, 0, 1, 2, 2]);
        let at = t.mul[regions::draw(cfg, r, t.mul.len())].at;
        let tag = t.tags[at + N];
        let x = match axis {
            0 => tag as usize >> 20,
            1 => tag as usize >> 16 & 15,
            _ => tag.trailing_zeros() as usize,
        };
        let (lo, hi) = if r.number(6) == 0 {
            (0, 16)
        } else {
            match axis {
                0 => match x {
                    0..=4 => (0, 5),
                    5..=9 => (5, 10),
                    _ => (10, 16),
                },
                1 => (x & 8, (x & 8) + 8),
                _ => (x & 14, (x & 14) + 2),
            }
        };
        let v = lo + r.number(hi - lo - 1);
        let y = v + usize::from(v >= x);
        let id = axis * 256 + x.min(y) * 16 + x.max(y);
        if let Some(h) = parity::sweep(t, opt, Some(id), 0, 1)?.0 {
            return Ok(Some((h, opt)));
        }
    }
    Ok(None)
}
