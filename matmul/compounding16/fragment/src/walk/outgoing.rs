//! Draw both the producing location and the slot-release location for
//! an outgoing sum. No exterior change enters the walk unless its
//! occupied lifetime can be packed with the other selected edits.
use super::*;
use crate::{ports, transfer::Hit};

fn option(w: usize, cfg: Config, gaps: bool, r: &mut Draw) -> ports::Options {
    let split = gaps && r.number(3) != 0;
    let left = if split {
        2 + r.number(w.saturating_sub(3).max(1))
    } else {
        w
    };
    ports::Options {
        width: left,
        right: if split {
            w.saturating_sub(left).max(2)
        } else {
            0
        },
        gap: if split {
            r.choose(&[1, 2, 2, 3, 4, 5, 7, 9, 12, 16, 24])
        } else {
            0
        },
        mask: r.choose(&[0, 1, 2, 3, 3, 3, 4, 8, 12, 15]),
        alternatives: r.choose(&[0, 1, 1, 2, 3, 4]),
        cfg,
        discounted: false,
        incoming: ports::Incoming::default(),
    }
}

fn retain(h: &Hit, trim: bool) -> bool {
    h.gain > 0 || !trim || h.edits[0].operations() <= h.edits[0].hi - h.edits[0].lo
}
fn incoming(r: &mut Draw) -> ports::Incoming {
    ports::Incoming {
        choices: r.choose(&[1, 2, 2, 3, 4]),
        radius: r.choose(&[1, 2, 2, 3, 4, 6]),
        changes: r.choose(&[2, 3, 4, 6]),
        slack: r.choose(&[0, 1, 2, 3]),
        nodes: 800,
    }
}
pub(super) fn perturb(
    t: &Trace<'_>,
    c: Options,
    cfg: Config,
    w: usize,
    r: &mut Draw,
    kind: usize,
    direct: &mut Vec<(Value, Program)>,
) -> Result<Option<Program>, String> {
    let idx = ports::Index::new(t);
    let mut counts = ports::Counts::default();
    let mut hits = vec![];
    let mut sites = if kind == 7 {
        idx.releases(t, r.choose(&[8, 16, 30, 64, 100]))
    } else {
        vec![]
    };
    if let Some((lo, hi)) = regions::interval(cfg) {
        sites.retain(|s| {
            let at = t.mul.partition_point(|p| p.at + N < s.value);
            lo <= at && at < hi
        });
    }
    let both = c.mask & BOTH_SIDES != 0;
    let attempts = if both {
        48 + 192 / regions::divisor(cfg)
    } else {
        100 + 480 / regions::divisor(cfg)
    };
    let require_move = r.number(3) != 0;
    for _ in 0..attempts {
        let n = (w + r.number(4)).clamp(4, 12);
        let mut settings = option(n, cfg, c.mask & (FROZEN | MIXED_GAPS | ONLY_GAPS) != 0, r);
        if both {
            settings.incoming = incoming(r)
        }
        let result = if kind == 7 {
            if sites.is_empty() {
                break;
            }
            let s = sites.swap_remove(r.number(sites.len()));
            settings.width = n / 2;
            settings.right = n - settings.width;
            idx.try_site(t, s, settings, &mut counts)?
        } else {
            let at = regions::draw(cfg, r, t.mul.len() - w);
            ports::search_one(t, &idx, at, settings, &mut counts)?
        };
        if let Some(h) = result {
            if require_move
                && h.gain == 0
                && h.details.get("incoming").is_none()
                && h.details["ports"].as_array().is_none_or(Vec::is_empty)
            {
                continue;
            }
            if retain(&h, c.cfg.mode & TRIM != 0) {
                hits.push(h)
            }
        }
    }
    let keep = transfer::select(hits);
    if keep.is_empty() {
        return Ok(None);
    }
    for h in keep.iter().filter(|h| h.gain > 0) {
        direct.push(crate::isolate::check(
            t,
            h.edits.iter().collect(),
            cfg,
            w,
            if kind == 6 { PORTS } else { RELEASE },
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
    let idx = ports::Index::new(t);
    let mut counts = ports::Counts::default();
    let mut hits = vec![];
    let mut cfg = plan.cfg;
    if cfg.mode & chain::MODES != 0 {
        cfg.extra = 0
    }
    let gap = c.mask & (MIXED_GAPS | ONLY_GAPS) != 0;
    for &at in &plan.starts {
        let mut opt = option(plan.width, cfg, gap, r);
        if c.mask & BOTH_SIDES != 0 && r.number(3) == 0 {
            opt.incoming = incoming(r)
        }
        if c.mask & ONLY_GAPS != 0 && opt.gap == 0 {
            opt.gap = 1 + r.number(12);
            opt.width = plan.width.div_ceil(2);
            opt.right = (plan.width / 2).max(1);
        }
        if let Some(h) = ports::search_one(t, &idx, at, opt, &mut counts)? {
            if retain(&h, c.cfg.mode & TRIM != 0) {
                hits.push(h)
            }
        }
    }
    let patches = transfer::select(hits)
        .into_iter()
        .flat_map(|h| h.edits)
        .collect();
    Ok((patches, counts.windows))
}
