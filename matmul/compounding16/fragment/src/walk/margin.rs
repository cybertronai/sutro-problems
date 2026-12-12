//! Keep the sampled mutation and every random draw independent of
//! optional changes to the cut-price assumptions during diagnostics.
use super::{regions, Config, Draw, Trace, ALIASES, DOTS, SHORTLIST};
use crate::{
    parity::marginal,
    saddle::{reprice::Counts, Hit},
};

pub(super) struct Batch {
    pub prices: marginal::Prices,
    pub settings: marginal::Options,
    pub starts: Vec<usize>,
    pub gap: usize,
}
impl Batch {
    pub fn draw(
        t: &Trace<'_>,
        c: super::Options,
        cfg: Config,
        w: usize,
        r: &mut Draw,
    ) -> Result<Self, String> {
        let width = w.clamp(3, 9);
        let (a, b) = r.choose(&[
            (1, 2),
            (2, 3),
            (1, 3),
            (2, 4),
            (3, 4),
            (3, 5),
            (4, 5),
            (5, 6),
            (8, 9),
            (12, 13),
        ]);
        let make = if c.mask & super::CIRCULATION != 0 {
            marginal::Prices::smooth_circulation
        } else if c.mask & super::SMOOTH_MIN != 0 {
            marginal::Prices::smooth_min
        } else if c.mask & super::SMOOTH != 0 {
            marginal::Prices::smooth_span
        } else {
            marginal::Prices::new
        };
        let prices = make(t.p, a, b)?;
        let count = 60 + 240 / regions::divisor(cfg);
        let starts = (0..count)
            .map(|_| regions::draw(cfg, r, t.mul.len() - width))
            .collect::<Vec<_>>();
        let policy = if c.mask & ALIASES != 0 {
            8
        } else if c.mask & DOTS != 0 {
            4
        } else {
            0
        };
        let shortlist = c.mask & SHORTLIST != 0;
        let settings = marginal::Options {
            width,
            slack: r.choose(&[0, 1, 1, 1, 2]),
            scale: if shortlist {
                r.choose(&[-25, -10, 0, 0, 15, 50])
            } else {
                r.choose(&[20, 40, 60, 80, 100, 120])
            },
            completions: if shortlist {
                r.choose(&[5, 8, 12, 24])
            } else {
                1
            },
            radius: if shortlist {
                r.choose(&[0, 3, 6, 12, 24])
            } else {
                0
            },
            mask: policy | r.choose(&[0, 0, 1, 2]),
            cfg: Config {
                extra: r.choose(&[0, 1, 1, 2, 3]),
                ..cfg
            },
        };

        let gap = r.choose(&[0, 0, 1, 2, 4, 8]);
        Ok(Self {
            prices,
            settings,
            starts,
            gap,
        })
    }
    pub fn run(&self, t: &Trace<'_>) -> Result<(Option<Hit>, Counts), String> {
        self.prices
            .batch(t, self.settings, &self.starts, self.gap, true)
    }
}

/// The frontier has a combinatorial dependence on the two capacities.
/// Keep the product windows small and include some overlapping rivals.
pub(super) fn frontier(
    t: &Trace<'_>,
    c: super::Options,
    cfg: Config,
    w: usize,
    r: &mut Draw,
) -> Result<Option<Hit>, String> {
    let width = w.clamp(3, 9);
    let (a, b) = r.choose(&[
        (1, 2),
        (1, 2),
        (1, 3),
        (1, 3),
        (1, 4),
        (1, 5),
        (2, 3),
        (2, 3),
        (2, 4),
    ]);
    let make = if c.mask & super::CIRCULATION != 0 {
        marginal::Prices::smooth_circulation
    } else if c.mask & super::SMOOTH_MIN != 0 {
        marginal::Prices::smooth_min
    } else if c.mask & super::SMOOTH != 0 {
        marginal::Prices::smooth_span
    } else {
        marginal::Prices::new
    };
    let prices = make(t.p, a, b)?;
    let count = 40 + 240 / regions::divisor(cfg);
    let mut starts = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let at = regions::draw(cfg, r, t.mul.len() - width);
        starts.push(at);
        if r.number(3) == 0 {
            starts.push(at.saturating_sub(1 + r.number(width - 1)));
        }
    }
    let policy = if c.mask & ALIASES != 0 {
        8
    } else if c.mask & DOTS != 0 {
        4
    } else {
        0
    };
    let o = marginal::Options {
        width,
        slack: r.choose(&[0, 1, 1, 2]),
        scale: r.choose(&[-25, -10, 0, 0, 15, 50]),
        completions: r.choose(&[3, 5, 8, 12, 16]),
        radius: 0,
        mask: policy | r.choose(&[0, 0, 1, 2]),
        cfg: Config {
            extra: r.choose(&[0, 1, 1, 2, 3]),
            ..cfg
        },
    };
    let bases = if c.mask & super::FRONTIER_POOL == 0 {
        1
    } else {
        Draw(cfg.seed).choose(&[2, 2, 3, 4, 5, 6, 7])
    };
    let bases = bases
        | if c.mask & super::FRONTIER_READS != 0 {
            8
        } else {
            0
        };
    let bases = bases
        | if c.mask & super::FRONTIER_RELAY != 0 {
            16
        } else {
            0
        };
    let bases = bases
        | if c.mask & super::FRONTIER_FORK != 0 {
            32
        } else {
            0
        };
    let bases = if c.mask & super::FRONTIER_JOINT != 0 {
        (bases & 7) | 64
    } else {
        bases
    };
    let (trial, stats) = prices.frontier_with(t, o, &starts, true, bases)?;
    Ok(trial.map(|mut hit|{
        hit.details["search"]=serde_json::json!({"width":width,"slack":o.slack,"scale":o.scale,
            "cap":o.completions,"mask":o.mask,"extra":o.cfg.extra,"starts":starts,"stats":stats.json(),"bases":bases});
        hit
    }))
}
