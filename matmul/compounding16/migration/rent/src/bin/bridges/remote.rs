//! Price two-tier exterior moves on a contracted interval. Every final
//! schedule must resolve all overloads inside this interval, using the
//! bridge changes and a fresh coloring of local lifetimes.
use super::{Config, Program, Z};
use std::collections::BTreeMap;
use sutro16::flow::exterior;

#[derive(Clone, Debug)]
pub struct Route {
    pub gain: i32,
    pub flips: Vec<(usize, usize)>,
    mask: u64,
}

pub type Routes = BTreeMap<(usize, usize), Vec<Route>>;

pub fn collect(p: &Program, c: &Config, windows: Vec<(usize, usize)>) -> Result<Routes, String> {
    let mut routes = Routes::new();
    if c.exchange == 0 || windows.is_empty() {
        return Ok(routes);
    }
    let mut pairs = vec![];
    for lo in 1..=c.top {
        for hi in lo + 1..=(lo + c.exchange).min(Z - 1) {
            if c.tier == 0 || c.tier == lo || c.tier == hi {
                pairs.push((lo, hi));
            }
        }
    }
    let cfg = exterior::Options {
        budget: c.hops,
        allowance: c.allowance as i32,
        cap: 400000,
        windows,
        pairs,
    };
    let (offers, _) = exterior::collect(p, &cfg)?;
    for o in offers {
        let flips = o
            .flips
            .into_iter()
            .map(|v| (v, o.lo + o.hi - p.tiers[v]))
            .collect();
        let mask = (1u64 << o.lo) | (1u64 << o.hi);
        routes.entry((o.first, o.stop)).or_default().push(Route {
            gain: o.gain,
            flips,
            mask,
        });
    }
    if c.twins > 0 {
        for bundle in routes.values_mut() {
            let mut combos = vec![];
            for (i, u) in bundle.iter().enumerate() {
                for v in &bundle[..i] {
                    if u.mask & v.mask == 0 {
                        combos.push((-(u.gain + v.gain), u.mask | v.mask, u, v));
                    }
                }
            }
            combos.sort_unstable_by_key(|r| (r.0, r.1));
            let extra = combos
                .into_iter()
                .take(c.twins)
                .map(|(cost, mask, a, b)| Route {
                    gain: -cost,
                    mask,
                    flips: a.flips.iter().chain(&b.flips).copied().collect(),
                })
                .collect::<Vec<_>>();
            bundle.extend(extra);
        }
    }
    Ok(routes)
}
