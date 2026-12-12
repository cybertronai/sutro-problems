//! Open regions around selected product ranks. A touched input can free
//! one of its old reads, collect one read from a different instance, or
//! both. A touched sum can feed another operation on the same output.
//! Every read still has to balance in the combined incidence equations.
use super::{align::Axis, Plan, Settings, Symbol, N};
use std::collections::{BTreeMap, BTreeSet};
use sutro_copy_search::Mt;
type Read = (usize, usize);
pub struct Region {
    pub touched: Vec<bool>,
    readers: Vec<BTreeSet<Read>>,
    pub centers: Vec<usize>,
}
impl Region {
    pub fn new(axis: &Axis, choices: &[BTreeMap<Plan, u64>], cfg: &Settings) -> Self {
        let m = axis.symbols.len();
        let mut centers = cfg.centers.clone();
        let mut rng = Mt::python(cfg.seed);
        if cfg.draw > 0 {
            // The supplied numbers form a ranked candidate set. Empty
            // sets allow every rank. Draw distinct centers without bias.
            if centers.is_empty() {
                centers = (1..=4096).collect()
            }
            for i in 0..cfg.draw.min(centers.len()) {
                let j = i + rng.below(centers.len() - i);
                centers.swap(i, j)
            }
            centers.truncate(cfg.draw);
        }
        let mut touched = vec![centers.is_empty(); m + 256];
        if !centers.is_empty() {
            let products = axis.positions[0]
                .iter()
                .copied()
                .filter(|&t| matches!(axis.symbols[t], Symbol::Mul(_)))
                .collect::<Vec<_>>();
            for &rank in &centers {
                let lo = products[rank.saturating_sub(1 + cfg.span)];
                let hi = products.get(rank + cfg.span).copied().unwrap_or(m);
                touched[lo..hi].fill(true)
            }
        }
        let mut readers = vec![BTreeSet::new(); 768];
        for (i, s) in axis.symbols.iter().enumerate() {
            for p in choices[i].keys() {
                let set = &mut readers[s.owner()];
                set.extend(p.uses.iter().copied().filter(|v| touched[v.0]));
            }
        }
        Self {
            touched,
            readers,
            centers,
        }
    }
    pub fn expand(
        &self,
        i: usize,
        kind: Symbol,
        cfg: &Settings,
        rents: Option<&super::prices::Prices>,
        bucket: &mut BTreeMap<Plan, u64>,
    ) {
        if cfg.radius == 0 && !cfg.graft && !cfg.links && !cfg.sums && rents.is_none() {
            return;
        }
        let mut plans = BTreeSet::new();
        let group = kind.owner();
        let column = &self.readers[group];
        let raw = group < N;
        for p in bucket.keys() {
            if !self.touched[i] && !p.uses.iter().any(|r| self.touched[r.0]) {
                continue;
            }
            plans.insert(p.clone());
            let end = p.uses.last().unwrap().0;
            if raw && cfg.links {
                let mut smaller = Vec::new();
                for (j, &(pos, _)) in p.uses.iter().enumerate() {
                    if self.touched[pos] {
                        let mut q = p.clone();
                        q.uses.remove(j);
                        if !q.uses.is_empty() {
                            plans.insert(q.clone());
                        }
                        smaller.push(q);
                    }
                }
                for &link in column {
                    if link.0 <= i || link.0 > end + cfg.horizon || p.uses.contains(&link) {
                        continue;
                    }
                    for q in std::iter::once(p).chain(smaller.iter()) {
                        if q.uses.len() > 32 {
                            continue;
                        }
                        let mut r = q.clone();
                        r.uses.push(link);
                        r.uses.sort_unstable();
                        plans.insert(r);
                    }
                }
            }
            if !raw && cfg.sums {
                for &link in column {
                    if link.0 > i && link.0 <= end + cfg.horizon {
                        plans.insert(Plan {
                            tier: p.tier,
                            uses: vec![link],
                        });
                    }
                }
            }
        }
        let others: Vec<_> = if cfg.graft {
            bucket.keys().map(|q| q.tier).collect()
        } else {
            vec![]
        };
        for p in plans {
            if let Some(prices) = rents {
                prices.expand(i, &p, cfg.slack, bucket);
                if cfg.radius == 0 && !cfg.graft {
                    continue;
                }
            }
            let start = p.tier.saturating_sub(cfg.radius).max(1);
            let stop = p.tier + cfg.radius.min(cfg.slack / p.uses.len());
            for tier in (start..=stop).chain(others.iter().copied()) {
                bucket
                    .entry(Plan {
                        tier,
                        uses: p.uses.clone(),
                    })
                    .or_default();
            }
        }
    }
}
