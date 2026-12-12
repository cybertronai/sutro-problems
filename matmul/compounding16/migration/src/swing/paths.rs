//! Price exterior assignments for several cuts inside a scheduling
//! window. A shorter cut can expose a different path in the same pair.
//! Paths in disjoint pairs never compete outside this window. Reprice
//! every interior reader and check all interior capacities in the beam.
use super::{tail::Change, Motion, Settings, Trace};
use std::collections::{BTreeMap, BTreeSet};
use sutro16::flow::exterior::{collect, Offer, Options};
use sutro_copy_search::Mt;

type Bounds = (usize, usize);
fn cuts((lo, hi): Bounds) -> [Bounds; 3] {
    let n = hi - lo;
    // Keep at least one operation in both subproblems.
    let a = lo + 2 * n / 3;
    let b = hi - 2 * n / 3;
    [(lo, hi), (lo, a.max(lo + 1)), (b.min(hi - 1), hi)]
}
fn proposal(t: &Trace<'_>, (lo, hi): Bounds, o: &Offer) -> Option<(Change, u32, i32)> {
    let mut cost = 0;
    let mut changed = false;
    let mut edits = vec![];
    for &v in &o.flips {
        let (a, b, reads) = t.life[v];
        // An internal temporary has no effect on the exterior. Give
        // it back to the flexible scheduler, even for shorter cuts.
        if a > lo && b <= hi {
            continue;
        }
        let z = t.p.tiers[v];
        let tier = if z == o.lo { o.hi } else { o.lo };
        changed |= a < hi && b > lo;
        cost += (tier as i32 - z as i32) * reads as i32;
        edits.push((v, tier));
    }
    if !changed && cost >= 0 {
        return None;
    }
    Some((Change::new(edits)?, (1 << o.lo) | (1 << o.hi), cost))
}

pub(super) struct Paths {
    by_cut: BTreeMap<Bounds, Vec<Offer>>,
}
impl Paths {
    pub fn new(t: &Trace<'_>, s: &Settings, motions: &[Motion]) -> Result<Option<Self>, String> {
        if s.paths == 0 || s.pin == 0 || s.flex == 0 {
            return Ok(None);
        }
        let windows = motions
            .iter()
            .filter_map(|m| m.region(t.p, s.margin))
            .flat_map(cuts)
            .collect::<BTreeSet<_>>();
        if windows.is_empty() {
            return Ok(None);
        }
        let options = Options {
            budget: 340,
            allowance: 2,
            cap: 120000,
            windows: windows.into_iter().collect(),
            pairs: (1..=16)
                .map(|a| (a, a + 1))
                .chain((1..=11).map(|a| (a, a + 2)))
                .chain((1..=7).map(|a| (a, a + 3)))
                .collect(),
        };
        let mut by_cut = BTreeMap::<Bounds, Vec<Offer>>::new();
        for offer in collect(t.p, &options)?.0 {
            by_cut
                .entry((offer.first, offer.stop))
                .or_default()
                .push(offer);
        }
        Ok(Some(Self { by_cut }))
    }
    pub fn expand(
        &self,
        t: &Trace<'_>,
        m: Motion,
        s: &Settings,
        rng: &mut Mt,
        out: &mut Vec<Motion>,
    ) {
        let Some(range) = m.region(t.p, s.margin) else {
            return;
        };
        let mut singles = Vec::new();
        let mut seen = BTreeSet::new();
        for cut in cuts(range) {
            for offer in self.by_cut.get(&cut).into_iter().flatten() {
                let Some((change, mask, cost)) = proposal(t, range, offer) else {
                    continue;
                };
                if !seen.insert(change) {
                    continue;
                }
                singles.push(((cost, rng.seed32()), change, mask));
            }
        }
        singles.sort_unstable_by_key(|x| x.0);
        let mut pairs = Vec::new();
        let single_cap = s.paths.div_ceil(2);
        if s.paths > 1 {
            for (i, &((a, _), x, mask)) in singles.iter().take(s.paths.max(4)).enumerate() {
                for &((b, _), y, k) in &singles[i + 1..] {
                    if mask & k != 0 {
                        continue;
                    }
                    if let Some(tail) = Change::new(x.edits().chain(y.edits())) {
                        pairs.push(((a + b, rng.seed32()), tail));
                    }
                }
            }
        }
        pairs.sort_unstable_by_key(|x| x.0);
        let n = single_cap
            .max(s.paths.saturating_sub(pairs.len()))
            .min(singles.len());
        let alternatives = singles
            .into_iter()
            .take(n)
            .map(|x| x.1)
            .chain(pairs.into_iter().take(s.paths - n).map(|x| x.1));
        out.extend(alternatives.map(|tail| Motion {
            tail: Some(tail),
            ..m
        }));
    }
}
