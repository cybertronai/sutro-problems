//! Two disjoint pairs of lines on one axis commute. Their changed
//! products, input aliases and reductions are disjoint, but one plan
//! can provide the storage capacity missing in the other.
use super::{search, Counts, Options, Plan};
use crate::{Trace, T};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

const BLOCK: usize = 32;
fn separate(x: usize, y: usize) -> bool {
    x / 256 == y / 256
        && [x % 16, x / 16 % 16]
            .iter()
            .all(|&a| a != y % 16 && a != y / 16 % 16)
}
fn size(bad: &[(usize, usize, usize)]) -> usize {
    bad.iter().map(|(a, b, _)| b - a).sum()
}
fn shrink(group: &mut Vec<Plan>, cap: usize) {
    group.sort_unstable_by_key(|p| (Reverse(p.gain), size(&p.bad), p.bad.len(), p.key));
    group.truncate(cap)
}
pub(super) fn compose(
    t: &Trace<'_>,
    c: Options,
    anchors: &BTreeSet<usize>,
    pool: &[Plan],
    n: &mut Counts,
) -> Vec<Plan> {
    // Index relief against a violating cut. Recheck all intervals
    // exactly, including where the same plan also consumes space.
    let mut relief = vec![vec![vec![]; t.free.len().div_ceil(BLOCK)]; 3 * T];
    for (j, p) in pool.iter().enumerate() {
        for s in &p.switches {
            if let Some((a, b, _, z)) = s.impact {
                for list in &mut relief[T * (p.id / 256) + z][a / BLOCK..b.div_ceil(BLOCK)] {
                    list.push(j)
                }
            }
        }
    }
    let mut groups = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for (i, p) in pool.iter().enumerate() {
        if p.bad.is_empty() {
            continue;
        }
        let mut candidates = BTreeSet::new();
        for &(l, r, z) in &p.bad {
            for list in &relief[T * (p.id / 256) + z][l / BLOCK..r.div_ceil(BLOCK)] {
                for &j in list {
                    let q = &pool[j];
                    if !separate(p.id, q.id)
                        || !(anchors.contains(&p.id) || anchors.contains(&q.id))
                    {
                        continue;
                    }
                    if p.gain + q.gain + c.cfg.extra + c.slack < 0
                        || !q.switches.iter().any(|s| {
                            s.impact
                                .is_some_and(|(a, b, _, y)| z == y && l < b && r > a)
                        })
                    {
                        continue;
                    }
                    let key = search::mix(p.key ^ q.key);
                    candidates.insert((Reverse(q.gain), size(&q.bad), key, j));
                }
            }
        }
        let mut accepted = 0;
        for (_, _, key, j) in candidates {
            if accepted >= c.budget {
                break;
            }
            if !seen.insert((i.min(j), i.max(j))) {
                continue;
            }
            n.joins += 1;
            let q = &pool[j];
            let mut switches = p.switches.clone();
            switches.extend(&q.switches);
            let Some(bad) = search::excess(t, &switches) else {
                continue;
            };
            if size(&bad) >= size(&p.bad) + size(&q.bad) {
                continue;
            }
            let gain = p.gain + q.gain;
            if bad.is_empty()
                && gain + c.cfg.extra < 0
                && c.mask & (super::FOCUS | super::SETTLE) == 0
            {
                continue;
            }
            let (id, other) = if anchors.contains(&p.id) {
                (p.id, q.id)
            } else {
                (q.id, p.id)
            };
            n.fused += 1;
            let group = groups.entry(id).or_insert_with(Vec::new);
            group.push(Plan {
                id,
                partner: Some(other),
                gain,
                bad,
                key,
                switches,
                changed: p.changed + q.changed,
            });
            if group.len() >= c.cap.saturating_mul(4) {
                shrink(group, c.cap)
            }
            accepted += 1;
        }
    }
    groups
        .into_values()
        .flat_map(|mut g| {
            shrink(&mut g, c.cap);
            g
        })
        .collect()
}
