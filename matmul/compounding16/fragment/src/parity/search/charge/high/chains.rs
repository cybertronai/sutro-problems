//! Partition intervals into chains of disjoint lifetimes. Occupied
//! chains attain the peak population exactly. Sorting these chains by
//! total reads gives a cheap feasible assignment for the chosen cover.
use super::{Program, T};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub(super) type Life = (usize, usize, usize);

#[derive(Clone, Debug)]
pub struct Cover {
    pub cost: usize,
    /// Number of occupied addresses, smallest possible for these intervals.
    pub peak: usize,
    /// Histogram indexed by the total number of reads at one address.
    pub weights: Vec<usize>,
}
struct Path {
    ids: Vec<usize>,
    weight: usize,
}

fn color(
    live: &[Life],
    ids: &[usize],
    first: usize,
    rev: bool,
) -> Result<(Cover, Vec<(usize, usize)>), String> {
    let mut list = ids
        .iter()
        .map(|&v| {
            let (s, e, n) = live[v];
            if rev {
                (usize::MAX - e, usize::MAX - s, n, v)
            } else {
                (s, e, n, v)
            }
        })
        .collect::<Vec<_>>();
    list.sort_unstable();
    let mut busy = BinaryHeap::<Reverse<(usize, usize)>>::new();
    let mut free = BinaryHeap::<(usize, usize)>::new();
    let mut paths = Vec::<Path>::new();
    for (s, e, w, v) in list {
        while let Some(&Reverse((at, j))) = busy.peek() {
            if at > s {
                break;
            }
            busy.pop();
            free.push((paths[j].weight, j));
        }
        let j = if let Some((_, j)) = free.pop() {
            j
        } else {
            paths.push(Path {
                ids: vec![],
                weight: 0,
            });
            paths.len() - 1
        };
        let row = &mut paths[j];
        row.ids.push(v);
        row.weight += w;
        busy.push(Reverse((e, j)));
    }
    paths.sort_by_key(|row| Reverse(row.weight));
    let mut report = Cover {
        cost: 0,
        peak: paths.len(),
        weights: vec![],
    };
    let mut changes = Vec::with_capacity(ids.len());
    let skip = (first - 1).pow(2);
    for (rank, row) in paths.into_iter().enumerate() {
        let tier = 1 + (skip + rank).isqrt();
        if tier >= T {
            return Err("high assignment exceeds tier limit".into());
        }
        if report.weights.len() <= row.weight {
            report.weights.resize(row.weight + 1, 0)
        }
        report.weights[row.weight] += 1;
        report.cost += tier * row.weight;
        changes.extend(row.ids.into_iter().map(|v| (v, tier)));
    }
    Ok((report, changes))
}

pub(super) fn assign(
    p: &mut Program,
    live: &[Life],
    ids: &[usize],
    floor: usize,
) -> Result<Cover, String> {
    let forward = color(live, ids, floor, false)?;
    let reverse = color(live, ids, floor, true)?;
    let (a, edits) = if reverse.0.cost < forward.0.cost {
        reverse
    } else {
        forward
    };
    for (v, z) in edits {
        p.tiers[v] = z
    }
    Ok(a)
}

/// Repack all intervals in tiers at or above the given floor. This is
/// a heuristic, so only adopt it when its own bill is no higher.
pub fn repack(p: &mut Program, floor: usize) -> Result<Cover, String> {
    if floor == 0 || floor >= T {
        return Err("invalid high-tier floor".into());
    }
    let live = p.lives();
    let ids = (0..live.len())
        .filter(|&v| p.tiers[v] >= floor)
        .collect::<Vec<_>>();
    let old = ids.iter().map(|&v| p.tiers[v] * live[v].2).sum::<usize>();
    let original = p.tiers.clone();
    let report = assign(p, &live, &ids, floor)?;
    if report.cost > old {
        p.tiers = original
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changes_always_match_the_peak_and_reuse_endpoints() {
        let live = [(0, 4, 1), (4, 7, 2), (1, 3, 2), (3, 7, 3), (3, 4, 1)];
        for rev in [false, true] {
            let (r, edits) = color(&live, &[0, 1, 2, 3, 4], 1, rev).unwrap();
            assert_eq!(r.peak, 3);
            let mut billed = 0;
            for (v, z) in &edits {
                billed += live[*v].2 * z;
            }
            assert_eq!(billed, r.cost);
            for cut in 0..7 {
                for tier in 1..=2 {
                    assert!(
                        edits
                            .iter()
                            .filter(|&&(v, z)| z == tier && live[v].0 <= cut && cut < live[v].1)
                            .count()
                            < 2 * tier
                    )
                }
            }
        }
    }
}
