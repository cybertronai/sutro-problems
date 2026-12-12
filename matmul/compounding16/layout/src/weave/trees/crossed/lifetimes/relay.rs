//! A relay moves an unfinished sum between tiers. Reopen the surrounding
//! products, input copies and competing reductions. A restrictive arm
//! prohibits further copies of the affected sum's output.
use super::{Problem, Removal, N};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use sutro16::{Code, Program};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Relay {
    pub at: usize,
    pub output: usize,
    pub gap: usize,
    pub retire: bool,
}
impl Relay {
    pub fn all(p: &Problem, gap: usize, retire: bool) -> Vec<Self> {
        if gap == 0 {
            return Vec::new();
        }
        p.trace
            .p
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| {
                let at = i + N;
                let tag = p.groups.tags[at];
                (op.code == Code::Copy && tag >> 31 == 0).then_some(Self {
                    at,
                    output: (tag >> 16) as usize,
                    gap,
                    retire,
                })
            })
            .collect()
    }
    pub fn labels(links: [Option<Removal>; 2]) -> Vec<Self> {
        let mut relays = Vec::new();
        for r in links.into_iter().flatten().filter_map(|r| r.relay) {
            if !relays.contains(&r) {
                relays.push(r);
            }
        }
        relays
    }
    pub fn describe(p: &Program, tags: &[u32], relays: &[Self]) -> Vec<[usize; 6]> {
        let mut out = Vec::new();
        for (i, op) in p.ops.iter().enumerate() {
            let id = i + N;
            let group = (tags[id] >> 16) as usize;
            if op.code == Code::Copy && relays.iter().any(|r| r.output == group) {
                out.push([
                    id,
                    op.a,
                    group,
                    p.tiers[op.a],
                    p.tiers[id],
                    tags[id] as u16 as usize,
                ]);
            }
        }
        out
    }
}

/// Prefer competitors at the old transfer and products fed by either
/// moving input copy. Only local output groups are eligible.
pub(super) fn groups(
    p: &Problem,
    links: [Option<Removal>; 2],
    needed: &[usize],
    n: usize,
) -> Vec<[usize; 4]> {
    let mut weights = [0usize; 256];
    let base = &p.trace.p;
    for r in Relay::labels(links) {
        let start = r.at.saturating_sub(r.gap).max(N);
        let end = (r.at + r.gap).min(base.tiers.len() - 1);
        let old = base.ops[r.at - N].a;
        for v in start..=end {
            let tag = p.groups.tags[v];
            if tag >> 31 != 0 {
                continue;
            }
            let g = (tag >> 16) as usize;
            let op = base.ops[v - N];
            let uses = links
                .iter()
                .flatten()
                .any(|r| [r.copy, r.parent].iter().any(|&u| u == op.a || u == op.b));
            let conflict = base.tiers[old] == base.tiers[v] || base.tiers[r.at] == base.tiers[v];
            weights[g] += 1
                + 240 / (v.abs_diff(r.at) + 1)
                + 600 * usize::from(uses)
                + 80 * usize::from(conflict);
        }
    }
    let mut nearby = (0..weights.len())
        .filter(|g| weights[*g] > 0 && !needed.contains(g))
        .map(|g| (g, weights[g]))
        .collect::<Vec<_>>();
    nearby.sort_unstable_by_key(|&(g, w)| (Reverse(w), g));
    best(&nearby, needed, n)
}

/// Enumerate the highest scoring distinct subsets without materializing
/// every triple. Each adjacent index increment only decreases its score.
fn best(ordered: &[(usize, usize)], needed: &[usize], n: usize) -> Vec<[usize; 4]> {
    let count = 4 - needed.len();
    let mut result = Vec::new();
    if ordered.len() < count {
        return result;
    }
    let mut first = [usize::MAX; 3];
    for (i, v) in first.iter_mut().take(count).enumerate() {
        *v = i;
    }
    let mut heap = BinaryHeap::new();
    let mut seen = BTreeSet::new();
    heap.push((
        ordered[..count].iter().map(|t| t.1).sum::<usize>(),
        Reverse(first),
    ));
    while let Some((score, Reverse(ids))) = heap.pop() {
        let mut group = [0; 4];
        group[..needed.len()].copy_from_slice(needed);
        for (i, &id) in ids[..count].iter().enumerate() {
            group[i + needed.len()] = ordered[id].0;
        }
        group.sort_unstable();
        result.push(group);
        if result.len() >= n {
            break;
        }
        for i in 0..count {
            let j = ids[i] + 1;
            if j >= ordered.len() || i + 1 < count && j >= ids[i + 1] {
                continue;
            }
            let mut next = ids;
            next[i] = j;
            if seen.insert(next) {
                let price = score - ordered[ids[i]].1 + ordered[j].1;
                heap.push((price, Reverse(next)));
            }
        }
    }
    result
}

/// A new input capture has no old definition or read credit. Anchor its
/// window at the sum feeding the relay. The solver can copy the donor
/// just before that sum and give it the donor's released slot. The
/// suffix of old donor reads contains both fixed and movable readers.
pub(super) fn births(
    p: &Problem,
    relays: &[Relay],
    rank: &[usize],
    req: super::contract::Request,
) -> Vec<Removal> {
    let base = &p.trace.p;
    let mut by_value = vec![Vec::<usize>::new(); base.tiers.len()];
    for (i, op) in base.ops.iter().enumerate() {
        if p.groups.tags[op.a] >> 31 != 0 {
            by_value[op.a].push(i + N);
            if op.code == Code::Mul {
                by_value[op.b].push(i + N);
            }
        }
    }
    let mut links = Vec::new();
    for &relay in relays {
        let at = relay.at;
        let source = base.ops[at - N].a;
        let copy = if at - source <= relay.gap { source } else { at };
        if !(req.band[0]..req.band[1]).contains(&rank[at]) {
            continue;
        }
        for (u, readers) in by_value.iter().enumerate() {
            if req.donor.is_some_and(|id| id != u) {
                continue;
            }
            for &first in readers.iter().rev().take(req.birth) {
                if first.abs_diff(at) > relay.gap || req.trigger.is_some_and(|id| id != first) {
                    continue;
                }
                links.push(Removal {
                    copy,
                    parent: u,
                    external: true,
                    trigger: Some(first),
                    relay: Some(relay),
                    rank: rank[copy],
                    side: (p.groups.tags[u] as usize >> 8) & 1,
                    ..Default::default()
                });
            }
        }
    }
    links
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn highest_scoring_neighbors_match_brute_force() {
        let order = [(5, 13), (10, 9), (9, 9), (11, 6), (4, 5), (1, 3)];
        let mut all = Vec::new();
        for i in 0..order.len() {
            for j in i + 1..order.len() {
                for k in j + 1..order.len() {
                    let mut group = [2, order[i].0, order[j].0, order[k].0];
                    group.sort_unstable();
                    all.push((
                        Reverse(order[i].1 + order[j].1 + order[k].1),
                        [i, j, k],
                        group,
                    ));
                }
            }
        }
        all.sort_unstable();
        assert_eq!(
            best(&order, &[2], 13),
            all.iter().take(13).map(|p| p.2).collect::<Vec<_>>()
        );
        assert_eq!(best(&order, &[2, 14, 12, 8], 3), vec![[2, 8, 12, 14]]);
        assert!(best(&order[..2], &[2], 4).is_empty());
    }
}
