//! Exchange row or column roles over an interval with matching ports.
//! The entering and leaving variables are paired by their polynomial.
//! No matching requirements are imposed on their storage prices.
use super::{Program, N};
use std::collections::{BTreeMap, BTreeSet};

fn swapped(tag: u32, [a, b]: [usize; 2], column: bool) -> u32 {
    let raw = tag >> 31 != 0;
    let shift = if raw {
        if column != (tag & 256 != 0) {
            return tag;
        }
        if column {
            0
        } else {
            4
        }
    } else if column {
        16
    } else {
        20
    };
    let label = (tag as usize >> shift) & 15;
    if label == a || label == b {
        tag ^ (((a ^ b) as u32) << shift)
    } else {
        tag
    }
}

fn remap(
    p: &Program,
    tags: &[u32],
    set: BTreeSet<usize>,
    pair: [usize; 2],
    column: bool,
) -> Result<Vec<usize>, String> {
    let mut groups = BTreeMap::<u32, Vec<usize>>::new();
    for v in set {
        groups.entry(tags[v]).or_default().push(v)
    }
    let mut ids = (0..tags.len()).collect::<Vec<_>>();
    for values in groups.values_mut() {
        values.sort_unstable_by_key(|&v| (p.tiers[v], v));
    }
    for (&tag, vs) in &groups {
        let target = swapped(tag, pair, column);
        if target == tag {
            continue;
        }
        let peers = groups
            .get(&target)
            .filter(|x| x.len() == vs.len())
            .ok_or_else(|| format!("unmatched role boundary for tag {tag:#x}"))?;
        for (&a, &b) in vs.iter().zip(peers) {
            ids[a] = b
        }
    }
    Ok(ids)
}
pub(super) fn exchange(
    p: &mut Program,
    pair: [usize; 2],
    column: bool,
    [l, r]: [usize; 2],
) -> Result<(), String> {
    if pair[0] >= 16 || pair[1] >= 16 || pair[0] == pair[1] || l >= r || r > p.ops.len() {
        return Err("unsupported role exchange".into());
    }
    let tags = p.tags()?;
    let before = remap(
        p,
        &tags,
        p.ops[l..r]
            .iter()
            .flat_map(|x| [x.a, x.b])
            .filter(|&v| v < N + l)
            .collect(),
        pair,
        column,
    )?;
    let after = remap(
        p,
        &tags,
        p.ops[r..]
            .iter()
            .flat_map(|x| [x.a, x.b])
            .chain(p.outputs.iter().copied())
            .filter(|&v| v >= N + l && v < N + r)
            .collect(),
        pair,
        column,
    )?;
    for item in &mut p.ops[l..r] {
        item.a = before[item.a];
        item.b = before[item.b]
    }
    for item in &mut p.ops[r..] {
        item.a = after[item.a];
        item.b = after[item.b]
    }
    for v in &mut p.outputs {
        *v = after[*v]
    }
    p.tags()?;
    Ok(())
}
