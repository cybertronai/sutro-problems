//! Lift a binary line exchange to a cyclic permutation on three lines.
//! Every switch needs a third homologous live value at a common cut.
//! Nested suffixes on the input side alternate the orientation of the
//! permutation. Nested subtrees on the reduction side start with the
//! inverse permutation, so each product still reaches its own root.
use super::{search, Bits, Counts, Options, Plan, Switch, AFTER, BEFORE};
use crate::Trace;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

type Key = (usize, usize, bool, Bits);
#[derive(Default)]
pub(super) struct Partners {
    index: BTreeMap<Key, Vec<(usize, usize, usize, bool)>>,
}
impl Partners {
    pub fn insert(&mut self, id: usize, list: &[Switch]) {
        let i = id / 16 % 16;
        let j = id % 16;
        for s in list {
            for (x, y, k) in [(s.x, s.y, j), (s.y, s.x, i)] {
                let v = self
                    .index
                    .entry((id / 256, x, s.first, s.bits))
                    .or_default();
                let a = (k, y, s.cut, s.branch);
                if v.last() != Some(&a) {
                    v.push(a)
                }
            }
        }
    }
    fn extend(&self, t: &Trace<'_>, p: &Plan, k: usize) -> Option<Vec<Triple>> {
        let mut v = vec![];
        let mut used = BTreeSet::new();
        for &s in &p.switches {
            if !used.insert(s.x) || !used.insert(s.y) {
                return None;
            }
            let peers = self.index.get(&(p.id / 256, s.x, s.first, s.bits))?;
            let mut mate = None;
            for &(label, z, at, branch) in peers {
                if label != k || used.contains(&z) {
                    continue;
                }
                let cut = at.max(s.cut);
                let still = |u: usize, from: usize| {
                    cut < t.live[u].1 && !t.reads[u].iter().any(|&a| a >= from && a < cut)
                };
                if !still(s.x, at.min(s.cut)) || !still(s.y, s.cut) || !still(z, at) {
                    continue;
                }
                mate = Some((z, cut, branch));
                break;
            }
            let (z, cut, branch) = mate?;
            used.insert(z);
            let mut inverse = p.id < 512 && !s.first;
            // Each opposite-line incidence follows a chain of nested
            // sets. A repeated set would make its direction ambiguous.
            for r in p
                .switches
                .iter()
                .filter(|r| r.first == s.first && r.x != s.x)
            {
                let overlap = s.bits.common(r.bits);
                if overlap == Bits::default() {
                    continue;
                }
                if overlap == s.bits && overlap != r.bits {
                    inverse = !inverse
                } else if overlap == s.bits || overlap != r.bits {
                    return None;
                }
            }
            v.push(Triple {
                names: [s.x, s.y, z],
                cut,
                inverse,
                first: s.first,
                branch: s.branch || branch,
            });
        }
        Some(v)
    }
}
#[derive(Clone, Copy)]
struct Triple {
    names: [usize; 3],
    cut: usize,
    inverse: bool,
    first: bool,
    branch: bool,
}
struct Alternative {
    switches: [Switch; 2],
    missing: usize,
    span: usize,
    gain: i32,
    key: u64,
}
impl Triple {
    /// p[k] is the new source of the suffix formerly read from k.
    /// Keeping tiers with the definitions changes only the suffix bill.
    /// Moving them with the suffixes changes only the prefix bill.
    fn cost(self, t: &Trace<'_>, c: Options, backward: bool, reverse: bool) -> Option<Alternative> {
        let mut v = self.names;
        if backward ^ self.inverse {
            v.swap(1, 2)
        }
        let cut = self.cut;
        let mut changes = [(0, 0, 0); 3];
        let mut gain = 0;
        for (i, u) in v.iter().copied().enumerate() {
            let (s, e, w) = t.live[u];
            let a = t.reads[u].partition_point(|&j| j < cut);
            let z = t.p.tiers[u];
            let y = t.p.tiers[v[(i + if reverse { 2 } else { 1 }) % 3]];
            let n = if reverse { a } else { w - a };
            gain += (z as i32 - y as i32) * n as i32;
            changes[i] = (if reverse { s } else { e }, z, y);
        }
        // While all three are live their total occupancy is unchanged.
        // On each of the two remaining strips a single tier loses a
        // slot and another gains one, even when two prices coincide.
        changes.sort_unstable();
        let [(a, z0, y0), (b, _, _), (d, z2, y2)] = changes;
        let mut switches = [Switch::default(); 2];
        let mut missing = 0;
        let mut span = 0;
        let mut key = 0;
        for (i, (x, y, l, r, mut z, mut w)) in
            [(v[1], v[2], a, b, z0, y0), (v[0], v[1], b, d, y2, z2)]
                .into_iter()
                .enumerate()
        {
            if reverse {
                std::mem::swap(&mut z, &mut w)
            }
            let impact = (l < r && z != w).then_some((l, r, z, w));
            if impact.is_some() {
                span += r - l;
                missing += t.free[l..r].iter().filter(|v| v[z] == 0).count();
            }
            switches[i] = Switch {
                x,
                y,
                cut,
                reverse,
                first: self.first,
                branch: self.branch,
                gain: if i == 0 { gain } else { 0 },
                impact,
                ..Default::default()
            };
            key = search::mix(
                key ^ (x as u64)
                    ^ ((y as u64) << 16)
                    ^ ((cut as u64) << 32)
                    ^ ((reverse as u64) << 60),
            );
        }
        let flag = if reverse { BEFORE } else { AFTER };
        if (gain != 0 || span != 0) && (c.mask & flag == 0 || span > c.length) {
            return None;
        }
        Some(Alternative {
            switches,
            missing,
            span,
            gain,
            key,
        })
    }
}
impl Alternative {
    fn rank(&self, i: usize, seed: u64) -> (i32, i32, u64) {
        let cost = -self.gain;
        let bad = self.missing as i32;
        let noise = search::mix(seed ^ self.key);
        match i {
            0 => (cost, bad, noise),
            1 => (bad, cost, noise),
            2 => (self.span as i32, cost, noise),
            _ => (
                (bad + cost * 4) / (1 << (i % 4)) + (noise % 8) as i32,
                0,
                noise,
            ),
        }
    }
}
fn trim(group: &mut Vec<Plan>, cap: usize) {
    group.sort_unstable_by_key(|p| {
        (
            Reverse(p.gain),
            p.bad.iter().map(|(a, b, _)| b - a).sum::<usize>(),
            p.bad.len(),
            p.key,
        )
    });
    group.truncate(cap)
}
pub(super) fn expand(
    t: &Trace<'_>,
    c: Options,
    peers: &Partners,
    pool: &[Plan],
    n: &mut Counts,
) -> Vec<Plan> {
    let mut groups = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut templates = BTreeSet::new();
    for p in pool {
        let shape = p
            .switches
            .iter()
            .map(|s| (s.x, s.y, s.cut))
            .collect::<Vec<_>>();
        if !templates.insert(shape) {
            continue;
        }
        for k in 0..16 {
            if k == p.id / 16 % 16 || k == p.id % 16 {
                continue;
            }
            let Some(v) = peers.extend(t, p, k) else {
                continue;
            };
            n.triples += 1;
            for backward in [false, true] {
                let mut options = vec![];
                for triple in &v {
                    let row = [false, true]
                        .into_iter()
                        .filter_map(|rev| triple.cost(t, c, backward, rev))
                        .collect::<Vec<_>>();
                    if row.is_empty() {
                        break;
                    }
                    options.push(row);
                }
                if options.len() != v.len() {
                    continue;
                }
                for attempt in 0..(2 + c.bases.min(16)) {
                    let seed = search::mix(c.cfg.seed ^ attempt as u64);
                    let mut key = c.cfg.seed;
                    let mut gain = 0;
                    let mut switches = Vec::with_capacity(v.len() * 2);
                    for pair in &options {
                        let q = pair.iter().min_by_key(|s| s.rank(attempt, seed)).unwrap();
                        key = search::mix(key ^ q.key);
                        switches.extend(q.switches);
                        gain += q.gain;
                    }
                    if gain + c.cfg.extra + c.slack < 0 || !seen.insert(key) {
                        continue;
                    }
                    n.rotations += 1;
                    let Some(bad) = search::excess(t, &switches) else {
                        continue;
                    };
                    if bad.is_empty()
                        && (c.mask & super::DEFICIT != 0
                            || (gain + c.cfg.extra < 0
                                && c.mask & (super::FOCUS | super::SETTLE) == 0))
                    {
                        continue;
                    }
                    let group = groups.entry(p.id).or_insert_with(Vec::new);
                    group.push(Plan {
                        id: p.id,
                        partner: Some(k),
                        switches,
                        changed: 3 * (p.changed / 2),
                        bad,
                        gain,
                        key,
                    });
                    if group.len() >= c.cap.saturating_mul(4) {
                        trim(group, c.cap)
                    }
                }
            }
        }
    }
    groups
        .into_values()
        .flat_map(|mut g| {
            trim(&mut g, c.cap);
            g
        })
        .collect()
}
