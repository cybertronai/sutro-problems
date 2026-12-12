//! Reassign fixed intervals as products, captures and sums move around
//! them. One mask per tier records the local values currently there.
//! Fixed obligations also restrict the larger three-tier tables.
//! The backward pass prices the cheapest completion of each assignment
//! while ignoring the selected arithmetic and input reservations.
use super::{Event, Kind, Problem, Removal, N};
use std::collections::BTreeMap;
use sutro16::Program;

#[derive(Clone, Copy, Default)]
struct Birth {
    end: usize,
    old: usize,
    reads: usize,
}
#[derive(Clone, Copy, Default)]
pub(super) struct Choice {
    pub slot: usize,
    pub price: i32,
    pub lower: i32,
}
pub(super) const DROP: Choice = Choice {
    slot: usize::MAX,
    price: 0,
    lower: 0,
};
const INF: i32 = 1 << 28;
struct Node {
    masks: [u32; 3],
    spare: [i8; 3],
    lower: i32,
    choices: [Choice; 3],
}
impl Node {
    fn new(masks: [u32; 3], previous: [u32; 3]) -> Self {
        Self {
            masks,
            spare: std::array::from_fn(|i| {
                previous[i].count_ones() as i8 - masks[i].count_ones() as i8
            }),
            lower: 0,
            choices: [DROP; 3],
        }
    }
}

pub(super) struct Residents {
    tiers: [usize; 3],
    pub fence: Vec<bool>,
    pub count: usize,
    births: Vec<Birth>,
    mask: Vec<u32>,
    stage: Vec<usize>,
    rows: Vec<Vec<Node>>,
}
impl Residents {
    pub fn new(
        p: &Problem,
        outputs: &[usize; 4],
        selected: &[u64],
        removal: [Option<Removal>; 2],
        radius: usize,
        refetch: bool,
    ) -> Option<Self> {
        let tiers = removal[0]?.resident?;
        let base = &p.trace.p;
        let mut births = vec![Birth::default(); base.ops.len() + 3];
        // An alias might gain a new reader from a selected product.
        // Leave its fee fixed if the search allows such references.
        let mut excluded = [false; N];
        if refetch {
            for (v, &mask) in selected.iter().enumerate() {
                if mask != 0 {
                    excluded[p.groups.tags[v] as usize & 511] = true;
                }
            }
        }
        for (v, &(a, b, reads)) in p.groups.lives.iter().enumerate().skip(N) {
            let z = base.tiers[v];
            if !tiers.contains(&z) {
                continue;
            }
            let last = b + N - 1;
            if last >= base.tiers.len()
                || !removal.iter().flatten().any(|r| {
                    v.abs_diff(r.copy) <= radius && last.abs_diff(r.copy) <= radius
                        || r.relay.is_some_and(|x| {
                            v.abs_diff(x.at) <= radius && last.abs_diff(x.at) <= radius
                        })
                })
            {
                continue;
            }
            let tag = p.groups.tags[v];
            if tag >> 31 != 0 {
                if selected[v] != 0
                    || excluded[tag as usize & 511]
                    || removal
                        .iter()
                        .flatten()
                        .any(|r| v == r.parent || v == r.copy || r.previous == Some(v))
                {
                    continue;
                }
            } else if outputs.contains(&((tag >> 16) as usize)) {
                continue;
            }

            births[a] = Birth {
                end: b,
                old: z,
                reads,
            };
        }
        let space = if tiers[2] != 0 {
            // A fixed lifetime still occupying a tier at any cut in a
            // stage prevents assigning that slot throughout the stage.
            // Exclude every input that may retire early and all sums of
            // the four movable outputs. The ordinary beam still checks
            // the exact selected reservations at each scheduling cut.
            let mut deltas = vec![[0i32; 3]; births.len()];
            for (v, &(a, b, _)) in p.groups.lives.iter().enumerate() {
                let Some(i) = tiers.iter().position(|&z| z == base.tiers[v]) else {
                    continue;
                };
                let tag = p.groups.tags[v];
                if births[a].end != 0
                    || selected[v] != 0
                    || tag >> 31 == 0 && outputs.contains(&((tag >> 16) as usize))
                    || removal
                        .iter()
                        .flatten()
                        .any(|r| v == r.parent || v == r.copy || r.previous == Some(v))
                {
                    continue;
                }
                deltas[a][i] += 1;
                deltas[b][i] -= 1;
            }
            Some(Self::space(tiers, &births, deltas))
        } else {
            None
        };
        Some(Self::compile(tiers, births, space))
    }

    fn space(tiers: [usize; 3], births: &[Birth], deltas: Vec<[i32; 3]>) -> Vec<[u32; 3]> {
        let mut stage = vec![false; births.len()];
        for (t, b) in births.iter().enumerate() {
            if b.end != 0 {
                stage[t] = true;
                stage[b.end] = true;
            }
        }
        let mut limits = Vec::with_capacity(deltas.len());
        let mut active = [0i32; 3];
        for changes in deltas {
            limits.push(std::array::from_fn(|i| {
                active[i] += changes[i];
                let cap = (2 * tiers[i] - 1) as i32;
                assert!((0..=cap).contains(&active[i]));
                (cap - active[i]) as u32
            }));
        }
        for i in (0..limits.len() - 1).rev() {
            if !stage[i + 1] {
                limits[i] = std::array::from_fn(|j| limits[i][j].min(limits[i + 1][j]));
            }
        }
        limits
    }
    fn compile(tiers: [usize; 3], births: Vec<Birth>, space: Option<Vec<[u32; 3]>>) -> Self {
        let n = births.len();
        let capacity = tiers.map(|v| (2 * v).saturating_sub(1) as u32);
        let mut retired = vec![0u32; n];
        let mut mask = vec![0u32; n];
        let mut stage = vec![0; n];
        let mut fence = vec![false; n];
        let mut rows = vec![vec![Node::new([0; 3], [0; 3])]];
        let mut active = 0u32;
        let mut old = [0u32; 3];
        let mut count = 0;
        for (t, &b) in births.iter().enumerate() {
            stage[t] = rows.len() - 1;
            if retired[t] == 0 && b.end == 0 {
                continue;
            }
            // Free bits at a last read before issuing a new value at
            // the same instruction. At most sixteen are needed for
            // a pair or thirteen for a triple in the allowed range.
            let limit = space.as_ref().map_or(capacity, |s| s[t]);
            active &= !retired[t];
            old = old.map(|m| m & active);
            let keep = active;
            if b.end != 0 {
                count += 1;
                let bit = 1 << active.trailing_ones();
                let i = tiers.iter().position(|&v| v == b.old).unwrap();
                old[i] |= bit;
                active |= bit;
                mask[t] = bit;
                retired[b.end] |= bit;
            }
            fence[t] = true;
            stage[t] = rows.len();
            let mut ids = BTreeMap::new();
            let mut next = Vec::new();
            for node in rows.last_mut().unwrap() {
                let held = node.masks.map(|m| m & keep);
                let mut out = 0;
                for (i, &z) in tiers.iter().enumerate() {
                    if i > 0 && b.end == 0 || z == 0 {
                        continue;
                    }
                    let mut masks = held;
                    masks[i] |= mask[t];
                    if (0..3).any(|j| masks[j].count_ones() > limit[j]) {
                        continue;
                    }
                    let slot = *ids.entry(masks).or_insert_with(|| {
                        next.push(Node::new(masks, old));
                        next.len() - 1
                    });
                    node.choices[out] = Choice {
                        slot,
                        price: (z as i32 - b.old as i32) * b.reads as i32,
                        lower: 0,
                    };
                    out += 1;
                }
            }
            rows.push(next);
        }
        for i in (0..rows.len() - 1).rev() {
            let (left, right) = rows.split_at_mut(i + 1);
            for node in &mut left[i] {
                node.lower = INF;
                for q in &mut node.choices {
                    if q.slot != usize::MAX {
                        q.lower = right[0][q.slot].lower;
                        node.lower = node.lower.min(q.price + q.lower);
                    }
                }
            }
        }
        Self {
            tiers,
            births,
            mask,
            stage,
            fence,
            count,
            rows,
        }
    }
    pub fn choices(&self, e: &Event, slot: usize) -> [Choice; 3] {
        let at = e.v + 1 - N;
        let stage = self.stage[at];
        if !e.after && self.fence[at] {
            self.rows[stage - 1][slot].choices
        } else {
            [
                Choice {
                    slot,
                    price: 0,
                    lower: self.rows[stage][slot].lower,
                },
                DROP,
                DROP,
            ]
        }
    }
    pub fn reserve(&self, e: &mut Event, slot: usize) -> Option<()> {
        let at = e.v + 1 - N;
        let spare = self.rows[self.stage[at]][slot].spare;
        for (z, change) in self.tiers.into_iter().zip(spare) {
            if change == 0 {
                continue;
            }
            e.cap[z] = e.cap[z].checked_add_signed(change)?;
            if e.cap[z] == 0 {
                e.tiers &= !(1 << z);
            } else {
                e.tiers |= 1 << z;
            }
        }
        Some(())
    }
    pub fn movement(&self, base: &Program, e: &Event, slot: usize) -> Option<[usize; 4]> {
        let at = e.v + 1 - N;
        if e.after || self.mask[at] == 0 {
            return None;
        }
        let old = base.tiers[e.v];
        let masks = self.rows[self.stage[at]][slot].masks;
        let i = masks.iter().position(|m| m & self.mask[at] != 0).unwrap();
        let new = self.tiers[i];
        (old != new).then_some([e.v, old, new, self.births[at].reads])
    }
}
/// Add a checkpoint on a fixed instruction without spending an arithmetic
/// opportunity. It inherits the selected outputs' old reservations.
pub(super) fn checkpoint(events: &mut Vec<Event>, v: usize) {
    if v == 0 || events.iter().any(|e| !e.after && e.v == v) {
        return;
    }
    let cap = events
        .iter()
        .filter(|e| !e.after && e.v < v)
        .max_by_key(|e| e.v)
        .map_or([0; 32], |e| e.cap);
    events.push(Event {
        v,
        after: false,
        kind: Kind::Fold,
        can_copy: false,
        can_add: false,
        optional: true,
        cap,
        tiers: 0,
        open: 0,
        future: 0,
        spare: 0,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interval_choices_match_direct_enumeration() {
        // Several intervals retire when another starts. This includes
        // durations hidden by two independent slots in the second pair.
        let cases = [
            (1, 4, 0, 1),
            (2, 6, 1, 4),
            (3, 4, 1, 1),
            (4, 7, 0, 3),
            (5, 8, 1, 2),
            (6, 9, 1, 6),
            (7, 8, 0, 1),
            (8, 9, 0, 1),
        ];
        for tiers in [[1, 2], [2, 3], [1, 4]] {
            let mut births = vec![Birth::default(); 11];
            for (at, end, z, reads) in cases {
                births[at] = Birth {
                    end,
                    old: tiers[z],
                    reads,
                };
            }
            let r = Residents::compile([tiers[0], tiers[1], 0], births, None);
            let mut expected = Vec::new();
            for choice in 0..1usize << cases.len() {
                let mut use_at = [[0; 2]; 11];
                let mut cost = 0i32;
                for (i, &(s, e, z, n)) in cases.iter().enumerate() {
                    let new = (choice >> i) & 1;
                    for cut in &mut use_at[s..e] {
                        cut[new] += 1;
                    }
                    cost += (tiers[new] as i32 - tiers[z] as i32) * n as i32;
                }
                if use_at.iter().all(|c| (0..2).all(|i| c[i] < 2 * tiers[i])) {
                    expected.push(cost);
                }
            }
            expected.sort_unstable();
            let mut states = vec![(0, 0)];
            for row in r.rows.iter().take(r.rows.len() - 1) {
                let mut next = Vec::new();
                for (id, price) in states {
                    let node: &Node = &row[id];
                    for q in &node.choices {
                        if q.slot != usize::MAX {
                            next.push((q.slot, price + q.price));
                        }
                    }
                }
                states = next;
            }
            let mut prices = states
                .into_iter()
                .map(|(id, p)| {
                    assert_eq!(id, 0);
                    p
                })
                .collect::<Vec<_>>();
            prices.sort_unstable();
            assert_eq!(expected, prices);
            assert_eq!(r.rows[0][0].lower, expected[0]);
        }
    }

    #[test]
    fn three_tiers_match_interval_choices_across_fixed_bottlenecks() {
        let tiers = [1, 2, 3];
        let cases = [
            (1, 6, 1, 1),
            (2, 5, 1, 4),
            (3, 5, 2, 3),
            (5, 7, 0, 1),
            (6, 9, 2, 4),
            (7, 9, 1, 2),
        ];
        let mut births = vec![Birth::default(); 11];
        for (start, end, tier, reads) in cases {
            births[start] = Birth {
                end,
                old: tiers[tier],
                reads,
            };
        }
        let mut outside = vec![[0i32; 3]; 11];
        // At time 4 the fixed intervals end one of the options even
        // though no mutable interval starts or finishes there.
        outside[4] = [1, 1, 4];
        outside[5] = [-1, -1, -4];
        let room = Residents::space(tiers, &births, outside);
        assert_eq!(room[3], [0, 2, 1]);
        assert_eq!(room[5], [1, 3, 5]);
        let r = Residents::compile(tiers, births, Some(room));
        let mut expected = Vec::new();
        for mut route in 0..3usize.pow(cases.len() as u32) {
            let mut active = [[0; 3]; 11];
            active[4] = [1, 1, 4];
            let mut total = 0;
            for (s, e, z, reads) in cases {
                let v = route % 3;
                route /= 3;
                for cut in &mut active[s..e] {
                    cut[v] += 1;
                }
                total += (tiers[v] as i32 - tiers[z] as i32) * reads as i32;
            }
            if active.iter().all(|c| (0..3).all(|i| c[i] < 2 * tiers[i])) {
                expected.push(total);
            }
        }
        let mut states = vec![(0, 0)];
        for row in &r.rows[..r.rows.len() - 1] {
            let mut next = Vec::new();
            for (i, cost) in states {
                let s: &Node = &row[i];
                assert_eq!(s.spare.iter().sum::<i8>(), 0);
                for q in &s.choices {
                    if q.slot != usize::MAX {
                        next.push((q.slot, cost + q.price));
                    }
                }
            }
            states = next;
        }
        let mut actual = states
            .into_iter()
            .map(|(slot, price)| {
                assert_eq!(slot, 0);
                price
            })
            .collect::<Vec<_>>();
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected);
        assert_eq!(r.rows[0][0].lower, actual[0]);
    }
}
