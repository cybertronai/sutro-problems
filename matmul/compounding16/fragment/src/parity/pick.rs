//! Exchange selected direct reads, including arbitrary unions of
//! descendant copy subtrees. Each edge in the bipartite graph is a
//! product. Its left and right direct reads must move together. A
//! connected component touching an unmatched product cannot move.
use super::{search::mix, switches::Labels, Bits, Options, Switch, AFTER, BEFORE};
use crate::Trace;
use std::cmp::Reverse;
use sutro16::{Code, Program};

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Pick {
    pub masks: [u16; 2],
    ends: [usize; 2],
}

impl Pick {
    pub fn active(self) -> bool {
        self.masks[0] != 0
    }

    // The direct reads are in instruction order. Other switches in
    // this plan cannot rewire either endpoint of a selected exchange.
    pub fn rewire(self, q: &mut Program, x: usize, y: usize) {
        let mut masks = self.masks;
        for op in &mut q.ops {
            let mut replace = |v: &mut usize| {
                if *v != x && *v != y {
                    return;
                }
                let at = usize::from(*v == y);
                if masks[at] & 1 != 0 {
                    *v = if at == 0 { y } else { x };
                }
                masks[at] >>= 1;
            };
            replace(&mut op.a);
            if op.code == Code::Copy {
                op.b = op.a
            } else {
                replace(&mut op.b)
            }
            if masks == [0, 0] {
                return;
            }
        }
        unreachable!("missing raw user")
    }
    // Price swaps already account for the two starts. Each old retirement
    // follows its price. Extend or shorten it independently of the other.
    pub fn pressure(self, t: &Trace<'_>, s: Switch, events: &mut Vec<(usize, usize, i32)>) {
        let old = if s.reverse { [s.y, s.x] } else { [s.x, s.y] };
        for (u, e) in old.into_iter().zip(self.ends) {
            let was = t.live[u].1;
            if e != was {
                let z = t.p.tiers[u];
                events.extend([(z, was, 1), (z, e, -1)]);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Group {
    masks: [u16; 2],
    terms: u16,
}
impl Group {
    fn union(mut self, other: Self) -> Self {
        self.terms |= other.terms;
        self.masks[0] |= other.masks[0];
        self.masks[1] |= other.masks[1];
        self
    }
    fn candidate(
        self,
        t: &Trace<'_>,
        ids: [usize; 2],
        c: Options,
        first: bool,
        k: usize,
        out: &mut Vec<Switch>,
    ) {
        let [x, y] = ids;
        let diff = self.masks[0].count_ones() as i32 - self.masks[1].count_ones() as i32;
        let (sx, ex, wx) = t.live[x];
        let (sy, ey, wy) = t.live[y];
        let zx = t.p.tiers[x];
        let zy = t.p.tiers[y];
        let mut ends = [0; 2];
        let mut first_moved = usize::MAX;
        let mut last_held = 0;
        for (i, u) in ids.into_iter().enumerate() {
            let reads = &t.reads[u];
            let mask = self.masks[i];
            first_moved = first_moved.min(reads[mask.trailing_zeros() as usize]);
            let moved = reads[15 - mask.leading_zeros() as usize] + 1;
            let rest = (u16::MAX >> (16 - reads.len())) & !mask;
            let kept = if rest == 0 {
                0
            } else {
                reads[15 - rest.leading_zeros() as usize] + 1
            };
            last_held = last_held.max(kept);
            ends[1 - i] = ends[1 - i].max(moved);
            ends[i] = ends[i].max(kept);
        }
        // Exclude suffixes that a branch exchange already covers.
        if first_moved < sx.max(sy) || last_held <= first_moved {
            return;
        }
        let ideal = |x: usize, y: usize| x.abs_diff(y) <= c.length;
        for reverse in [false, true] {
            let flag = if reverse { BEFORE } else { AFTER };
            if c.mask & flag == 0 || reverse && (zx == zy || !ideal(sx, sy)) {
                continue;
            }
            let [old_a, old_b] = if reverse { [ey, ex] } else { [ex, ey] };
            if !ideal(old_a, ends[0]) || !ideal(old_b, ends[1]) {
                continue;
            }
            let impact = if !reverse || sx == sy {
                None
            } else if sx < sy {
                Some((sx, sy, zy, zx))
            } else {
                Some((sy, sx, zx, zy))
            };
            let gain = (zx as i32 - zy as i32)
                * if reverse {
                    wx as i32 - wy as i32 - diff
                } else {
                    diff
                };
            if gain + c.slack + c.cfg.extra < 0 && gain < 0 {
                continue;
            }
            out.push(Switch {
                x,
                y,
                cut: first_moved,
                first,
                bits: if first {
                    Bits::raw(k, self.terms)
                } else {
                    Bits::output(k, self.terms)
                },
                gain,
                impact,
                reverse,
                pick: Pick {
                    masks: self.masks,
                    ends,
                },
                ..Default::default()
            });
        }
    }
}

/// A direct read's labels are disjoint from those of every sibling.
/// Repeatedly close a left seed under both partitions of the labels.
fn groups(sets: [&[u16]; 2]) -> Vec<Group> {
    let mut left = u16::MAX >> (16 - sets[0].len());
    let mut groups = vec![];
    while left != 0 {
        let i = left.trailing_zeros() as usize;
        let mut terms = sets[0][i];
        let mut masks = [0, 0];
        let mut union = [0u16; 2];
        loop {
            let previous = terms;
            for k in [1, 0] {
                for (j, &v) in sets[k].iter().enumerate() {
                    if terms & v != 0 {
                        masks[k] |= 1 << j;
                        union[k] |= v;
                        terms |= v;
                    }
                }
            }
            if previous == terms {
                break;
            }
        }
        left &= !(masks[0] | (1 << i));
        if union[0] == union[1] && terms != 0 {
            groups.push(Group { masks, terms })
        }
    }
    groups
}

impl Labels {
    pub(super) fn pick(
        &self,
        t: &Trace<'_>,
        c: Options,
        pair: [&Vec<usize>; 2],
        k: usize,
        first: bool,
        out: &mut Vec<Switch>,
    ) {
        let mut pending = Vec::new();
        for &x in pair[0] {
            for &y in pair[1] {
                let (sx, ex, wx) = t.live[x];
                let (sy, ey, wy) = t.live[y];
                if ex <= sy || ey <= sx || wx + wy <= 2 || wx > 16 || wy > 16 {
                    continue;
                }
                let mut sets = [[0u16; 16]; 2];
                for (i, id) in [x, y].into_iter().enumerate() {
                    for (dst, &at) in sets[i].iter_mut().zip(&t.reads[id]) {
                        *dst = self.child(t, id, at);
                    }
                }
                let pieces = groups([&sets[0][..wx], &sets[1][..wy]]);
                let mut all = Group::default();
                for (i, &p) in pieces.iter().enumerate() {
                    p.candidate(t, [x, y], c, first, k, &mut pending);
                    all = all.union(p);
                    for &q in &pieces[..i] {
                        p.union(q).candidate(t, [x, y], c, first, k, &mut pending)
                    }
                }
                if pieces.len() > 2 {
                    all.candidate(t, [x, y], c, first, k, &mut pending)
                }
            }
        }
        // Keep equal-cost alternatives reproducibly across walks while
        // limiting growth of the charged residual combinations.
        pending.sort_unstable_by_key(|s| (Reverse(s.gain), mix(c.cfg.seed ^ s.key())));
        pending.truncate(c.budget.max(1));
        out.extend(pending);
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_edges_predict_repriced_lifetimes() {
        use std::collections::BTreeMap;
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            mask: super::super::PICK | AFTER | BEFORE,
            length: usize::MAX,
            budget: 32,
            slack: 32,
            ..Default::default()
        };
        let labels = Labels::new(&t, c.mask);
        let mut sample = [0; 2];
        let mut asymmetric = 0;
        for id in [3, 18, 293, 461, 513, 581] {
            for s in labels
                .choices(&t, c, id)
                .into_iter()
                .filter(|s| s.pick.active())
            {
                sample[usize::from(s.reverse)] += 1;
                let mut q = p.clone();
                s.change(&mut q);
                assert_eq!(p.score() as i32 - q.score() as i32, s.gain);
                let new = q.lives();
                asymmetric += usize::from(new[s.x].2 != t.live[s.x].2);
                let mut events = vec![];
                if let Some((a, b, z, w)) = s.impact {
                    events.extend([(z, a, 1), (z, b, -1), (w, a, -1), (w, b, 1)])
                }
                s.pick.pressure(&t, s, &mut events);
                // Subtract the change obtained directly from the two
                // interval tables. The event lists must cancel at every cut.
                for u in [s.x, s.y] {
                    let (a, b, _) = t.live[u];
                    let (d, e, _) = new[u];
                    events.extend([
                        (p.tiers[u], a, 1),
                        (p.tiers[u], b, -1),
                        (q.tiers[u], d, -1),
                        (q.tiers[u], e, 1),
                    ])
                }
                let mut net = BTreeMap::new();
                for (tier, cut, d) in events {
                    *net.entry((tier, cut)).or_insert(0) += d;
                }
                assert!(net.values().all(|v| *v == 0), "{s:?}");
            }
        }
        assert!(sample[0] > 100 && sample[1] > 100 && asymmetric > 1);
    }

    #[test]
    fn common_coarsening_skips_unmatched_components() {
        let g = super::groups([&[3, 4, 24, 32, 64], &[1, 6, 24, 96]]);
        assert_eq!(g.len(), 3);
        assert_eq!(g[0].masks, [3, 3]);
        assert_eq!(g[0].terms, 7);
        assert_eq!(g[1].masks, [4, 4]);
        assert_eq!(g[2].masks, [24, 8]);
        let h = super::groups([&[1, 2, 12], &[5, 2]]);
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].masks, [2, 2]);
    }
}
