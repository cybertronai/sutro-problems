//! Adjacent packets use one or two old instruction positions. Reorder
//! them at those positions before solving for the new lifetimes. Extra
//! copies can still be placed in the gaps. A stationary packet is passed
//! to the optimizer as well, so its original tier and wiring are released.
use super::{Code, Frame, Move, SCALE};
impl Frame<'_> {
    pub(super) fn group_movement(&self, rank: usize, d: i32, kind: &str) -> Option<Move> {
        let &t = self.products.get(rank)?;
        if kind == "slide" {
            // Select a copy between the current product and the next.
            let stop = self
                .products
                .get(rank + 1)
                .copied()
                .unwrap_or(self.p.ops.len() + 1);
            let mut copies = (t + 1..stop).filter(|&v| self.p.ops[v - 1].code == Code::Copy);
            let copy = if d < 0 {
                copies.next()?
            } else {
                copies.next_back()?
            };
            let before = if d < 0 { copy - 1 } else { copy };
            let slot = before.checked_add_signed(d as isize)?;
            if slot > self.p.ops.len() {
                return None;
            }
            return Some(Move {
                from: copy,
                target: slot,
                changes: vec![(copy, slot * SCALE + 8)],
            });
        }
        let count = match kind {
            "rotate" => 3,
            "shuffle" => 4,
            "orbit" => 5,
            "window" => return self.window_movement(t, d),
            _ => return None,
        };
        // A negative index anchors the second packet instead. It can
        // include a preceding copy or an isolated addition.
        let first = if d < 0 { t.checked_sub(1)? } else { t };
        if first == 0 {
            return None;
        }
        let mut at = first;
        let mut runs = Vec::with_capacity(count);
        for _ in 0..count {
            let start = at;
            let op = self.p.ops.get(at - 1)?;
            at += 1;
            if op.code == Code::Mul
                && self.p.ops.get(at - 1).is_some_and(|x| {
                    x.code == Code::Add && (x.a == start + 511 || x.b == start + 511)
                })
            {
                at += 1;
            }
            runs.push(start..at)
        }
        let stop = at;
        // The factoradic index is one-based over nonidentity permutations.
        let mut index = d.unsigned_abs() as usize;
        let mut order = vec![];
        while !runs.is_empty() {
            let i = index % runs.len();
            index /= runs.len();
            order.extend(runs.remove(i));
        }
        if index > 0 {
            return None;
        }
        let changes = order
            .into_iter()
            .zip((first..stop).map(|u| u * SCALE))
            .collect();
        Some(Move {
            from: first,
            target: stop - 1,
            changes,
        })
    }
    fn window_movement(&self, t: usize, d: i32) -> Option<Move> {
        // Move an entire update across d neighboring instructions,
        // including their unchanged-order lifetimes in the same solve.
        let pair = self
            .p
            .ops
            .get(t)
            .is_some_and(|x| x.code == Code::Add && (x.a == t + 511 || x.b == t + 511));
        let width = 1 + usize::from(pair);
        let size = d.unsigned_abs() as usize;
        if size > 16 {
            return None;
        }
        let start = if d < 0 { t.checked_sub(size)? } else { t };
        let end = start + size + width;
        if start == 0 || end > self.p.ops.len() + 1 {
            return None;
        }
        let mut order = (start..end).collect::<Vec<_>>();
        if d < 0 {
            order.rotate_right(width)
        } else {
            order.rotate_left(width)
        }
        let changes = order
            .into_iter()
            .zip((start..end).map(|u| u * SCALE))
            .collect();
        Some(Move {
            from: start,
            target: end - 1,
            changes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relocate::Counters;
    use std::collections::BTreeSet;
    #[test]
    fn moves_are_bijective() {
        let p = sutro16::Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let f = Frame::new(&p).unwrap();
        for (kind, bound) in [("rotate", 6), ("shuffle", 24), ("orbit", 120)] {
            for rank in [1, 55, 77, 1240, 2500, 3156] {
                for sign in [1, -1] {
                    let mut seen = BTreeSet::new();
                    for i in 1..bound {
                        let m = f.movement(rank, i * sign, kind).unwrap();
                        let positions = (m.from..=m.target).collect::<BTreeSet<_>>();
                        let order = m.changes.iter().map(|x| x.0).collect::<Vec<_>>();
                        assert!(positions.iter().copied().ne(order.iter().copied()));
                        assert_eq!(positions, order.iter().copied().collect());
                        assert_eq!(positions, m.changes.iter().map(|x| x.1 / SCALE).collect());
                        assert!(seen.insert(order));
                    }
                    assert!(f.movement(rank, bound * sign, kind).is_none());
                }
            }
        }
    }
    #[test]
    fn rebuild_permutations() {
        let p = sutro16::Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let mut f = Frame::new(&p).unwrap();
        for kind in ["window", "slide", "rotate", "shuffle", "orbit"] {
            let mut stats = Counters::default();
            let mut hits = vec![];
            for rank in 0..245 {
                let Some(m) = f.movement(rank, if rank % 2 == 0 { 1 } else { -1 }, kind) else {
                    continue;
                };
                if let Some(hit) = f.transfer(&m, 5, 45, &mut stats, 4, 0, 4) {
                    assert!(f.apply(&hit).unwrap().emit().is_ok());
                    hits.push(hit);
                    if hits.len() >= 8 {
                        break;
                    }
                }
            }
            let (q, n) = f.pack(hits, 12, 8).unwrap();
            assert!(n > 0, "{kind}");
            assert!(q.emit().is_ok() && q.verify().unwrap() <= 62048);
        }
    }
}
