//! Insert a low-tier parent before a fixed copy. The old copy remains
//! available to the exterior. One or more consumers can instead read the
//! new value. The packet DP determines which uses can meet its lifetime.
use super::{
    routes,
    tiles::{self, Locked},
    Frame, Gap, Line, Row,
};
use crate::trace::{Trace, N, X};
use sutro16::{Code, Op};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    Product(usize, usize),
    Fixed(usize),
    Export(usize),
}

struct OptionSet {
    item: usize,
    chosen: Vec<Read>,
    early: bool,
    cost: i32,
}
impl OptionSet {
    fn build(
        &self,
        t: &Trace<'_>,
        frame: &Frame,
        original: &[Line],
        moved: &[usize],
    ) -> Option<Gap> {
        let base = &frame.gaps[0];
        let (mut rows, mut locks) = reset(base);
        let mut lines = original.to_vec();
        let (y, op, z) = lines[self.item];
        let tmp = t.p.tiers.len();
        // One new local ID. All long-lived IDs retain their old consumer
        // bindings. Recompute arrival and release cuts for this order.
        let mut promoted = None;
        for &read in &self.chosen {
            match read {
                Read::Product(i, k) => {
                    if rows[i].left[k] == y {
                        rows[i].left[k] = tmp
                    } else {
                        locks[i].right[k] = tmp
                    }
                }
                Read::Fixed(j) | Read::Export(j) => {
                    let r = &mut lines[j].1;
                    if r.a == y {
                        r.a = tmp;
                    }
                    if r.b == y {
                        r.b = tmp;
                    }
                    if self.early && r.code == Code::Copy {
                        promoted = Some(j)
                    }
                }
            }
        }
        lines[self.item] = (
            y,
            Op {
                code: Code::Copy,
                a: tmp,
                b: tmp,
            },
            z,
        );
        if let Some(j) = promoted {
            // The promoted copy now depends only on the fresh parent.
            // Pulling it up can free the parent before a fixed operation.
            let line = lines.remove(j);
            lines.insert(self.item, line);
        }
        lines.insert(self.item, (tmp, op, 1));
        if self.early {
            let earliest = lines[..self.item]
                .iter()
                .position(|line| line.0 == op.a)
                .map_or(0, |i| i + 1);
            let at = self.item.saturating_sub(3).max(earliest);
            if at < self.item {
                let end = self.item + 2 + usize::from(promoted.is_some());
                lines[at..end].rotate_right(end - self.item);
            }
        }
        let span = (frame.lo, frame.hi);
        let g = routes::specified(t, span, moved, rows, &lines, self.cost)?;
        tiles::bind(t, span, g, locks)
    }
}
pub(super) fn reset(base: &Gap) -> (Vec<Row>, Vec<Locked>) {
    let mut rows = base.rows.clone();
    let locks = base
        .locked
        .iter()
        .map(|l| Locked {
            right: l.right,
            ..Default::default()
        })
        .collect::<Vec<_>>();
    for r in &mut rows {
        r.ready = 0;
        r.arrival = [0; 2];
        r.hold = [0; 2];
        r.release = [0; 2];
    }
    (rows, locks)
}
pub(super) fn inputs(rows: &[Row]) -> Vec<usize> {
    let mut ids = Vec::new();
    for row in rows {
        ids.extend(row.dots);
        ids.push(row.dest);
        if row.mid != X {
            ids.push(row.mid)
        }
    }
    ids
}
pub(super) fn expand(t: &Trace<'_>, f: &mut Frame, limit: usize) -> usize {
    if limit == 0 || f.gaps.is_empty() || f.gaps[0].locked.is_empty() {
        return 0;
    }
    let base = &f.gaps[0];
    let lines = base.fixed.iter().map(|x| x.line).collect::<Vec<_>>();
    let moved = inputs(&base.rows);
    let mut options = Vec::new();
    for (item, &(y, op, z)) in lines.iter().enumerate() {
        if op.code != Code::Copy || z <= 1 || t.life[y].2 < 2 {
            continue;
        }
        let mut products = vec![];
        let mut exports = vec![];
        for (i, (row, lock)) in base.rows.iter().zip(&base.locked).enumerate() {
            for k in 0..2 {
                if row.left[k] == y || lock.right[k] == y {
                    products.push(Read::Product(i, k));
                }
            }
        }
        for (j, &(_, other, _)) in lines.iter().enumerate().skip(item + 1) {
            if other.a != y && other.b != y {
                continue;
            }
            match other.code {
                Code::Mul => products.push(Read::Fixed(j)),
                Code::Copy => exports.push(Read::Export(j)),
                Code::Add => unreachable!(),
            }
        }
        let mut propose = |mut chosen: Vec<Read>, export: Option<Read>| {
            if let Some(v) = export {
                chosen.push(v);
            }
            if chosen.len() >= t.life[y].2 {
                return;
            }
            // The former source read still occurs once. The new parent
            // feeds y at cost 1, discounting each redirected old use by z-1.
            let cost = 1 - (z as i32 - 1) * chosen.len() as i32;
            options.push(OptionSet {
                item,
                chosen: chosen.clone(),
                early: false,
                cost,
            });
            if export.is_some() || item > 0 {
                options.push(OptionSet {
                    item,
                    chosen,
                    early: true,
                    cost,
                });
            }
        };
        for (i, &product) in products.iter().enumerate() {
            propose(vec![product], None);
            for &next in products.iter().skip(i + 1) {
                propose(vec![product, next], None);
            }
            for &child in &exports {
                propose(vec![product], Some(child));
            }
        }
        for &child in &exports {
            propose(vec![], Some(child));
        }
    }
    // A copy and a movable product together replicate the observed
    // fork while preserving the weighted cost of a tier-2 export path.
    options.sort_by_key(|e| {
        let branch = e.chosen.iter().any(|r| matches!(r, Read::Export(_)));
        let moving = e.chosen.iter().any(|r| matches!(r, Read::Product(..)));
        (!(branch && moving), !moving, e.cost, e.item)
    });
    let count = f.gaps.len();
    for choice in options.iter().take(limit) {
        if let Some(g) = choice.build(t, f, &lines, &moved) {
            f.gaps.push(g);
        }
    }
    f.gaps.len() - count
}

/// Include the birth of a carrier used by the selected products. A
/// nearby export may be placed before it or before a competing capture.
pub(super) fn enlarge(
    t: &Trace<'_>,
    packets: &[super::Packet],
    range: (usize, usize),
    limit: usize,
) -> (usize, usize) {
    let (mut lo, mut hi) = range;
    for q in packets {
        for &v in &q.products {
            let op = t.p.ops[v - N];
            for x in [op.a, op.b] {
                if x < N || t.p.tiers[x] < 2 || t.life[x].2 < 2 {
                    continue;
                }
                let at = x - N;
                if at + 18 < range.0 {
                    continue;
                }
                let left = at.saturating_sub(3).min(lo);
                if hi - left > limit {
                    continue;
                }
                lo = left;
                let bound = (lo + limit).min(hi + 12).min(t.p.ops.len());
                for i in hi..bound {
                    let other = t.p.ops[i];
                    if other.code == Code::Copy && other.a == x {
                        hi = i + 1;
                        break;
                    }
                }
            }
        }
    }
    (lo, hi)
}
