//! Relocate one stationary operation past a run of disjoint operations.
//! The fixed dependencies remain unchanged. Producer and last-use cursor
//! indices are remapped before solving the moving rows again.
use super::{Frame, Gap, Resident};
use std::cmp::Reverse;
use sutro_copy_search::Mt;
fn independent(a: Resident, b: Resident) -> bool {
    let b = [b.line.0, b.line.1.a, b.line.1.b];
    [a.line.0, a.line.1.a, a.line.1.b]
        .iter()
        .all(|v| !b.contains(v))
}
fn pressure(item: Resident) -> i32 {
    let value = |z| match z {
        1 => 8,
        2 => 5,
        3 => 3,
        4 => 2,
        5..=7 => 1,
        _ => 0,
    };
    value(item.release[0]) + value(item.release[1]) - value(item.line.2)
}
fn shift(mut g: Gap, from: usize, to: usize) -> Gap {
    let op = g.fixed.remove(from);
    g.fixed.insert(to, op);
    g.slide = from.abs_diff(to);
    let cursor = |x: usize| {
        if x == from + 1 {
            to + 1
        } else if from < to && x > from + 1 && x <= to + 1 {
            x - 1
        } else if to < from && x > to && x <= from {
            x + 1
        } else {
            x
        }
    };
    for (i, row) in g.rows.iter_mut().enumerate() {
        row.ready = cursor(row.ready);
        for k in 0..2 {
            row.hold[k] = cursor(row.hold[k]);
            if let Some(lock) = g.locked.get_mut(i) {
                lock.hold[k] = cursor(lock.hold[k]);
                if row.arrival[k] > 0 {
                    row.arrival[k] = 1 + g
                        .fixed
                        .iter()
                        .rposition(|r| r.line.0 == row.left[k] || r.line.0 == lock.right[k])
                        .unwrap();
                }
            } else {
                row.arrival[k] = cursor(row.arrival[k]);
            }
        }
    }
    g
}
pub(super) fn expand(f: &mut Frame, limit: usize, rng: &mut Mt) -> usize {
    if limit == 0 || f.gaps.is_empty() {
        return 0;
    }
    let fixed = &f.gaps[0].fixed;
    let mut list = Vec::new();
    for (i, &item) in fixed.iter().enumerate() {
        let mut a = i;
        let mut b = i;
        while a > 0 && independent(item, fixed[a - 1]) {
            a -= 1;
        }
        while b + 1 < fixed.len() && independent(item, fixed[b + 1]) {
            b += 1;
        }
        for target in [a, b] {
            if target == i || target == i + 1 {
                continue;
            }
            let relief = (i as i32 - target as i32) * pressure(item);
            let priority = relief.clamp(-30, 60) + rng.below(64) as i32;
            list.push((Reverse(priority), i, target));
        }
    }
    list.sort_unstable();
    let n = list.len().min(limit);
    for (_, i, target) in list.into_iter().take(n) {
        f.gaps.push(shift(f.gaps[0].clone(), i, target));
    }
    n
}
