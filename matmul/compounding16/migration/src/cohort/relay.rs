//! Split a completed partial into a short low-tier value and a later
//! copy to its original tier. Its row is still free to move. The copy
//! can separate the two lifetimes by any number of fixed instructions.
//! The incoming version of the same move frees the exterior tier early.
use super::{fork, routes, tiles, Frame, Line};
use crate::trace::{Trace, N, X};
use sutro16::{Code, Op};
use sutro_copy_search::Mt;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Input,
    Output,
}
#[derive(Clone, Copy)]
struct Choice {
    row: usize,
    side: Side,
    at: usize,
    z: usize,
}

pub(super) fn expand(t: &Trace<'_>, f: &mut Frame, limit: usize, rng: &mut Mt) -> usize {
    if limit == 0 || f.gaps.is_empty() || f.gaps[0].locked.is_empty() {
        return 0;
    }
    let mut choices = vec![];
    let base = &f.gaps[0];
    let lines: Vec<Line> = base.fixed.iter().map(|r| r.line).collect();
    for (row, r) in base.rows.iter().enumerate() {
        for side in [Side::Output, Side::Input] {
            let id = if side == Side::Output { r.dest } else { r.src };
            if id == X || t.p.tiers[id] <= 1 {
                continue;
            }
            // Keep the crossing version of the partial unchanged. All of
            // its uses are single, so the new value is confined to the tile.
            if side == Side::Input && t.life[id].0 > f.lo
                || side == Side::Output && t.life[id].1 <= f.hi
            {
                continue;
            }
            let old = if side == Side::Output {
                r.dest - N
            } else {
                t.life[id].1 - 1
            };
            for at in 0..=lines.len() {
                let cursor = lines.get(at).map_or(f.hi, |line| line.0 - N);
                let distance = old.abs_diff(cursor);
                if distance > 22 {
                    continue;
                }
                let copy = at > 0 && lines[at - 1].1.code == Code::Copy;
                let better = if side == Side::Output {
                    cursor > old
                } else {
                    cursor < old
                };
                for z in 1..=2.min(t.p.tiers[id] - 1) {
                    let priority = rng.below(32)
                        + 3 * distance
                        + 12 * (z - 1)
                        + 8 * usize::from(!copy)
                        + 9 * usize::from(!better);
                    choices.push((priority, Choice { row, side, at, z }));
                }
            }
        }
    }
    choices.sort_by_key(|x| x.0);
    let count = f.gaps.len();
    let tmp = t.p.tiers.len();
    let span = (f.lo, f.hi);
    for (_, Choice { row, side, at, z }) in choices.into_iter().take(limit) {
        let (mut rows, locks) = fork::reset(&f.gaps[0]);
        let r = &mut rows[row];
        let mut fixed = lines.clone();
        let (to, from, tier) = match side {
            Side::Input => {
                let id = r.src;
                r.src = tmp;
                r.entry = z;
                (tmp, id, z)
            }
            Side::Output => {
                let id = r.dest;
                let exit = r.exit;
                r.dest = tmp;
                r.exit = z;
                (id, tmp, exit)
            }
        };
        // For an incoming split the old read is still paid by the copy
        // and the new read costs z. For an outgoing split the DP already
        // pays z, and the original exterior read costs the retained tier.
        fixed.insert(
            at,
            (
                to,
                Op {
                    code: Code::Copy,
                    a: from,
                    b: from,
                },
                tier,
            ),
        );
        let moving = fork::inputs(&rows);
        if let Some(g) = routes::specified(t, span, &moving, rows, &fixed, tier as i32) {
            if let Some(g) = tiles::bind(t, span, g, locks) {
                f.gaps.push(g)
            }
        }
    }
    f.gaps.len() - count
}
