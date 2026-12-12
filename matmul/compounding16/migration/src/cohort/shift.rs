//! Move a fixed product with its immediate reduction, or move an
//! addition alone. Shared inputs are allowed. Rebuild all use counts
//! and arrival cuts, then let the selected packet rows compensate.
use super::{fork, routes, tiles, Frame, Gap, Line};
use crate::trace::{Trace, N};
use sutro16::Code;
use sutro_copy_search::Mt;

fn reads(line: &Line, v: usize) -> bool {
    line.1.a == v || line.1.b == v
}
pub(super) fn expand(
    t: &Trace<'_>,
    frame: &mut Frame,
    limit: usize,
    rank: &[usize],
    sites: &[usize],
    rng: &mut Mt,
) -> usize {
    if limit == 0 || frame.gaps.is_empty() || frame.gaps[0].locked.is_empty() {
        return 0;
    }
    let span = (frame.lo, frame.hi);
    let extra = variants(t, &frame.gaps[0], span, limit, rank, sites, rng);
    let count = extra.len();
    frame.gaps.extend(extra);
    count
}

/// Rotate fixed arithmetic on top of a raw-copy rewrite. Each source
/// contains an independently priced copy change that preserves all
/// exterior bindings. Recounting uses makes the costs additive even
/// when shifted arithmetic consumes a freshly created copy.
pub(super) fn cross(
    t: &Trace<'_>,
    frame: &mut Frame,
    sources: &mut [usize],
    limit: usize,
    rank: &[usize],
    sites: &[usize],
    rng: &mut Mt,
) -> usize {
    if limit == 0 || sources.is_empty() || frame.gaps[0].locked.is_empty() {
        return 0;
    }
    rng.shuffle(sources);
    let before = frame.gaps.len();
    let span = (frame.lo, frame.hi);
    let n = sources.len();
    for (i, &src) in sources.iter().enumerate().take(limit) {
        let k = limit / n + usize::from(i < limit % n);
        let extra = variants(t, &frame.gaps[src], span, k, rank, sites, rng);
        frame.gaps.extend(extra);
    }
    frame.gaps.len() - before
}

fn variants(
    t: &Trace<'_>,
    base: &Gap,
    span: (usize, usize),
    limit: usize,
    rank: &[usize],
    sites: &[usize],
    rng: &mut Mt,
) -> Vec<Gap> {
    let original = base.fixed.iter().map(|r| r.line).collect::<Vec<_>>();
    let mut cases = Vec::new();
    for (i, &(v, op, _)) in original.iter().enumerate() {
        let n = match op.code {
            Code::Copy => continue,
            Code::Add => 1,
            Code::Mul => {
                if i + 1 >= original.len()
                    || original[i + 1].1.code != Code::Add
                    || !reads(&original[i + 1], v)
                {
                    continue;
                }
                2
            }
        };
        let moved = &original[i..i + n];
        let r = rank[v - N] + usize::from(op.code == Code::Mul);
        let near = sites.iter().map(|&s| s.abs_diff(r)).min().unwrap_or(0);
        let priority = if near <= 1 { near } else { 2 + near.min(8) };
        for after in [true, false] {
            let avail = if after { original.len() - i - n } else { i };
            for d in 1..=avail.min(12) {
                let j = if after { i + n + d - 1 } else { i - d };
                let conflict = if after {
                    moved.iter().any(|m| reads(&original[j], m.0))
                } else {
                    moved.iter().any(|m| reads(m, original[j].0))
                };
                if conflict {
                    break;
                }
                // Frequently try shifts of two or four cuts. Other
                // shifts remain possible, ordered by an independent draw.
                let tie = rng.below(96) + if [1, 2, 4, 8].contains(&d) { 0 } else { 24 };
                cases.push(((priority, tie), i, n, after, d));
            }
        }
    }
    cases.sort_unstable();
    let moved = fork::inputs(&base.rows);
    let mut out = Vec::new();
    for (_, i, n, after, d) in cases.into_iter().take(limit) {
        let mut lines = original.clone();
        if after {
            lines[i..i + n + d].rotate_left(n)
        } else {
            lines[i - d..i + n].rotate_right(n)
        }
        let (rows, locks) = fork::reset(base);
        if let Some(g) = routes::specified(t, span, &moved, rows, &lines, base.delta) {
            if let Some(mut g) = tiles::bind(t, span, g, locks) {
                g.slide = d;
                g.paired = base.paired;
                out.push(g)
            }
        }
    }
    out
}

/// Report the anchor, the product shift, the shift of its first
/// addition and a tie-breaking score. Measure in operations, at a
/// one-based product rank equal to the cut after that product.
pub(super) fn displacement(
    t: &Trace<'_>,
    e: &super::Edit,
    rank: &[usize],
    sites: &[usize],
    target: i32,
) -> [i32; 4] {
    if target == 0 || e.removed.len() != e.hi - e.lo || e.lo != e.at {
        return [0; 4];
    }
    let mut best = [0; 4];
    for (i, &(v, op, _)) in e.ops.iter().enumerate() {
        if op.code != Code::Mul {
            continue;
        }
        let at = rank[v - N + 1];
        if !sites.contains(&at) {
            continue;
        }
        let first = t.life[v].1 - 1;
        let product = (e.at + i) as i32 - (v - N) as i32;
        let sum = e
            .ops
            .iter()
            .enumerate()
            .skip(i + 1)
            .find(|(_, line)| reads(line, v))
            .map_or(0, |(j, _)| (e.at + j) as i32 - first as i32);
        let direction = target.signum();
        let value = |x: i32| {
            if x * direction > 0 {
                96 - 4 * (x - target).abs().min(20)
            } else {
                0
            }
        };
        let score = value(product)
            + value(sum)
            + if product * direction > 0 && sum * direction > 0 {
                96 - 4 * (product - sum).abs().min(20)
            } else {
                0
            };
        if score > best[3] {
            best = [at as i32, product, sum, score]
        }
    }
    best
}
