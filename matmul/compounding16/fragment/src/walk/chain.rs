//! Keep selected equal-price follow-ups for the next iteration.
//! Optimize weighted savings first, then a small randomized preference
//! for product order changes. A neutral patch can never block a strict one.
use super::{Draw, Patch};

pub const CHAIN: usize = 1 << 56;
pub const TRIM: usize = 1 << 57;
pub(super) const MODES: usize = CHAIN | TRIM;

pub(super) fn select(mut edits: Vec<Patch>, trim: bool, r: &mut Draw) -> Vec<Patch> {
    edits.sort_by_key(|p| (p.hi, p.lo));
    let mut best = vec![(0i32, 0usize)];
    let mut links = vec![None];
    for (i, p) in edits.iter().enumerate() {
        let start = edits[..i].partition_point(|e| e.hi <= p.lo);
        let count = p.operations();
        let old = p.hi - p.lo;
        let change = p.order.windows(2).filter(|s| s[1] < s[0]).count();
        let reward = if trim {
            16 * old.saturating_sub(count)
        } else {
            4 * count.abs_diff(old)
        };
        let merit = 1 + r.number(7) + 2 * change + reward;
        let score = (best[start].0 + p.gain, best[start].1 + merit);
        if score > best[i] && !(trim && p.gain == 0 && count > old) {
            best.push(score);
            links.push(Some(start));
        } else {
            best.push(best[i]);
            links.push(None);
        }
    }
    let mut keeper = vec![];
    while !edits.is_empty() {
        let i = edits.len();
        let p = edits.pop().unwrap();
        if let Some(prior) = links[i] {
            keeper.push(p);
            edits.truncate(prior);
        }
    }
    keeper.reverse();
    keeper
}
