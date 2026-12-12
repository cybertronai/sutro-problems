//! Combine independently priced schedule changes. The protected region
//! includes the entire old lifetime of every retiered value. The new
//! lifetime can only extend within the changed instruction window.
use super::{Motion, Trace};

pub(super) type Key = (i32, i32, bool, u32);
pub(super) struct Offer {
    pub key: Key,
    pub motion: Motion,
    pub edits: Vec<(usize, usize)>,
    start: usize,
    end: usize,
}
impl Offer {
    pub fn new(t: &Trace<'_>, key: Key, motion: Motion, edits: Vec<(usize, usize)>) -> Self {
        let (mut start, mut end) = motion.bounds();
        for &(v, _) in &edits {
            let (a, b, _) = t.life[v];
            start = start.min(a.saturating_sub(1));
            end = end.max(b);
        }
        Self {
            key,
            motion,
            edits,
            start,
            end,
        }
    }
}

/// Minimize weighted reads, then maximize the count of disjoint moves.
/// If every offer requires debt, only a single one is admitted.
pub(super) fn select(mut all: Vec<Offer>, pack: bool) -> Vec<Offer> {
    if !pack || all.iter().all(|x| x.key.0 > 0) {
        return all.into_iter().min_by_key(|x| x.key).into_iter().collect();
    }
    all.retain(|x| x.key.0 <= 0);
    all.sort_unstable_by_key(|x| (x.end, x.start, x.key));
    let mut best = vec![(0i32, 0usize, 0u64); all.len() + 1];
    let mut pred = vec![None; all.len()];
    for (i, o) in all.iter().enumerate() {
        let j = all[..i].partition_point(|x| x.end <= o.start);
        let (saved, count, tie) = best[j];
        let value = (
            saved - o.key.0,
            count + 1,
            tie + (u32::MAX - o.key.3) as u64,
        );
        if value > best[i] {
            best[i + 1] = value;
            pred[i] = Some(j);
        } else {
            best[i + 1] = best[i]
        }
    }
    let mut selected = Vec::new();
    let mut i = all.len();
    while i != 0 {
        i -= 1;
        if let Some(j) = pred[i] {
            selected.push(all.swap_remove(i));
            i = j;
        }
    }
    selected.sort_by_key(|o| o.key);
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    fn offer(l: usize, h: usize, cost: i32) -> Offer {
        Offer {
            key: (cost, 0, true, 0),
            motion: Motion {
                rank: l,
                at: l,
                width: 1,
                by: 1,
                pinned: None,
                feed: None,
                route: None,
                tail: None,
                rotate: None,
                stage: false,
                excise: None,
            },
            edits: vec![],
            start: l,
            end: h,
        }
    }
    #[test]
    fn disjoint_capacity_reservations_optimize_savings_before_count() {
        let all = vec![
            offer(1, 9, -3),
            offer(1, 5, -2),
            offer(5, 9, -2),
            offer(9, 11, 0),
            offer(11, 14, 1),
        ];
        let best = select(all, true);
        assert_eq!(best.len(), 3);
        assert_eq!(best.iter().map(|x| x.key.0).sum::<i32>(), -4);
        let forced = select(vec![offer(2, 7, 3), offer(1, 3, 2)], true);
        assert_eq!(forced.len(), 1);
        assert_eq!(forced[0].key.0, 2);
    }
}
