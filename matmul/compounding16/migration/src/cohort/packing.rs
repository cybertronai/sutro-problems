//! Weighted interval scheduling with a limit on accepted edits.
//! Keep all frame solutions until the old and extended lifetimes are
//! compared. A cheaper local tie can be much more expensive in context.
use super::Edit;

type Key = (i32, i32, u64);
fn select(items: &[([usize; 2], Key)], limit: usize) -> Vec<bool> {
    let n = items.len();
    let before = items
        .iter()
        .map(|(range, _)| items.partition_point(|(other, _)| other[1] < range[0]))
        .collect::<Vec<_>>();
    let mut prev = vec![(0, 0, 0); n + 1];
    let mut row = prev.clone();
    let mut choices = Vec::new();
    for _ in 0..limit.min(n) {
        let mut use_it = vec![false; n];
        for (i, &(_, value)) in items.iter().enumerate() {
            let base = prev[before[i]];
            let proposal = (base.0 + value.0, base.1 + value.1, base.2 + value.2);
            use_it[i] = proposal > row[i];
            row[i + 1] = row[i].max(proposal);
        }
        choices.push(use_it);
        if prev == row {
            break;
        }
        std::mem::swap(&mut row, &mut prev);
    }
    let mut keep = vec![false; n];
    let mut at = n;
    for chosen in choices.iter().rev() {
        while at > 0 && !chosen[at - 1] {
            at -= 1;
        }
        if at == 0 {
            break;
        }
        keep[at - 1] = true;
        at = before[at - 1];
    }
    keep
}

pub(super) fn pack(mut edits: Vec<Edit>, limit: usize, bias: i32) -> Vec<Edit> {
    edits.sort_unstable_by_key(|e| (e.bounds[1], e.bounds[0], e.cost, e.tie));
    let items = edits
        .iter()
        .map(|e| {
            let priority = match bias {
                -1 | 1 => bias * (e.ops.len() as i32 - e.removed.len() as i32),
                2 => e.path as i32,
                3 => e.slide as i32,
                4 => e.vacancy,
                5 => -e.vacancy,
                6 => e.vacancy.abs(),
                7 => i32::from(e.paired),
                8 => e.deferred as i32,
                9 => e.chains as i32,
                10 => i32::from(e.fork),
                11 => i32::from(e.crossed),
                12 => i32::from(e.relay),
                _ => 0,
            };
            let priority = if e.pivot[3] > 0 {
                e.pivot[3] * 256 + priority.clamp(-127, 127)
            } else {
                priority
            };
            (e.bounds, (-e.cost, priority, 1 + (u32::MAX - e.tie) as u64))
        })
        .collect::<Vec<_>>();
    let keep = select(&items, limit);
    edits
        .into_iter()
        .zip(keep)
        .filter_map(|(e, chosen)| chosen.then_some(e))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro_copy_search::Mt;
    #[test]
    fn exact_against_subsets() {
        let mut rng = Mt::native(4481);
        for case in 0..70 {
            let mut items = (0..9)
                .map(|_| {
                    let a = rng.seed32() as usize % 17;
                    let b = a + rng.seed32() as usize % 8;
                    (
                        [a, b],
                        (
                            rng.seed32() as i32 & 3,
                            (rng.seed32() % 7) as i32 - 3,
                            rng.seed32() as u64,
                        ),
                    )
                })
                .collect::<Vec<_>>();
            items.sort_unstable_by_key(|x| x.0[1]);
            let k = case % 10;
            let score = |chosen: &[bool]| {
                let mut value = (0, 0, 0);
                let mut end = None;
                let mut remaining = k;
                for (i, &(range, gain)) in items.iter().enumerate() {
                    if !chosen[i] {
                        continue;
                    }
                    if remaining == 0 || end.is_some_and(|b| b >= range[0]) {
                        return None;
                    }
                    value.0 += gain.0;
                    value.1 += gain.1;
                    value.2 += gain.2;
                    end = Some(range[1]);
                    remaining -= 1;
                }
                Some(value)
            };
            let exact = (0..512)
                .filter_map(|mask| score(&std::array::from_fn::<_, 9, _>(|i| mask & (1 << i) != 0)))
                .max();
            assert_eq!(score(&select(&items, k)), exact);
        }
    }
}
