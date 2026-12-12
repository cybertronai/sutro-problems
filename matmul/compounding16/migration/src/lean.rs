//! Exact lexicographic packing of overlapping resynthesized windows.
//! Products and additions are preserved globally, so operation-count
//! changes are copy-count changes. Ties still admit neutral rewrites.
use sutro_fragment::Patch;

#[derive(Clone, Copy)]
struct Window {
    lo: usize,
    hi: usize,
    gain: i32,
    saved: i32,
    id: usize,
}
fn select(mut items: Vec<Window>) -> Vec<usize> {
    items.sort_by_key(|e| e.hi);
    let mut best = vec![(0, 0, 0); items.len() + 1];
    let mut via = vec![None; items.len()];
    for (i, p) in items.iter().enumerate() {
        let j = items[..i].partition_point(|e| e.hi <= p.lo);
        let before = best[j];
        let take = (before.0 + p.gain, before.1 + p.saved, before.2 + 1);
        if take > best[i] {
            best[i + 1] = take;
            via[i] = Some(j);
        } else {
            best[i + 1] = best[i];
        }
    }
    let mut out = Vec::new();
    let mut k = items.len();
    while k > 0 {
        k -= 1;
        if let Some(j) = via[k] {
            out.push(items[k].id);
            k = j;
        }
    }
    out
}
pub(super) fn choose(hits: &[Patch]) -> Vec<&Patch> {
    let candidates = hits
        .iter()
        .enumerate()
        .map(|(id, p)| Window {
            lo: p.lo,
            hi: p.hi,
            gain: p.gain,
            saved: (p.hi - p.lo) as i32 - p.operations() as i32,
            id,
        })
        .collect();
    select(candidates).into_iter().map(|id| &hits[id]).collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    use sutro_copy_search::Mt;
    #[test]
    fn exact_against_subsets() {
        let mut rng = Mt::native(352219);
        for _ in 0..96 {
            let items = (0..10)
                .map(|id| {
                    let lo = rng.below(16);
                    Window {
                        lo,
                        hi: lo + 1 + rng.below(7),
                        gain: rng.below(4) as i32,
                        saved: rng.below(9) as i32 - 4,
                        id,
                    }
                })
                .collect::<Vec<_>>();
            let value = |ids: &[usize]| {
                let mut out = (0, 0, 0);
                let mut free = 0u32;
                for &id in ids {
                    let a = items[id];
                    let range = (1u32 << a.hi) - (1u32 << a.lo);
                    if free & range != 0 {
                        return None;
                    }
                    free |= range;
                    out.0 += a.gain;
                    out.1 += a.saved;
                    out.2 += 1;
                }
                Some(out)
            };
            let best = (0..1024)
                .filter_map(|mask| {
                    value(&(0..10).filter(|i| mask & (1 << i) != 0).collect::<Vec<_>>())
                })
                .max();
            assert_eq!(best, value(&select(items.clone())));
        }
    }
}
