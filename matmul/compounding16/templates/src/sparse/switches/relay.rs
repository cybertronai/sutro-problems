//! An endpoint can wait at one tier and transfer once before the newly
//! attached read. The two legs are separate interval-coloring variables.
use super::*;
use color::Split;
use std::cmp::Reverse;
pub(super) fn options(
    t: &Trace<'_>,
    ix: &Index,
    p: &Params,
    cut: usize,
    items: &[Endpoint],
    r: &mut Rng,
) -> Vec<Split> {
    if p.relay == 0 {
        return vec![];
    }
    let mut list = vec![];
    for (index, e) in items.iter().enumerate() {
        let raw = t.tags[e.v] >> 31 != 0;
        if p.relay_kind & (1 << usize::from(raw)) == 0 {
            continue;
        }
        let (a, b, _) = t.live[e.v];
        let (c, d, _) = t.live[e.other];
        let uses = &ix.reads[e.v];
        let right = &ix.reads[e.other];
        let left = uses.partition_point(|&i| i < cut);
        let first = if left == 0 { a } else { uses[left - 1] + 1 };
        let Some(&last) = right.get(right.partition_point(|&i| i < cut)) else {
            continue;
        };
        if first >= last || e.weight <= left as i32 {
            continue;
        }
        let z = t.p.tiers[e.v];
        let alt = t.p.tiers[e.other];
        let mut times = vec![cut, first, last, r.draw(last - first + 1) + first];
        for pivot in [first.min(last), b.min(last), c.min(last), cut, last] {
            for j in pivot.saturating_sub(3).max(first)..=(pivot + 3).min(last) {
                times.push(j)
            }
        }
        times.sort_unstable();
        times.dedup();
        let mut choices = vec![];
        for at in times {
            if at < first || at > last {
                continue;
            }
            let start = if at == a {
                0
            } else {
                (1..=4)
                    .filter(|&q| q < z)
                    .find(|&q| t.room[at][q] > 0 && t.room[a][q] > 0)
                    .unwrap_or(z)
            };
            let end = (1..=4)
                .filter(|&q| q < alt)
                .find(|&q| t.room[at][q] > 0 && t.room[last][q] > 0)
                .unwrap_or(alt);
            let delta = (z as i32 - start.max(1) as i32) * left as i32
                + (alt as i32 - end as i32) * (e.weight - left as i32)
                - start.max(1) as i32;
            let turnover = at > 0 && (1..=8).any(|q| t.room[at][q] > t.room[at - 1][q]);
            let score = r.draw(52) as i32
                + delta.clamp(-6, 8) * 4
                + 12 * i32::from(turnover)
                + 8 * i32::from(b != d);
            choices.push((Reverse(score), index, at, left as i32));
        }
        choices.sort_unstable();
        list.extend(choices.into_iter().take(3));
    }
    list.sort_unstable();
    list.into_iter()
        .take(p.relay)
        .map(|(_, index, at, prefix)| Split { index, at, prefix })
        .collect()
}
