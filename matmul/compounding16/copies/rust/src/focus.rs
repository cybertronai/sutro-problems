//! Rank possible repair intervals by changes in where the read fees occur.

use crate::repair::Interval;
use sutro16::{Code, Program};
use sutro_copy_search::Mt;

/// Ordered arithmetic expressions are invariant under all copy-side changes.
/// Return original SSA IDs for the products and additions of the edited trace.
pub fn mapping(p: &Program, q: &Program) -> Vec<usize> {
    let mut pending = q
        .outputs
        .iter()
        .copied()
        .zip(p.outputs.iter().copied())
        .collect::<Vec<_>>();
    let mut matches = vec![0; q.tiers.len()];
    while let Some((id, old)) = pending.pop() {
        let changed = q.ops[id - 512];
        let source = p.ops[old - 512];
        assert_eq!(changed.code, source.code);
        matches[id] = old;
        if changed.code == Code::Add {
            pending.push((changed.a, source.a));
            pending.push((changed.b, source.b));
        }
    }
    matches
}

/// Charge each copy to exactly one consuming product. If an alias is copied
/// again before its first read, its first descendant inherits the fee.
fn attributed(p: &Program) -> Vec<usize> {
    let mut fees = vec![0; p.tiers.len()];
    let mut pending = vec![0; p.tiers.len()];
    for (i, op) in p.ops.iter().enumerate() {
        let left = p.tiers[op.a] + std::mem::take(&mut pending[op.a]);
        if op.code == Code::Copy {
            pending[512 + i] = left;
        } else {
            fees[512 + i] = left + p.tiers[op.b] + std::mem::take(&mut pending[op.b]);
        }
    }
    for &id in &p.outputs {
        fees[id] += p.tiers[id]
    }
    debug_assert_eq!(fees.iter().sum::<usize>(), p.score());
    fees
}

/// Weighted availability of tiers one through four at each operation.
fn slack(p: &Program) -> Vec<usize> {
    let mut delta = vec![[0i32; 5]; p.ops.len() + 3];
    for (id, (a, b, reads)) in p.lives().into_iter().enumerate() {
        let z = p.tiers[id];
        if z > 4 || reads == 0 {
            continue;
        }
        delta[a][z] -= 1;
        delta[b][z] += 1;
    }
    let mut free = [0, 1, 3, 5, 7];
    let mut slots = vec![0; p.tiers.len()];
    for (i, d) in delta.iter().take(p.ops.len()).enumerate() {
        for z in 1..=4 {
            free[z] += d[z];
            if free[z] > 0 {
                slots[i + 512] += 5 - z
            }
        }
    }
    slots
}

pub struct Focus {
    pub(crate) prefix: Vec<usize>,
}

impl Focus {
    pub fn new(p: &Program, q: &Program, mode: &str) -> Self {
        let fees = attributed(p);
        let now = attributed(q);
        let room = slack(q);
        let old_room = slack(p);
        let mut prefix = vec![0; q.tiers.len() + 1];
        for (i, old) in mapping(p, q).into_iter().enumerate() {
            let val = if old == 0 {
                0
            } else {
                let rise = now[i].saturating_sub(fees[old]);
                let change = now[i].abs_diff(fees[old]);
                let released = room[i].saturating_sub(old_room[old]);
                match mode {
                    "rise" => rise,
                    "change" => change,
                    "room" => released * (1 + now[i]),
                    "pressure" => rise * (1 + room[i]) + released,
                    "fees" => now[i].saturating_sub(2),
                    _ => unreachable!(),
                }
            };
            prefix[i + 1] = prefix[i] + val;
        }
        Self { prefix }
    }
    pub fn value(&self, (a, b): Interval) -> usize {
        self.prefix[b] - self.prefix[a]
    }

    /// Sample many starts, retain a spread of high-scoring ones, then fill
    /// any remaining places with the best candidates at closer offsets.
    pub fn choose(&self, intervals: &mut Vec<Interval>, keep: usize, rng: &mut Mt) {
        let Some(&(a, b)) = intervals.first() else {
            return;
        };
        let radius = ((b - a) / 3).max(1);
        let mut scored: Vec<_> = intervals
            .iter()
            .map(|&iv| {
                let x = (1 + self.value(iv)) as f64 * (0.5 + rng.chance());
                (x, iv)
            })
            .collect();
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        intervals.clear();
        let mut blocked = vec![false; self.prefix.len()];
        let mut rest = Vec::new();
        for (_, iv) in scored {
            if blocked[iv.0] {
                rest.push(iv);
                continue;
            }
            intervals.push(iv);
            if intervals.len() == keep {
                return;
            }
            blocked[iv.0.saturating_sub(radius)..iv.0 + radius].fill(true);
        }
        intervals.extend(rest.into_iter().take(keep - intervals.len()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fee_identity() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        assert_eq!(attributed(&p).iter().sum::<usize>(), p.score());
        for mode in ["rise", "change", "room", "pressure"] {
            let focus = Focus::new(&p, &p, mode);
            assert_eq!(focus.value((512, p.tiers.len())), 0);
        }
    }
}
