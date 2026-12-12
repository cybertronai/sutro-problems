//! Heuristic priority for overlapping repair starts. This is only a way
//! to spend the search budget. Every change still needs an exact replay.
use crate::{native::Interval, rng::Rng};
use sutro16::{Code, Program};

/// Count arithmetic, additions reading two non-minimal tiers and possible
/// savings from staging repeated inputs. The latter ignores contention for
/// the single tier-one slot and is deliberately optimistic.
pub fn priority(p: &Program, (lo, hi): Interval) -> usize {
    let mut reads = Vec::<(usize, usize)>::with_capacity(hi - lo);
    let mut weight = 0;
    for op in &p.ops[lo - 512..hi - 512] {
        match op.code {
            Code::Copy => continue,
            Code::Mul => {
                for v in [op.a, op.b] {
                    if let Some((_, n)) = reads.iter_mut().find(|(u, _)| *u == v) {
                        *n += 1;
                    } else {
                        reads.push((v, 1));
                    }
                }
            }
            Code::Add => {
                weight += 2 * usize::from(p.tiers[op.a].min(p.tiers[op.b]) > 1);
            }
        }
        weight += 1;
    }
    for (v, n) in reads {
        let tier = p.tiers[v];
        weight += ((tier - 1) * n).saturating_sub(tier);
    }
    weight
}

/// Jitter the ranking, then spread the first choices across the trace.
/// Fill the balance in rank order if the sample was highly clustered.
/// The caller supplies distinct valid starts of one common width. A zero
/// count retains the complete pool in its original order.
pub fn pick(p: &Program, windows: Vec<Interval>, count: usize, rng: &mut Rng) -> Vec<Interval> {
    if windows.len() <= count || count == 0 {
        return windows;
    }
    let width = windows[0].1 - windows[0].0;
    let mut ranked = windows
        .into_iter()
        .map(|w| (priority(p, w) + rng.below(width + 1), rng.tie(), w))
        .collect::<Vec<_>>();
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    let mut selected = Vec::with_capacity(count);
    let mut deferred = Vec::new();
    let mut covered = vec![false; p.tiers.len()];
    let radius = width / 6;
    for (_, _, w) in ranked {
        let lo = w.0;
        if covered[lo] {
            deferred.push(w);
            continue;
        }
        selected.push(w);
        covered[lo.saturating_sub(radius)..=lo + radius].fill(true);
        if selected.len() == count {
            break;
        }
    }
    selected.extend(deferred.into_iter().take(count - selected.len()));
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Op;

    #[test]
    fn charge_repeated_sources_and_expensive_sums() {
        let mut p = Program {
            tiers: vec![1; 517],
            outputs: Vec::new(),
            ops: vec![
                Op {
                    code: Code::Mul,
                    a: 12,
                    b: 256,
                },
                Op {
                    code: Code::Mul,
                    a: 12,
                    b: 257,
                },
                Op {
                    code: Code::Copy,
                    a: 13,
                    b: 13,
                },
                Op {
                    code: Code::Mul,
                    a: 12,
                    b: 258,
                },
                Op {
                    code: Code::Add,
                    a: 512,
                    b: 513,
                },
            ],
        };
        p.tiers[12] = 4;
        p.tiers[512] = 2;
        p.tiers[513] = 3;
        // Four arithmetic instructions, 12 - (4 + 3) potential saving
        // from the tier-four operand, and a high-price addition.
        assert_eq!(priority(&p, (512, 517)), 4 + 5 + 2);
        assert_eq!(priority(&p, (513, 516)), 2 + 2);
        assert_eq!(priority(&p, (514, 515)), 0);
    }

    #[test]
    fn picks_requested_count_even_with_clustered_starts() {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let windows = (555..620).map(|i| (i, i + 25)).collect::<Vec<_>>();
        for count in [1, 5, 25, 77] {
            let a = pick(&p, windows.clone(), count, &mut Rng::new(4));
            let b = pick(&p, windows.clone(), count, &mut Rng::new(4));
            assert_eq!(a, b);
            assert!(a.iter().all(|w| windows.contains(w)));
            assert_eq!(
                a.iter().collect::<std::collections::BTreeSet<_>>().len(),
                count.min(windows.len())
            );
        }
    }
}
