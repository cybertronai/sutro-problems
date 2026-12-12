//! Preserve an accounting identity across a reordering. Charge each
//! operation to the immediately preceding product (the first product
//! also takes any opening copies). Charge the terminal reads to the last.
//! The identifiers are mathematical (output, k), independent of the order.
use std::collections::BTreeSet;
use sutro16::attribution::{analyze, UNIT};
use sutro16::{Code, Program};
use sutro_copy_search::Mt;
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Bill {
    pub(crate) cost: i32,
    pub(crate) tick: usize,
    pub(crate) signature: u64,
}

pub(crate) fn bills(p: &Program) -> Result<Vec<Bill>, String> {
    let tags = p.tags()?;
    let mut bills = vec![Bill::default(); 4096];
    let (mut current, mut bill) = (None, Bill::default());
    for (i, op) in p.ops.iter().enumerate() {
        if op.code == Code::Mul {
            if let Some(k) = current {
                bills[k] = bill;
                bill = Bill::default()
            }
            let tag = tags[512 + i];
            let j = ((tag >> 16) * 16 + tag.trailing_zeros()) as usize;
            if j >= 4096 || bills[j].tick != 0 {
                return Err("non-classical product set".into());
            }
            current = Some(j);
            bill.tick = i + 512;
        }
        let a = p.tiers[op.a];
        let b = if op.code == Code::Copy {
            0
        } else {
            p.tiers[op.b]
        };
        bill.cost += (a + b) as i32;
        let part = tags[512 + i] as u64 | (((a * 32 + b) * 32 + p.tiers[512 + i]) as u64) << 32;
        bill.signature = bill
            .signature
            .wrapping_mul(11400714819323198485)
            .wrapping_add(part);
    }
    bill.cost += p.outputs.iter().map(|&v| p.tiers[v] as i32).sum::<i32>();
    bills[current.ok_or("no products")?] = bill;
    if bills.iter().any(|r| r.tick < 512)
        || bills.iter().map(|r| r.cost as usize).sum::<usize>() != p.score()
    {
        return Err("billing mismatch".into());
    }
    Ok(bills)
}
pub fn intervals(
    old: &Program,
    new: &Program,
    mode: &str,
    count: usize,
    width: usize,
    seed: u64,
) -> Result<Vec<(usize, usize)>, String> {
    let a = bills(old)?;
    let b = bills(new)?;
    let mut weighted = vec![0; 4096];
    if matches!(mode, "shared" | "capture" | "burden" | "hotdots") {
        let current = analyze(new)?;
        let reference = analyze(old)?;
        let total = |x: &[u64]| x.iter().sum::<u64>() as i64;
        for g in 0..256 {
            let range = g * 16..(g + 1) * 16;
            let dot = current.terms[range.clone()]
                .iter()
                .map(|x| total(x))
                .sum::<i64>();
            for i in range {
                let part = &current.terms[i];
                let delta = match mode {
                    "shared" => total(part) - total(&reference.terms[i]),
                    "capture" => total(&part[0..2]) - total(&reference.terms[i][0..2]),
                    "hotdots" => (dot - 240 * UNIT as i64) / 16,
                    _ => total(part) - 15 * UNIT as i64,
                };
                weighted[i] = (delta.max(0) * 100 / UNIT as i64) as i32;
            }
        }
    }
    let mut rng = Mt::native(seed as u32);
    let mut order = (0..4096).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&i| b[i].tick);
    let mut acc = vec![0];
    for &i in &order {
        acc.push(*acc.last().unwrap() + b[i].cost - a[i].cost)
    }
    let mut scores = Vec::with_capacity(order.len());
    let mut options = BTreeSet::new();
    let n = new.tiers.len();
    let count = count.min(n - 511 - width);
    for (idx, &i) in order.iter().enumerate() {
        let changed = a[i].signature != b[i].signature;
        let delta = b[i].cost - a[i].cost;
        let nearby = acc[(idx + 4).min(order.len())] - acc[idx.saturating_sub(3)];
        let priority = match mode {
            "cost" => 4 * delta.max(0) + nearby.max(0) + i32::from(changed),
            "changed" => i32::from(changed) * 3,
            "uniform" => 0,
            "decrease" => 4 * (-delta).max(0) + (-nearby).max(0) + i32::from(changed),
            "shared" | "capture" | "burden" | "hotdots" => weighted[i] + i32::from(changed),
            _ => return Err(format!("unknown sampling mode {mode}")),
        };
        scores.push((priority * (1 + rng.below(3) as i32), rng.next(), b[i].tick));
    }
    scores.sort_unstable_by(|a, b| b.cmp(a));
    for _ in 0..4 {
        for &(_, _, t) in &scores {
            let lo = (t - rng.below(width)).clamp(512, n - width);
            options.insert((lo, lo + width));
            if options.len() == count {
                return Ok(options.into_iter().collect());
            }
        }
    }
    Ok(options.into_iter().collect())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn costs_and_bounds() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let q = Program::parse(include_str!("../../results/leader.ir")).unwrap();
        for policy in [
            "cost", "changed", "uniform", "decrease", "shared", "capture", "burden", "hotdots",
        ] {
            let points = intervals(&p, &q, policy, 150, 22, 7112).unwrap();
            assert_eq!(points.len(), 150);
            assert!(points
                .iter()
                .all(|&(i, j)| i >= 512 && j <= q.tiers.len() && j - i == 22));
        }
    }
}
