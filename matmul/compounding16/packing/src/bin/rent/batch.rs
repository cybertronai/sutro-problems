//! Reuse an LP basis, generated columns and cuts while varying rewards
//! for specific product choices. This proposes nonnegative price tables.
//! Exact validation by `cover` and the independent checker is separate
//! and ignores the rewards and solver objectives entirely.
use super::{blocks, Columns, Mode, Model};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn order(n: usize, listed: &[usize]) -> Result<Vec<usize>, String> {
    if !(1..=16).contains(&n) {
        return Err("select 1 to 16 product owners for --branch-table".into());
    }
    if listed.is_empty() {
        return Ok((0..1usize << n).map(|i| i ^ (i >> 1)).collect());
    }
    if listed.iter().any(|&v| v >= (1 << n))
        || listed.iter().collect::<BTreeSet<_>>().len() != listed.len()
    {
        return Err("invalid or duplicate mask in --masks".into());
    }
    Ok(listed.to_owned())
}
pub(super) fn signs(owners: &[i64], mask: usize) -> Vec<i64> {
    owners
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if mask & (1 << i) == 0 {
                -v.abs()
            } else {
                v.abs()
            }
        })
        .collect()
}
pub(super) fn prepare(mode: &mut Mode) -> Result<(), String> {
    if mode.table {
        if mode.branch.iter().any(|&v| v <= 0)
            || !mode.all
            || mode.submit
            || mode.max_loss != -1
            || !mode.motion.carry
            || mode.bundle
            || !mode.trees
        {
            return Err("--branch-table needs positive owners, --all-cuts --trees --carry and no submissions, bundle or loss budget".into());
        }
        mode.masks = order(mode.branch.len(), &mode.masks)?;
        mode.branch = signs(&mode.branch, mode.masks[0]);
    } else if !mode.masks.is_empty() {
        return Err("--masks requires --branch-table".into());
    }
    Ok(())
}
impl Columns {
    /// A time incentive enters only the true product-and-addition
    /// blocks. The corresponding two input charges remain unchanged.
    pub(super) fn rewards(
        &mut self,
        model: &mut Model,
        mode: &Mode,
        times: &[usize],
        mask: usize,
    ) -> Result<f64, String> {
        let fields = signs(&mode.branch, mask);
        let fresh = times
            .iter()
            .copied()
            .zip(fields.iter().map(|v| v.signum() * mode.charge))
            .collect::<BTreeMap<_, _>>();
        if times.len() != mode.branch.len() || fresh.len() != times.len() {
            return Err("branch times disagree".into());
        }
        let old = std::mem::replace(&mut self.blocks.incentives, fresh);
        for (&col, &(kind, j)) in self.ids.iter().zip(&self.items) {
            if kind != blocks::BLOCK {
                continue;
            }
            let prior: i64 = self.blocks.plans[j]
                .intervals
                .iter()
                .map(|(e, _)| old.get(&e.from).copied().unwrap_or_default())
                .sum();
            let next = self.blocks.incentive(j);
            if prior != next {
                let base = self
                    .blocks
                    .neutral
                    .get(&j)
                    .ok_or("lost a product objective")?;
                model.change_column_cost(col, *base + next as f64);
            }
        }
        Ok(self
            .blocks
            .incentives
            .values()
            .map(|&v| v.max(0))
            .sum::<i64>() as f64)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_bit_changes() {
        for n in 1..=12 {
            let path = order(n, &[]).unwrap();
            assert_eq!(path.iter().collect::<BTreeSet<_>>().len(), 1 << n);
            assert!(path.windows(2).all(|p| (p[0] ^ p[1]).count_ones() == 1));
        }
        assert!(order(0, &[]).is_err());
        assert!(order(2, &[0, 4]).is_err());
        assert!(order(3, &[1, 2, 1]).is_err());
        assert_eq!(order(3, &[7, 0, 2]).unwrap(), [7, 0, 2]);
        assert_eq!(signs(&[-151, 145, 154, -6707], 5), [151, -145, 154, -6707]);
    }
}
