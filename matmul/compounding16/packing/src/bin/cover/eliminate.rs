//! Exact bucket elimination. All bit vectors use the first listed
//! variable as the lowest bit. Eliminate a variable by minimizing over
//! it after adding all tables that contain it. No dual links survive.
use std::collections::BTreeSet;
pub const INF: i64 = i64::MAX / 4;
#[derive(Clone, Debug)]
pub struct Factor {
    pub ids: Vec<usize>,
    pub costs: Vec<i64>,
}
impl Factor {
    pub fn new(ids: Vec<usize>, costs: Vec<i64>) -> Self {
        assert_eq!(costs.len(), 1usize << ids.len());
        Self { ids, costs }
    }
    fn index(&self, order: &[usize]) -> Vec<usize> {
        self.ids
            .iter()
            .map(|k| 1 << order.iter().position(|v| v == k).unwrap())
            .collect()
    }
}
fn total(items: &[Factor], order: &[usize]) -> Vec<i64> {
    let mut result = vec![0i64; 1 << order.len()];
    for factor in items {
        let mask = factor.index(order);
        for (u, r) in result.iter_mut().enumerate() {
            if *r == INF {
                continue;
            }
            let i = mask
                .iter()
                .enumerate()
                .fold(0, |i, (j, m)| i | (usize::from(u & m != 0) << j));
            *r = if factor.costs[i] == INF {
                INF
            } else {
                *r + factor.costs[i]
            };
        }
    }
    result
}
pub fn solve(
    mut factors: Vec<Factor>,
    n: usize,
    keep: &[usize],
) -> Result<(Vec<i64>, usize), String> {
    let mut remaining = (0..n)
        .filter(|i| !keep.contains(i))
        .collect::<BTreeSet<_>>();
    if keep.iter().any(|&v| v >= n) || keep.len() + remaining.len() != n || keep.len() > 16 {
        return Err("invalid or duplicate retained bit".into());
    }
    let mut width = keep.len();
    while !remaining.is_empty() {
        let mut neighbors = vec![BTreeSet::<usize>::new(); n];
        for f in &factors {
            for &i in &f.ids {
                neighbors[i].extend(&f.ids);
            }
        }
        let bit = *remaining
            .iter()
            .min_by_key(|&&v| neighbors[v].len())
            .unwrap();
        remaining.remove(&bit);
        let mut order = vec![bit];
        order.extend(neighbors[bit].iter().copied().filter(|&v| v != bit));
        width = width.max(order.len());
        if width > 21 {
            return Err("elimination table too large".into());
        }
        let (used, rest): (Vec<_>, Vec<_>) =
            factors.into_iter().partition(|f| f.ids.contains(&bit));
        let costs = total(&used, &order)
            .chunks_exact(2)
            .map(|p| p[0].min(p[1]))
            .collect();
        factors = rest;
        factors.push(Factor::new(order[1..].to_vec(), costs))
    }
    Ok((total(&factors, keep), width))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_minima() {
        let mut seed = 53289u64;
        let mut sample = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 28) as usize % n
        };
        for _ in 0..800 {
            let n = 1 + sample(9);
            let mut fields = Vec::new();
            for i in 0..n {
                fields.push(Factor::new(vec![i], vec![0, sample(21) as i64 - 10]));
                if i == 0 {
                    continue;
                }
                let j = sample(i);
                let last = if sample(4) == 0 {
                    INF
                } else {
                    sample(18) as i64
                };
                fields.push(Factor::new(vec![i, j], vec![1, 7, 3, last]));
                if i >= 2 && sample(2) == 0 {
                    fields.push(Factor::new(
                        vec![i - 1, i - 2, i],
                        (0..8).map(|_| sample(20) as i64 - 10).collect(),
                    ));
                }
            }
            let mut keep = (0..n).filter(|_| sample(3) == 0).collect::<Vec<_>>();
            keep.reverse();
            let (got, _) = solve(fields.clone(), n, &keep).unwrap();
            let mut want = vec![INF; 1 << keep.len()];
            for mask in 0..1usize << n {
                let bits =
                    |keys: &[usize]| keys.iter().rev().fold(0, |x, &j| 2 * x + ((mask >> j) & 1));
                let mut score = 0;
                for f in &fields {
                    let cost = f.costs[bits(&f.ids)];
                    if cost == INF {
                        score = INF;
                        break;
                    }
                    score += cost
                }
                let index = bits(&keep);
                want[index] = want[index].min(score);
            }
            assert_eq!(got, want);
        }
    }
}
