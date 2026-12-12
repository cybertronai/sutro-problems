//! Lower bounds on the remaining charge. Two temporaries must coexist
//! when each must already exist before some reader of the other. At
//! most one of them can then use tier 1. A weighted vertex cover of
//! these conflicts prices the minimum number of reads that must move
//! to tier 2 or above.
use super::{Node, N};
use std::collections::HashMap;

fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let j = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(j)
    })
}

pub(super) struct Pressure {
    mutable: u64,
    forced: u64,
    fixed_exit: u64,
    prior: Vec<u64>,
    graph: Vec<u64>,
    weights: Vec<i32>,
    memo: HashMap<u64, i32>,
}

impl Pressure {
    pub fn new(
        nodes: &[Node],
        lives: &[(usize, usize, usize)],
        reads: &[u64],
        tiers: &[usize],
        start: usize,
        end: usize,
        lag: usize,
    ) -> Self {
        let n = nodes.len();
        let mut mutable = 0;
        let mut before = vec![0u64; n];
        let mut fixed_exit = 0;
        for (i, node) in nodes.iter().enumerate() {
            // Task i cannot issue while anyone more than lag places
            // earlier is unfinished. These precedence edges are as
            // binding in this search as the data dependencies.
            let deps = node.dependency | ((1 << i.saturating_sub(lag)) - 1);
            before[i] = bits(deps).fold(deps, |m, v| m | before[v]);
            if node.fixed == 0 {
                mutable |= 1 << i;
            }
            if node.fixed == 1 {
                fixed_exit |= 1 << i;
            }
        }
        let ancestors = |uses: u64| bits(uses).fold(0u64, |m, v| m | before[v]);
        let prior = nodes.iter().map(|q| ancestors(q.users)).collect::<Vec<_>>();
        let mut forced = 0u64;
        for v in 0..start + N {
            if tiers[v] != 1 || lives[v].1 <= start {
                continue;
            }
            if lives[v].1 > end {
                forced = mutable;
            } else {
                forced |= ancestors(reads[v]);
            }
        }
        let mut graph = vec![0u64; n];
        for i in bits(mutable) {
            if prior[i] & fixed_exit != 0 {
                forced |= 1 << i;
            }
            for j in bits(prior[i] & mutable & !(1 << i)) {
                if prior[j] & (1 << i) != 0 {
                    graph[i] |= 1 << j;
                }
            }
        }
        Self {
            mutable,
            forced,
            fixed_exit,
            prior,
            graph,
            weights: nodes.iter().map(|v| v.weight).collect(),
            memo: HashMap::new(),
        }
    }

    fn cost(&self, mask: u64) -> i32 {
        bits(mask).map(|v| self.weights[v]).sum()
    }

    fn cover(&mut self, mask: u64) -> i32 {
        if mask == 0 {
            return 0;
        }
        if let Some(&v) = self.memo.get(&mask) {
            return v;
        }
        let mut answer = 0;
        for i in bits(mask) {
            let next = self.graph[i] & mask;
            if next == 0 {
                continue;
            }
            let rest = mask & !(1 << i);
            let take = self.weights[i] + self.cover(rest);
            let leave = self.cost(next) + self.cover(rest & !next);
            answer = take.min(leave);
            break;
        }
        self.memo.insert(mask, answer);
        answer
    }

    pub fn lower(&mut self, left: u64, one: u64) -> i32 {
        let remaining = self.mutable & left;
        if self.fixed_exit & !left != 0 {
            return self.cost(remaining);
        }
        let denied = if one == 0 {
            self.forced
        } else {
            // This temporary already occupies the unique cheap slot.
            // Every pending predecessor of a read of it must now pay.
            self.forced | self.prior[one.trailing_zeros() as usize]
        };
        self.cost(remaining & denied) + self.cover(remaining & !denied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weighted_cover_matches_all_subsets() {
        let n = 7usize;
        for seed in 0..8 {
            let mut graph = vec![0; n];
            for v in 0..n {
                for w in 0..v {
                    if crate::strip::mix((seed * 53 + 7 * v + w) as u64) % 5 < 3 {
                        graph[v] |= 1 << w;
                        graph[w] |= 1 << v;
                    }
                }
            }
            let mut p = Pressure {
                mutable: (1 << n) - 1,
                forced: 0,
                fixed_exit: 0,
                prior: vec![0; n],
                graph,
                weights: (0..n).map(|v| 1 + ((v + seed) % 3) as i32).collect(),
                memo: HashMap::new(),
            };
            for mask in 0..=p.mutable {
                let brute = (0..=mask)
                    .filter(|&paid| {
                        let free = mask & !paid;
                        paid & !mask == 0 && bits(free).all(|v| p.graph[v] & free == 0)
                    })
                    .map(|paid| p.cost(paid))
                    .min()
                    .unwrap();
                assert_eq!(p.cover(mask), brute);
            }
        }
    }
}
