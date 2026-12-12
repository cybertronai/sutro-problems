//! Enumerate local assignments under both nominal and dual-adjusted budgets.
//! A pooled placement with a different nominal tier can make the complete
//! disjoint-pair assignment cheaper by releasing an expensive cut.
use super::{Interval, Pool, Z};
use crate::pricing::Prices;

pub(crate) struct Bounds {
    pub region: (usize, usize, usize),
    pub nominal: i32,
    pub priced: i32,
    pub nodes: usize,
    pub limit: usize,
}

struct Job {
    item: Interval,
    // Both costs are relative to the minimum over this job. Independent
    // minima give a safe bound even when attained by different tiers.
    choices: Vec<(usize, i32, i32)>,
}
struct Walker<'a> {
    rules: Bounds,
    pool: &'a mut Pool,
    jobs: Vec<Job>,
    hits: Vec<Vec<usize>>,
}
impl Walker<'_> {
    fn visit(&mut self, at: usize, nominal: i32, priced: i32) {
        if at == self.jobs.len() {
            self.hits
                .push(self.pool.tiers[..self.rules.region.2].to_vec());
            return;
        }
        if self.pool.nodes >= self.rules.nodes {
            return;
        }
        self.pool.nodes += 1;
        let v = self.jobs[at].item;
        for i in 0..self.jobs[at].choices.len() {
            if self.hits.len() >= self.rules.limit {
                break;
            }
            let (z, base, total) = self.jobs[at].choices[i];
            if total > priced {
                break;
            }
            if base > nominal || v.bits & !self.pool.open[z] != 0 {
                continue;
            }
            let prior = self.pool.open[z];
            self.pool.tiers[v.pos] = z;
            for j in v.pos..v.end {
                self.pool.room[z][j] -= 1;
                if self.pool.room[z][j] == 0 {
                    self.pool.open[z] &= !(1u64 << j);
                }
            }
            self.visit(at + 1, nominal - base, priced - total);
            self.pool.open[z] = prior;
            for j in v.pos..v.end {
                self.pool.room[z][j] += 1;
            }
        }
    }
}
impl Pool {
    /// Start with a fresh difference array, with each selected pair
    /// already collapsed into its cheaper tier. The second member has
    /// no free slots. The dual charge on the first includes its partner.
    pub(crate) fn variations(
        &mut self,
        rules: Bounds,
        prices: &[(usize, &Prices)],
    ) -> Vec<Vec<usize>> {
        self.nodes = 0;
        let (lo, hi, n) = rules.region;
        let map = |j: usize| if j + 1 == n { hi } else { (lo + j + 1).min(hi) };
        let mut nominal = rules.nominal;
        let mut priced = rules.priced;
        if nominal < 0 || priced < 0 || rules.limit == 0 {
            return vec![];
        }
        for z in 1..Z {
            let mut count = 0;
            let mut bits = 0u64;
            for (j, d) in self.room[z][..n].iter_mut().enumerate() {
                count += *d;
                if count < 0 {
                    return vec![];
                }
                *d = count;
                if count > 0 {
                    bits |= 1u64 << j;
                }
            }
            self.open[z] = bits;
        }
        let mut jobs = Vec::with_capacity(self.len);
        for &v in &self.intervals[..self.len] {
            let mut choices = vec![];
            let mut low = i32::MAX;
            let mut high = i32::MAX;
            for z in 1..Z {
                if v.bits & !self.open[z] != 0 {
                    continue;
                }
                let base = v.weight * z as i32;
                let surcharge = prices.iter().find(|(k, _)| *k == z).map_or(0, |(_, p)| {
                    p.extra(z, map(v.pos), map(v.end), v.weight as usize)
                });
                debug_assert!(surcharge >= 0);
                let total = base + surcharge;
                low = low.min(base);
                high = high.min(total);
                choices.push((z, base, total));
            }
            if low > nominal || high > priced {
                return vec![];
            }
            nominal -= low;
            priced -= high;
            for (_, a, b) in &mut choices {
                *a -= low;
                *b -= high;
            }
            jobs.push(Job { item: v, choices });
        }
        for j in &mut jobs {
            j.choices.retain(|&(_, a, b)| a <= nominal && b <= priced);
            if j.choices.is_empty() {
                return vec![];
            }
            j.choices.sort_unstable_by_key(|&(z, a, b)| (b, a, z));
        }
        jobs.sort_unstable_by_key(|j| (j.choices.len(), -j.item.weight, j.item.end, j.item.pos));
        let mut s = Walker {
            rules,
            pool: self,
            jobs,
            hits: vec![],
        };
        s.visit(0, nominal, priced);
        s.hits
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn variant_limits_preserve_the_two_budgets() {
        let mut p = Pool::default();
        let mut free = [0i8; Z];
        free[1] = 1;
        free[2] = 1;
        free[4] = 1;
        p.begin(&free);
        p.request(0, 3, 2);
        p.request(1, 2, 1);
        p.request(2, 3, 1);
        for cap in 0i32..=16 {
            for price in [4, 7, 10, 16] {
                let mut expected = vec![];
                for a in [1, 2, 4] {
                    for b in [1, 2, 4] {
                        for c in [1, 2, 4] {
                            if a != b && a != c && (2 * a + b + c) as i32 <= cap.min(price) {
                                expected.push(vec![a, b, c, 0]);
                            }
                        }
                    }
                }
                let mut got = p.clone().variations(
                    Bounds {
                        nominal: cap,
                        priced: price,
                        region: (0, 4, 4),
                        nodes: 200,
                        limit: 64,
                    },
                    &[],
                );
                got.sort();
                assert_eq!(got, expected);
            }
        }
        let mut q = p.clone();
        let got = q.variations(
            Bounds {
                nominal: 16,
                priced: 16,
                region: (0, 4, 4),
                nodes: 200,
                limit: 3,
            },
            &[],
        );
        assert_eq!(got.len(), 3);
        assert!(q.nodes <= 200);
    }
}
