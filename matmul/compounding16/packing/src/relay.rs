//! Price paths that can move a value between tiers at arbitrary times.
//!
//! Use half steps. Even times are operations, odd times charge capacity
//! immediately after the operation. Relax capacities at any extra copy
//! instructions. A minimum path need only move once between consecutive
//! charged events, as a second move there would cost another positive read.
//! No intermediate copies are mandatory, and each tier has its own cost.
//! A one-use partial can use this pricing for every legal consumer.
//! For raw values here the endpoints and consumers of each instance are
//! fixed. The original copies are additional consumers like any other.
/// Lift prices from a transfer-enabled center through additional dormant
/// operations. The two sides of the gap must enclose *all* new private
/// times. Placing the second price right after the first transfer instead
/// would permit another unpriced move before the next original event.
pub fn lift_cut(lift: &[usize], cut: usize) -> usize {
    if cut % 2 == 0 {
        lift[cut / 2]
    } else {
        lift[cut / 2 + 1] - 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leg {
    pub tier: usize,
    /// Last phase at this tier. For intermediate legs, insert a copy
    /// after this phase, before phase through+1.
    pub through: usize,
}

#[derive(Clone, Debug)]
pub struct Path {
    pub fee: i64,
    pub legs: Vec<Leg>,
}
struct Epoch {
    at: usize,
    price: Vec<(usize, i64)>,
}
pub struct Rents {
    epochs: Vec<Epoch>,
    lo: Vec<usize>,
    k: usize,
    unit: i64,
}
impl Rents {
    /// Prefix rows include the unpriced outside tier and the unused 0.
    pub fn new(prefix: &[Vec<i64>], unit: i64) -> Self {
        assert!(prefix.len() >= 2 && unit > 0);
        let mut epochs = vec![];
        let mut lo = vec![];
        for t in 0..prefix[0].len() - 1 {
            lo.push(epochs.len());
            let mut price = vec![];
            for (z, r) in prefix.iter().enumerate().skip(1) {
                let val = r[t + 1] - r[t];
                assert!(val >= 0);
                if val > 0 {
                    price.push((z, val));
                }
            }
            if !price.is_empty() {
                epochs.push(Epoch { at: t, price });
            }
        }
        lo.push(epochs.len());
        Self {
            epochs,
            lo,
            k: prefix.len() - 1,
            unit,
        }
    }
    /// Cheapest carrier chain for all listed reads. Charge the final
    /// read exactly once and retire the carrier.
    pub fn price(&self, birth: usize, reads: &[usize]) -> Path {
        self.path(birth, reads, false)
    }
    /// Real events at 2t, optional moves at 2t+1. A capacity charge on
    /// either side of the move is possible. Earlier and later transfers
    /// in the very same gap cannot improve a single chain.
    pub fn private(&self, birth: usize, reads: &[usize]) -> Path {
        self.path(birth, reads, true)
    }
    fn path(&self, birth: usize, reads: &[usize], private: bool) -> Path {
        let end = *reads.last().unwrap();
        assert!(birth < reads[0] && reads.windows(2).all(|w| w[0] < w[1]));
        let mut cuts = &self.epochs[self.lo[birth]..self.lo[end]];
        let mut demands = &reads[..reads.len() - 1];
        let mut dp = vec![0i64; self.k + 1];
        let mut origin = vec![usize::MAX; self.k + 1];
        let mut trace: Vec<(usize, Leg)> = vec![];
        let charge = |dp: &mut [i64], pressure: Option<&Epoch>| {
            if let Some(r) = pressure {
                for &(z, fee) in &r.price {
                    dp[z] += fee;
                }
            } else {
                for (z, c) in dp.iter_mut().enumerate().skip(1) {
                    *c += z as i64 * self.unit;
                }
            }
        };
        let best = |dp: &[i64]| {
            (1..=self.k)
                .map(|z| (dp[z] + z as i64 * self.unit, z))
                .min()
                .unwrap()
        };
        while !cuts.is_empty() || !demands.is_empty() {
            let at;
            if demands.is_empty() || (!cuts.is_empty() && cuts[0].at < demands[0]) {
                at = cuts[0].at * 2 + 1;
                charge(&mut dp, Some(&cuts[0]));
                cuts = &cuts[1..];
            } else {
                at = demands[0] * 2;
                charge(&mut dp, None);
                demands = &demands[1..];
            }
            let at = if private {
                let t = (at / 2 + 1) | 1;
                // The next chosen copy must fit before the next
                // charge. After that charge it will be reconsidered.
                if t >= end
                    || cuts.first().is_some_and(|c| c.at < t)
                    || demands.first().is_some_and(|&j| j < t)
                {
                    continue;
                }
                t * 2 - 1
            } else {
                at
            };
            // Only changed tiers can benefit if the preceding vector
            // was already closed. Keep exact ties at the existing tier.
            let (fee, src) = best(&dp);
            let mut action = None;
            for z in 1..=self.k {
                if dp[z] > fee {
                    dp[z] = fee;
                    let j = *action.get_or_insert_with(|| {
                        trace.push((
                            origin[src],
                            Leg {
                                tier: src,
                                through: at,
                            },
                        ));
                        trace.len() - 1
                    });
                    origin[z] = j;
                }
            }
        }
        let (fee, tier) = best(&dp);
        let mut legs = vec![Leg {
            tier,
            through: 2 * end,
        }];
        let mut ptr = origin[tier];
        while let Some(&(prev, leg)) = trace.get(ptr) {
            legs.push(leg);
            ptr = prev;
        }
        legs.reverse();
        Path { fee, legs }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_no_motion_prices() {
        // Adding three candidate operations in gap 1 changes no charge
        // for an unmoved program, regardless of earlier/later transfer.
        let lift = [0, 2, 10, 12, 13];
        let mut a = vec![vec![0; 8]; 5];
        let mut b = vec![vec![0; 14]; 5];
        for (z, t, value) in [
            (1, 0, 9),
            (1, 2, 5),
            (2, 3, 7),
            (3, 3, 5),
            (1, 4, 8),
            (2, 5, 3),
            (1, 6, 6),
        ] {
            a[z][t + 1] += value;
            b[z][lift_cut(&lift, t) + 1] += value;
        }
        for r in a.iter_mut().chain(&mut b) {
            for j in 1..r.len() {
                r[j] += r[j - 1];
            }
        }
        let old = Rents::new(&a, 1);
        let new = Rents::new(&b, 1);
        for i in 0..4 {
            for j in i + 1..=4 {
                let end = if j == 4 { 7 } else { j * 2 };
                assert_eq!(
                    old.private(i * 2, &[end]).fee,
                    new.private(lift[i], &[lift[j]]).fee
                );
            }
        }
    }

    #[test]
    fn exact_against_stepwise_enumeration() {
        let mut seed = 7349859u64;
        let mut sample = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as usize) % n
        };
        for _ in 0..3500 {
            let n = 3 + sample(25);
            let k = 2 + sample(7);
            let unit = 1 + sample(11) as i64;
            let mut prefix = vec![vec![0; n + 1]; k + 1];
            let mut paid = vec![vec![0; k + 1]; n * 2 + 1];
            for z in 1..k {
                for i in 0..n {
                    paid[i * 2 + 1][z] = if sample(4) == 0 { sample(18) as i64 } else { 0 };
                    prefix[z][i + 1] = prefix[z][i] + paid[i * 2 + 1][z];
                }
            }
            let birth = sample(n / 2);
            let mut reads = (birth + 1..n)
                .filter(|_| sample(4) == 0)
                .collect::<Vec<_>>();
            reads.push(n);
            for &r in &reads {
                for z in 1..=k {
                    paid[2 * r][z] = z as i64 * unit;
                }
            }
            let mut d = vec![0; k + 1];
            for costs in &paid[2 * birth + 1..] {
                d = (0..=k)
                    .map(|to| {
                        costs[to]
                            + (1..=k)
                                .map(|z| d[z] + if to == z { 0 } else { z as i64 * unit })
                                .min()
                                .unwrap()
                    })
                    .collect();
            }
            let p = Rents::new(&prefix, unit).price(birth, &reads);
            assert_eq!(p.fee, *d[1..].iter().min().unwrap());
            let mut start = 2 * birth + 1;
            let mut value = 0;
            for leg in p.legs {
                assert!(leg.through >= start);
                if leg.through < 2 * n {
                    value += leg.tier as i64 * unit;
                }
                value += paid[start..=leg.through]
                    .iter()
                    .map(|r| r[leg.tier])
                    .sum::<i64>();
                start = leg.through + 1;
            }
            assert_eq!(value, p.fee);
            assert_eq!(start, 2 * n + 1);
        }
    }

    #[test]
    fn exact_private_relay_times() {
        let mut random = 17863_u64;
        let mut sample = |n: usize| {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            (random >> 32) as usize % n
        };
        for _ in 0..5100 {
            let k = 2 + sample(9);
            let unit = 1 + sample(7) as i64;
            let n = 1 + sample(24);
            let end = 2 * n + sample(2); // An odd exit (no final transfer) is also allowed.
            let birth = 2 * sample(n);
            let mut prefix = vec![vec![0; end + 1]; k + 1];
            for r in &mut prefix[1..k] {
                for t in 0..end {
                    r[t + 1] = r[t] + if sample(4) == 0 { sample(40) as i64 } else { 0 };
                }
            }
            let mut reads = ((birth + 2)..end)
                .step_by(2)
                .filter(|_| sample(4) == 0)
                .collect::<Vec<_>>();
            reads.push(end);
            let mut reference = (0..=k).map(|z| z as i64 * unit).collect::<Vec<_>>();
            for t in (birth..end).rev() {
                for z in 1..=k {
                    reference[z] += prefix[z][t + 1] - prefix[z][t];
                }
                if t % 2 == 1 {
                    reference = (0..=k)
                        .map(|z| {
                            (1..=k)
                                .map(|to| reference[to] + if z == to { 0 } else { z as i64 * unit })
                                .min()
                                .unwrap()
                        })
                        .collect();
                } else if reads.contains(&t) {
                    for z in 1..=k {
                        reference[z] += z as i64 * unit;
                    }
                }
            }
            let plan = Rents::new(&prefix, unit).private(birth, &reads);
            assert_eq!(plan.fee, *reference[1..].iter().min().unwrap());
            let mut t = birth;
            let mut check = 0;
            for step in &plan.legs {
                let z = step.tier;
                let b = (step.through + 1) / 2;
                assert!(
                    t < b && b <= end && (b == end || (b % 2 == 1 && step.through == 2 * b - 1))
                );
                let w = reads.iter().filter(|&&r| t < r && r <= b).count() + usize::from(b < end);
                check += (w * z) as i64 * unit + prefix[z][b] - prefix[z][t];
                t = b;
            }
            assert_eq!((t, check), (end, plan.fee));
        }
    }
}
