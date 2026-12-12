//! During the four-output search two tiers may share their total number of
//! slots. Each value still has a provisional tier. Prefix sums of marginal
//! prices penalize holding a value there as time advances. After reconstruction
//! the shared min-cost flow assigns the actual tiers to all affected lifetimes.
use super::{capture, Cut, Event, Tokens, N};
use sutro16::Program;

#[derive(Clone, Copy, Debug)]
pub(super) struct Pool {
    pub tiers: [usize; 2],
    pub prices: [i32; 2],
}

impl Pool {
    pub fn install(
        p: &Program,
        cuts: &mut [Cut],
        tiers: [usize; 2],
        shadow: bool,
        slope: i32,
    ) -> Option<[i32; 3]> {
        let [a, b] = tiers;
        // A virtual insertion belongs to the same original cut as the
        // preceding real instruction. Charge the cut only once, on the
        // last scheduling event there.
        let mut end = p.ops.len() + 1;
        #[cfg(not(feature = "repair"))]
        let _ = slope;
        let supported;
        let (low, high) = if shadow {
            #[cfg(feature = "repair")]
            {
                let result = if slope > 0 {
                    bounded(end + 1, &p.tiers, &p.lives(), tiers, slope)
                } else {
                    None
                };
                supported = result.is_some();
                result.unwrap_or_else(|| sutro_fragment::parity::marginal(p, a, b))
            }
            #[cfg(not(feature = "repair"))]
            {
                unreachable!("pricing needs --features repair")
            }
        } else {
            supported = false;
            (Vec::<i32>::new(), Vec::new())
        };
        for cut in cuts.iter_mut().rev() {
            let start = cut.event.v + 1 - N;
            let prices = if shadow {
                [low[end] - low[start], high[end] - high[start]]
            } else {
                [0, 0]
            };
            cut.prices = Some(Self {
                tiers: [a, b],
                prices,
            });
            end = start;
        }
        shadow.then(|| {
            let max = low
                .windows(2)
                .chain(high.windows(2))
                .map(|w| w[1] - w[0])
                .max()
                .unwrap_or(0);
            [
                i32::from(supported),
                max,
                low.last().unwrap() + high.last().unwrap(),
            ]
        })
    }
    pub fn widen(self, e: &mut Event) {
        let [a, b] = self.tiers;
        let n = e.cap[a] + e.cap[b];
        e.cap[a] = n;
        e.cap[b] = n;
        if n > 0 {
            e.tiers |= 1 << a | 1 << b;
        }
    }
    fn price(self, z: usize) -> i32 {
        if z == self.tiers[0] {
            self.prices[0]
        } else if z == self.tiers[1] {
            self.prices[1]
        } else {
            0
        }
    }
    /// Credit a retirement only for a complete interval of availability,
    /// mirroring the conservative capacity calculation for raw operands.
    pub fn inputs(self, cut: &Cut, left: u64, target: u16) -> i32 {
        if self.prices == [0, 0] {
            return 0;
        }
        let mut bill = 0;
        for &(before, after, z, predecessor) in &cut.release {
            if !cut.needed(left, target, before, after, predecessor) {
                bill -= self.price(z);
            }
        }
        for &(before, after, z, predecessor) in &cut.reserve {
            if cut.needed(left, target, before, after, predecessor) {
                bill += self.price(z);
            }
        }
        for z in target.to_le_bytes() {
            if z != 0 && z != capture::DONE {
                bill += self.price(z as usize);
            }
        }
        bill
    }
    /// The two per-tier caps were widened for provisional arithmetic.
    /// Their common limit still applies to the sum after every event.
    pub fn sums(self, e: &Event, live: u128) -> Option<i32> {
        let mut held = 0;
        let mut bill = 0;
        for i in 0..live.len() {
            let z = (live.get(i) / 4) as usize;
            held += usize::from(self.tiers.contains(&z));
            bill += self.price(z);
        }
        (held <= e.cap[self.tiers[0]] as usize).then_some(bill)
    }
}

/// Find a supporting pair of shadow prices with bounded jumps. If h is
/// the difference between the two cumulative price curves, a lifetime
/// [s,e) assigned to a must satisfy h[e] - h[s] <= (b-a)*reads. A lifetime
/// assigned to b reverses the inequality. A slack tier has zero price.
/// The extra edges on saturated cuts bound the jumps without clipping
/// prices after the solve, which could break the interval inequalities.
#[cfg(any(feature = "repair", test))]
fn bounded(
    n: usize,
    assignment: &[usize],
    lives: &[(usize, usize, usize)],
    [a, b]: [usize; 2],
    slope: i32,
) -> Option<(Vec<i32>, Vec<i32>)> {
    use std::collections::VecDeque;
    let mut edges = vec![Vec::<(usize, i32)>::new(); n];
    let mut counts = vec![[0i32; 2]; n];
    for (&z, &(s, e, reads)) in assignment.iter().zip(lives) {
        if z != a && z != b {
            continue;
        }
        let j = usize::from(z == b);
        counts[s][j] += 1;
        counts[e][j] -= 1;
        let delta = ((b - a) * reads) as i32;
        if j == 0 {
            edges[s].push((e, delta));
        } else {
            edges[e].push((s, -delta));
        }
    }
    let mut active = [0i32; 2];
    for t in 0..n - 1 {
        active[0] += counts[t][0];
        active[1] += counts[t][1];
        edges[t].push((
            t + 1,
            if active[0] < (2 * a - 1) as i32 {
                0
            } else {
                slope
            },
        ));
        edges[t + 1].push((
            t,
            if active[1] < (2 * b - 1) as i32 {
                0
            } else {
                slope
            },
        ));
    }
    let mut height = vec![0i32; n];
    let mut queue = (0..n).rev().collect::<VecDeque<_>>();
    let mut queued = vec![true; n];
    let mut remaining = 48 * n;
    while let Some(u) = queue.pop_front() {
        // A cap can be infeasible, and the parent need not be optimal.
        // On timeout fall back to the original unbounded price heuristic.
        remaining = remaining.checked_sub(1)?;
        queued[u] = false;
        for &(v, cost) in &edges[u] {
            let next = height[u] + cost;
            if next >= height[v] {
                continue;
            }
            height[v] = next;
            if !queued[v] {
                queued[v] = true;
                if queue.front().is_some_and(|&x| height[x] > next) {
                    queue.push_front(v);
                } else {
                    queue.push_back(v);
                }
            }
        }
    }
    let mut low = vec![0; n];
    let mut high = vec![0; n];
    for t in 1..n {
        let d = height[t] - height[t - 1];
        low[t] = low[t - 1] + d.max(0);
        high[t] = high[t - 1] + (-d).max(0);
    }
    Some((low, high))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_slope_respects_complementarity() {
        // Two separate dear values compete against one longer cheap
        // value. Each short interval needs a credit of exactly one.
        let tiers = [1, 2, 2];
        let lives = [(0, 2, 2), (0, 1, 1), (1, 2, 1)];
        let r = bounded(3, &tiers, &lives, [1, 2], 1).unwrap();
        assert_eq!(r, (vec![0, 1, 2], vec![0, 0, 0]));
        assert!(bounded(3, &tiers, &lives, [1, 2], 0).is_none());
        let worse = [(0, 2, 1), lives[1], lives[2]];
        assert!(bounded(3, &tiers, &worse, [1, 2], 2).is_none());
    }
}
