//! Price a changed graph directly from the old complementary field.
//!
//! The cheap slots are paths along time. Every assigned lifetime is
//! a unit shortcut. A cut with r unused slots in the two tiers allows
//! at most r idle paths. Saturating negative reduced-cost arcs minimizes
//! the Lagrangian of this path problem. Restore the remaining endpoint
//! imbalances using the same routine as for minimum price variation.
//! Keeping the new heights gives another complementary field at no
//! extra search cost, useful when trimming the next set of proposals.
use super::{Patch, Prices, Program};
use sutro_fragment::parity::marginal::circulation::Transport;

fn projected(prices: &Prices, plans: &[&Patch]) -> Vec<i32> {
    let old = prices.a.len();
    let mut h = Vec::with_capacity(old + plans.len() * 2);
    let get = |j| prices.b[j] - prices.a[j];
    let mut cursor = 0;
    for q in plans {
        debug_assert!(q.lo >= cursor && q.hi > q.lo);
        h.extend((cursor..q.lo).map(get));
        for j in 0..q.order.len() {
            h.push(get((q.lo + j).min(q.hi)));
        }
        cursor = q.hi;
    }
    h.extend((cursor..old).map(get));
    h
}
struct Solution {
    changed: usize,
    steps: usize,
}
fn solve(
    lives: &[(usize, usize, usize)],
    tiers: &mut [usize],
    pair: [usize; 2],
    original: &mut [i32],
    mut seed: u64,
    tie: usize,
) -> Result<Solution, String> {
    let [z, w] = pair;
    let mut present = vec![false; original.len()];
    let mut members = vec![];
    present[0] = true;
    present[original.len() - 1] = true;
    for (v, &(a, b, _)) in lives.iter().enumerate() {
        if tiers[v] == z || tiers[v] == w {
            if a >= b || b >= original.len() {
                return Err("invalid assigned lifetime".into());
            }
            present[a] = true;
            present[b] = true;
            members.push(v);
        }
    }
    let mut times = vec![];
    let mut rank = vec![0usize; original.len()];
    for (i, &flag) in present.iter().enumerate() {
        if flag {
            rank[i] = times.len();
            times.push(i);
        }
    }
    let n = times.len();
    let cheap = (2 * z - 1) as i32;
    let total = cheap + (2 * w - 1) as i32;
    let mut h = times.iter().map(|&j| original[j]).collect::<Vec<_>>();
    let mut flow = vec![0i32; n];
    let mut load = vec![0i32; n];
    let mut g = Transport::new(n);
    for &v in &members {
        let (a, b, r) = lives[v];
        let (a, b) = (rank[a], rank[b]);
        let fee = -(((w - z) * r) as i32);
        let reduced = fee + h[a] - h[b];
        let prefer = match tie {
            0 => tiers[v] == z,
            1 => {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                seed >> 63 != 0
            }
            _ => tiers[v] != z,
        };
        let use_low = i32::from(reduced < 0 || reduced == 0 && prefer);
        flow[a] -= use_low;
        flow[b] += use_low;
        load[a] += 1;
        load[b] -= 1;
        g.edge(a, b, 1 - use_low, use_low, fee);
    }
    flow[0] += cheap;
    flow[n - 1] -= cheap;
    let mut used = 0;
    for j in 0..n - 1 {
        used += load[j];
        let room = total - used;
        if room < 0 {
            return Err(format!("overfull pair at cut {}", times[j]));
        }
        let idle = match h[j].cmp(&h[j + 1]) {
            std::cmp::Ordering::Less => room,
            std::cmp::Ordering::Equal => flow[j].clamp(0, room),
            std::cmp::Ordering::Greater => 0,
        };
        flow[j] -= idle;
        flow[j + 1] += idle;
        if room > 0 {
            g.edge(j, j + 1, room - idle, idle, 0);
        }
    }
    let (spare, steps) = g
        .settle(&mut h, &flow)
        .ok_or("infeasible physical recovery")?;
    let mut changed = 0;
    for (j, &v) in members.iter().enumerate() {
        let y = if spare[j] == 0 { z } else { w };
        changed += usize::from(y != tiers[v]);
        tiers[v] = y;
    }
    // Place each height difference on the last cut before its endpoint.
    for j in 0..n - 1 {
        original[times[j]..times[j + 1]].fill(h[j]);
    }
    *original.last_mut().unwrap() = h[n - 1];
    Ok(Solution { changed, steps })
}

pub(super) fn recover(
    q: &mut Program,
    old: &Prices,
    plans: &[&Patch],
    seed: u64,
    tie: usize,
    retain: bool,
) -> Result<(usize, usize, Option<Prices>), String> {
    let mut h = projected(old, plans);
    if h.len() != q.ops.len() + 2 {
        return Err("misaligned assignment heights".into());
    }
    let pair = [old.cheap, old.dear];
    let result = solve(&q.lives(), &mut q.tiers, pair, &mut h, seed, tie)?;
    let fields = if retain {
        let mut a = vec![0i32; h.len()];
        let mut b = vec![0i32; h.len()];
        for i in 1..h.len() {
            a[i] = a[i - 1] + (h[i - 1] - h[i]).max(0);
            b[i] = b[i - 1] + (h[i] - h[i - 1]).max(0);
        }
        let fields = Prices::from_fields(q, pair[0], pair[1], (a, b));
        if fields.gap != 0 {
            return Err(format!("flow dual gap of {}", fields.gap));
        }
        Some(fields)
    } else {
        None
    };
    Ok((result.changed, result.steps, fields))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_against_all_small_physical_assignments() {
        let mut seed = 219349u64;
        let mut draw = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize % n
        };
        let mut feasible = 0;
        let mut blocked = 0;
        for _ in 0..1152 {
            let z = draw(2) + 1;
            let w = z + 1;
            let n = 2 + draw(7);
            let mut lives = vec![];
            let mut tiers = vec![];
            for _ in 0..n {
                let a = draw(6);
                lives.push((a, a + 1 + draw(4), 1 + draw(5)));
                tiers.push(z + draw(2));
            }
            let valid = |u: &[usize]| {
                let mut occ = [[0usize; 2]; 9];
                for (&y, &(a, b, _)) in u.iter().zip(&lives) {
                    for row in &mut occ[a..b] {
                        row[y - z] += 1;
                        if row[y - z] >= 2 * y {
                            return false;
                        }
                    }
                }
                true
            };
            let score = |u: &[usize]| {
                u.iter()
                    .zip(&lives)
                    .map(|(&y, &(_, _, r))| y * r)
                    .sum::<usize>()
            };
            let mut best = None;
            let mut target = vec![0usize; n];
            for mask in 0..1usize << n {
                for (j, t) in target.iter_mut().enumerate() {
                    *t = z + (mask >> j & 1);
                }
                if valid(&target) {
                    let s = score(&target);
                    best = Some(best.map_or(s, |v: usize| v.min(s)));
                }
            }
            let mut h = (0..10).map(|_| draw(25) as i32 - 12).collect::<Vec<_>>();
            let tie = draw(3);
            let out = solve(&lives, &mut tiers, [z, w], &mut h, 39, tie);
            if let Some(lowest) = best {
                feasible += 1;
                assert!(out.is_ok());
                assert!(valid(&tiers));
                assert_eq!(score(&tiers), lowest);
                let mut gap = 0;
                for i in 1..h.len() {
                    let e = h[i] - h[i - 1];
                    gap += e.max(0) * (2 * w - 1) as i32 + (-e).max(0) * (2 * z - 1) as i32;
                }
                for (&y, &(a, b, r)) in tiers.iter().zip(&lives) {
                    let (mut va, mut vb) = ((z * r) as i32, (w * r) as i32);
                    for pair in h[a..=b].windows(2) {
                        va += (pair[0] - pair[1]).max(0);
                        vb += (pair[1] - pair[0]).max(0);
                    }
                    gap -= va.min(vb) - (y * r) as i32;
                }
                assert_eq!(gap, 0);
            } else {
                blocked += 1;
                assert!(out.is_err());
            }
        }
        assert!(feasible > 900 && blocked > 5);
    }
    #[test]
    fn replay_exact_scores_using_fresh_and_reused_duals() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        for p0 in [[1, 2], [2, 4], [4, 5], [6, 7], [9, 11]] {
            let [a, b] = p0;
            let prices = Prices::select(&p, a, b, 2);
            let mut expected = p.clone();
            sutro16::flow::pooled::assign(&mut expected, a, b, 0, 0).unwrap();
            let mut test = p.clone();
            let (_, _, next) = recover(&mut test, &prices, &[], 91, 1, true).unwrap();
            assert_eq!(expected.score(), test.verify().unwrap());
            test.addresses().unwrap();
            let (changed, steps, _) = recover(&mut test, &next.unwrap(), &[], 91, 0, true).unwrap();
            assert_eq!((changed, steps), (0, 0));
        }
    }
}
