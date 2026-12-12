//! Exact two-tier assignment for an arbitrary pooled schedule.
//! Route one path per cheap slot along the time axis. Using a value arc
//! from its birth to its last read earns that value's read count. The
//! idle arc at a cut is capped by the number of unoccupied slots across
//! both tiers, forcing enough of the active intervals into cheap storage.
use crate::Program;
use std::{cmp::Reverse, collections::BinaryHeap};
type Life = (usize, usize, usize);
#[derive(Clone, Copy)]
struct Arc {
    to: usize,
    cap: i32,
    fee: i64,
    next: usize,
}
const NONE: usize = usize::MAX;
const INF: i64 = i64::MAX / 4;
struct Net {
    arcs: Vec<Arc>,
    head: Vec<usize>,
}
impl Net {
    fn add(&mut self, a: usize, b: usize, cap: i32, fee: i64) -> usize {
        let id = self.arcs.len();
        self.arcs.push(Arc {
            to: b,
            cap,
            fee,
            next: self.head[a],
        });
        self.head[a] = id;
        self.arcs.push(Arc {
            to: a,
            cap: 0,
            fee: -fee,
            next: self.head[b],
        });
        self.head[b] = id + 1;
        id
    }
    fn paths(&mut self, mut slots: i32) -> Result<(), String> {
        let n = self.head.len();
        let sink = n - 1;
        let mut h = vec![0i64; n];
        // Initial forward arcs are acyclic. A virtual zero-cost source
        // supplies a feasible height at every node, including isolated cuts.
        for u in 0..n {
            let mut j = self.head[u];
            while j != NONE {
                let arc = self.arcs[j];
                if arc.cap > 0 {
                    h[arc.to] = h[arc.to].min(h[u] + arc.fee);
                }
                j = arc.next;
            }
        }
        let mut pred = vec![NONE; n];
        let mut d = vec![INF; n];
        let mut heap = BinaryHeap::new();
        while slots > 0 {
            d.fill(INF);
            pred.fill(NONE);
            heap.clear();
            d[0] = 0;
            heap.push(Reverse((0i64, 0usize)));
            while let Some(Reverse((du, u))) = heap.pop() {
                if d[u] != du {
                    continue;
                }
                if u == sink {
                    break;
                }
                let mut j = self.head[u];
                while j != NONE {
                    let arc = self.arcs[j];
                    if arc.cap > 0 {
                        let price = arc.fee + h[u] - h[arc.to];
                        if price < 0 {
                            return Err("negative reduced time arc".into());
                        }
                        let candidate = du + price;
                        if candidate < d[arc.to] {
                            pred[arc.to] = j;
                            d[arc.to] = candidate;
                            heap.push(Reverse((candidate, arc.to)));
                        }
                    }
                    j = arc.next;
                }
            }
            if d[sink] == INF {
                return Err("infeasible pooled time path".into());
            }
            for i in 0..n {
                h[i] += d[i].min(d[sink]);
            }
            let mut units = slots;
            let mut v = sink;
            while v != 0 {
                let id = pred[v];
                units = units.min(self.arcs[id].cap);
                v = self.arcs[id ^ 1].to;
            }
            v = sink;
            while v != 0 {
                let id = pred[v];
                self.arcs[id].cap -= units;
                self.arcs[id ^ 1].cap += units;
                v = self.arcs[id ^ 1].to;
            }
            slots -= units;
        }
        Ok(())
    }
}
/// Reassign the values in tiers z and w, leaving other tiers untouched.
/// Entries are (birth, last read, read count). Each value occupies its
/// slot over [birth,last read), allowing reuse by the final consumer.
/// Returns the number of assignments changed on success.
pub fn assign_intervals(
    lives: &[Life],
    tiers: &mut [usize],
    z: usize,
    w: usize,
    mut seed: u64,
    tie: usize,
) -> Result<usize, String> {
    if z == 0 || z >= w || w > 1_000_000 {
        return Err("pooled assignment requires 0 < cheap < expensive <= 1000000".into());
    }
    if lives.len() != tiers.len() {
        return Err("pooled lives and tiers have different lengths".into());
    }
    let mut ids = vec![];
    let mut times = vec![];
    for (i, &k) in tiers.iter().enumerate() {
        if k == z || k == w {
            let (a, b, _) = lives[i];
            if a >= b {
                return Err("empty pooled lifetime".into());
            }
            ids.push(i);
            times.extend([a, b]);
        }
    }
    if ids.is_empty() {
        return Ok(0);
    }
    times.sort_unstable();
    times.dedup();
    let n = times.len();
    // Sparse hypothetical schedules can have very large timestamps.
    let mut rank = vec![];
    if times[n - 1] < n.saturating_mul(64).max(65536) {
        rank.resize(times[n - 1] + 1, 0);
        for (i, &a) in times.iter().enumerate() {
            rank[a] = i;
        }
    }
    let index = |t: usize| {
        if rank.is_empty() {
            times.binary_search(&t).unwrap()
        } else {
            rank[t]
        }
    };
    let mut net = Net {
        arcs: Vec::with_capacity((n + ids.len()) * 2),
        head: vec![NONE; n],
    };
    let mut diff = vec![0i32; n];
    let mut links = vec![];
    let scale = (ids.len() as i64 + 1) * 32;
    for &v in &ids {
        let (a, b, r) = lives[v];
        let (a, b) = (index(a), index(b));
        diff[a] += 1;
        diff[b] -= 1;
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (seed >> 32) as i64;
        let secondary = match tie {
            0 => {
                if tiers[v] == z {
                    -1
                } else {
                    1
                }
            }
            1 => bits % 31 - 15,
            _ => (8 + bits % 8) * if tiers[v] == z { 1 } else { -1 },
        };
        let arc = net.add(a, b, 1, -scale * r as i64 + secondary);
        links.push((arc, v));
    }
    let (cheap, total) = ((2 * z - 1) as i32, (2 * z + 2 * w - 2) as i32);
    let mut used = 0;
    for (i, &d) in diff.iter().take(n - 1).enumerate() {
        used += d;
        let room = total - used;
        if room < 0 {
            return Err(format!("pooled overdraw at {}", times[i]));
        }
        if room > 0 {
            net.add(i, i + 1, cheap.min(room), 0);
        }
    }
    net.paths(cheap)?;
    let mut changed = 0;
    for (arc, v) in links {
        let tier = if net.arcs[arc].cap == 0 { z } else { w };
        changed += usize::from(tiers[v] != tier);
        tiers[v] = tier;
    }
    Ok(changed)
}
pub fn assign(q: &mut Program, z: usize, w: usize, seed: u64, tie: usize) -> Result<usize, String> {
    assign_intervals(&q.lives(), &mut q.tiers, z, w, seed, tie)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_against_exhaustive_small_intervals() {
        for seed in 0..500u64 {
            let mut r = seed;
            let mut draw = || {
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                (r >> 32) as usize
            };
            let n = 2 + draw() % 6;
            let z = 1 + draw() % 2;
            let w = z + 1;
            let mut t = vec![];
            let mut lives = vec![];
            for _ in 0..n {
                let a = draw() % 5;
                lives.push((a, a + 1 + draw() % 3, 1 + draw() % 4));
                t.push(z + draw() % 2);
            }
            let valid = |u: &[usize]| {
                (0..8).all(|s| {
                    [z, w].iter().all(|&k| {
                        u.iter()
                            .enumerate()
                            .filter(|(i, f)| **f == k && lives[*i].0 <= s && s < lives[*i].1)
                            .count()
                            < 2 * k
                    })
                })
            };
            let score = |u: &[usize]| {
                u.iter()
                    .enumerate()
                    .map(|(i, x)| x * lives[i].2)
                    .sum::<usize>()
            };
            let exact = (0..1usize << n)
                .filter_map(|mask| {
                    let v = (0..n).map(|i| z + ((mask >> i) & 1)).collect::<Vec<_>>();
                    valid(&v).then(|| score(&v))
                })
                .min();
            let got = assign_intervals(&lives, &mut t, z, w, seed, (seed % 3) as usize);
            assert_eq!(got.is_ok(), exact.is_some());
            if let Some(price) = exact {
                assert!(valid(&t));
                assert_eq!(score(&t), price);
            }
        }
    }
}
