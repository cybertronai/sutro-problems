//! Minimum-fee tier placement for a group of arithmetic intervals.
//!
//! Releasing several short products can give a tree a much better route,
//! but replanning each interval separately repeatedly rediscovers the same
//! conflicts. Keep all arithmetic intervals in one low-level subproblem.
//! A branch on any of them replans the whole group under the new exclusion.

use crate::route::{Need, Path};
use crate::Stats;
use sutro_copy_search::{Ban, Cell, Room};

const N: usize = 24;

#[derive(Clone, Copy, Default)]
struct Job {
    start: usize,
    stop: usize,
    reads: i32,
    tiers: u32,
}

struct Color {
    jobs: [Job; N],
    current: [usize; N],
    chosen: [usize; N],
    best: i32,
    visited: usize,
}

impl Color {
    fn visit(&mut self, free: &mut Room, mask: u32, cost: i32) {
        self.visited += 1;
        if mask == 0 {
            if cost < self.best {
                self.best = cost;
                self.chosen = self.current;
            }
            return;
        }
        // All remaining intervals must individually fit under the choices
        // already made. Their independent minima give a safe cost floor.
        let mut left = mask;
        let mut floor = cost;
        let mut next = 0;
        let mut choices = u32::MAX;
        while left > 0 {
            let j = left.trailing_zeros() as usize;
            left &= left - 1;
            let job = self.jobs[j];
            let mut tried = job.tiers;
            let mut tiers = 0u32;
            while tried > 0 {
                let z = tried.trailing_zeros() as usize;
                tried &= tried - 1;
                if free.end(z, job.start) >= job.stop {
                    tiers |= 1 << z;
                }
            }
            if tiers == 0 {
                return;
            }
            floor += job.reads * tiers.trailing_zeros() as i32;
            if floor >= self.best {
                return;
            }
            if tiers.count_ones() < choices.count_ones() {
                choices = tiers;
                next = j;
            }
        }
        let job = self.jobs[next];
        let bound = floor - job.reads * choices.trailing_zeros() as i32;
        while choices > 0 {
            let z = choices.trailing_zeros() as usize;
            choices &= choices - 1;
            let fee = z as i32 * job.reads;
            if bound + fee >= self.best {
                break;
            }
            let cell = Cell {
                z,
                a: job.start,
                b: job.stop,
            };
            self.current[next] = z;
            free.change(cell, false);
            self.visit(free, mask ^ (1 << next), cost + fee);
            free.change(cell, true);
        }
    }
}

/// Recompute the arithmetic terms for this branch. Existing tree paths cost
/// part of the budget and can still conflict with the new term reservations.
pub fn fit(
    free: &mut Room,
    needs: &[Need],
    paths: &mut [Path],
    bans: &[Vec<Ban>],
    budget: i32,
    loss: usize,
    stats: &mut Stats,
) -> Option<i32> {
    assert!(needs.len() <= N);
    let mut mask = 0u32;
    let mut search = Color {
        jobs: [Job::default(); N],
        current: [0; N],
        chosen: [0; N],
        best: budget + 1,
        visited: 0,
    };
    let mut paid = 0;
    for (j, task) in needs.iter().enumerate() {
        let &Need::Term { a, b, reads, .. } = task else {
            paid += paths[j].cost();
            continue;
        };
        let top = free.k.min((task.cost() as usize + loss) / reads);
        let mut tiers = (2u32 << top) - 2;
        for ban in &bans[j] {
            tiers &= !(1 << ban.z);
        }
        search.jobs[j] = Job {
            start: a,
            stop: b,
            reads: reads as i32,
            tiers,
        };
        mask |= 1 << j;
    }
    search.visit(free, mask, paid);
    stats.placements += search.visited;
    if search.best > budget {
        return None;
    }
    while mask > 0 {
        let j = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let job = search.jobs[j];
        let z = search.chosen[j];
        paths[j] = Path::Term(
            Cell {
                z,
                a: job.start,
                b: job.stop,
            },
            z as i32 * job.reads,
        );
    }
    Some(search.best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_weighted_intervals_agree_with_full_enumeration() {
        let mut rng = sutro_copy_search::Mt::python(969);
        for _ in 0..96 {
            let mut free = Room::new(3, 10);
            let mut base = [[0usize; 10]; 4];
            for z in [1, 2, 2, 3, 3] {
                let a = rng.below(9);
                let b = a + 1 + rng.below(10 - a);
                free.change(Cell { z, a, b }, false);
                for count in &mut base[z][a..b] {
                    *count += 1;
                }
            }
            let mut needs = Vec::new();
            let mut paths = Vec::new();
            let mut bans = Vec::new();
            for id in 0..5 {
                let a = rng.below(9);
                let b = a + 1 + rng.below(10 - a);
                let old = Cell { z: 3, a, b };
                let reads = 1 + rng.below(3);
                needs.push(Need::Term {
                    id,
                    old,
                    a,
                    b,
                    reads,
                });
                paths.push(Path::Term(old, 3 * reads as i32));
                bans.push(vec![Ban {
                    t: 0,
                    z: 1 + rng.below(4),
                }]);
            }
            let mut best = i32::MAX;
            'case: for mut pick in 0..243 {
                let mut cost = 0;
                let mut occupied = base;
                for (j, task) in needs.iter().enumerate() {
                    let &Need::Term { a, b, reads, .. } = task else {
                        unreachable!()
                    };
                    let z = 1 + pick % 3;
                    pick /= 3;
                    if z == bans[j][0].z {
                        continue 'case;
                    }
                    for count in &mut occupied[z][a..b] {
                        *count += 1;
                        if *count > 2 * z - 1 {
                            continue 'case;
                        }
                    }
                    cost += (z * reads) as i32;
                }
                best = best.min(cost);
            }
            for budget in [16, 40, 100] {
                let found = fit(
                    &mut free,
                    &needs,
                    &mut paths,
                    &bans,
                    budget,
                    2,
                    &mut Stats::default(),
                );
                assert_eq!(found, (best <= budget).then_some(best));
            }
        }
    }

    #[test]
    fn longer_interval_can_yield_to_two_shorter_ones() {
        let mut free = Room::new(4, 200);
        let intervals = [(33, 155), (42, 100), (100, 145)];
        let mut needs = Vec::new();
        let mut paths = Vec::new();
        for (id, (a, b)) in intervals.into_iter().enumerate() {
            let cell = Cell { z: 2, a, b };
            needs.push(Need::Term {
                id,
                old: cell,
                a,
                b,
                reads: 1,
            });
            paths.push(Path::Term(cell, 2));
        }
        let mut bans = vec![vec![]; 3];
        let mut stats = Stats::default();
        assert_eq!(
            fit(&mut free, &needs, &mut paths, &bans, 3, 1, &mut stats),
            None
        );
        assert_eq!(
            fit(&mut free, &needs, &mut paths, &bans, 5, 1, &mut stats),
            Some(4)
        );
        assert_eq!(paths.iter().map(Path::cost).collect::<Vec<_>>(), [2, 1, 1]);
        bans[1].push(Ban { z: 1, t: 0 });
        assert_eq!(
            fit(&mut free, &needs, &mut paths, &bans, 5, 1, &mut stats),
            Some(5)
        );
        for z in 1..=4 {
            assert_eq!(free.minimum(z, 0, 200, 8), 2 * z - 1);
        }
    }
}
