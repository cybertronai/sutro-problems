//! Eject one incumbent per tier to improve or perturb a fixed operation graph.
//!
//! The first and last overfull gaps characterize valid single blockers.
//! Each tier occurs at most once in a path. Thus each test against its own
//! initial capacity is still valid when the entire path is installed.

use crate::{Config, Stats};
use sutro16::Program;
use sutro_copy_search::{Cell, Mt, Room};

type Life = (usize, usize, usize);

struct Snapshot {
    tick: usize,
    ids: Vec<usize>,
}
struct Index(Vec<Vec<Snapshot>>);
impl Index {
    fn new(tiers: &[usize], lives: &[Life], k: usize) -> Self {
        let mut rows: Vec<Vec<Snapshot>> = (0..=k).map(|_| Vec::new()).collect();
        for (id, &(a, _, w)) in lives.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let row = &mut rows[tiers[id]];
            if row.last().is_none_or(|q| q.tick != a) {
                let ids = row.last().map_or_else(Vec::new, |q| {
                    q.ids.iter().copied().filter(|&v| lives[v].1 > a).collect()
                });
                row.push(Snapshot { tick: a, ids });
            }
            row.last_mut().unwrap().ids.push(id);
        }
        Self(rows)
    }
    fn active(&self, tier: usize, t: usize) -> &[usize] {
        let row = &self.0[tier];
        let n = row.partition_point(|q| q.tick <= t);
        if n == 0 {
            &[]
        } else {
            &row[n - 1].ids
        }
    }
}

/// A candidate blocker must cover every gap where the newcomer would overflow.
fn missing(room: &Room, c: Cell) -> Option<(usize, usize)> {
    let first = room.end(c.z, c.a);
    if first >= c.b {
        return None;
    }
    let (_, last) = room.deficit(c.z, first, c.b, 1, 1).unwrap();
    Some((first, last + 1))
}

struct Search<'a> {
    cfg: &'a Config,
    lives: &'a [Life],
    tiers: &'a [usize],
    room: &'a mut Room,
    index: &'a Index,
    locked: &'a [bool],
    rng: &'a mut Mt,
    choices: &'a [Vec<usize>],
    origin: usize,
    target: i32,
    budget: usize,
    probes: usize,
    path: Vec<(usize, usize)>,
}

impl Search<'_> {
    fn solve(&mut self, visited: u32) -> Option<i32> {
        if self.cfg.direction == "chain" {
            return self.extend(self.origin, visited, 0);
        }
        let (a, b, _) = self.lives[self.origin];
        let cell = Cell {
            z: self.tiers[self.origin],
            a,
            b,
        };
        self.room.change(cell, true);
        let result = self.forest(self.origin, 0, &mut Vec::new());
        self.room.change(cell, false);
        result
    }

    /// Once the current value fits, settle the new debts in reverse order.
    /// Capacity is rolled back on both success and failure. On success only
    /// the path survives, so the caller can verify and book it in one step.
    fn put(&mut self, v: usize, c: Cell, gain: i32, pending: &mut Vec<usize>) -> Option<i32> {
        self.probes += 1;
        let t = self.room.end(c.z, c.a);
        if t >= c.b {
            if pending.is_empty() {
                if gain < self.target
                    || gain == 0 && self.cfg.kind == "chain" && self.path.len() < 2
                {
                    return None;
                }
                self.path.push((v, c.z));
                return Some(gain);
            }
            self.path.push((v, c.z));
            self.room.change(c, false);
            let u = pending.pop().unwrap();
            let result = self.forest(u, gain, pending);
            pending.push(u);
            self.room.change(c, true);
            if result.is_none() {
                self.path.pop();
            }
            return result;
        }
        if self.budget == 0 || self.path.len() + pending.len() + 1 >= self.cfg.blockers + 2 {
            return None;
        }
        let ids = self.index.active(c.z, t);
        if ids.is_empty() {
            return None;
        }
        let offset = self.rng.below(ids.len());
        let mut trials = 0;
        for i in 0..ids.len() {
            let u = ids[(i + offset) % ids.len()];
            let (a, b, _) = self.lives[u];
            if self.locked[u]
                || b <= t
                || pending.contains(&u)
                || self.path.iter().any(|q| q.0 == u)
            {
                continue;
            }
            debug_assert_eq!(self.tiers[u], c.z);
            debug_assert_ne!(u, v);
            let old = Cell { z: c.z, a, b };
            self.budget -= 1;
            trials += 1;
            pending.push(u);
            self.room.change(old, true);
            let result = self.put(v, c, gain, pending);
            self.room.change(old, false);
            pending.pop();
            if result.is_some() {
                return result;
            }
            if self.budget == 0 || trials >= self.cfg.trials {
                break;
            }
        }
        None
    }

    /// This mode permits multiple blockers in the same tier and reserves
    /// earlier choices explicitly. It can trade a long life for several
    /// shorter ones separated by stretches of unused capacity.
    fn forest(&mut self, v: usize, gain: i32, pending: &mut Vec<usize>) -> Option<i32> {
        let z = self.tiers[v];
        let (a, b, w) = self.lives[v];
        let row = &self.choices[z];
        let start = if self.cfg.mode == 2 && !row.is_empty() {
            self.rng.below(row.len())
        } else {
            0
        };
        let slack = if pending.is_empty() {
            0
        } else {
            self.cfg.loss as i32
        };
        for j in 0..row.len() {
            let k = row[(j + start) % row.len()];
            let paid = gain + (z as i32 - k as i32) * (w as i32);
            if paid + slack < self.target {
                continue;
            }
            if let Some(result) = self.put(v, Cell { z: k, a, b }, paid, pending) {
                return Some(result);
            }
        }
        None
    }

    fn extend(&mut self, v: usize, visited: u32, gain: i32) -> Option<i32> {
        if self.budget == 0 {
            return None;
        }
        self.budget -= 1;
        let old = self.tiers[v];
        let (a, b, w) = self.lives[v];
        let delta = |z: usize| (old as i32 - z as i32) * w as i32;
        // A cycle can end in the slot vacated by the initial value.
        if v != self.origin {
            let z = self.tiers[self.origin];
            let finish = gain + delta(z);
            if finish >= self.target && z.abs_diff(old) <= self.cfg.width {
                self.probes += 1;
                let (oa, ob, _) = self.lives[self.origin];
                if missing(self.room, Cell { z, a, b }).is_none_or(|(l, r)| oa <= l && ob >= r) {
                    self.path.push((v, z));
                    return Some(finish);
                }
            }
        }
        let row = &self.choices[old];
        let shift = if self.cfg.mode == 2 && !row.is_empty() {
            self.rng.below(row.len())
        } else {
            0
        };
        for i in 0..row.len() {
            let z = row[(i + shift) % row.len()];
            let next = gain + delta(z);
            if visited & (1 << z) != 0 || next < self.target {
                continue;
            }
            self.probes += 1;
            let Some((l, r)) = missing(self.room, Cell { z, a, b }) else {
                self.path.push((v, z));
                return Some(next);
            };
            if self.path.len() + 1 >= self.cfg.blockers + 2 {
                continue;
            }
            let ids = self.index.active(z, l);
            let start = if ids.is_empty() {
                0
            } else {
                self.rng.below(ids.len())
            };
            self.path.push((v, z));
            for j in 0..ids.len() {
                let u = ids[(start + j) % ids.len()];
                if self.locked[u] || self.lives[u].1 < r {
                    continue;
                }
                if let Some(value) = self.extend(u, visited | (1 << z), next) {
                    return Some(value);
                }
                if self.budget == 0 {
                    break;
                }
            }
            self.path.pop();
            if self.budget == 0 {
                break;
            }
        }
        None
    }
}

pub fn sweep(mut p: Program, cfg: &Config) -> (Program, Stats) {
    let before = p.score();
    let lives = p.lives();
    let n = p.ops.len() + 3;
    let k = *p.tiers.iter().max().unwrap();
    let mut room = Room::new(k, n);
    let mut order = Vec::new();
    for (id, &(a, b, w)) in lives.iter().enumerate() {
        if w != 0 {
            room.change(
                Cell {
                    z: p.tiers[id],
                    a,
                    b,
                },
                false,
            );
            if p.tiers[id] > 1 {
                order.push(id)
            }
        }
    }
    let choices: Vec<Vec<usize>> = (0..=k)
        .map(|z| {
            let mut row: Vec<_> = (1..=k)
                .filter(|&w| w != z && w.abs_diff(z) <= cfg.width)
                .collect();
            if cfg.mode == 0 {
                row.sort_by_key(|&w| w.abs_diff(z))
            }
            row
        })
        .collect();
    let mut stats = Stats {
        offers: order.len(),
        ..Stats::default()
    };
    let index = Index::new(&p.tiers, &lives, k);
    let mut locked = vec![false; p.tiers.len()];
    let mut spend = cfg.spend;
    let mut rng = Mt::python(cfg.seed);
    rng.shuffle(&mut order);
    if cfg.pref != 0 {
        order.sort_by_key(|&id| cfg.pref * lives[id].2 as i32)
    }
    for origin in order {
        if locked[origin] {
            continue;
        }
        let allow = rng.chance() < cfg.neutral;
        let loss = spend > 0 && rng.chance() < 0.05;
        stats.tested += 1;
        let mut search = Search {
            cfg,
            lives: &lives,
            tiers: &p.tiers,
            room: &mut room,
            index: &index,
            locked: &locked,
            rng: &mut rng,
            choices: &choices,
            origin,
            target: 1,
            budget: cfg.limit,
            probes: 0,
            path: Vec::new(),
        };
        let visited = 1 << p.tiers[origin];
        let mut value = search.solve(visited);
        stats.nodes += cfg.limit - search.budget;
        stats.capped += usize::from(search.budget == 0 && value.is_none());
        if value.is_none() && (allow || loss) {
            search.budget = cfg.limit;
            search.target = -i32::from(loss);
            value = search.solve(visited);
            stats.nodes += cfg.limit - search.budget;
            stats.capped += usize::from(search.budget == 0 && value.is_none());
        }
        stats.placements += search.probes;
        if let Some(gain) = value {
            let path = search.path;
            spend += gain.min(0);
            stats.gain += gain;
            stats.events.push((origin, path[0].1, gain));
            stats.promising += path.len();
            for &(v, _) in &path {
                let (a, b, _) = lives[v];
                room.change(
                    Cell {
                        z: p.tiers[v],
                        a,
                        b,
                    },
                    true,
                );
            }
            for (v, z) in path {
                let (a, b, _) = lives[v];
                room.change(Cell { z, a, b }, false);
                locked[v] = true;
                p.tiers[v] = z;
                for t in [a, b] {
                    if t > 0 && t <= p.ops.len() {
                        stats.anchors.push(t + 511)
                    }
                }
            }
        }
        if cfg.count > 0 && stats.tested >= cfg.count {
            break;
        }
    }
    stats.anchors.sort_unstable();
    stats.anchors.dedup();
    assert_eq!(p.score() as i32, before as i32 - stats.gain);
    (p, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exercise(
        room: &mut Room,
        lives: &[Life],
        tiers: &[usize],
        direction: &str,
    ) -> Option<(i32, Vec<(usize, usize)>)> {
        let mut rng = Mt::python(271);
        let index = Index::new(tiers, lives, room.k);
        let cfg = Config {
            direction: direction.into(),
            blockers: 1,
            limit: 30,
            ..Default::default()
        };
        let mut search = Search {
            cfg: &cfg,
            lives,
            tiers,
            room,
            index: &index,
            locked: &vec![false; tiers.len()],
            rng: &mut rng,
            choices: &[vec![], vec![2, 3], vec![1, 3], vec![1, 2]],
            origin: 0,
            target: 1,
            budget: 30,
            probes: 0,
            path: Vec::new(),
        };
        let gain = search.solve(1 << tiers[0])?;
        Some((gain, search.path))
    }

    #[test]
    fn one_long_for_two_short() {
        let mut room = Room::new(3, 12);
        let lives = [(0, 10, 4), (0, 5, 1), (5, 10, 1)];
        let tiers = [2, 1, 1];
        for (&(a, b, _), &z) in lives.iter().zip(&tiers) {
            room.change(Cell { z, a, b }, false)
        }
        assert_eq!(exercise(&mut room, &lives, &tiers, "chain"), None);
        let (gain, mut path) = exercise(&mut room, &lives, &tiers, "forest").unwrap();
        path.sort_unstable();
        assert_eq!(path, [(0, 1), (1, 2), (2, 2)]);
        assert_eq!(gain, 2);
        // Trial reservations have all been undone.
        assert_eq!(room.minimum(1, 0, 10, 3), 0);
        assert_eq!(room.minimum(2, 0, 10, 3), 2);
    }

    #[test]
    fn three_distinct_tiers() {
        let mut room = Room::new(3, 8);
        let lives = [(0, 4, 3), (0, 6, 1), (1, 3, 2)];
        let tiers = [3, 1, 2];
        for (&(a, b, _), &z) in lives.iter().zip(&tiers) {
            room.change(Cell { z, a, b }, false)
        }
        for _ in 0..2 {
            room.change(Cell { z: 2, a: 1, b: 3 }, false)
        }
        for _ in 0..5 {
            room.change(Cell { z: 3, a: 5, b: 6 }, false)
        }
        assert_eq!(
            exercise(&mut room, &lives, &tiers, "chain"),
            Some((3, vec![(0, 1), (1, 2), (2, 3)]))
        );
    }
}
