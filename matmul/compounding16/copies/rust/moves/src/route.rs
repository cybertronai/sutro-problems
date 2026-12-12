//! Joint routes for input trees and ordinary arithmetic lives.
//!
//! Every actor has a private price, a set of reservations and an admissible
//! floor. Combining separate cheapest paths may use too many slots. Splitting
//! an overloaded gap forces one participant at a time to vacate the slot.
//! Serial planning offers cheaper, order-dependent proposals.

use crate::{Config, Stats};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::rc::Rc;
use sutro_copy_search::{Ban, Cell, Engine, Mt, Plan, Room};

pub enum Need {
    Tree {
        raw: usize,
        cost: i32,
        req: [usize; 16],
    },
    Term {
        id: usize,
        old: Cell,
        a: usize,
        b: usize,
        reads: usize,
    },
}

impl Need {
    pub fn cost(&self) -> i32 {
        match self {
            Self::Tree { cost, .. } => *cost,
            Self::Term { old, reads, .. } => (old.z * reads) as i32,
        }
    }
    fn floor(&self) -> i32 {
        match self {
            Self::Tree { .. } => 16,
            Self::Term { reads, .. } => *reads as i32,
        }
    }
    fn canonical(&self, ban: Ban) -> Ban {
        match self {
            Self::Tree { .. } => ban,
            Self::Term { .. } => Ban { t: 0, z: ban.z },
        }
    }
    fn plan(&self, room: &Room, top: i32, bans: &[Ban], work: &mut Context<'_>) -> Option<Path> {
        let cap = top.min(self.cost() + work.config.loss as i32);
        if cap < self.floor() {
            return None;
        }
        match self {
            Self::Tree { req, .. } => {
                let cfg = work.config;
                work.stats.solves += 1;
                let result = work.engine.solve(
                    room,
                    req,
                    cap,
                    cfg.live,
                    cfg.add,
                    cfg.pref,
                    work.rng.seed32(),
                    bans,
                );
                work.stats.visits += work.engine.visits;
                Some(Path::Tree(Rc::new(result?)))
            }
            Self::Term { a, b, reads, .. } => {
                work.stats.placements += 1;
                for z in 1..=room.k.min(cap as usize / reads) {
                    if room.end(z, *a) >= *b && !bans.iter().any(|q| q.z == z) {
                        return Some(Path::Term(Cell { z, a: *a, b: *b }, (z * reads) as i32));
                    }
                }
                None
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum Path {
    Tree(Rc<Plan>),
    Term(Cell, i32),
}
impl Path {
    pub fn cost(&self) -> i32 {
        match self {
            Self::Tree(q) => q.cost,
            Self::Term(_, z) => *z,
        }
    }
    fn cells(&self) -> &[Cell] {
        match self {
            Self::Tree(q) => &q.cells,
            Self::Term(c, _) => std::slice::from_ref(c),
        }
    }
}

pub struct Context<'a> {
    pub config: &'a Config,
    pub stats: &'a mut Stats,
    pub rng: &'a mut Mt,
    pub engine: &'a mut Engine,
}

const MAX_PATHS: usize = 24;

/// Sweep reservation endpoints in each tier. A three-way collision at a
/// capacity-two gap is invisible to pairwise tests and must also branch.
fn conflict(room: &Room, paths: &[Path], mode: usize) -> Option<(Ban, u32)> {
    assert!(paths.len() <= MAX_PATHS);
    let mut events = Vec::with_capacity(paths.len() * 10);
    for (j, p) in paths.iter().enumerate() {
        for c in p.cells() {
            events.push((c.z, c.a, true, j));
            events.push((c.z, c.b, false, j));
        }
    }
    events.sort_unstable();
    let mut counts = [0usize; MAX_PATHS];
    let (mut alive, mut held, mut last) = (0u32, 0, 0);
    let mut best = None;
    for (z, t, enter, j) in events {
        if held > 1 && t > last {
            if let Some((n, at)) = room.deficit(z, last, t, held, mode) {
                if mode < 2 {
                    return Some((Ban { t: at, z }, alive));
                }
                let item = (n, Ban { t: at, z }, alive);
                if best.is_none_or(|old| item > old) {
                    best = Some(item)
                }
            }
        }
        if enter {
            counts[j] += 1;
            held += 1;
            alive |= 1 << j;
        } else {
            counts[j] -= 1;
            held -= 1;
            if counts[j] == 0 {
                alive &= !(1 << j)
            }
        }
        last = t;
    }
    best.map(|(_, ban, mask)| (ban, mask))
}

/// Solve one actor at a time, temporarily booking its result. On return the
/// room is unchanged and the caller can decide whether to take the offer.
fn serial(
    room: &mut Room,
    needs: &[Need],
    budget: i32,
    work: &mut Context<'_>,
) -> Option<Vec<Path>> {
    let mut order: Vec<_> = (0..needs.len()).collect();
    let floor: i32 = needs.iter().map(Need::floor).sum();
    for _ in 0..work.config.trials {
        work.rng.shuffle(&mut order);
        let mut slack = budget - floor;
        let mut chosen = Vec::with_capacity(needs.len());
        for &idx in &order {
            let need = &needs[idx];
            let Some(p) = need.plan(room, slack + need.floor(), &[], work) else {
                break;
            };
            slack -= p.cost() - need.floor();
            room.book(p.cells(), false);
            chosen.push((idx, p));
        }
        for (_, path) in &chosen {
            room.book(path.cells(), true)
        }
        if chosen.len() == needs.len() {
            work.stats.promising += 1;
            chosen.sort_unstable_by_key(|row| row.0);
            return Some(chosen.into_iter().map(|(_, p)| p).collect());
        }
    }
    None
}

pub fn solve(
    room: &mut Room,
    needs: &[Need],
    budget: i32,
    work: &mut Context<'_>,
) -> Option<Vec<Path>> {
    let reserve = work.config.resolver == "pin";
    let grouped = reserve || work.config.resolver == "color";
    if !grouped && work.config.resolver != "cbs" {
        let q = serial(room, needs, budget, work);
        if q.is_some() || work.config.resolver == "serial" {
            return q;
        }
    }
    let mut root = Vec::with_capacity(needs.len());
    let mut total = 0;
    let mut floor: i32 = needs.iter().map(Need::floor).sum();
    for need in needs {
        floor -= need.floor();
        let q = need.plan(room, budget - total - floor, &[], work)?;
        total += q.cost();
        root.push(q);
    }
    let empty = vec![Vec::<Ban>::new(); needs.len()];
    if grouped {
        total = crate::color::fit(
            room,
            needs,
            &mut root,
            &empty,
            budget,
            work.config.loss,
            work.stats,
        )?;
    }
    work.stats.promising += 1;
    let mut nodes = vec![(root, empty)];
    let mut cache: Vec<Vec<(Vec<Ban>, Path)>> = vec![Vec::new(); needs.len()];
    let mut seen = HashSet::new();
    let mut pending = BinaryHeap::new();
    pending.push(Reverse((total, 0usize)));
    for _ in 0..work.config.limit {
        let Reverse((cost, index)) = pending.pop()?;
        work.stats.nodes += 1;
        let (paths, bans) = nodes[index].clone();
        let Some((ban, mut mask)) = conflict(room, &paths, work.config.mode) else {
            return Some(paths);
        };
        if reserve {
            // Fix a mutually compatible set of tree paths before exact term
            // assignment. A feasible result can cost more than the node's
            // lower bound, but it meets the target already.
            let trees: Vec<_> = paths
                .iter()
                .filter(|p| matches!(p, Path::Tree(_)))
                .cloned()
                .collect();
            if conflict(room, &trees, 0).is_none() {
                for tree in &trees {
                    room.book(tree.cells(), false);
                }
                let mut placed = paths.clone();
                let found = crate::color::fit(
                    room,
                    needs,
                    &mut placed,
                    &bans,
                    budget,
                    work.config.loss,
                    work.stats,
                );
                for tree in &trees {
                    room.book(tree.cells(), true);
                }
                if found.is_some() {
                    return Some(placed);
                }
            }
        }
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let challenge = needs[j].canonical(ban);
            let mut next = bans.clone();
            let Err(pos) = next[j].binary_search(&challenge) else {
                continue;
            };
            next[j].insert(pos, challenge);
            if !seen.insert(next.clone()) {
                continue;
            }
            if grouped && matches!(needs[j], Need::Term { .. }) {
                let mut child = paths.clone();
                if let Some(price) = crate::color::fit(
                    room,
                    needs,
                    &mut child,
                    &next,
                    budget,
                    work.config.loss,
                    work.stats,
                ) {
                    pending.push(Reverse((price, nodes.len())));
                    nodes.push((child, next));
                }
                continue;
            }
            let paid = cost - paths[j].cost();
            let q = if let Some((_, path)) = cache[j].iter().find(|row| row.0 == next[j]) {
                if path.cost() > budget - paid {
                    continue;
                }
                path.clone()
            } else {
                let Some(path) = needs[j].plan(room, budget - paid, &next[j], work) else {
                    continue;
                };
                cache[j].push((next[j].clone(), path.clone()));
                path
            };
            let mut child = paths.clone();
            pending.push(Reverse((paid + q.cost(), nodes.len())));
            child[j] = q;
            nodes.push((child, next));
        }
    }
    work.stats.capped += usize::from(!pending.is_empty());
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_way_conflict() {
        let mut room = Room::new(4, 300);
        let gap = Cell {
            z: 2,
            a: 115,
            b: 165,
        };
        room.change(gap, false);
        let mut paths = [
            Path::Term(Cell { z: 2, a: 0, b: 155 }, 2),
            Path::Term(
                Cell {
                    z: 2,
                    a: 60,
                    b: 172,
                },
                2,
            ),
            Path::Term(
                Cell {
                    z: 2,
                    a: 44,
                    b: 220,
                },
                2,
            ),
        ];
        for (m, t) in [115, 154, 135].into_iter().enumerate() {
            assert_eq!(conflict(&room, &paths, m), Some((Ban { z: 2, t }, 7)));
            assert_eq!(conflict(&room, &paths[..2], m), None);
        }
        paths[1] = Path::Term(
            Cell {
                z: 3,
                a: 100,
                b: 200,
            },
            3,
        );
        assert!(conflict(&room, &paths, 0).is_none());
    }
}
