//! Time-expanded search over currently available storage tiers.
//!
//! The search retains only cheaper replicas with successively later expiry.
//! It considers transfers at reads or just before the cheapest replica must
//! disappear. Live-replica and per-event transfer caps restrict the search.

use crate::{Ban, Cell, Mt, Room};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const ROOT: usize = usize::MAX;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Replica {
    /// First node is the input itself. Other nodes are copies just after this tick.
    pub at: usize,
    /// Earlier node index, or usize::MAX for the root.
    pub from: usize,
    pub z: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Plan {
    pub cost: i32,
    pub nodes: Vec<Replica>,
    pub edges: Vec<usize>,
    /// Rounded outwards to keep both sides of copies available in their gap.
    pub cells: Vec<Cell>,
}

impl Plan {
    /// Label dominance can discard an earlier replica after preferring a
    /// different live set at equal cost. Remove the entire unused branch,
    /// including the read that created it, before making reservations.
    fn compact(&mut self, req: &[usize]) {
        let mut ends: Vec<_> = self.nodes.iter().map(|n| n.at).collect();
        let mut cost = 0;
        for (&edge, &tick) in self.edges.iter().zip(req) {
            ends[edge] = ends[edge].max(tick);
            cost += self.nodes[edge].z as i32;
        }
        for i in (1..self.nodes.len()).rev() {
            let node = self.nodes[i];
            if ends[i] > node.at {
                ends[node.from] = ends[node.from].max(node.at + 1);
                cost += self.nodes[node.from].z as i32;
            }
        }
        let mut remap = vec![ROOT; ends.len()];
        let mut count = 0;
        for (i, &end) in ends.iter().enumerate() {
            let mut node = self.nodes[i];
            if end <= node.at {
                continue;
            }
            remap[i] = count;
            if i > 0 {
                node.from = remap[node.from];
                assert_ne!(node.from, ROOT)
            }
            self.nodes[count] = node;
            self.cells[count] = Cell {
                z: node.z,
                a: node.at,
                b: end,
            };
            count += 1;
        }
        self.nodes.truncate(count);
        self.cells.truncate(count);
        for e in &mut self.edges {
            *e = remap[*e]
        }
        assert!(cost < self.cost);
        self.cost = cost;
    }
}

#[derive(Clone, Copy)]
struct Step {
    prev: u32,
    event: u32,
    sources: u32,
    added: u32,
    used: usize,
}
#[derive(Clone, Copy)]
struct Label {
    state: u32,
    cover: u32,
    cost: i32,
    copies: i32,
    step: u32,
}

/// Reusable scratch space. One engine is sufficient for a single-threaded search.
pub struct Engine {
    slots: Vec<[u32; 32]>,
    stamps: Vec<u32>,
    generation: u32,
    history: Vec<Step>,
    queue: BinaryHeap<Reverse<usize>>,
    layers: Vec<Vec<Label>>,
    pub visits: u64,
    pub probes: u64,
    pub width: usize,
}

struct Search<'a> {
    e: &'a mut Engine,
    room: &'a Room,
    req: &'a [usize],
    blocked: &'a [Ban],
    horizon: u32,
    live: u32,
    add: u32,
    pref: i32,
    rng: Mt,
    best: i32,
    best_copies: i32,
    goal: u32,
}

impl Engine {
    pub fn new(n: usize) -> Self {
        Self {
            slots: vec![[0; 32]; n + 1],
            stamps: vec![0; n + 1],
            generation: 0,
            history: Vec::new(),
            queue: BinaryHeap::new(),
            layers: vec![Vec::new(); n + 1],
            visits: 0,
            probes: 0,
            width: 0,
        }
    }

    /// Demand times are actual read ticks in increasing order. A replica ends
    /// at a read tick and may be overwritten by that read's destination.
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        room: &Room,
        req: &[usize],
        limit: i32,
        live: usize,
        add: usize,
        pref: i32,
        seed: u32,
        blocked: &[Ban],
    ) -> Option<Plan> {
        assert!(!req.is_empty() && req.len() <= 16);
        let horizon = *req.last().unwrap();
        assert!(
            req[0] >= 1
                && horizon <= room.n
                && horizon < self.slots.len()
                && req.windows(2).all(|p| p[0] < p[1])
        );
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamps.fill(0);
            self.generation = 1;
        }
        self.history.clear();
        self.visits = 0;
        self.probes = 0;
        self.width = 0;
        debug_assert!(self.queue.is_empty());
        Search {
            e: self,
            room,
            req,
            blocked,
            horizon: horizon as u32,
            live: live as u32,
            add: add as u32,
            pref,
            rng: Mt::native(seed),
            best: limit,
            best_copies: i32::MAX,
            goal: NONE,
        }
        .run()
    }
}

#[inline]
fn low(mask: u32) -> usize {
    mask.trailing_zeros() as usize
}

impl Search<'_> {
    #[inline]
    fn refresh(&mut self, t: usize) {
        if self.e.stamps[t] == self.e.generation {
            return;
        }
        let row = &mut self.e.slots[t];
        for (z, v) in row.iter_mut().enumerate().take(self.room.k + 1).skip(1) {
            *v = (self.room.end(z, t) as u32).min(self.horizon);
        }
        for &Ban { t: b, z } in self.blocked {
            if b >= t && b < (row[z] as usize) {
                row[z] = b as u32
            }
        }
        self.e.stamps[t] = self.e.generation;
    }
    #[inline]
    fn frontier(&self, t: usize, mut choices: u32) -> u32 {
        let row = &self.e.slots[t];
        let mut end = t as u32;
        let mut keep = 0;
        while choices != 0 {
            let z = low(choices);
            if row[z] > end {
                end = row[z];
                keep |= 1 << z
            }
            choices &= choices - 1;
        }
        keep
    }
    #[inline]
    fn dominates(&self, t: usize, mask: u32) -> u32 {
        let mut end = t as u32;
        let mut cover = 0;
        for (z, &v) in self.e.slots[t]
            .iter()
            .enumerate()
            .take(self.room.k + 1)
            .skip(1)
        {
            if mask & (1 << z) != 0 {
                end = v
            }
            if v <= end {
                cover |= 1 << z
            }
        }
        cover
    }
    #[inline]
    fn better(&mut self, a: i32, ca: i32, b: i32, cb: i32) -> bool {
        if a != b {
            return a < b;
        }
        if self.pref != 0 && ca != cb {
            return self.pref * ca < self.pref * cb;
        }
        self.rng.next() & 7 == 0
    }

    fn submit(&mut self, action: Step, cost: i32, copies: i32, consumed: usize) {
        self.e.probes += 1;
        if cost > self.best {
            return;
        }
        if consumed == self.req.len() {
            if self.goal == NONE || self.better(cost, copies, self.best, self.best_copies) {
                self.goal = self.e.history.len() as u32;
                self.best = cost;
                self.best_copies = copies;
                self.e.history.push(action);
            }
            return;
        }
        let t = action.event.wrapping_add(1) as usize;
        self.refresh(t);
        let state = self.frontier(t, action.sources | action.added);
        if state == 0 || state.count_ones() > self.live {
            return;
        }
        let z = low(state);
        let bound = cost + z as i32 + (self.req.len() - consumed) as i32 - 1;
        if bound > self.best {
            return;
        }
        let demand = self.req[consumed] - 1;
        let at = demand.min(self.e.slots[t][z] as usize - 1);
        if at < demand && bound + 1 > self.best {
            return;
        }
        for j in 0..self.e.layers[at].len() {
            let l = self.e.layers[at][j];
            if state & !l.cover == 0 && !self.better(cost, copies, l.cost, l.copies) {
                return;
            }
        }
        self.refresh(at);
        let cover = self.dominates(at, state);
        let row = &mut self.e.layers[at];
        if row.is_empty() {
            self.e.queue.push(Reverse(at))
        }
        row.retain(|l| {
            !(l.state & !cover == 0
                && (state == l.state
                    || cost < l.cost
                    || (cost == l.cost && copies * self.pref <= l.copies * self.pref)))
        });
        let mut step = action.prev;
        if action.used != 0 || action.added != 0 {
            step = self.e.history.len() as u32;
            self.e.history.push(action);
        }
        row.push(Label {
            state,
            cover,
            cost,
            copies,
            step,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn branch(
        &mut self,
        l: Label,
        t: usize,
        consumed: usize,
        reading: bool,
        mut rest: u32,
        added: u32,
        count: u32,
        cost: i32,
        cheapest: usize,
    ) {
        let used = if reading { cheapest } else { 0 };
        let paid = cost + used as i32;
        if paid > self.best {
            return;
        }
        self.submit(
            Step {
                prev: l.step,
                event: t as u32,
                sources: l.state,
                added,
                used,
            },
            paid,
            l.copies + count as i32,
            consumed,
        );
        if count >= self.add
            || consumed == self.req.len()
            || cost + cheapest as i32 + i32::from(reading) + (self.req.len() - consumed) as i32
                > self.best
        {
            return;
        }
        while rest != 0 {
            let d = low(rest);
            rest &= rest - 1;
            self.branch(
                l,
                t,
                consumed,
                reading,
                rest,
                added | (1 << d),
                count + 1,
                cost + cheapest as i32,
                d.min(cheapest),
            );
        }
    }

    fn run(&mut self) -> Option<Plan> {
        let all = (1u32 << (self.room.k + 1)) - 2;
        self.refresh(0);
        let mut roots = self.frontier(0, all);
        while roots != 0 {
            let next = 1 << low(roots);
            self.submit(
                Step {
                    prev: NONE,
                    event: NONE,
                    sources: 0,
                    added: next,
                    used: 0,
                },
                0,
                0,
                0,
            );
            roots &= roots - 1;
        }
        let mut consumed = 0;
        while let Some(Reverse(t)) = self.e.queue.pop() {
            while consumed < self.req.len() && self.req[consumed] - 1 < t {
                consumed += 1
            }
            let reading = self.req[consumed] - 1 == t;
            consumed += usize::from(reading);
            let free = self.frontier(t, all);
            let mut labels = std::mem::take(&mut self.e.layers[t]);
            self.e.width = self.e.width.max(labels.len());
            self.e.visits += labels.len() as u64;
            for l in labels.drain(..) {
                self.branch(
                    l,
                    t,
                    consumed,
                    reading,
                    free & !l.cover,
                    0,
                    0,
                    l.cost,
                    low(l.state),
                );
            }
            self.e.layers[t] = labels;
        }
        if self.goal == NONE {
            return None;
        }
        Some(self.reconstruct())
    }

    fn reconstruct(&self) -> Plan {
        let mut route = Vec::new();
        let mut index = self.goal;
        while index != NONE {
            let step = self.e.history[index as usize];
            route.push(step);
            index = step.prev;
        }
        let mut owner = [ROOT; 32];
        let mut plan = Plan {
            nodes: Vec::new(),
            cells: Vec::new(),
            edges: Vec::with_capacity(self.req.len()),
            cost: 0,
        };
        for step in route.into_iter().rev() {
            let mut active = step.sources;
            let mut q = step.added;
            while q != 0 {
                let z = low(q);
                let from = if active == 0 {
                    ROOT
                } else {
                    owner[low(active)]
                };
                let at = if step.event == NONE {
                    0
                } else {
                    step.event as usize
                };
                if from != ROOT {
                    plan.cells[from].b = at + 1;
                    plan.cost += plan.nodes[from].z as i32;
                } else {
                    assert!(plan.nodes.is_empty())
                }
                owner[z] = plan.nodes.len();
                plan.nodes.push(Replica { at, from, z });
                plan.cells.push(Cell { z, a: at, b: at });
                active |= 1 << z;
                q &= q - 1;
            }
            if step.used != 0 {
                let v = owner[step.used];
                let tick = self.req[plan.edges.len()];
                assert_eq!(tick, step.event as usize + 1);
                plan.cells[v].b = tick;
                plan.edges.push(v);
                plan.cost += step.used as i32;
            }
        }
        assert_eq!(plan.edges.len(), self.req.len());
        assert_eq!(plan.cost, self.best);
        if plan.cells.iter().any(|c| c.a >= c.b) {
            plan.compact(self.req)
        }
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn remove_unused_captures() {
        let mut p = Plan {
            nodes: vec![
                Replica {
                    at: 0,
                    from: ROOT,
                    z: 5,
                },
                Replica {
                    at: 3,
                    from: 0,
                    z: 3,
                },
                Replica {
                    at: 4,
                    from: 1,
                    z: 4,
                },
                Replica {
                    at: 6,
                    from: 0,
                    z: 1,
                },
            ],
            edges: vec![0, 3],
            cost: 19,
            cells: vec![Cell { z: 1, a: 0, b: 0 }; 4],
        };
        p.compact(&[1, 10]);
        assert_eq!(p.cost, 11);
        assert_eq!(p.edges, [0, 1]);
        assert_eq!(p.nodes[1].from, 0);
        assert_eq!(
            p.cells,
            [Cell { z: 5, a: 0, b: 7 }, Cell { z: 1, a: 6, b: 10 }]
        );
    }
    #[test]
    fn changing_occupancy() {
        let mut r = Room::new(4, 20);
        let mut e = Engine::new(20);
        let req = [3, 5, 8, 11, 14, 16];
        let base = e.solve(&r, &req, 6, 4, 4, 0, 381, &[]).unwrap();
        assert_eq!(base.cost, 6);
        assert_eq!(base.cells, [Cell { z: 1, a: 0, b: 16 }]);
        let gap = Cell { z: 1, a: 0, b: 4 };
        r.change(gap, false);
        assert!(e.solve(&r, &req, 7, 4, 4, 0, 381, &[]).is_none());
        let plan = e.solve(&r, &req, 20, 4, 4, 0, 381, &[]).unwrap();
        assert_eq!(plan.cost, 9);
        assert_eq!(
            plan.cells,
            [Cell { z: 2, a: 0, b: 5 }, Cell { z: 1, a: 4, b: 16 }]
        );
        r.book(&plan.cells, false);
        r.book(&plan.cells, true);
        r.change(gap, true);
        let blocked = e
            .solve(&r, &req, 20, 4, 4, 0, 381, &[Ban { t: 0, z: 1 }])
            .unwrap();
        assert_eq!(blocked.cost, 8);
    }
}
