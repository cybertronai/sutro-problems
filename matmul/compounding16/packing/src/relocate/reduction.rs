//! Assignment of partial sums to addition slots at fixed times.
//!
//! Every event supplies one value. Each addition first consumes two
//! older values, and its own result can only feed a later addition.
//! A storage tier is a track with a capacity between consecutive events.
//! Sending one unit from a birth down that track costs the tier number.
//! A feasible integral flow therefore supplies a valid addition tree.
//! At an addition leaving only one live term, that term must be the one
//! just born, so the two sides can be solved independently.

use super::{Cell, Code, Frame, Move, Plan, Room, Rule, SCALE, Z};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
pub(super) struct Event {
    v: usize, // original value ID, not time
    at: usize,
    add: bool,
}
pub(super) struct Block {
    events: Vec<Event>,
    capacity: Vec<[u8; Z + 1]>,
}

struct Edge {
    to: usize,
    rev: usize,
    residual: u8,
    price: i32,
}
struct Network(Vec<Vec<Edge>>);
impl Network {
    fn new(n: usize) -> Self {
        Self((0..n).map(|_| vec![]).collect())
    }
    fn wire(&mut self, a: usize, b: usize, c: u8, price: i32) -> usize {
        let forward = self.0[a].len();
        let backward = self.0[b].len();
        self.0[a].push(Edge {
            to: b,
            rev: backward,
            residual: c,
            price,
        });
        self.0[b].push(Edge {
            to: a,
            rev: forward,
            residual: 0,
            price: -price,
        });
        forward
    }
    fn units(&self, a: usize, j: usize) -> u8 {
        let e = &self.0[a][j];
        self.0[e.to][e.rev].residual
    }
    /// Integral min-cost flow. Reverse arcs can have negative prices.
    /// Each augmenting path includes a unit-capacity source arc.
    fn send(&mut self, source: usize, sink: usize, count: usize, limit: usize) -> Option<usize> {
        let mut d = vec![i32::MAX; self.0.len()];
        let mut prev = vec![(0, 0); d.len()];
        let mut queued = vec![false; d.len()];
        let mut q = VecDeque::with_capacity(d.len());
        let mut total = 0;
        for i in 0..count {
            d.fill(i32::MAX);
            d[source] = 0;
            q.push_back(source);
            queued[source] = true;
            while let Some(a) = q.pop_front() {
                queued[a] = false;
                for (j, e) in self.0[a].iter().enumerate() {
                    if e.residual > 0 && d[a] + e.price < d[e.to] {
                        d[e.to] = d[a] + e.price;
                        prev[e.to] = (a, j);
                        if !queued[e.to] && e.to != sink {
                            q.push_back(e.to);
                            queued[e.to] = true;
                        }
                    }
                }
            }
            if d[sink] == i32::MAX {
                return None;
            }
            // Every augmenting path has one more birth than cancelled
            // births. The marginal cost is nondecreasing from at least 1.
            debug_assert!(d[sink] >= 1);
            total += d[sink] as usize;
            if total + count - i - 1 >= limit {
                return None;
            }
            let mut u = sink;
            while u != source {
                let (a, j) = prev[u];
                let idx = self.0[a][j].rev;
                self.0[u][idx].residual += 1;
                self.0[a][j].residual -= 1;
                u = a;
            }
        }
        Some(total)
    }
}

impl Block {
    pub(super) fn new(events: Vec<Event>, room: &Room) -> Self {
        let mut capacity = vec![];
        let mut live = 1;
        for pair in events.windows(2) {
            let mut row = [0; Z + 1];
            for (z, r) in row.iter_mut().enumerate().skip(1) {
                *r = room.minimum(z, pair[0].at, pair[1].at, live) as u8;
            }
            capacity.push(row);
            if pair[1].add {
                live -= 1
            } else {
                live += 1
            }
        }
        assert_eq!(live, 1);
        Self { events, capacity }
    }
    fn interval(&self, t: usize) -> usize {
        self.events.partition_point(|x| x.at <= t) - 1
    }
    pub(super) fn normalize(&self, t: usize) -> usize {
        self.events[self.interval(t)].at
    }
    pub(super) fn plan(&self, limit: usize, restrictions: &[Rule]) -> Option<Plan> {
        let n = self.capacity.len();
        if n >= limit {
            return None;
        }
        let mut cap = self.capacity.clone();
        for r in restrictions {
            let j = self.interval(r.ban.t);
            cap[j][r.ban.z] = cap[j][r.ban.z].min(r.cap);
        }
        // Common case. Two products, or one product and the previous
        // partial sum, are necessarily consumed by the next addition.
        if n == 2 {
            let mut choices = vec![];
            for z in 1..=Z {
                if cap[0][z] == 0 || cap[1][z] == 0 {
                    continue;
                }
                let Some(b) = (1..=Z).find(|&j| cap[1][j] > u8::from(j == z)) else {
                    continue;
                };
                if z + b < limit {
                    choices.push((z + b, z, b));
                }
            }
            let (cost, a, b) = choices.into_iter().min()?;
            let mut out = Plan {
                cost,
                ..Default::default()
            };
            for (j, z) in [a, b].into_iter().enumerate() {
                let e = self.events[j];
                out.cells.push(Cell {
                    a: e.at,
                    b: self.events[2].at,
                    z,
                });
                out.tiers.push((e.v, z));
                out.links.push((self.events[2].v - 511, j, e.v));
            }
            return Some(out);
        }
        // Two separate ports per interval ensure that reads at the end
        // cannot consume a just-written value from the same instruction.
        let mut net = Network::new(2 + 2 * n);
        let source = 0;
        let sink = 1;
        let mut active = [usize::MAX; Z + 1];
        let mut births = vec![vec![]; n];
        let mut reads = vec![vec![]; n];
        for i in 0..n {
            let at = 2 + 2 * i;
            let read = at + 1;
            net.wire(source, at, 1, 0);
            let add = self.events[i + 1].add;
            if add {
                net.wire(read, sink, 2, 0);
            }
            let mut cheaper = 0;
            for (z, last) in active.iter_mut().enumerate().skip(1) {
                let c = cap[i][z];
                if c == 0 || (cheaper >= n && *last == usize::MAX) {
                    *last = usize::MAX;
                    continue;
                }
                let enter = net.0.len();
                let exit = enter + 1;
                net.0.extend([vec![], vec![]]);
                net.wire(enter, exit, c, 0);
                if *last != usize::MAX {
                    net.wire(*last, enter, c, 0);
                }
                *last = exit;
                // A higher tier can outlive a cheaper one, so keep it
                // unless the entire remaining block fits below it.
                if cheaper < n {
                    let edge = net.wire(at, enter, 1, z as i32);
                    births[i].push((z, at, edge));
                }
                if add {
                    let edge = net.wire(exit, read, 2, 0);
                    reads[i].push((z, exit, edge));
                }
                if cap[i..].iter().all(|row| row[z] > 0) {
                    cheaper += 1;
                }
            }
        }
        let cost = net.send(source, sink, n, limit)?;
        let mut plan = Plan {
            cost,
            ..Default::default()
        };
        let mut stacks: [Vec<(usize, usize)>; Z + 1] = std::array::from_fn(|_| vec![]);
        for i in 0..n {
            let e = self.events[i];
            let z = births[i]
                .iter()
                .find(|&&(_, u, j)| net.units(u, j) > 0)
                .unwrap()
                .0;
            stacks[z].push((e.v, e.at));
            plan.tiers.push((e.v, z));
            let next = self.events[i + 1];
            let mut port = 0;
            for &(tier, u, j) in &reads[i] {
                for _ in 0..net.units(u, j) {
                    let (v, start) = stacks[tier].pop().expect("unmatched flow");
                    plan.cells.push(Cell {
                        a: start,
                        b: next.at,
                        z: tier,
                    });
                    plan.links.push((next.v - 511, port, v));
                    port += 1;
                }
            }
            assert_eq!(port, if next.add { 2 } else { 0 });
        }
        assert_eq!(plan.tiers.iter().map(|x| x.1).sum::<usize>(), plan.cost);
        Some(plan)
    }
}

impl Frame<'_> {
    /// Only reconsider blocks that intersect a change. On either side
    /// retain the nearest untouched single-token boundary.
    pub(super) fn reductions(&self, m: &Move) -> Option<(Vec<Vec<Event>>, Vec<usize>)> {
        let mut affected = m
            .changes
            .iter()
            .map(|x| self.owner[x.0])
            .collect::<Vec<_>>();
        affected.sort_unstable();
        affected.dedup();
        let mut blocks = vec![];
        let mut last_values = vec![];
        for id in affected {
            let times = self.dot.get(id)?;
            let mut lo = usize::MAX;
            let mut hi = 0;
            for &(t, at) in &m.changes {
                if self.owner[t] == id {
                    lo = lo.min(at).min(t * SCALE);
                    hi = hi.max(at).max(t * SCALE);
                }
            }
            let mut events = times
                .iter()
                .map(|&t| Event {
                    v: t + 511,
                    at: m.tick(t),
                    add: self.p.ops[t - 1].code == Code::Add,
                })
                .collect::<Vec<_>>();
            events.sort_unstable_by_key(|e| e.at);
            if events[0].add || events.last()?.v != self.p.outputs[id] {
                return None;
            }
            let mut live = 1;
            let mut first = 0;
            for i in 1..events.len() {
                if events[i].add {
                    if live < 2 {
                        return None;
                    }
                    live -= 1;
                    if live == 1 {
                        if events[i].at >= lo && events[first].at <= hi {
                            blocks.push(events[first..=i].to_vec());
                        }
                        first = i;
                    }
                } else {
                    live += 1
                }
            }
            if live != 1 {
                return None;
            }
            let v = self.p.outputs[id];
            if events.last()?.at != (v - 511) * SCALE {
                last_values.push(v)
            }
        }
        Some((blocks, last_values))
    }
}
pub(super) fn births(block: &[Event]) -> impl Iterator<Item = usize> + '_ {
    block[..block.len() - 1].iter().map(|e| e.v)
}

// Enumerate all active tier choices and all ways to retire two distinct
// terms. This reference has no flow graph and no potential calculations.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::relocate::{Ban, Counters};
    use sutro16::Program;
    use sutro_copy_search::Mt;
    const NONE: usize = usize::MAX / 2;
    fn brute(block: &Block, i: usize, pending: Vec<usize>, k: usize) -> usize {
        if i == block.capacity.len() {
            return if pending.is_empty() { 0 } else { NONE };
        }
        let mut best = NONE;
        for z in 1..=k {
            let mut active = pending.clone();
            active.push(z);
            if active.iter().any(|&v| {
                active.iter().filter(|&&w| v == w).count() > block.capacity[i][v] as usize
            }) {
                continue;
            }
            if !block.events[i + 1].add {
                best = best.min(z + brute(block, i + 1, active, k));
                continue;
            }
            for a in 0..active.len() {
                for b in a + 1..active.len() {
                    let mut row = active.clone();
                    row.remove(b);
                    row.remove(a);
                    best = best.min(z + brute(block, i + 1, row, k));
                }
            }
        }
        best
    }
    #[test]
    fn exact_against_tiny_forests() {
        let mut rng = Mt::native(72341);
        for case in 0..1100 {
            // The final event consumes two values. Its own result
            // belongs to the following block.
            let codes = &[
                vec![false, false, true],
                vec![false, false, false, true, true],
                vec![false, false, false, false, true, true, true],
                vec![true, false, false, true, false, true, true],
            ][case % 4];
            let events = codes
                .iter()
                .enumerate()
                .map(|(i, &add)| Event {
                    add,
                    at: i * 7,
                    v: 512 + i,
                })
                .collect::<Vec<_>>();
            let k = 2 + rng.below(3);
            let mut capacity = vec![[0u8; Z + 1]; events.len() - 1];
            for row in &mut capacity {
                for value in &mut row[1..=k] {
                    *value = rng.below(4) as u8;
                }
            }
            let mut block = Block { events, capacity };
            let mut rules = vec![];
            let i = rng.below(block.capacity.len());
            let z = 1 + rng.below(k);
            let cap = rng.below(2) as u8;
            if case % 3 > 0 {
                rules.push(Rule {
                    ban: Ban { z, t: 7 * i + 3 },
                    cap,
                });
            }
            let actual = block.plan(200, &rules);
            if !rules.is_empty() {
                block.capacity[i][z] = cap.min(block.capacity[i][z]);
            }
            let best = brute(&block, 0, vec![], k);
            assert_eq!(
                actual.as_ref().map(|r| r.cost).unwrap_or(NONE),
                best,
                "case {case}"
            );
            if let Some(plan) = actual {
                assert!(block.plan(plan.cost, &rules).is_none());
                assert_eq!(block.plan(plan.cost + 1, &rules).unwrap().cost, plan.cost);
                for (j, limits) in block.capacity.iter().enumerate() {
                    for z in 1..=k {
                        assert!(
                            plan.cells
                                .iter()
                                .filter(|c| c.z == z && c.a <= 7 * j && 7 * j < c.b)
                                .count()
                                <= limits[z] as usize
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn regroup_and_pack_valid_programs() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let mut frame = Frame::new(&p).unwrap();
        let mut counters = Counters::default();
        for kind in ["product", "coupled", "swap", "exchange", "add"] {
            let mut hits = vec![];
            for rank in (0..4096).step_by(19) {
                let d = if rank % 2 == 0 { 1 } else { -1 };
                let Some(m) = frame.movement(rank, d, kind) else {
                    continue;
                };
                if let Some(hit) = frame.regroup(&m, 2, 18, &mut counters, 2, 1) {
                    if hits.len() < 3 {
                        assert_eq!(
                            frame.apply(&hit).unwrap().verify().unwrap() as i32,
                            62036 + hit.delta
                        );
                    }
                    hits.push(hit)
                }
            }
            let (q, n) = frame.pack(hits, 12, 25).unwrap();
            assert!(n > 0, "{kind}");
            assert!(q.verify().unwrap() <= 62048 && q.emit().is_ok());
        }
    }
}
