//! Joint prices and reduction inputs on two tiers. Each arithmetic
//! value is read once. For a fixed output, carry the *number* of
//! currently live cheap partials through its local birth/death events.
//! This is an ordinary min-cost flow because each event changes that
//! inventory by one unit. Departures precede arrivals at the same time.
pub mod aliases;
use super::restore::Network;
use crate::{Trace, T};
use sutro16::{Code, Program};

const RAW: usize = 256;
const FIXED: usize = RAW + crate::N;
type Life = (usize, usize, usize);
#[derive(Clone, Copy, Debug)]
struct Item {
    id: usize,
    start: usize,
    end: usize,
    reads: usize,
    old: usize,
    dot: usize,
    reward: i64,
}
#[derive(Clone, Debug)]
pub struct Plan {
    pub pair: (usize, usize),
    pub edits: Vec<(usize, usize)>,
    /// Replace the unique use of the first SSA value with the second.
    /// These substitutions are simultaneous.
    pub reads: Vec<(usize, usize)>,
    pub savings: i32,
}
impl Plan {
    pub fn changes(&self) -> usize {
        self.edits.len() + self.reads.len()
    }
    /// Apply to the same graph from which the assignment was derived.
    pub fn apply(&self, p: &mut Program) {
        for &(id, z) in &self.edits {
            p.tiers[id] = z
        }
        if self.reads.is_empty() {
            return;
        }
        let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
        for &(a, b) in &self.reads {
            map[a] = b
        }
        for op in &mut p.ops {
            op.a = map[op.a];
            if op.code != Code::Copy {
                op.b = map[op.b]
            } else {
                op.b = op.a;
            }
        }
        for u in &mut p.outputs {
            *u = map[*u]
        }
    }
}

fn next(r: &mut u64) -> usize {
    *r = r
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*r >> 32) as usize
}
fn gather(
    tiers: &[usize],
    tags: &[u32],
    life: &[Life],
    pair: (usize, usize),
    mut reward: impl FnMut(usize, usize) -> i64,
) -> Option<Vec<Item>> {
    let mut vars = vec![];
    for (id, &old) in tiers.iter().enumerate() {
        if old != pair.0 && old != pair.1 {
            continue;
        }
        let (start, end, reads) = life[id];
        if start >= end {
            return None;
        }
        let dot = if tags[id] >> 31 == 0 && reads == 1 {
            (tags[id] >> 16) as usize
        } else {
            FIXED
        };
        if dot >= RAW && dot != FIXED {
            return None;
        }
        vars.push(Item {
            id,
            start,
            end,
            reads,
            old,
            dot,
            reward: reward(id, old),
        });
    }
    Some(vars)
}

/// Track only blocks with several overlapping lifetimes and at least
/// two distinct consumption times. The other intervals are fixed.
fn pools(vars: &mut [Item]) {
    let mut bins: [Vec<usize>; 256] = std::array::from_fn(|_| vec![]);
    for (i, v) in vars.iter().enumerate() {
        if v.dot < RAW {
            bins[v.dot].push(i)
        }
    }
    for ids in bins {
        let mut at = 0;
        while at < ids.len() {
            let begin = at;
            let first = vars[ids[begin]].end;
            let mut last = first;
            let mut choice = false;
            while at < ids.len() && vars[ids[at]].start < last {
                let end = vars[ids[at]].end;
                choice |= end != first;
                last = last.max(end);
                at += 1;
            }
            if !choice {
                for &i in &ids[begin..at] {
                    vars[i].dot = FIXED
                }
            }
        }
    }
}

// Order events by tick, then departures, global time, arrivals.
const STRIDE: usize = 2048;
fn tick(t: usize) -> usize {
    t * STRIDE + FIXED
}
fn enter(v: Item) -> usize {
    tick(v.start) + 1 + v.dot
}
fn leave(v: Item) -> usize {
    tick(v.end) - FIXED + v.dot
}
#[derive(Clone, Copy)]
struct Event {
    node: usize,
    id: usize,
    arrival: bool,
    arc: (usize, usize),
}

fn solve(vars: Vec<Item>, pair: (usize, usize), seed: u64, rotate: bool) -> Option<Plan> {
    allocate(vars, pair, seed, rotate, None).map(|p| p.prices)
}
fn allocate(
    mut vars: Vec<Item>,
    pair: (usize, usize),
    mut seed: u64,
    rotate: bool,
    aliases: Option<&aliases::Uses<'_>>,
) -> Option<aliases::Plan> {
    let (a, b) = pair;
    if a == 0 || a >= b || b >= T {
        return None;
    }
    let mut plan = aliases::Plan::from(Plan {
        pair,
        edits: vec![],
        reads: vec![],
        savings: 0,
    });
    if vars.is_empty() {
        return Some(plan);
    }
    pools(&mut vars);
    let mut times = Vec::with_capacity(2 * vars.len());
    let mut scale = 1;
    for &v in &vars {
        times.extend([tick(v.start), tick(v.end)]);
        if v.dot < FIXED {
            times.extend([enter(v), leave(v)])
        }
        scale += v.reward.abs();
    }
    times.sort_unstable();
    times.dedup();
    let node = |key| times.binary_search(&key).unwrap();
    let mut graph = Network::new(times.len());
    let mut demand = vec![0i32; times.len()];
    let mut births = vec![];
    let mut events = vec![vec![]; if aliases.is_some() { FIXED } else { RAW }];
    for &v in &vars {
        let (l, r) = (node(tick(v.start)), node(tick(v.end)));
        demand[l] += 1;
        demand[r] -= 1;
        // A dynamic input gets one guaranteed terminal read. Other
        // reads earn a credit on the first unit of its local inventory.
        let reads = if v.dot == FIXED { v.reads } else { 1 };
        let gap = if aliases.is_some() { b - a } else { 1 };
        let cost = -((reads * gap) as i64) * scale - v.reward;
        let high = if v.dot == FIXED { r } else { node(enter(v)) };
        let j = graph.connect(l, high, cost, 1);
        births.push((l, j));
        if v.dot < FIXED {
            let low = node(leave(v));
            let k = graph.connect(low, r, 0, 1);
            events[v.dot].extend([
                Event {
                    node: high,
                    id: v.id,
                    arrival: true,
                    arc: (l, j),
                },
                Event {
                    node: low,
                    id: v.id,
                    arrival: false,
                    arc: (low, k),
                },
            ]);
        }
    }
    // A unit on a local path must occupy a live partial at every cut.
    // The upper bound also leaves enough values for expensive reads.
    for (dot, e) in events.iter_mut().enumerate() {
        if e.is_empty() {
            continue;
        }
        let mut visits = aliases.map_or(&[][..], |s| s.visits(dot));
        e.sort_unstable_by_key(|v| (v.node, v.id));
        let (mut last, mut carried) = (0, 0usize);
        for x in e {
            let extra = aliases::take(&mut visits, times[x.node]);
            if carried != 0 && x.node != last {
                let credit = extra.iter().map(|u| u.credit(pair)).sum::<usize>();
                if credit > 0 {
                    graph.connect(last, x.node, -(credit as i64) * scale, 1);
                }
                let remaining = carried - usize::from(credit > 0);
                if remaining > 0 {
                    graph.connect(last, x.node, 0, remaining);
                }
            }
            if x.arrival {
                carried += 1
            } else {
                carried = carried.checked_sub(1)?
            }
            last = x.node;
        }
        if carried != 0 {
            return None;
        }
    }
    let mut free = (2 * a + 2 * b - 2) as i32;
    let mut prev = None;
    for (i, &time) in times.iter().enumerate() {
        if time % STRIDE != FIXED {
            continue;
        }
        if let Some(j) = prev {
            if free > 0 {
                graph.connect(j, i, 0, free as usize);
            }
        }
        free -= demand[i];
        if free < 0 {
            return None;
        }
        prev = Some(i);
    }
    if !graph.fill(2 * a - 1) {
        return None;
    }
    for (v, arc) in vars.iter().zip(births) {
        let tier = if graph.full(arc) { a } else { b };
        if v.old != tier {
            plan.prices.edits.push((v.id, tier));
            plan.prices.savings += (v.old as i32 - tier as i32) * v.reads as i32;
        }
    }
    // Decode the two inventory counts into distinct producers. Equal
    // output labels and exactly one consumer per producer suffice.
    for (dot, e) in events.iter().enumerate() {
        if e.is_empty() {
            continue;
        }
        let mut visits = aliases.map_or(&[][..], |s| s.visits(dot));
        let mut live = [vec![], vec![]];
        for v in e {
            let extra = aliases::take(&mut visits, times[v.node]);
            if !extra.is_empty() && live.iter().any(|q| !q.is_empty()) {
                for u in extra {
                    u.read(&live, pair, &mut plan)
                }
            }
            let available = &mut live[usize::from(graph.full(v.arc))];
            if v.arrival {
                available.push(v.id);
            } else {
                if available.is_empty() {
                    return None;
                }
                let at = if rotate {
                    let i = next(&mut seed) % available.len();
                    (i + usize::from(available[i] == v.id)) % available.len()
                } else {
                    available.iter().position(|&id| id == v.id).unwrap_or(0)
                };
                let producer = available.swap_remove(at);
                if producer != v.id {
                    if dot < RAW {
                        plan.prices.reads.push((v.id, producer))
                    } else {
                        plan.operands
                            .push((times[v.node] / STRIDE - 1, v.id, producer))
                    }
                }
            }
        }
        if live.iter().any(|q| !q.is_empty()) {
            return None;
        }
    }
    if let Some(raw) = aliases {
        raw.account(&mut plan)
    }
    Some(plan)
}

/// Minimize the full bill. A nonempty weights slice gives one secondary
/// preference per SSA birth for placement in the cheaper tier. The empty
/// slice maximizes price changes among all primary minima.
pub fn ranked(t: &Trace<'_>, a: usize, b: usize, weights: &[i16], seed: u64) -> Option<Plan> {
    if !weights.is_empty() && weights.len() != t.tags.len() {
        return None;
    }
    let vars = gather(&t.p.tiers, &t.tags, &t.live, (a, b), |id, z| {
        if weights.is_empty() {
            if z == a {
                -1
            } else {
                1
            }
        } else {
            weights[id] as i64
        }
    })?;
    solve(vars, (a, b), seed, true)
}

/// Reallocate a pair whose members may initially exceed their separate
/// capacities. Keep each raw use and the instruction order. Return the
/// total number of changed prices and rewired reads. Tie zero favors
/// retaining incumbent prices. Tie one samples random weights, and
/// larger values favor price changes. Only the two chosen tiers must
/// fit after the pass. Call Program::verify after all pairs are fixed.
pub fn assign(
    p: &mut Program,
    a: usize,
    b: usize,
    mut seed: u64,
    tie: usize,
) -> Result<usize, String> {
    let tags = p.tags()?;
    let vars = gather(&p.tiers, &tags, &p.lives(), (a, b), |_, z| {
        let bits = next(&mut seed) as i64;
        let sign = if z == a { 1 } else { -1 };
        match tie {
            0 => sign,
            1 => 15 - bits % 31,
            _ => -(8 + bits % 8) * sign,
        }
    })
    .ok_or("unsupported lifetime in paired assignment")?;
    let hit = solve(vars, (a, b), seed, tie != 0).ok_or("infeasible paired assignment")?;
    let before = p.score();
    hit.apply(p);
    if p.score() as i32 + hit.savings != before as i32 {
        return Err("paired assignment cost mismatch".into());
    }
    Ok(hit.changes())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn value(
        vars: &[Item],
        pair: (usize, usize),
        early: &[bool],
        ends: &[usize],
    ) -> Option<(i32, i64)> {
        let mut saved = 0;
        let mut preference = 0;
        let mut demand = [[0usize; 2]; 12];
        for (i, v) in vars.iter().enumerate() {
            let z = if early[i] { pair.0 } else { pair.1 };
            let k = usize::from(!early[i]);
            if ends[i] <= v.start {
                return None;
            }
            for slot in &mut demand[v.start..ends[i]] {
                slot[k] += 1;
                if slot[k] >= 2 * z {
                    return None;
                }
            }
            saved += (v.old as i32 - z as i32) * v.reads as i32;
            if early[i] {
                preference += v.reward
            }
        }
        Some((saved, preference))
    }
    fn brute(
        vars: &[Item],
        pair: (usize, usize),
        ends: &mut [usize],
        i: usize,
        used: usize,
    ) -> Option<(i32, i64)> {
        if i == vars.len() {
            let mut best = None;
            let mut mask = [false; 8];
            for v in 0..1 << vars.len() {
                for (j, m) in mask.iter_mut().enumerate() {
                    *m = (v >> j) & 1 != 0
                }
                best = best.max(value(vars, pair, &mask, ends));
            }
            return best;
        }
        let mut best = None;
        for (j, v) in vars.iter().enumerate() {
            if used >> j & 1 == 0
                && v.dot == vars[i].dot
                && (v.dot != FIXED || i == j)
                && vars[i].start < v.end
            {
                ends[i] = v.end;
                best = best.max(brute(vars, pair, ends, i + 1, used | 1 << j));
            }
        }
        best
    }
    #[test]
    fn exact_against_matchings_and_assignments() {
        let mut r = 42;
        let mut witnesses = 0;
        for _ in 0..280 {
            let pair = (1, 2 + next(&mut r) % 2);
            let mut vars = vec![];
            for _ in 0..3 + next(&mut r) % 5 {
                let start = next(&mut r) % 5;
                let dot = [1, 1, 2, FIXED, FIXED][next(&mut r) % 5];
                vars.push(Item {
                    id: 0,
                    start,
                    end: start + 1 + next(&mut r) % 5,
                    old: if next(&mut r) & 1 == 1 {
                        pair.0
                    } else {
                        pair.1
                    },
                    dot,
                    reads: if dot == FIXED {
                        1 + next(&mut r) % 4
                    } else {
                        1
                    },
                    reward: (next(&mut r) % 19) as i64 - 9,
                });
            }
            vars.sort_by_key(|v| v.start);
            for (j, v) in vars.iter_mut().enumerate() {
                v.id = j
            }
            let expected = brute(&vars, pair, &mut [0; 8], 0, 0);
            let actual = solve(vars.clone(), pair, r, true).map(|p| {
                let mut early = vars.iter().map(|v| v.old == pair.0).collect::<Vec<_>>();
                let mut ends = vars.iter().map(|v| v.end).collect::<Vec<_>>();
                for (id, z) in p.edits {
                    early[id] = z == pair.0
                }
                let mut from = vec![];
                let mut to = vec![];
                for (a, b) in p.reads {
                    assert_eq!(vars[a].dot, vars[b].dot);
                    assert_ne!(vars[a].dot, FIXED);
                    ends[b] = vars[a].end;
                    from.push(a);
                    to.push(b);
                }
                from.sort_unstable();
                to.sort_unstable();
                assert_eq!(from, to);
                from.dedup();
                assert_eq!(from.len(), to.len());
                witnesses += usize::from(!from.is_empty());
                let score = value(&vars, pair, &early, &ends).unwrap();
                assert_eq!(score.0, p.savings);
                score
            });
            assert_eq!(expected, actual, "{pair:?} {vars:?}");
        }
        assert!(witnesses > 10);
    }
}
