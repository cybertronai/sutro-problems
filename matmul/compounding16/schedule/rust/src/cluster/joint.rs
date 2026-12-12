//! Jointly place the partial sums of up to four outputs. The event order
//! is a hypothesis, with adjustable addition times. Each history keeps a
//! sorted multiset of tiers for each output. A write is charged at birth
//! because every arithmetic value has exactly one read, including outputs.
use super::*;
use crate::gaps::Event;
use std::cmp::{max, min};

type Key = [u32; 4];
const W: usize = 5;
const MAX_LIVE: usize = 6;
fn tier(key: u32, i: usize) -> usize {
    ((key >> (W * i)) & 31) as usize
}
fn remove(key: u32, i: usize) -> u32 {
    let low = (1u32 << (i * W)) - 1;
    (key & low) | ((key >> W) & !low)
}
fn insert(key: u32, k: usize) -> u32 {
    let mut i = 0;
    while i < MAX_LIVE && tier(key, i) != 0 && tier(key, i) < k {
        i += 1;
    }
    let low = (1u32 << (i * W)) - 1;
    (key & low) | ((key & !low) << W) | ((k as u32) << (i * W))
}

struct Stage {
    time: usize,
    who: usize,
    add: bool,
    old: usize,
    gate: Slots,
    own: Slots,
    cap: i32,
    tie: u32,
}

fn meet(a: &mut Slots, b: &Slots) {
    for k in 0..K {
        a[k] = a[k].min(b[k]);
    }
}

/// Choose a cut that can hold the old pair of operands through the
/// addition and the old destination afterwards. If no such cut exists,
/// prefer a short local deficit. The beam can still choose other tiers.
fn timing_cut(
    room: &[Slots],
    prior: usize,
    lo: usize,
    hi: usize,
    tiers: [usize; 3],
    radius: usize,
) -> usize {
    let [a, b, z] = tiers;
    let base = prior.clamp(lo, hi);
    let first = lo.max(base.saturating_sub(radius));
    let last = hi.min(base + radius);
    let mut penalty = room[first..=last].iter().filter(|row| row[z] <= 0).count() as i32;
    let mut best = (i32::MAX, usize::MAX, base);
    for (i, row) in room[first..=last].iter().enumerate() {
        let t = first + i;
        penalty += i32::from(row[a] <= 0) + i32::from(row[b] <= i8::from(a == b));
        best = best.min((penalty, t.abs_diff(base), t));
        penalty -= i32::from(row[z] <= 0);
    }
    best.2
}

fn stages(
    c: &Timeline,
    p: &Problem,
    room: &[Slots],
    budget: i32,
    cfg: &Config,
    rng: &mut Ties,
) -> Option<Vec<Stage>> {
    let mut stages = Vec::with_capacity(p.positions.len() * 31);
    for (j, slot) in p.positions.iter().enumerate() {
        let products = &p.products[j];
        let (mut muls, mut adds, mut last) = (0, 0, 0);
        for &v in c.dots[slot.dot].nodes.iter().rev() {
            let op = c.p.ops[v - INPUTS];
            let add = op.code == Code::Add;
            let time = if add {
                let prior = (v - INPUTS + 1) * c.scale;
                let lo = products[muls - 1];
                let hi = products.get(muls).map_or(room.len() - 1, |&x| x - 1);
                let earliest = products[adds + 1];
                let t = match cfg.timing {
                    0 => max(prior, lo),
                    1 => prior.clamp(lo, hi),
                    2 => lo,
                    3 => earliest,
                    4 => hi,
                    5 => max(earliest, prior),
                    6 => lo + rng.below(hi - lo + 1),
                    8 => (lo + prior.saturating_sub(c.dots[slot.dot].products[muls - 1])).min(hi),
                    9 => (prior.clamp(lo, hi) + lo) / 2,
                    10 => timing_cut(
                        room,
                        prior,
                        lo,
                        hi,
                        [c.p.tiers[op.a], c.p.tiers[op.b], c.p.tiers[v]],
                        cfg.radius * c.scale,
                    ),
                    11 => {
                        let earliest_cut = earliest.max(prior.saturating_sub(cfg.radius * c.scale));
                        earliest_cut + rng.below(prior.max(earliest) - earliest_cut + 1)
                    }
                    _ => {
                        if rng.below(2) == 0 {
                            lo
                        } else {
                            prior.clamp(lo, hi)
                        }
                    }
                };
                adds += 1;
                last = max(last, t);
                last
            } else {
                let t = products[muls];
                muls += 1;
                t
            };
            stages.push(Stage {
                time,
                who: j,
                add,
                old: c.p.tiers[v],
                gate: [i8::MAX; K],
                own: [0; K],
                cap: 0,
                tie: rng.tie() as u32,
            });
        }
    }
    // Products happen before inserted additions. At equal cuts use the
    // renderer's stable owner and merge order.
    stages.sort_by_key(|s| (s.time, s.add, s.who));
    let mut until = room.len();
    let mut hold = [[i8::MAX; K]; 4];
    let mut remainder = budget;
    for s in stages.iter_mut().rev() {
        for slots in &room[s.time..until] {
            meet(&mut s.gate, slots);
        }
        for row in &mut hold[..p.positions.len()] {
            meet(row, &s.gate);
        }
        s.own = hold[s.who];
        s.cap = remainder;
        let minimum = (1..=cfg.top).find(|&k| s.own[k] > 0)?;
        remainder -= minimum as i32;
        if remainder < 0 {
            return None;
        }
        if s.add {
            hold[s.who] = [i8::MAX; K];
        }
        until = s.time + usize::from(s.add);
    }
    Some(stages)
}

#[derive(Clone, Copy)]
struct History {
    state: Key,
    cost: i32,
    from: usize,
    action: Event,
    tie: u32,
}
impl History {
    fn root() -> Self {
        Self {
            state: [0; 4],
            cost: 0,
            from: 0,
            action: Event::default(),
            tie: 0,
        }
    }
}

struct Layer<'a> {
    cfg: &'a Config,
    stage: &'a Stage,
    all: &'a mut Vec<History>,
}
impl Layer<'_> {
    fn write(&mut self, mut state: Key, price: i32, from: usize, left: usize, right: usize) {
        let s = self.stage;
        let before = state[s.who];
        let mut free = s.gate;
        let mut own = s.own;
        for (i, &word) in state.iter().enumerate().take(self.cfg.arity) {
            let mut active = word;
            while active != 0 {
                let k = (active & 31) as usize;
                free[k] -= 1;
                if free[k] < 0 {
                    return;
                }
                if i == s.who {
                    own[k] -= 1;
                    if own[k] < 0 {
                        return;
                    }
                }
                active >>= W;
            }
        }
        let mut count = 0;
        for k in 1..=self.cfg.top {
            let cost = price + k as i32;
            if cost > s.cap {
                break;
            }
            if free[k] <= 0 || own[k] <= 0 {
                continue;
            }
            if count >= self.cfg.choices && s.old != k {
                continue;
            }
            count += 1;
            state[s.who] = insert(before, k);
            let tie = state.iter().fold(s.tie, |h, &v| {
                h.rotate_left(7).wrapping_add(v).wrapping_mul(0x9e3779b9)
            });
            self.all.push(History {
                state,
                cost,
                from,
                action: Event {
                    at: s.time,
                    left: left as u8,
                    right: right as u8,
                    tier: k as u8,
                },
                tie,
            });
        }
    }
    fn expand(&mut self, prev: &History, from: usize, live: usize) {
        let s = self.stage;
        if !s.add {
            self.write(prev.state, prev.cost, from, 0, 0);
        } else {
            let pending = prev.state[s.who];
            for i in 0..live - 1 {
                let a = tier(pending, i);
                if i > 0 && a == tier(pending, i - 1) {
                    continue;
                }
                for j in i + 1..live {
                    let b = tier(pending, j);
                    if j > i + 1 && b == tier(pending, j - 1) {
                        continue;
                    }
                    let mut state = prev.state;
                    state[s.who] = remove(remove(pending, j), i);
                    self.write(state, prev.cost, from, a, b);
                }
            }
        }
    }
}

pub(super) fn solve(
    c: &Timeline,
    p: &Problem,
    room: &[Slots],
    budget: i32,
    cfg: &Config,
    rng: &mut Ties,
    stats: &mut Stats,
) -> Option<Vec<Plan>> {
    stats.joint_calls += 1;
    let steps = stages(c, p, room, budget, cfg, rng)?;
    let mut history = Vec::with_capacity(steps.len() + 1);
    history.push(vec![History::root()]);
    let mut live = [0usize; 4];
    let mut pool = Vec::with_capacity(cfg.joint * 6);
    for s in &steps {
        let width = live[s.who];
        if s.add && width < 2 || !s.add && width >= MAX_LIVE {
            return None;
        }
        live[s.who] = if s.add { width - 1 } else { width + 1 };
        pool.clear();
        let prior = history.last().unwrap();
        stats.joint_states += prior.len() as u64;
        let mut layer = Layer {
            cfg,
            stage: s,
            all: &mut pool,
        };
        for (i, last) in prior.iter().enumerate() {
            layer.expand(last, i, width);
        }
        stats.joint_moves += pool.len() as u64;
        if pool.is_empty() {
            return None;
        }
        pool.sort_unstable_by_key(|s| (s.cost, s.tie, s.state));
        let mut kept = Vec::with_capacity(min(pool.len(), cfg.joint));
        for (j, h) in pool.iter().enumerate() {
            if j > 0 && h.state == pool[j - 1].state
                || kept.iter().any(|q: &History| q.state == h.state)
            {
                continue;
            }
            if kept.len() == cfg.joint {
                stats.joint_pruned += 1;
                break;
            }
            kept.push(*h);
        }
        history.push(kept);
    }
    let mut result = vec![
        Plan {
            cost: 0,
            events: vec![]
        };
        cfg.arity
    ];
    let mut i = 0;
    for (line, s) in history.iter().skip(1).zip(&steps).rev() {
        let q = &line[i];
        let plan = &mut result[s.who];
        plan.cost += q.action.tier as i32;
        plan.events.push(q.action);
        i = q.from;
    }
    for q in &mut result {
        q.events.reverse();
    }
    stats.joint_success += 1;
    Some(result)
}
