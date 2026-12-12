//! Schedule the neighborhood of a forced move. A visited subset fixes
//! all live ranges at the current cut when tiers are unchanged. Keep one
//! order per subset, favoring fewer conflicts and cheaper repairs.
use super::{Motion, Room, Settings, Trace, N};
use std::collections::HashMap;
use sutro16::Code;
use sutro_copy_search::Mt;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Order {
    pub lo: usize,
    pub n: usize,
    pub seq: [u8; 32],
    pub tiers: [u8; 32],
}
#[derive(Clone, Copy, Default)]
struct Task {
    deps: u32,
    users: [u32; 2],
    release: [usize; 2],
    tier: usize,
    weight: usize,
    local: [u8; 2],
    relay: bool,
    dynamic: bool,
}
#[derive(Clone, Copy, Default)]
struct Node {
    mask: u32,
    room: Room,
    order: Order,
    violations: i32,
    score: i32,
    paid: i32,
    live: [u8; 32],
}
impl Node {
    fn key(&self) -> (i32, i32, i32, u32) {
        (self.violations, self.paid, self.score, self.mask)
    }
}
pub(super) fn schedule(
    t: &Trace<'_>,
    m: Motion,
    s: &Settings,
    rng: &mut Mt,
    visited: &mut usize,
) -> Option<Order> {
    let (lo, hi) = m.region(t.p, s.margin)?;
    let n = hi - lo + usize::from(m.stage);
    let first = m.at - lo;
    let target = (first as i32 + m.by) as usize;
    let fixed = ((1u32 << m.width) - 1) << first;
    // A deleted copy is represented by a final empty tick so all other
    // SSA ids and exterior cuts remain stable during interval pricing.
    let omitted = m.excise.map(|d| d.at - lo);
    let full = (u32::MAX >> (32 - n)) & !omitted.map_or(0, |i| 1 << i);
    let steps = full.count_ones() as usize;
    let mut tasks = [Task::default(); 32];
    let mut readers = 0u32;
    let mut lines = (lo..hi).map(|i| m.op(t.p, i)).collect::<Vec<_>>();
    let extra = N + hi;
    if let Some(x) = m.incoming() {
        lines.push(sutro16::Op {
            code: Code::Copy,
            a: x,
            b: x,
        });
    } else if m.stage {
        // The extra task computes the original arithmetic. The old
        // definition now publishes that result at its exterior tier.
        lines.push(lines[first]);
        lines[first] = sutro16::Op {
            code: Code::Copy,
            a: extra,
            b: extra,
        };
    }
    let life = |v: usize| {
        if m.stage && v == extra {
            (lo, hi, 1)
        } else {
            t.life[v]
        }
    };
    let tier = |v: usize| {
        if m.stage && v == extra {
            1
        } else {
            m.tier(t, v)
        }
    };

    for (i, op) in lines.iter().enumerate() {
        if omitted == Some(i) {
            continue;
        }
        let mut a = Task {
            tier: tier(lo + i + N),
            dynamic: m.route.is_some_and(|r| r.either(lo + i + N)),
            ..Default::default()
        };
        let (_, last, reads) = life(lo + i + N);
        if s.flex > 0 && last <= hi {
            a.weight = m.feed.map_or(reads, |f| f.count(lo + i + N, reads));
            if let Some(d) = m.excise {
                a.weight = d.count(lo + i + N, reads);
            }
        }
        for (k, v) in [op.a, op.b].into_iter().enumerate() {
            if k == 1 && op.code == Code::Copy {
                break;
            }
            if let Some(r) = m.route.filter(|r| r.either(v)) {
                // Both old inputs are interchangeable within this
                // region. Until the copy, all uses depend only on x.
                if r.src >= lo + N {
                    let j = r.src - lo - N;
                    a.deps |= 1 << j | tasks[j].deps;
                }
                a.relay = true;
                if lo + i != r.at {
                    readers |= 1 << i;
                }
                continue;
            }
            if v >= lo + N {
                let j = v - N - lo;
                a.deps |= 1 << j | tasks[j].deps;
                if s.flex > 0 && life(v).1 <= hi {
                    a.local[k] = 1 + j as u8;
                }
            }
            if life(v).1 <= hi {
                a.release[k] = tier(v);
                for (j, other) in lines.iter().enumerate() {
                    if omitted != Some(j) && (other.a == v || other.b == v) {
                        a.users[k] |= 1 << j
                    }
                }
            }
        }
        tasks[i] = a;
    }
    // A rewritten product can depend on a later capture in the old
    // order. Complete transitive masks after discovering every input.
    if m.stage || m.feed.is_some() || m.rotate.is_some() || m.excise.is_some_and(|d| d.promoted()) {
        for i in 0..n {
            let mask = tasks[i].deps;
            for task in &mut tasks[..n] {
                if task.deps & (1 << i) != 0 {
                    task.deps |= mask;
                }
            }
        }
    }
    let required = tasks[first..first + m.width]
        .iter()
        .fold(0, |bits, t| bits | t.deps)
        & !fixed;
    if required.count_ones() as usize > target {
        return None;
    }
    let mut beam = vec![Node {
        room: m.capacity(t, lo),
        order: Order {
            lo,
            n: hi - lo,
            ..Default::default()
        },
        ..Default::default()
    }];
    let mut next = Vec::<Node>::new();
    let mut index = HashMap::<(u32, [u8; 32]), usize>::new();
    let near = [-3, 0, 1, 6][rng.below(4)];
    let pressure = [-3, 0, 2, 6][rng.below(4)];
    for pos in 0..steps {
        let pinned = (target..target + m.width).contains(&pos);
        let eligible = if pinned {
            1 << (first + pos - target)
        } else {
            full & !fixed
        };
        next.clear();
        index.clear();
        for x in &beam {
            let mut choices = eligible & !x.mask;
            if pos < target {
                let left = required & !x.mask;
                if left.count_ones() as usize == target - pos {
                    choices &= left;
                }
            }
            while choices != 0 {
                let i = choices.trailing_zeros() as usize;
                choices &= choices - 1;
                let item = tasks[i];
                if item.deps & !x.mask != 0 {
                    continue;
                }
                *visited += 1;
                let mut y = *x;
                y.mask |= 1 << i;
                y.order.seq[pos] = i as u8;
                if item.relay {
                    let r = m.route.unwrap();
                    let before = x.mask & (1 << (r.at - lo)) == 0;
                    let boundary = i + lo == r.at;
                    let last = readers & !y.mask == 0;
                    if boundary && last && life(r.dst()).1 <= hi {
                        // Deleting an unused relay is a separate move.
                        continue;
                    }
                    let v = if before { r.src } else { r.dst() };
                    let local = v >= N + lo && life(v).1 <= hi;
                    let z = if local {
                        y.live[v - N - lo] as usize
                    } else {
                        m.tier(t, v)
                    };
                    debug_assert_ne!(z, 0);
                    // The output's demand is known once the boundary
                    // has been selected. Charge it at that point.
                    if before {
                        y.paid += z as i32 - 1;
                    }
                    if life(v).1 <= hi && (boundary || !before && last) {
                        y.room[z] += 1;
                        if local {
                            y.live[v - N - lo] = 0;
                        }
                    }
                }
                for k in 0..2 {
                    if item.release[k] != 0 && item.users[k] & !y.mask == 0 {
                        let tier = if item.local[k] == 0 {
                            item.release[k]
                        } else {
                            let at = item.local[k] as usize - 1;
                            let z = y.live[at];
                            y.live[at] = 0;
                            z as usize
                        };
                        y.room[tier] += 1
                    }
                }
                let fixed = item.weight == 0;
                let range = if fixed {
                    item.tier..item.tier + 1
                } else {
                    1..32
                };
                let mut count = 0;
                for tier in range {
                    if s.flex > 0 && y.room[tier] <= 0 {
                        continue;
                    }
                    if !fixed && count >= s.flex && tier != item.tier {
                        continue;
                    }
                    count += 1;
                    let mut y = y;
                    y.room[tier] -= 1;
                    if !fixed {
                        y.live[i] = tier as u8;
                        y.order.tiers[i] = tier as u8;
                        // The cheapest remaining tier is one. Paying
                        // only the excess compares different subsets
                        // without favoring rows with fewer consumers.
                        if !item.dynamic {
                            y.paid += ((tier - 1) * item.weight) as i32;
                        }
                    }
                    if item.relay && m.route.is_some_and(|r| r.at == i + lo) {
                        let after = (readers & !y.mask).count_ones();
                        y.paid += (tier as i32 - 1) * after as i32;
                    }
                    if s.flex == 0 {
                        for (z, &free) in y.room.iter().enumerate().skip(1) {
                            if free < 0 {
                                let missing = -(free as i32);
                                y.violations += missing * missing * (16 + z.min(8) as i32);
                            }
                        }
                    }
                    y.score += near * pos.abs_diff(i) as i32 + rng.below(32) as i32;
                    y.score -=
                        pressure * (3 * y.room[1] as i32 + 2 * y.room[2] as i32 + y.room[3] as i32);
                    let j = *index.entry((y.mask, y.live)).or_insert(next.len());
                    if j == next.len() {
                        next.push(y)
                    } else if y.key() < next[j].key() {
                        next[j] = y
                    }
                    if count >= s.flex && tier >= item.tier {
                        break;
                    }
                }
            }
        }
        if next.is_empty() {
            return None;
        }
        if next.len() > s.pin {
            next.select_nth_unstable_by_key(s.pin, Node::key);
            next.truncate(s.pin);
        }
        std::mem::swap(&mut beam, &mut next);
    }
    let mut chosen = beam[0];
    if let Some(i) = omitted {
        chosen.order.seq[steps] = i as u8;
    }
    debug_assert_eq!(chosen.room, m.capacity(t, hi));
    Some(chosen.order)
}
