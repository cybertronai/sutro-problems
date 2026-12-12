//! Arithmetic values have exactly one user. Replacing a live value by
//! a copy therefore adds the tier of the new destination to the bill.
//! A staged output already owes its final read, so its initial scratch
//! write pays the additional tier and its final move consumes that debt.
use super::*;
use crate::{Group, T};

/// A final result has no further local user. Give it a compatible output
/// slot immediately, or hold it for a later unary copy.
#[inline]
pub(super) fn commit(f: &Fragment, i: usize, v: Node, q: &mut Frontier, direct_product: bool) {
    let g = &f.groups[i];
    let mut write = |mut a: Node, z: u8, hold: bool| {
        a.free[z as usize] -= 1;
        a.step.action.dst = z;
        a.step.action.hold = hold;
        if direct_product {
            a.step.action.prod = z;
        }
        q.add(a)
    };
    let mut remaining = if g.output { v.key.pool } else { 0 };
    if let Some(plan) = f.destinations.as_ref().filter(|v| v.includes(i)) {
        plan.choices(f, &v.key, i, |z, next, extra| {
            if v.free[z as usize] > 0 {
                let mut a = v;
                a.key.pool = next;
                a.cost += extra;
                write(a, z, false);
            }
        });
    } else if remaining == 0 {
        if v.free[g.tier as usize] > 0 {
            write(v, g.tier, false);
        }
    } else {
        let mut used = 0u32;
        while remaining != 0 {
            let slot = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let z = f.groups[slot].tier;
            if used & (1 << z) != 0 || v.free[z as usize] <= 0 {
                continue;
            }
            used |= 1 << z;
            let mut a = v;
            a.key.pool ^= 1 << slot;
            write(a, z, false);
        }
    }
    if v.key.tails & g.relay == 0 {
        return;
    }
    let mut tried = 0;
    for z in 1..T {
        if v.free[z] <= 0 || f.destinations.is_none() && z as u8 == g.tier {
            continue;
        }
        let mut a = v;
        a.cost += z as i32;
        if a.cost > q.cap {
            break;
        }
        a.key.parts[g.start] = z as u8;
        a.free[z] -= 1;
        a.step.action.dst = z as u8;
        a.step.action.hold = true;
        if direct_product {
            a.step.action.prod = z as u8
        }
        q.add(a);
        tried += 1;
        if tried >= q.cfg.choices {
            break;
        }
    }
}

/// Move one unfinished partial before a later multiply or reduction.
/// Sorting equal-tier terms gives the same state and future choices.
fn shift(g: &Group, v: Node, count: usize, track: bool, q: &mut Frontier) {
    let k = g.start;
    let old = &v.key.parts[k..k + count];
    for i in 0..count {
        if i > 0 && old[i - 1] == old[i] {
            continue;
        }
        let mut tried = 0;
        for z in 1..T {
            if v.free[z] <= 0 || z as u8 == old[i] {
                continue;
            }
            let mut a = v;
            a.free[old[i] as usize] += 1;
            a.free[z] -= 1;
            a.key.parts[k + i] = z as u8;
            a.key.parts[k..k + count].sort_unstable();
            a.cost += z as i32;
            if track {
                a.cost += i32::from(a.key.parts[k] == 1) - i32::from(old[0] == 1);
            }
            if a.cost > q.cap {
                continue;
            }
            a.step.action.merge = 1 << i;
            a.step.action.dst = z as u8;
            a.step.action.hold = true;
            q.add(a);
            tried += 1;
            if tried >= q.cfg.choices {
                break;
            }
        }
    }
}
pub(super) fn relay(
    f: &Fragment,
    node: Node,
    prior: usize,
    q: &mut Frontier,
    credit: &Credit,
    i: usize,
) {
    let idx = f.moves[i - f.move_start()];
    let g = &f.groups[idx];
    let pending = g.jobs & node.key.todo != 0;
    let complete = !pending && node.key.tails & (1 << idx) == 0;
    let k = g.start;
    let limit = g.inputs.len() + g.jobs.count_ones() as usize;
    let count = node.key.parts[k..k + limit]
        .iter()
        .take_while(|&&z| z != 0)
        .count();
    let mut v = node;
    v.key.tails ^= 1 << i;
    v.step = Step {
        parent: prior,
        action: Move {
            job: f.size() + i,
            ..Default::default()
        },
    };
    if !complete {
        shift(g, v, count, pending && credit.track, q);
    } else if count == 1 {
        v.free[v.key.parts[k] as usize] += 1;
        v.key.parts[k] = 0;
        v.step.action.merge = 1;
        commit(f, idx, v, q, false);
    } else {
        debug_assert_eq!(count, 0);
        // Consume an unused ticket only once all products are done.
        if node.key.todo == 0 && node.key.tails.trailing_zeros() as usize == i {
            q.add(v)
        }
    }
}
