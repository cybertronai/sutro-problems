//! Reassign private lifetimes inside a fixed instruction order. Each
//! assignment ends at the original final read. Thus the crossing slot
//! change stays constant, but different entry inventories can lead to
//! different costs or make the order impossible.
use crate::{Slots, Trace, N};

const K: usize = 6;
const FRONT: usize = 48;
const LIMIT: usize = 42;

#[derive(Clone, Copy)]
struct Birth {
    shift: usize,
    index: usize,
    tier: i32,
    weight: i32,
    one: bool,
}
#[derive(Clone, Default)]
struct Cut {
    capacity: [i8; K + 1],
    clear: u64,
    birth: Option<Birth>,
}

#[derive(Clone)]
pub(super) struct Table {
    old: [i8; K + 1],
    floor: [i8; K + 1],
    cuts: Vec<Cut>,
    vars: Vec<usize>,
    pub(super) bound: i32,
    pub(super) allowance: i32,
}

#[derive(Clone, Copy, Default)]
struct State {
    // At most eighteen concurrent private intervals. Three bits give
    // the assigned tier in each lane. A zero lane has been released.
    active: u64,
    cost: i32,
    path: u128,
}

#[derive(Default)]
pub(crate) struct Assignments {
    memo: Vec<(u64, Option<State>)>,
}

impl Table {
    pub(super) fn build(t: &Trace<'_>, b: usize, c: usize, limit: i32) -> Option<Self> {
        if limit == 0 || c - b > 120 {
            return None;
        }
        let mut cuts = vec![Cut::default(); c - b + 1];
        for (i, u) in cuts.iter_mut().enumerate() {
            u.capacity.copy_from_slice(&t.free[b + i][..=K]);
        }
        let mut busy = 0u64;
        let mut vars = Vec::new();
        let mut bound = 0;
        for i in 1..=c - b {
            busy &= !cuts[i].clear;
            let v = b + i - 1 + N;
            let (s, e, w) = t.live[v];
            let z = t.p.tiers[v];
            if e > c || z > K || vars.len() >= LIMIT {
                continue;
            }
            debug_assert_eq!(s, b + i);
            let lane = busy.trailing_ones() as usize;
            if lane >= 18 {
                continue;
            }
            let shift = 3 * lane;
            busy |= 1 << lane;
            cuts[e - b].clear |= 1 << lane;
            cuts[i].birth = Some(Birth {
                shift,
                index: vars.len(),
                tier: z as i32,
                weight: w as i32,
                one: e == s + 1,
            });
            vars.push(i - 1);
            bound += (z as i32 - 1) * w as i32;
            for k in &mut cuts[i..e - b] {
                k.capacity[z] += 1
            }
        }
        if vars.is_empty() {
            return None;
        }
        let old = cuts[0].capacity;
        let mut floor = old;
        for cut in &mut cuts {
            for (a, &b) in floor.iter_mut().zip(&cut.capacity) {
                *a = (*a).min(b);
            }
            // Convert the lane mask to a keep mask over packed slots.
            let mut freed = cut.clear;
            cut.clear = u64::MAX;
            while freed != 0 {
                cut.clear &= !(7 << (3 * freed.trailing_zeros()));
                freed &= freed - 1;
            }
        }
        Some(Self {
            old,
            floor,
            cuts,
            vars,
            bound,
            allowance: limit.min(bound),
        })
    }

    fn price(&self, shift: [i8; K + 1]) -> Option<State> {
        let mut current = vec![State::default()];
        let mut next = Vec::<State>::new();
        for v in self.cuts.iter().skip(1) {
            let mut cap = v.capacity;
            for (q, d) in cap.iter_mut().zip(shift) {
                *q += d
            }
            for mut a in current.drain(..) {
                a.active &= v.clear;
                let mut free = cap;
                let mut x = a.active;
                while x != 0 {
                    free[(x & 7) as usize] -= 1;
                    x >>= 3;
                }
                if free[1..].iter().any(|&n| n < 0) {
                    continue;
                }
                let Some(b) = v.birth else {
                    next.push(a);
                    continue;
                };
                for (z, &room) in free.iter().enumerate().skip(1) {
                    if room > 0 {
                        next.push(State {
                            active: a.active | ((z as u64) << b.shift),
                            cost: a.cost + (z as i32 - b.tier) * b.weight,
                            path: a.path | ((z as u128) << (3 * b.index)),
                        });
                        // A one-cut lifetime has no future competition.
                        if b.one {
                            break;
                        }
                    }
                }
            }
            if next.is_empty() {
                return None;
            }
            if v.clear != u64::MAX && next.len() > 1 {
                next.sort_unstable_by_key(|x| (x.active, x.cost, x.path));
                next.dedup_by_key(|x| x.active);
            }
            if next.len() > FRONT {
                next.select_nth_unstable_by_key(FRONT, |x| (x.cost, x.active, x.path));
                next.truncate(FRONT);
            }
            std::mem::swap(&mut current, &mut next);
        }
        current.into_iter().min_by_key(|x| x.cost)
    }
    pub(super) fn cross(
        &self,
        free: &Slots,
        fits: bool,
        memo: &mut Assignments,
    ) -> Option<(i32, usize)> {
        let mut shift = [0; K + 1];
        let mut more = false;
        for z in 1..=K {
            shift[z] = free[z] - self.old[z];
            if shift[z] < -self.floor[z] {
                return None;
            }
            more |= shift[z] > 0;
        }
        if fits && !more {
            return Some((0, 0));
        }
        let key = shift
            .into_iter()
            .fold(0u64, |a, b| (a << 8) | b as u8 as u64);
        let id = memo
            .memo
            .iter()
            .position(|&(v, _)| v == key)
            .unwrap_or_else(|| {
                let i = memo.memo.len();
                memo.memo.push((key, self.price(shift)));
                i
            });
        match memo.memo[id].1 {
            Some(s) if s.cost < 0 || !fits => Some((s.cost, id + 1)),
            _ if fits => Some((0, 0)),
            _ => None,
        }
    }

    pub(super) fn replay(&self, id: usize, memo: &Assignments) -> (i32, Vec<(usize, usize)>) {
        let plan = memo.memo[id - 1].1.unwrap();
        let changes = self
            .vars
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let z = ((plan.path >> (i * 3)) & 7) as usize;
                (v, z)
            })
            .collect();
        (plan.cost, changes)
    }
}

pub(super) fn locked() -> usize {
    K + 1
}
