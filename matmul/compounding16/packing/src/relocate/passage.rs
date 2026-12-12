//! A single-use arithmetic value may traverse several tiers. For a cost
//! budget c, remember only how far that value can travel. To finish in
//! tier z the previous part must cost at most c-z. Its path may end early
//! at any reserved transfer time. Of those times only the latest can
//! extend the current frontier: an earlier start leading further would
//! also work at the later time. This gives O(cost * tiers) range queries,
//! independent of the number of instructions crossed.
use super::{Cell, Plan, Room, Rule, SCALE};

#[derive(Clone, Copy)]
pub(super) struct Passage {
    pub v: usize,
    pub a: usize,
    pub b: usize,
    pub slot: usize,
}

#[derive(Clone, Copy, Debug)]
struct Reach {
    t: usize,
    a: usize,
    z: usize,
    previous: usize,
}

impl Passage {
    pub fn normalize(&self, t: usize) -> usize {
        let index = t.saturating_sub(self.slot) / SCALE * SCALE + self.slot;
        if index > t {
            self.a
        } else {
            self.a.max(index)
        }
    }
    pub fn plan(&self, room: &Room, limit: usize, ban: &[Rule]) -> Option<Plan> {
        debug_assert!(self.a < self.b && self.b <= room.n && self.slot > 0 && self.slot < SCALE);
        let mut reach = vec![Reach {
            t: self.a,
            a: self.a,
            z: 0,
            previous: 0,
        }];
        for cost in 1..limit {
            let mut record = reach[cost - 1];
            for z in 1..=cost.min(room.k) {
                let prev = reach[cost - z];
                let start = self.normalize(prev.t);
                let mut end = room.end(z, start).min(self.b);
                if end <= record.t {
                    continue;
                }
                for rule in ban {
                    debug_assert_eq!(rule.cap, 0);
                    if rule.ban.z == z && rule.ban.t >= start {
                        end = end.min(rule.ban.t);
                    }
                }
                if end <= record.t {
                    continue;
                }
                record = Reach {
                    a: start,
                    t: end,
                    z,
                    previous: cost - z,
                };
                if end == self.b {
                    let mut plan = Plan {
                        cost,
                        ..Default::default()
                    };
                    let mut next = end;
                    let mut cur = record;
                    while cur.z != 0 {
                        assert!(cur.a < next && next <= cur.t);
                        plan.cells.push(Cell {
                            z: cur.z,
                            a: cur.a,
                            b: next,
                        });
                        if cur.a == self.a {
                            plan.tiers.push((self.v, cur.z));
                            break;
                        }
                        plan.copies.push((cur.a, self.v, cur.z));
                        next = cur.a;
                        cur = reach[cur.previous];
                    }
                    assert_eq!(plan.tiers.len(), 1);
                    assert_eq!(cost, plan.cells.iter().map(|c| c.z).sum::<usize>());
                    return Some(plan);
                }
            }
            reach.push(record);
            if cost >= room.k && record.t == reach[cost - room.k].t {
                return None;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro_copy_search::Ban;
    #[test]
    fn exact_against_stepwise_tier_changes() {
        const INF: usize = 999999;
        let mut state = 546377u64;
        let mut pick = |k: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 31) as usize % k
        };
        let mut transfers = 0;
        for _ in 0..4500 {
            let k = 1 + pick(6);
            let n = SCALE * 2 + pick(120);
            let a = pick(n / 3);
            let b = n - pick(n / 3);
            let slot = 1 + pick(SCALE - 1);
            let mut room = Room::new(k, n);
            let mut ban = vec![];
            for z in 1..=k {
                for _ in 0..pick(10) {
                    let t = pick(n);
                    if pick(2) == 0 {
                        for _ in 0..room.count(z, t) {
                            room.change(Cell { z, a: t, b: t + 1 }, false);
                        }
                    } else {
                        ban.push(Rule {
                            ban: Ban { t, z },
                            cap: 0,
                        })
                    }
                }
            }
            let allowed =
                |z, t| room.count(z, t) > 0 && !ban.iter().any(|r| r.ban.z == z && r.ban.t == t);
            let mut cost = vec![0; k + 1];
            for t in a..b {
                if t % SCALE == slot {
                    let best = (1..=k).map(|z| cost[z] + z).min().unwrap();
                    for c in &mut cost {
                        *c = (*c).min(best)
                    }
                }
                for z in 1..=k {
                    if !allowed(z, t) {
                        cost[z] = INF
                    }
                }
            }
            let best = (1..=k).map(|z| cost[z] + z).min().unwrap();
            let pass = Passage { v: 34, a, b, slot };
            let result = pass.plan(&room, 500, &ban);
            assert_eq!(
                result.as_ref().map(|p| p.cost),
                (best < INF).then_some(best)
            );
            if let Some(p) = result {
                assert!(pass.plan(&room, best, &ban).is_none());
                let mut t = a;
                for c in p.cells.iter().rev() {
                    assert_eq!(t, c.a);
                    assert!(t == a || t % SCALE == slot);
                    assert!((c.a..c.b).all(|t| allowed(c.z, t)));
                    t = c.b
                }
                assert_eq!(t, b);
                transfers += p.copies.len();
            }
        }
        assert!(transfers > 40);
    }
}
