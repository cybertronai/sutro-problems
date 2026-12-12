//! A rejected layout supplies a linear inequality on all future
//! choices of physical tier pairs for the same packet order. Keep
//! those inequalities in a bounded conflict search, including the
//! original dual and the optional cap on nominal debt.
use super::{Interval, Pool, Z};
use crate::{
    pricing::{Layer, Prices},
    Patch,
};

const LIMIT: usize = 10;
type Vector = [i32; LIMIT];
struct Choice {
    tier: usize,
    fee: Vector,
}
struct Job {
    item: Interval,
    choices: Vec<Choice>,
}
pub(crate) struct Menu {
    jobs: Vec<Job>,
    cap: Vector,
    count: usize,
}

impl Menu {
    pub fn new(
        pool: &Pool,
        q: &Patch,
        prices: &[Prices],
        headroom: i32,
        target: i32,
        debt: usize,
    ) -> Self {
        let nominal = pool.nominal();
        let mut cap = [0; LIMIT];
        cap[0] = if debt == 0 {
            1 << 26
        } else {
            nominal + q.saving - target + debt as i32
        };
        cap[1] = headroom;
        let endpoint = |j: usize| {
            if j + 1 == q.order.len() {
                q.hi
            } else {
                (q.lo + j + 1).min(q.hi)
            }
        };
        let mut jobs = vec![];
        for &v in &pool.intervals[..pool.len] {
            let mut choices = vec![];
            for z in 1..Z {
                if v.bits & !pool.open[z] != 0 {
                    continue;
                }
                let mut fee = [0; LIMIT];
                fee[0] = v.weight * z as i32;
                fee[1] = fee[0]
                    + prices
                        .iter()
                        .map(|r| r.extra(z, endpoint(v.pos), endpoint(v.end), v.weight as usize))
                        .sum::<i32>();
                if q.tiers[v.pos] == z {
                    cap[1] += fee[1];
                }
                choices.push(Choice { tier: z, fee });
            }
            jobs.push(Job { item: v, choices });
        }
        Self {
            jobs,
            cap,
            count: 2,
        }
    }
    /// The new cut is tight on the rejected layout. Its capacity
    /// equals the fee of that layout less the missed target.
    pub fn impose(&mut self, q: &Patch, layers: &[Layer], margin: i32) {
        assert!(margin < 0 && self.count < LIMIT);
        let k = self.count;
        self.cap[k] = margin;
        for job in &mut self.jobs {
            let v = job.item;
            for x in &mut job.choices {
                x.fee[k] = layers
                    .iter()
                    .find(|f| f.tier() == x.tier)
                    .map_or(x.fee[0], |f| f.charge(v.pos, v.end, v.weight));
                if q.tiers[v.pos] == x.tier {
                    self.cap[k] += x.fee[k];
                }
            }
        }
        self.count += 1;
    }
    pub fn slack(&self, tiers: &[usize]) -> i32 {
        let mut free = self.cap;
        for job in &self.jobs {
            let x = job
                .choices
                .iter()
                .find(|x| x.tier == tiers[job.item.pos])
                .unwrap();
            for (s, c) in free[1..self.count].iter_mut().zip(&x.fee[1..self.count]) {
                *s -= c;
            }
        }
        *free[1..self.count].iter().min().unwrap()
    }
    /// Subtract each job's independent minimum on every retained cut.
    /// Strictly infeasible choices can be discarded permanently.
    pub fn next(&mut self, pool: &mut Pool, limit: usize) -> bool {
        if self.jobs.is_empty() {
            return false;
        }
        for job in &mut self.jobs {
            for k in 0..self.count {
                let min = job.choices.iter().map(|x| x.fee[k]).min().unwrap();
                self.cap[k] -= min;
                if self.cap[k] < 0 {
                    return false;
                }
                for x in &mut job.choices {
                    x.fee[k] -= min;
                }
            }
        }
        for job in &mut self.jobs {
            job.choices
                .retain(|x| (0..self.count).all(|k| x.fee[k] <= self.cap[k]));
            if job.choices.is_empty() {
                return false;
            }
            job.choices.sort_unstable_by_key(|x| {
                (
                    x.fee[self.count - 1],
                    x.fee[1..self.count].iter().sum::<i32>(),
                    x.tier,
                )
            });
        }
        self.jobs.sort_unstable_by_key(|job| {
            (
                job.choices.len(),
                -job.item.weight,
                job.item.end,
                job.item.pos,
            )
        });
        self.visit(pool, 0, self.cap, pool.nodes + limit)
    }
    fn visit(&self, pool: &mut Pool, at: usize, left: Vector, limit: usize) -> bool {
        if at == self.jobs.len() {
            return true;
        }
        if pool.nodes >= limit {
            return false;
        }
        pool.nodes += 1;
        let job = &self.jobs[at];
        let v = job.item;
        for choice in &job.choices {
            let z = choice.tier;
            if v.bits & !pool.open[z] != 0 {
                continue;
            }
            let mut next = left;
            if (0..self.count).any(|k| {
                next[k] -= choice.fee[k];
                next[k] < 0
            }) {
                continue;
            }
            let prior = pool.open[z];
            pool.tiers[v.pos] = z;
            for j in v.pos..v.end {
                pool.room[z][j] -= 1;
                if pool.room[z][j] == 0 {
                    pool.open[z] &= !(1u64 << j);
                }
            }
            let found = self.visit(pool, at + 1, next, limit);
            pool.open[z] = prior;
            for j in v.pos..v.end {
                pool.room[z][j] += 1;
            }
            if found {
                return true;
            }
            if pool.nodes >= limit {
                break;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_independent_inequalities_exclude_different_layouts() {
        let mut pool = Pool::default();
        pool.open[1] = 7;
        pool.open[3] = 7;
        pool.room[1][..3].fill(1);
        pool.room[3][..3].fill(1);
        pool.request(0, 1, 1);
        pool.request(1, 2, 1);
        let mut jobs = vec![];
        for j in 0..2 {
            let item = pool.intervals[j];
            let mut first = Choice {
                tier: 1,
                fee: [0; LIMIT],
            };
            first.fee[j + 2] = 1;
            let second = Choice {
                tier: 3,
                fee: [0; LIMIT],
            };
            jobs.push(Job {
                item,
                choices: vec![first, second],
            });
        }
        let mut m = Menu {
            jobs,
            cap: [0; LIMIT],
            count: 4,
        };
        assert!(m.next(&mut pool, 12));
        assert_eq!(&pool.tiers[..2], &[3, 3]);
        assert_eq!(pool.open[3], 7);
        assert_eq!(m.slack(&pool.tiers), 0);
    }
}
