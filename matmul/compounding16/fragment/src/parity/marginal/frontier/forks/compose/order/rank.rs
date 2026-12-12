//! An exact secondary objective for the schedule choices. Carrier
//! transitions minimize primary cost only. Running one transition
//! per distinct incoming rank prevents the carrier solver from
//! discarding a more desirable equally priced history. All histories
//! in a rank cohort receive the same increment on this action.
use super::{bridges, groups, holding, jumps::Clock, Row, INF, UNSET};

#[derive(Default)]
pub(super) struct Rank {
    mask: usize,
    distance: Vec<usize>,
    categories: Vec<usize>,
    score: Vec<i32>,
}
impl Rank {
    pub fn new(mask: usize, lag: usize) -> Result<Self, String> {
        if mask > 2097151 {
            return Err("order tie mask must be at most 2097151".into());
        }
        Ok(Self {
            mask,
            distance: (0usize..64).map(|i| i.abs_diff(lag)).collect(),
            categories: vec![0; 64],
            score: vec![0],
        })
    }
    pub fn prepare(&mut self, c: &Clock, at: usize) {
        if self.mask != 0 && c.sparse() {
            let mut m = c.allowed(at);
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                let id = c.id(at, i);
                self.distance[i] = id.abs_diff(at);
                self.categories[i] = c.category(at, id);
                m &= m - 1;
            }
        }
    }
    pub fn at(&self, id: usize) -> i32 {
        if self.mask == 0 {
            0
        } else {
            self.score[id]
        }
    }
    fn increment(&self, distance: usize, category: usize, variant: usize, pick: usize) -> i32 {
        let d = distance as i32;
        let reward = |bit: usize, on: bool| i32::from(self.mask & bit != 0 && on);
        let x = reward(1, d != 0)
            + reward(2, true) * d
            + reward(4, (1..groups::OPEN).contains(&variant))
            + reward(8, (groups::OPEN..bridges::OPEN).contains(&variant))
            + reward(16, (bridges::OPEN..bridges::END).contains(&variant))
            + reward(32, variant == bridges::OMIT)
            + reward(
                64,
                (holding::OPEN..holding::CLOSE).contains(&variant)
                    || variant == holding::DROP_EXPORT,
            )
            + reward(128, pick != 0)
            + reward(512, category != 0)
            + reward(category, true)
            + reward(8192, variant >= super::sharing::REASSIGN)
            + reward(32768, super::cover::opens(variant))
            + reward(32768, super::cover::double(variant))
            + reward(524288, super::cover::both(variant))
            + reward(1048576, super::cover::double(variant))
            + reward(65536, variant == super::cover::RETARGET)
            + reward(131072, variant == super::cover::OMIT)
            + reward(262144, super::exterior::destination(variant).is_some())
            + reward(16384, super::cover::edited(variant));
        if self.mask & 256 != 0 {
            -x
        } else {
            x
        }
    }
    pub(super) fn next(&self, key: usize) -> i32 {
        let i = key & 63;
        self.at(key >> 30)
            + self.increment(
                self.distance[i],
                self.categories[i],
                (key >> 14) & 65535,
                (key >> 6) & 255,
            )
    }
    pub fn push(&mut self, key: usize) {
        if self.mask != 0 {
            self.score.push(self.next(key));
        }
    }
    pub fn relocate(&mut self, from: usize, to: usize) {
        if self.mask != 0 {
            self.score[to] = self.score[from];
        }
    }
    pub fn truncate(&mut self, n: usize) {
        if self.mask != 0 {
            self.score.truncate(n + 1);
        }
    }
    pub fn prefer(&self, a: usize, b: usize, ties: &[u64; 64]) -> bool {
        if self.mask != 0 {
            let (x, y) = (self.next(a), self.next(b));
            if x != y {
                return x > y;
            }
        }
        ties[a & 63] > ties[b & 63]
    }
    pub fn split(&self, row: &Row) -> Vec<Row> {
        let mut out = vec![];
        if self.mask == 0 {
            return out;
        }
        let mut levels = vec![];
        for (&link, &cost) in row.path.iter().zip(&row.prices) {
            if cost == INF {
                continue;
            }
            let x = self.at(link);
            if !levels.contains(&x) {
                levels.push(x);
            }
        }
        if levels.len() <= 1 {
            return out;
        }
        for x in levels {
            let mut r = row.clone();
            for (p, c) in r.path.iter_mut().zip(&mut r.prices) {
                if *c != INF && self.at(*p) != x {
                    *c = INF;
                    *p = UNSET;
                }
            }
            out.push(r);
        }
        out
    }
    pub fn check(
        &self,
        link: usize,
        clock: &Clock,
        edits: &[[usize; 2]],
        picks: &[usize],
        swaps: &[usize],
    ) -> Result<usize, String> {
        if self.mask == 0 {
            return Ok(0);
        }
        let mut total = edits
            .iter()
            .map(|&[to, from]| self.increment(from.abs_diff(to), clock.category(to, from), 0, 0))
            .sum::<i32>();
        for (&pick, &variant) in picks.iter().zip(swaps) {
            total += self.increment(0, 0, variant, pick);
        }
        if total != self.at(link) {
            return Err("secondary objective changed on replay".into());
        }
        Ok(total.unsigned_abs() as usize)
    }
}
