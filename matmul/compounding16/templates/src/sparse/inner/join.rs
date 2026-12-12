//! Price each orientation on the row, and its negative on the column.
//! A forward and backward pass through a line gives both conditional
//! minima for all 16 cells. The sum of the 32 minima is a lower bound
//! even when the independently chosen orientations disagree.
use super::*;
use line::{Choice, Cost, Fix, Graph, Work};

#[derive(Clone)]
struct State {
    line: [Cost; 32],
    fix: [Fix; 32],
    price: [[i32; 16]; 32],
    dirty: u32,
}
impl State {
    fn new() -> Self {
        Self {
            line: [Cost::default(); 32],
            fix: [Fix::default(); 32],
            price: [[0; 16]; 32],
            dirty: u32::MAX,
        }
    }
    fn assign(&mut self, i: usize, j: usize, v: usize) {
        self.fix[i].assign(j, v);
        self.fix[16 + j].assign(i, v);
        self.dirty |= 1 << i | 1 << (j + 16);
    }
    fn shift(&mut self, i: usize, j: usize, value: i32) {
        self.price[i][j] += value;
        self.price[16 + j][i] -= value;
        self.dirty |= 1 << i | 1 << (j + 16);
    }
    fn sum(&mut self, search: &mut Search<'_>) -> Option<i32> {
        while self.dirty != 0 {
            let i = self.dirty.trailing_zeros() as usize;
            self.dirty &= self.dirty - 1;
            search.stats.evals += 1;
            self.line[i] =
                search.lines[i].evaluate(self.fix[i], &self.price[i], search.work, false);
            if self.line[i].best == INF {
                return None;
            }
        }
        Some(self.line.iter().map(|c| c.best).sum::<i32>())
    }
    fn extra(&self, i: usize, j: usize) -> [i32; 2] {
        let a = &self.line[i];
        let b = &self.line[16 + j];
        std::array::from_fn(|v| {
            let x = a.forced[j][v];
            let y = b.forced[i][v];
            if x == INF || y == INF {
                INF
            } else {
                x - a.best + y - b.best
            }
        })
    }
}
pub(super) struct Solution {
    pub choices: Vec<Choice>,
    pub cells: usize,
    pub price: i32,
}
pub(super) struct Search<'a> {
    lines: &'a [Graph],
    params: &'a Params,
    stats: &'a mut Stats,
    work: &'a mut Work,
    rng: &'a mut Rng,
    start: usize,
    cap: i32,
    winner: Option<Solution>,
}
impl<'a> Search<'a> {
    pub fn run(
        lines: &'a [Graph],
        params: &'a Params,
        stats: &'a mut Stats,
        work: &'a mut Work,
        rng: &'a mut Rng,
        required: &[u16; 16],
        extra: i32,
    ) -> Option<Solution> {
        let mut state = State::new();
        if params.root && required.iter().all(|&x| x == 0) {
            state.assign(15, 15, 0);
        }
        for (i, &mask) in required.iter().enumerate() {
            for j in 0..16 {
                if mask & (1 << j) != 0 {
                    state.assign(i, j, 0)
                }
            }
        }
        let start = stats.visited;
        let mut q = Self {
            lines,
            params,
            stats,
            work,
            rng,
            start,
            cap: extra * SCALE,
            winner: None,
        };
        q.branch(state, 0);
        if q.stats.visited - q.start >= params.nodes {
            q.stats.limited += 1
        }
        q.winner
    }
    fn branch(&mut self, mut state: State, depth: usize) {
        if self.stats.visited - self.start >= self.params.nodes || self.done() {
            return;
        }
        self.stats.visited += 1;
        let mut rounds = if depth == 0 {
            self.params.rounds
        } else {
            self.params.rounds.min(1)
        };
        let mut phase = self.rng.draw(16);
        let mut skip = 0;
        loop {
            let Some(sum) = state.sum(self) else { return };
            if depth == 0 {
                if self.stats.root == -INF {
                    self.stats.bound = sum
                }
                self.stats.root = self.stats.root.max(sum);
            }
            if sum > self.cap {
                return;
            }
            let allowance = self.cap - sum;
            let mut selected = None;
            let mut rank = None;
            let mut extra_min = 0;
            let mut shifted = 0;
            let mut forced = false;
            for i in 0..16 {
                let mut free = !state.fix[i].known;
                while free != 0 {
                    let j = free.trailing_zeros() as usize;
                    free &= free - 1;
                    let delta = state.extra(i, j);
                    if delta[0] > allowance || delta[1] > allowance {
                        if delta[0].min(delta[1]) > allowance {
                            return;
                        }
                        state.assign(i, j, usize::from(delta[0] > allowance));
                        self.stats.forced += 1;
                        forced = true;
                        continue;
                    }
                    extra_min = extra_min.max(delta[0].min(delta[1]));
                    if rounds > 0 && (i + phase) % 16 == j {
                        let [a, b] = state.line[i].forced[j];
                        let [c, d] = state.line[16 + j].forced[i];
                        let diff = ((d - c) - (b - a)) / 2;
                        if diff != 0 {
                            state.shift(i, j, diff);
                            shifted += 1;
                        }
                    }
                    let priority = (
                        delta[0].min(delta[1]),
                        delta[0].max(delta[1]),
                        self.rng.next(),
                    );
                    if rank.is_none_or(|old| priority > old) {
                        let preferred = match delta[1].cmp(&delta[0]) {
                            std::cmp::Ordering::Less => 1,
                            std::cmp::Ordering::Greater => 0,
                            _ => self.rng.draw(2),
                        };
                        selected = Some((i, j, preferred));
                        rank = Some(priority)
                    }
                }
            }
            if depth == 0 {
                self.stats.root = self.stats.root.max(sum + extra_min)
            }
            if rounds > 0 {
                if shifted > 0 {
                    skip = 0
                } else {
                    skip += 1
                }
                phase = (phase + 1) % 16;
                rounds -= 1;
                self.stats.updates += shifted;
                if skip >= 16 {
                    rounds = 0
                }
            }
            if forced || shifted > 0 || rounds > 0 {
                continue;
            }
            if let Some((i, j, preferred)) = selected {
                for b in [preferred, preferred ^ 1] {
                    let mut child = state.clone();
                    child.assign(i, j, b);
                    self.branch(child, depth + 1);
                    if self.done() {
                        break;
                    }
                }
            } else {
                let cells = state.fix[..16]
                    .iter()
                    .map(|s| s.value.count_ones() as usize)
                    .sum::<usize>();
                let count = cells.min(256 - cells);
                if count < self.params.min {
                    return;
                }
                let choices: Vec<_> = self
                    .lines
                    .iter()
                    .enumerate()
                    .map(|(i, g)| {
                        let path = g.recover(state.fix[i], self.work).unwrap();
                        debug_assert_eq!(path.mask, state.fix[i].value);
                        path
                    })
                    .collect();
                let price: i32 = choices.iter().map(|x| x.price).sum();
                assert_eq!(price * SCALE, sum);
                self.stats.complete += 1;
                self.winner = Some(Solution {
                    choices,
                    cells,
                    price,
                });
                self.cap = sum - SCALE;
            }
            return;
        }
    }
    fn done(&self) -> bool {
        self.winner
            .as_ref()
            .is_some_and(|x| self.params.early || x.price < 0)
    }
}
