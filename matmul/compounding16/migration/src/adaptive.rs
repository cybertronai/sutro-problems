//! Learn where removing a relay or changing its final use might help.
//! All positions are product ranks, stable when copies are inserted
//! or removed. The heuristic only orders work. It never certifies a gain.
use crate::{
    trace::{Trace, N},
    Config,
};
use sutro16::{Code, Program};
use sutro_copy_search::Mt;

const WIDTH: usize = 8;
const BINS: usize = 4096 / WIDTH;
#[derive(Clone, Copy, Default)]
struct Cell {
    reward: usize,
    tried: usize,
    pressure: usize,
    recent: usize,
}
impl Cell {
    fn signal(self) -> usize {
        (self.reward * 4 / (4 + self.tried)).min(72)
    }
}

pub struct History {
    cells: Vec<Cell>,
    tried: Vec<usize>,
    hits: Vec<usize>,
    pass: usize,
}
impl History {
    pub fn new() -> Self {
        Self {
            cells: vec![Cell::default(); BINS],
            tried: vec![0; BINS],
            hits: vec![0; BINS],
            pass: 0,
        }
    }

    /// The cost change of deleting a copy at unchanged tiers is known
    /// exactly. Count how often the source would encounter a full tier
    /// if kept alive until the copy's final read. Near misses are useful
    /// candidates for local reordering even when deletion alone fails.
    pub fn windows(&mut self, t: &Trace<'_>, width: usize, learn: bool) -> Vec<usize> {
        let q = t.p;
        let mut rank = vec![0; q.ops.len() + 2];
        for (i, op) in q.ops.iter().enumerate() {
            rank[i + 1] = rank[i] + usize::from(op.code == Code::Mul);
        }
        let mut score = vec![0usize; 4097 - width];
        for (i, op) in q.ops.iter().enumerate() {
            if op.code != Code::Copy {
                continue;
            }
            let x = op.a;
            let y = i + N;
            let z = q.tiers[x];
            let (_, end, uses) = t.life[y];
            let first = rank[i];
            let last = rank[end];
            let a = last.saturating_sub(width);
            let b = first.min(score.len() - 1);
            if a > b {
                continue;
            }
            let cost = (z as i32 - q.tiers[y] as i32) * uses as i32 - z as i32;
            let conflicts = if t.life[x].1 >= end || z == q.tiers[y] {
                0
            } else {
                t.free[t.life[x].1..end]
                    .iter()
                    .filter(|room| room[z] == 0)
                    .take(7)
                    .count()
            };
            let value = match cost {
                ..=-1 => 32,
                0 => 22,
                1 => 12,
                2 => 7,
                3 => 4,
                _ => 1,
            };
            let weight = 1 + (4 * value) / (1 + conflicts);
            for s in &mut score[a..=b] {
                *s += weight
            }
        }
        for cell in &mut self.cells {
            cell.pressure = 0;
        }
        for (i, x) in score.iter_mut().enumerate() {
            let at = (i + width / 2) / WIDTH;
            let cell = &mut self.cells[at];
            cell.pressure = cell.pressure.max((*x).min(300));
            *x = (*x).min(220);
        }
        if learn {
            for (i, x) in score.iter_mut().enumerate() {
                let at = (i + width / 2) / WIDTH;
                let here = self.cells[at].signal();
                let near = self.cells[at.saturating_sub(1)].signal()
                    + self.cells[(at + 1).min(BINS - 1)].signal();
                *x = (*x + 10) * (4 + here + near / 3) / 8;
            }
        }
        score
    }

    pub fn bridges(&mut self, values: &[usize], width: usize) {
        for (i, &v) in values.iter().enumerate() {
            let c = &mut self.cells[(i + width / 2) / WIDTH];
            c.pressure = c.pressure.max(v.min(1000));
        }
    }
    pub fn tested(&mut self, at: usize, hit: bool) {
        self.tried[at / WIDTH] += 1;
        self.hits[at / WIDTH] += usize::from(hit);
    }

    /// Compare copy counts in fixed rank bins and apply a decaying
    /// reward. Changes near a bin boundary receive some neighboring
    /// attention on the next pass. Too many unsuccessful probes dilute it.
    pub fn update(&mut self, p: &Program, q: &Program) {
        let count = |p: &Program| {
            let mut out = vec![0usize; BINS];
            let mut at = 0;
            for op in &p.ops {
                if op.code == Code::Mul {
                    at += 1
                } else if op.code == Code::Copy {
                    out[(at / WIDTH).min(BINS - 1)] += 1;
                }
            }
            out
        };
        let before = count(p);
        let after = count(q);
        for (i, c) in self.cells.iter_mut().enumerate() {
            let saved = before[i].saturating_sub(after[i]);
            c.reward = c.reward * 3 / 4 + 24 * saved.min(4) + 3 * self.hits[i].min(4);
            c.tried = c.tried * 3 / 4 + self.tried[i];
            c.recent = c.recent.saturating_sub(1);
        }
        self.tried.fill(0);
        self.hits.fill(0);
        self.pass += 1;
    }

    /// Draw one center, with replacement across passes but a penalty for
    /// repeated visits. An explicit cluster stays a hard limit on motion.
    pub fn region(&mut self, c: &Config, seed: u32) -> Option<(usize, usize)> {
        if self.pass == 0 || c.feedback == 0 {
            return None;
        }
        let (lo, hi) = if c.cluster > 0 { c.band } else { (0, 4096) };
        let width = (hi - lo).min(c.feedback);
        if width == 0 {
            return None;
        }
        let mut rng = Mt::native(seed ^ 0x2a591ef1);
        let at = (lo / WIDTH..hi.div_ceil(WIDTH)).max_by_key(|&i| {
            let cell = self.cells[i];
            let x = i * WIDTH + WIDTH / 2;
            let boost = if (c.band.0..c.band.1).contains(&x) {
                c.boost.max(1)
            } else {
                1
            };
            let weight = 8 + cell.pressure + 3 * cell.signal();
            weight * (1 + rng.below(65535)) * boost / (1 + cell.recent)
        })?;
        let a = (at * WIDTH + WIDTH / 2)
            .saturating_sub(width / 2)
            .clamp(lo, hi - width);
        for c in &mut self.cells[a / WIDTH..(a + width).div_ceil(WIDTH)] {
            c.recent = 3;
        }
        Some((a, a + width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adaptive_region_stays_inside_explicit_cluster() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let c = Config {
            band: (1323, 1384),
            feedback: 32,
            cluster: 61,
            ..Config::default()
        };
        let mut h = History::new();
        assert_eq!(h.region(&c, 33), None);
        for width in [1, 6, 9, 24] {
            let weights = h.windows(&Trace::new(&p).unwrap(), width, true);
            assert_eq!(weights.len(), 4097 - width);
            assert!(weights.iter().any(|&x| x > 8));
            h.tested(1363, true);
            h.update(&p, &p);
            let (a, b) = h.region(&c, width as u32).unwrap();
            assert!(a >= 1323 && b <= 1384 && b - a == 32);
        }
    }
}
