//! Resolve equal weighted gains by the number of unoccupied slots at
//! product boundaries. Count residence in products, so extra copies or
//! additions do not increase the measurement simply by adding more cuts.
use super::{Code, Edit, Line, Trace, N};

fn weight(z: usize) -> i32 {
    match z {
        1 => 8,
        2 => 5,
        3 => 3,
        4 => 2,
        5 => 1,
        _ => 0,
    }
}

#[derive(Clone, Copy, Default)]
struct Life {
    seen: bool,
    z: usize,
    start: i32,
    end: i32,
}

pub(super) struct Index<'a, 'p> {
    t: &'a Trace<'p>,
    rank: Vec<i32>,
    reads: Vec<Vec<usize>>,
    touched: Vec<usize>,
    new: Vec<Life>,
    removed: Vec<bool>,
}

impl<'a, 'p> Index<'a, 'p> {
    pub fn new(t: &'a Trace<'p>) -> Self {
        let n = t.p.tiers.len();
        let mut rank = vec![0; t.p.ops.len() + 2];
        let mut reads = vec![vec![]; n];
        for (i, op) in t.p.ops.iter().enumerate() {
            rank[i + 1] = rank[i] + i32::from(op.code == Code::Mul);
            reads[op.a].push(i + 1);
            if op.code != Code::Copy {
                reads[op.b].push(i + 1);
            }
        }
        rank[t.p.ops.len() + 1] = rank[t.p.ops.len()];
        Self {
            t,
            rank,
            reads,
            touched: vec![],
            new: vec![Life::default(); n],
            removed: vec![false; n],
        }
    }

    fn touch(&mut self, e: &Edit, v: usize) -> &mut Life {
        let new = &mut self.new[v];
        if !new.seen {
            new.seen = true;
            self.touched.push(v);
            if v < self.t.life.len() {
                let (a, b, _) = self.t.life[v];
                let end = if b > e.lo && b <= e.hi {
                    self.reads[v]
                        .iter()
                        .rev()
                        .copied()
                        .find(|&r| r <= e.lo)
                        .unwrap_or_default()
                } else {
                    b
                };
                new.end = self.rank[end];
                if a <= e.lo || a > e.hi {
                    new.start = self.rank[a];
                    new.z = self.t.p.tiers[v];
                }
            }
        }
        new
    }
    fn emit(&mut self, e: &Edit, at: &mut i32, (v, op, z): Line) {
        *at += i32::from(op.code == Code::Mul);
        let x = self.touch(e, v);
        x.start = *at;
        x.z = z;
        for &u in &[op.a, op.b][..if op.code == Code::Copy { 1 } else { 2 }] {
            let b = self.touch(e, u);
            b.end = b.end.max(*at);
        }
    }

    pub fn change(&mut self, e: &Edit) -> i32 {
        self.new
            .resize(self.t.life.len() + e.ops.len(), Life::default());
        let mut at = self.rank[e.lo];
        for &(v, z) in &e.updates {
            self.touch(e, v).z = z;
        }
        for &v in &e.removed {
            self.removed[v] = true;
        }
        for i in e.lo..=e.hi {
            if i == e.at {
                for &line in &e.ops {
                    self.emit(e, &mut at, line);
                }
            }
            if i == e.hi {
                break;
            }
            let v = i + N;
            let op = self.t.p.ops[i];
            if self.removed[v] {
                self.touch(e, v);
                self.touch(e, op.a);
                if op.code != Code::Copy {
                    self.touch(e, op.b);
                }
                self.removed[v] = false;
            } else {
                self.emit(e, &mut at, (v, op, self.t.p.tiers[v]));
            }
        }
        debug_assert_eq!(at, self.rank[e.hi]);
        let mut gain = 0;
        for v in self.touched.drain(..) {
            if v < self.t.life.len() {
                let (a, b, _) = self.t.life[v];
                gain += weight(self.t.p.tiers[v]) * (self.rank[b] - self.rank[a]);
            }
            let x = std::mem::take(&mut self.new[v]);
            gain -= weight(x.z) * (x.end - x.start);
        }
        gain
    }
}

/// Independent reference using all live cuts only in tests.
#[cfg(test)]
pub(super) fn count(t: &Trace<'_>) -> i32 {
    t.p.ops
        .iter()
        .enumerate()
        .filter(|(_, op)| op.code == Code::Mul)
        .map(|(i, _)| {
            (1..=5)
                .map(|z| weight(z) * t.free[i][z] as i32)
                .sum::<i32>()
        })
        .sum()
}
