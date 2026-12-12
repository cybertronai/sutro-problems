//! Match 32 local price tables. Each table specifies a 16-bit row or
//! column, so the two encodings of every product swap must agree.
//!
//! The affordable masks often form an affine binary space. Add its
//! equations directly, project the smaller solution space back to the
//! remaining tables, and repeat. Branch only on unpriced holes or on
//! masks whose costs differ within a surviving projection.
use super::{mix, Price};
use serde_json::{json, Value};

pub(super) mod project;
const SIDE: usize = 16;
const LINES: usize = 32;
const VARS: usize = 256;

#[derive(Clone, Copy, Debug, Default)]
struct Form {
    bits: [u64; 4],
    rhs: bool,
}
impl Form {
    fn variable(i: usize) -> Self {
        let mut f = Self::default();
        f.bits[i / 64] = 1 << (i % 64);
        f
    }
    fn pivot(self) -> Option<usize> {
        for i in (0..4).rev() {
            if self.bits[i] != 0 {
                return Some(64 * i + 63 - self.bits[i].leading_zeros() as usize);
            }
        }
        None
    }
    fn xor(&mut self, other: Self) {
        for i in 0..4 {
            self.bits[i] ^= other.bits[i];
        }
        self.rhs ^= other.rhs;
    }
    fn unset(&mut self, i: usize) {
        self.bits[i / 64] &= !(1 << (i % 64));
    }
    fn visit(&self, mut f: impl FnMut(usize)) {
        for (i, &word) in self.bits.iter().enumerate() {
            let mut u = word;
            while u != 0 {
                f(i * 64 + u.trailing_zeros() as usize);
                u &= u - 1;
            }
        }
    }
}
#[inline]
fn slot(i: usize, j: usize) -> usize {
    if i < SIDE {
        i * SIDE + j
    } else {
        j * SIDE + (i - SIDE)
    }
}
#[derive(Clone)]
struct System {
    rows: [Form; VARS],
    rank: usize,
}
impl System {
    fn new() -> Self {
        Self {
            rows: [Form::default(); VARS],
            rank: 0,
        }
    }
    fn add(&mut self, mut x: Form) -> bool {
        while let Some(p) = x.pivot() {
            if self.rows[p].bits[p / 64] == 0 {
                self.rows[p] = x;
                self.rank += 1;
                return true;
            }
            x.xor(self.rows[p]);
        }
        !x.rhs
    }
    fn line(&mut self, i: usize, m: u16) -> bool {
        (0..SIDE).all(|j| {
            let mut q = Form::variable(slot(i, j));
            q.rhs = m >> j & 1 != 0;
            self.add(q)
        })
    }
    /// Express each cell as an affine function of the free variables.
    fn reduce(&self) -> [Form; VARS] {
        let mut forms = [Form::default(); VARS];
        for i in 0..VARS {
            let mut row = self.rows[i];
            if row.bits[i / 64] == 0 {
                forms[i] = Form::variable(i);
                continue;
            }
            row.unset(i);
            let mut expression = Form {
                rhs: row.rhs,
                ..Form::default()
            };
            row.visit(|v| expression.xor(forms[v]));
            forms[i] = expression;
        }
        forms
    }
}
#[derive(Clone, Copy, Debug, Default)]
struct Hull {
    base: u16,
    basis: [u16; SIDE],
    dim: usize,
}
impl Hull {
    fn point(m: u16) -> Self {
        Self {
            base: m,
            ..Self::default()
        }
    }
    fn projected(i: usize, forms: &[Form; VARS]) -> Self {
        let mut h = Self::default();
        let mut values = [0; VARS];
        for j in 0..SIDE {
            let f = forms[slot(i, j)];
            if f.rhs {
                h.base |= 1 << j;
            }
            f.visit(|v| values[v] |= 1 << j);
        }
        for u in values {
            if u != 0 {
                h.extend(u);
            }
        }
        h
    }
    #[inline]
    fn extend(&mut self, mut u: u16) {
        while u != 0 {
            let h = 15 - u.leading_zeros() as usize;
            if self.basis[h] == 0 {
                self.basis[h] = u;
                self.dim += 1;
                return;
            }
            u ^= self.basis[h];
        }
    }
    #[inline]
    fn contains(&self, m: u16) -> bool {
        let mut u = m ^ self.base;
        while u != 0 {
            let h = 15 - u.leading_zeros() as usize;
            if self.basis[h] == 0 {
                return false;
            }
            u ^= self.basis[h];
        }
        true
    }
    /// For each non-pivot choose an orthogonal vector with that free
    /// coefficient set. Its parity is fixed throughout the affine hull.
    fn require(self, sys: &mut System, i: usize) -> bool {
        for j in 0..SIDE {
            if self.basis[j] != 0 {
                continue;
            }
            let mut coeff = 1u16 << j;
            for k in j + 1..SIDE {
                if (self.basis[k] & coeff).count_ones() & 1 != 0 {
                    coeff |= 1 << k;
                }
            }
            let mut f = Form {
                rhs: (self.base & coeff).count_ones() & 1 != 0,
                ..Form::default()
            };
            while coeff != 0 {
                f.xor(Form::variable(slot(i, coeff.trailing_zeros() as usize)));
                coeff &= coeff - 1;
            }
            if !sys.add(f) {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Limits {
    pub nodes: usize,
    pub draws: usize,
    pub seed: u64,
    pub whole: bool,
    pub identity: bool,
    pub minimum: usize,
    pub partial: bool,
}
#[derive(Clone, Copy, Debug)]
pub struct Solution {
    pub mask: [u16; LINES],
    pub delta: i32,
}
impl Solution {
    pub fn flips(&self) -> usize {
        self.mask[..SIDE]
            .iter()
            .map(|m| m.count_ones() as usize)
            .sum()
    }
    pub fn partial(&self) -> [usize; 2] {
        [0, SIDE].map(|start| {
            self.mask[start..start + SIDE]
                .iter()
                .filter(|&&m| m != 0 && m != u16::MAX)
                .count()
        })
    }
    pub fn report(&self) -> Value {
        json!({"delta":self.delta,"mask":self.mask,"products":2*self.flips(),"partial":self.partial()})
    }
}
#[derive(Default, Debug)]
pub struct Stats {
    pub lower: i32,
    pub nodes: usize,
    pub branches: usize,
    pub projections: usize,
    pub truncated: bool,
    pub freedom: usize,
    pub affine: usize,
    pub leaves: usize,
    pub seen: usize,
    pub budget: i32,
}
impl Stats {
    pub fn report(&self) -> Value {
        json!({"lower":self.lower,"nodes":self.nodes,"branches":self.branches,
            "projected":self.projections,"truncated":self.truncated,"free":self.freedom,
            "affine":self.affine,"leaves":self.leaves,"seen":self.seen,"budget":self.budget})
    }
}
struct Search<'a> {
    tables: &'a [Price],
    c: Limits,
    n: Stats,
    result: Vec<Solution>,
}
#[derive(Clone, Copy)]
struct Pending {
    bits: u32,
    lower: [i32; LINES],
    sum: i32,
}
impl Pending {
    fn new(tables: &[Price]) -> Self {
        let lower = std::array::from_fn(|i| tables[i].minimum());
        Self {
            bits: u32::MAX,
            lower,
            sum: lower.iter().sum(),
        }
    }
    fn update(&mut self, i: usize, value: i32) {
        self.sum += value - self.lower[i];
        self.lower[i] = value;
    }
}
impl Search<'_> {
    fn stop(&self) -> bool {
        self.n.truncated || self.result.len() >= self.c.draws
    }
    fn draw(&mut self, forms: &[Form; VARS], cost: i32, rank: usize) {
        self.n.leaves += 1;
        self.n.freedom = self.n.freedom.max(VARS - rank);
        let dim = VARS - rank;
        let tries = (1usize << dim.min(20)).min(4 * self.c.draws + 4);
        for i in 0..tries {
            if self.stop() {
                return;
            }
            self.n.seen += 1;
            let seed = mix(self.c.seed ^ self.n.leaves as u64);
            let words = std::array::from_fn::<_, 4, _>(|t| mix(seed ^ (4 * i + t) as u64));
            let exact = dim <= 16 && tries == 1 << dim;
            let mut packed = 0;
            let mut mask = [0u16; LINES];
            for v in 0..VARS {
                let f = forms[v];
                let bit = if exact {
                    if f.pivot() == Some(v) {
                        let x = ((i ^ (seed as usize)) >> packed) & 1 != 0;
                        packed += 1;
                        x
                    } else {
                        let mut x = f.rhs;
                        f.visit(|u| x ^= mask[u / 16] >> (u % 16) & 1 != 0);
                        x
                    }
                } else {
                    let mut q = 0u64;
                    for (word, b) in words.iter().zip(f.bits) {
                        q ^= word & b
                    }
                    f.rhs ^ (q.count_ones() & 1 != 0)
                };
                if bit {
                    mask[v / 16] |= 1 << (v % 16);
                    mask[16 + v % 16] |= 1 << (v / 16);
                }
            }
            let q = Solution { mask, delta: cost };
            let count = q.flips();
            if count.min(256 - count) < self.c.minimum || self.c.partial && q.partial().contains(&0)
            {
                continue;
            }
            if !self.result.iter().any(|r| r.mask == q.mask) {
                self.result.push(q);
            }
        }
    }
    fn dfs(&mut self, mut sys: System, mut task: Pending) {
        if self.stop() {
            return;
        }
        self.n.nodes += 1;
        if self.n.nodes > self.c.nodes {
            self.n.truncated = true;
            return;
        }
        let (id, mut choices) = loop {
            let rank = sys.rank;
            let old = task.sum;
            let forms = sys.reduce();
            let mut bits = task.bits;
            let mut best = None;
            let mut choices = vec![];
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let proj = Hull::projected(i, &forms);
                self.n.projections += 1;
                let cap = self.n.budget - task.sum + task.lower[i];
                let mut candidates = vec![];
                let mut hull = Hull::default();
                let mut low = i32::MAX;
                let mut high = i32::MIN;
                for &(m, z) in &self.tables[i].masks {
                    if z > cap {
                        continue;
                    }
                    for v in [m, !m] {
                        if proj.contains(v) {
                            if candidates.is_empty() {
                                hull.base = v;
                            }
                            if hull.dim < proj.dim {
                                hull.extend(v ^ hull.base);
                            }
                            low = low.min(z);
                            high = high.max(z);
                            candidates.push((v, z));
                        }
                    }
                }
                if candidates.is_empty() {
                    return;
                }
                task.update(i, low);
                if task.sum > self.n.budget {
                    return;
                }
                if hull.dim < proj.dim && !hull.require(&mut sys, i) {
                    return;
                }
                if candidates.len() == 1 << hull.dim && low == high {
                    task.bits &= !(1 << i);
                } else if best.is_none() || candidates.len() < choices.len() {
                    best = Some(i);
                    choices = candidates;
                }
            }
            if task.bits == 0 {
                let forms = if rank == sys.rank {
                    forms
                } else {
                    sys.reduce()
                };
                self.draw(&forms, task.sum, sys.rank);
                return;
            }
            if rank == sys.rank && old == task.sum {
                break (best.unwrap(), choices);
            }
        };
        self.n.branches += 1;
        choices.sort_unstable_by_key(|&(m, c)| (c, mix(self.c.seed ^ m as u64)));
        for (m, z) in choices {
            if self.stop() {
                return;
            }
            let mut child = sys.clone();
            if !child.line(id, m) {
                continue;
            }
            let mut next = task;
            next.bits &= !(1 << id);
            next.update(id, z);
            self.dfs(child, next);
        }
    }
    /// Compile all flat affine domains before the first projection.
    fn search(&mut self, target: i32) {
        self.n.budget = target;
        let mut task = Pending::new(self.tables);
        if task.sum > target {
            return;
        }
        let mut sys = System::new();
        sys.add(Form::variable(255));
        for (i, t) in self.tables.iter().enumerate() {
            let cap = target - task.sum + task.lower[i];
            let mut masks = t.masks.iter().filter(|&&(m, z)| {
                z <= cap && (!self.c.whole || i < SIDE || m == 0) && (!self.c.identity || m == 0)
            });
            let Some(&(m, cost)) = masks.next() else {
                return;
            };
            let mut h = Hull::point(m);
            if !self.c.identity {
                h.extend(u16::MAX);
            }
            let mut low = cost;
            let mut high = cost;
            let mut count = 1;
            for &(v, z) in masks {
                h.extend(v ^ m);
                low = low.min(z);
                high = high.max(z);
                count += 1;
            }
            if !self.c.identity {
                count *= 2;
            }
            if !h.require(&mut sys, i) {
                return;
            }
            task.update(i, low);
            if task.sum > target {
                return;
            }
            if count == 1 << h.dim && high == low {
                task.bits &= !(1 << i);
            }
        }
        self.n.affine = LINES - task.bits.count_ones() as usize;
        self.dfs(sys, task);
    }
}
pub(super) fn solve(tables: &[Price], c: Limits, budget: i32) -> (Vec<Solution>, Stats) {
    let mut s = Search {
        tables,
        c,
        n: Stats::default(),
        result: vec![],
    };
    s.n.lower = Pending::new(tables).sum;
    for bound in s.n.lower..=budget {
        s.search(bound);
        if !s.result.is_empty() || s.stop() {
            break;
        }
    }
    (s.result, s.n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn small(seed: u64) -> Vec<Price> {
        (0..32)
            .map(|i| {
                let mut masks = vec![(0, 0)];
                if i % 16 < 2 {
                    for m in 1u16..=3 {
                        let n = mix((seed << 10) ^ (i << 3) as u64 ^ m as u64);
                        if !n.is_multiple_of(5) {
                            masks.push((m, (n % 7) as i32 - 3));
                        }
                    }
                }
                Price {
                    masks,
                    ..Price::fallback(0, 0)
                }
            })
            .collect()
    }
    #[test]
    fn exact_match_against_all_four_bit_assignments() {
        // Constant rows and columns plus the zero anchor leave only the
        // four top-left cells free. Nonlinear domains have holes and costs.
        for seed in 0..96 {
            let tables = small(seed);
            let config = Limits {
                nodes: 1000,
                draws: 16,
                seed,
                ..Limits::default()
            };
            let (result, stats) = solve(&tables, config, 0);
            let mut expected = BTreeSet::new();
            for bits in 0..16u16 {
                let [a, b] = [bits & 3, bits >> 2];
                let prices = [
                    (0, a),
                    (1, b),
                    (16, (a & 1) | ((b & 1) << 1)),
                    (17, (a >> 1) | (b & 2)),
                ];
                let score: Option<i32> = prices
                    .into_iter()
                    .map(|(i, m)| tables[i].masks.iter().find(|q| q.0 == m).map(|q| q.1))
                    .sum();
                if let Some(cost) = score {
                    expected.insert((cost, bits));
                }
            }
            let low = expected.first().unwrap().0;
            expected.retain(|(cost, _)| *cost == low);
            let got = result
                .iter()
                .map(|q| (q.delta, q.mask[0] | (q.mask[1] << 2)))
                .collect::<BTreeSet<_>>();
            assert_eq!(got, expected, "seed {seed}, stats {stats:?}");
            assert!(!stats.truncated);
        }
    }
    #[test]
    fn incompatible_binary_equations_are_detected() {
        let mut s = System::new();
        assert!(s.line(1, 0x405));
        assert!(s.line(16, 2));
        assert!(!s.line(18, 0));
    }
}
