//! Permute a two-by-two-by-two subproblem while retaining all other
//! product identities. An assignment of two bits at each of eight sites
//! describes one of the three roles A(i,k), B(k,j), or C(i,j). A complete
//! move agrees on all shared coordinates and uses every triple once.
use super::{decode, mix, pairs, trees::Pair, Problem, Settings};
use crate::duplex::{self, Block, Edits};
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::HashMap;
use sutro16::{Code, Program};

const UNAVAILABLE: i32 = 1 << 20;
const UNCHANGED: u8 = 0b1100;
// Select exactly two of four positions for the higher of two role labels.
const OWNERS: [u8; 6] = [12, 3, 5, 6, 9, 10];
const AXES: [u8; 3] = [0xf0, 0xcc, 0xaa];
type Labels = [u8; 2];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Cube {
    pub ids: [usize; 3],
    pub axes: [[usize; 2]; 3],
    pub operations: [usize; 8],
    pub ticks: [usize; 8],
}
impl Cube {
    pub fn new(problem: &Problem, ids: [usize; 3]) -> Result<Self, String> {
        let mut axes = [[0; 2]; 3];
        for i in 0..3 {
            if ids[i] >= 256 {
                return Err("cube needs unordered index pairs in 0..256".into());
            }
            axes[i] = decode(ids[i])?.1;
        }
        let [rows, cols, inner] = axes;
        let key = |s: usize| rows[s >> 2] * 256 + cols[s >> 1 & 1] * 16 + inner[s & 1];
        let operations = std::array::from_fn(|s| problem.groups.occurrences[key(s)]);
        let ticks = std::array::from_fn(|s| problem.groups.ranks[key(s)]);
        Ok(Self {
            ids,
            axes,
            operations,
            ticks,
        })
    }
    pub fn keys(wide: bool, spread: usize, fixed: [Option<usize>; 3]) -> Vec<[usize; 3]> {
        let lines = pairs(wide);
        let mut cols = Vec::new();
        let mut rows = Vec::new();
        for id in lines {
            if id < 256 {
                rows.push(id);
            } else {
                cols.push(id - 256);
            }
        }
        let mut inner = pairs(true)
            .into_iter()
            .filter(|&id| {
                id < 256
                    && if spread == 0 {
                        id % 16 == id / 16 + 1 && id / 16 % 2 == 0
                    } else {
                        id % 16 - id / 16 <= spread
                    }
            })
            .collect::<Vec<_>>();
        for (v, opt) in [&mut rows, &mut cols, &mut inner].into_iter().zip(fixed) {
            if let Some(id) = opt {
                *v = vec![id];
            }
        }
        let mut out = Vec::new();
        for &r in &rows {
            for &j in &cols {
                for &k in &inner {
                    out.push([r, j, k]);
                }
            }
        }
        out
    }
    pub fn code(&self) -> u64 {
        (self.ids[0] * 65536 + self.ids[1] * 256 + self.ids[2]) as u64
    }
    fn symbol(self, role: usize, x: usize) -> usize {
        let [rows, cols, inner] = self.axes;
        let (p, q) = (x >> 1, x & 1);
        match role {
            0 => rows[p] * 16 + inner[q],
            1 => 256 + inner[p] * 16 + cols[q],
            _ => 512 + rows[p] * 16 + cols[q],
        }
    }
    fn slots(role: usize, x: usize) -> [usize; 2] {
        let (p, q) = (x >> 1, x & 1);
        [0, 1].map(|u| match role {
            0 => p * 4 + u * 2 + q,
            1 => u * 4 + q * 2 + p,
            _ => p * 4 + q * 2 + u,
        })
    }
    fn spec(self, role: usize, pair: [usize; 2]) -> (Spec, [usize; 4]) {
        let [a, b] = pair.map(|x| Self::slots(role, x));
        let slots = [a[0], a[1], b[0], b[1]];
        let symbols = pair.map(|x| self.symbol(role, x) as u16);
        let positions = slots.map(|x| self.operations[x] as u16);
        (Spec { symbols, positions }, slots)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub settings: Settings,
    pub axes: usize,
    pub moved: usize,
    pub braid: bool,
    pub hold: bool,
    pub budget: i32,
    pub seed: u64,
    pub vary: bool,
    pub draws: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Spec {
    symbols: [u16; 2],
    positions: [u16; 4],
}
impl Spec {
    fn sums(self) -> bool {
        self.symbols[0] >= 512
    }
    fn route(self, problem: &Problem, c: Settings) -> Block {
        Block::scoped(
            &problem.trace,
            self.symbols.map(usize::from),
            self.positions.map(usize::from),
            duplex::Settings {
                slots: c.slots,
                extra: c.raw_free,
                control: false,
            },
        )
    }
    fn pair(self, problem: &Problem, c: Settings) -> Pair {
        Pair::scoped(
            &problem.trace,
            &problem.groups,
            self.symbols.map(|i| i as usize - 512),
            self.positions.map(usize::from),
            c,
        )
    }
}
#[derive(Clone, Copy)]
struct Action {
    spec: Spec,
    delta: i32,
    flip: u8,
    frozen: bool,
}
impl Action {
    fn apply(
        self,
        problem: &Problem,
        edits: &mut Edits,
        c: Settings,
        seed: u64,
    ) -> Result<(), String> {
        if self.frozen {
            return Ok(());
        }
        let price = if self.spec.sums() {
            self.spec
                .pair(problem, c)
                .assign(self.flip as u16, edits, seed)?
        } else {
            self.spec
                .route(problem, c)
                .assign(self.flip as u16, edits)?
        };
        if price != self.delta {
            return Err("inconsistent role quote".into());
        }
        Ok(())
    }
}
#[derive(Clone, Copy)]
struct Quote {
    delta: [i32; 6],
    frozen: bool,
}
#[derive(Clone, Copy)]
struct Half {
    action: Action,
    labels: Labels,
}
#[derive(Clone, Copy)]
struct Role {
    delta: i32,
    labels: Labels,
    actions: [Action; 2],
    pairing: u8,
}
#[derive(Clone, Copy)]
pub struct Proposal {
    roles: [Role; 3],
    pub permutation: [u8; 8],
    pub changes: [u8; 3],
    pub moved: usize,
    pub delta: i32,
}
impl Proposal {
    pub fn report(&self) -> Value {
        json!({"permutation":self.permutation,"changes":self.changes,"moved":self.moved,"delta":self.delta,
            "fees":self.roles.map(|r|r.delta),"pairings":self.roles.map(|r|r.pairing)})
    }
    fn key(&self, seed: u64) -> (i32, Reverse<usize>, Reverse<usize>, u64) {
        let spread = self.changes.iter().filter(|&&n| n > 0 && n < 8).count();
        (
            self.delta,
            Reverse(spread),
            Reverse(self.moved),
            mix(seed ^ u64::from_le_bytes(self.permutation)),
        )
    }
}
#[derive(Default)]
pub struct Stats {
    pub roles: [usize; 3],
    pub orders: usize,
    pub moves: [usize; 4],
    pub feasible: usize,
    pub cached: usize,
    pub computed: usize,
    pub frozen: usize,
}
impl Stats {
    pub fn report(&self) -> Value {
        json!({"roles":self.roles,"orders":self.orders,"moves":self.moves,"feasible":self.feasible,
            "cached":self.cached,"computed":self.computed,"frozen":self.frozen})
    }
}
pub struct Catalog<'a> {
    problem: &'a Problem,
    c: Limits,
    quotes: HashMap<Spec, Quote>,
}
impl<'a> Catalog<'a> {
    pub fn new(problem: &'a Problem, c: Limits) -> Self {
        Self {
            problem,
            c,
            quotes: HashMap::new(),
        }
    }
    fn price(&mut self, spec: Spec, stats: &mut Stats) -> Quote {
        if let Some(&v) = self.quotes.get(&spec) {
            stats.cached += 1;
            return v;
        }
        stats.computed += 1;
        let c = self.c.settings;
        let mut delta = [UNAVAILABLE; 6];
        let count = if self.c.hold { 1 } else { 6 };
        let mask = |i: usize| (UNCHANGED ^ OWNERS[i]) as u16;
        if spec.sums() {
            let pair = spec.pair(self.problem, c);
            for (i, d) in delta.iter_mut().enumerate().take(count) {
                if let Some(v) = pair.fixed(mask(i), c.states).0 {
                    *d = v;
                }
            }
        } else {
            let block = spec.route(self.problem, c);
            for (i, d) in delta.iter_mut().enumerate().take(count) {
                if let Some(v) = block.fixed(mask(i)) {
                    *d = v;
                }
            }
        }
        let frozen = delta[0] > 0;
        if frozen {
            delta[0] = 0;
            stats.frozen += 1;
        }
        let quote = Quote { delta, frozen };
        if self.quotes.len() >= 262144 {
            self.quotes.clear();
        }
        self.quotes.insert(spec, quote);
        quote
    }
    fn halves(
        &mut self,
        cube: Cube,
        role: usize,
        pair: [usize; 2],
        stats: &mut Stats,
    ) -> Vec<Half> {
        let (spec, slots) = cube.spec(role, pair);
        let price = self.price(spec, stats);
        let mut out = Vec::new();
        for (i, &owners) in OWNERS.iter().enumerate() {
            let delta = price.delta[i];
            if delta > self.c.settings.slack {
                continue;
            }
            let mut labels = [0, 0];
            for (j, &slot) in slots.iter().enumerate() {
                let x = pair[((owners >> j) & 1) as usize] as u8;
                labels[0] |= (x >> 1) << slot;
                labels[1] |= (x & 1) << slot;
            }
            out.push(Half {
                labels,
                action: Action {
                    spec,
                    delta,
                    flip: owners ^ UNCHANGED,
                    frozen: i == 0 && price.frozen,
                },
            });
        }
        out
    }
    fn role(&mut self, cube: Cube, id: usize, stats: &mut Stats) -> Vec<Role> {
        let mut results = Vec::new();
        for s in 1..4 {
            let t = if s == 1 { 2 } else { 1 };
            let a = self.halves(cube, id, [0, s], stats);
            let b = self.halves(cube, id, [t, t ^ s], stats);
            for x in &a {
                for y in &b {
                    let labels = [x.labels[0] | y.labels[0], x.labels[1] | y.labels[1]];
                    let delta = x.action.delta + y.action.delta;
                    results.push(Role {
                        labels,
                        delta,
                        pairing: s as u8,
                        actions: [x.action, y.action],
                    });
                }
            }
        }
        let seed = if self.c.vary {
            mix(self.c.seed ^ cube.code() ^ id as u64) % 3
        } else {
            0
        };
        results.sort_unstable_by_key(|r| (r.labels, r.delta, (r.pairing as u64 + seed) % 3));
        results.dedup_by_key(|r| r.labels);
        stats.roles[id] = results.len();
        results
    }
    pub fn candidates(&mut self, cube: Cube) -> (Vec<Proposal>, Stats) {
        let mut stats = Stats::default();
        let a = self.role(cube, 0, &mut stats);
        let b = self.role(cube, 1, &mut stats);
        let c = self.role(cube, 2, &mut stats);
        let mut results = Vec::new();
        for x in &a {
            for y in &b {
                if x.labels[1] != y.labels[0] {
                    continue;
                }
                let [rows, inner] = x.labels;
                let cols = y.labels[1];
                let Ok(index) = c.binary_search_by_key(&[rows, cols], |q| q.labels) else {
                    continue;
                };
                let z = c[index];
                let changes = [
                    (rows ^ AXES[0]).count_ones() as u8,
                    (cols ^ AXES[1]).count_ones() as u8,
                    (inner ^ AXES[2]).count_ones() as u8,
                ];
                let mut used = 0u8;
                let mut moved = 0;
                let permutation = std::array::from_fn(|s| {
                    let val = ((rows >> s & 1) << 2) | ((cols >> s & 1) << 1) | (inner >> s & 1);
                    used |= 1 << val;
                    moved += usize::from(val as usize != s);
                    val
                });
                if used != 255 {
                    continue;
                }
                stats.orders += 1;
                let axes = changes.iter().filter(|&&n| n > 0).count();
                stats.moves[axes] += 1;
                let delta = x.delta + y.delta + z.delta;
                if axes < self.c.axes
                    || moved < self.c.moved
                    || delta > self.c.budget
                    || self.c.braid && changes.contains(&8)
                {
                    continue;
                }
                results.push(Proposal {
                    roles: [*x, *y, z],
                    permutation,
                    changes,
                    moved,
                    delta,
                });
            }
        }
        let seed = self.c.seed ^ cube.code();
        results.sort_unstable_by_key(|q| q.key(seed));
        stats.feasible = results.len();
        results.truncate(self.c.draws);
        (results, stats)
    }
    pub fn replay(&self, cube: Cube, q: Proposal) -> Result<Option<Program>, String> {
        let p = &self.problem.trace.p;
        let mut edits = Edits::new(p);
        for id in [2, 0, 1] {
            for (i, act) in q.roles[id].actions.iter().enumerate() {
                let seed = if self.c.vary {
                    mix(self.c.seed ^ cube.code() ^ (2 * id + i) as u64)
                } else {
                    0
                };
                act.apply(self.problem, &mut edits, self.c.settings, seed)?;
            }
        }
        let v = edits.build()?;
        if v.verify()? as i32 != p.score() as i32 + q.delta {
            return Err("cube price mismatch".into());
        }
        let tags = v.tags()?;
        let mut expected = cube
            .ticks
            .into_iter()
            .zip(q.permutation)
            .map(|(tick, index)| {
                let [r, c, k] = cube.axes;
                let x = index as usize;
                (
                    tick,
                    (((16 * r[x >> 2] + c[x >> 1 & 1]) as u32) << 16) | (1 << k[x & 1]),
                )
            })
            .collect::<Vec<_>>();
        expected.sort_unstable();
        let mut at = 0;
        for (rank, (i, _)) in v
            .ops
            .iter()
            .enumerate()
            .filter(|(_, o)| o.code == Code::Mul)
            .enumerate()
        {
            if rank != expected[at].0 {
                continue;
            }
            if tags[i + 512] != expected[at].1 {
                return Err("wrong product in cube".into());
            }
            at += 1;
            if at == 8 {
                break;
            }
        }
        if v.addresses().is_err() {
            return Ok(None);
        }
        Ok(Some(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Problem {
        Problem::new(Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap()).unwrap()
    }
    fn config() -> Limits {
        Limits {
            settings: Settings::default(),
            axes: 0,
            moved: 0,
            braid: false,
            hold: false,
            budget: 0,
            seed: 53,
            vary: true,
            draws: 128,
        }
    }
    #[test]
    fn each_leg_sees_two_sites_per_role() {
        let plain = Cube::keys(false, 0, [None; 3]);
        assert_eq!(plain.len(), 35 * 56 * 8);
        let p = seed();
        let cube = Cube::new(&p, [0x45, 0x78, 0x56]).unwrap();
        let tags = p.trace.p.tags().unwrap();
        for r in 0..3 {
            let mut used = 0u8;
            for x in 0..4 {
                for s in Cube::slots(r, x) {
                    let tag = tags[cube.operations[s]];
                    let out = (tag >> 16) as usize;
                    let k = (tag as u16).trailing_zeros() as usize;
                    assert_eq!(
                        cube.symbol(r, x),
                        [out / 16 * 16 + k, 256 + k * 16 + out % 16, 512 + out][r]
                    );
                    used |= 1 << s;
                }
            }
            assert_eq!(used, 255);
        }
    }
    #[test]
    fn cube_replays_and_caches_all_six_pairs() {
        let p = seed();
        let cube = Cube::new(&p, [0x01, 0x23, 0x45]).unwrap();
        let mut catalog = Catalog::new(&p, config());
        let (choices, initial) = catalog.candidates(cube);
        assert!(choices.iter().any(|q| q.moved == 0));
        assert_eq!(initial.computed, 18);
        let (_, again) = catalog.candidates(cube);
        assert_eq!(again.cached, 18);
        for plan in choices {
            let result = catalog.replay(cube, plan).unwrap().unwrap();
            assert_eq!(result.verify().unwrap() as i32, 62036 + plan.delta);
        }
    }
}
