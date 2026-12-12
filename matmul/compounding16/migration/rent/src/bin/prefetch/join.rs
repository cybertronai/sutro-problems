//! Combine independently searched, disjoint edits. A lifetime born in
//! the first window can be consumed in the second at a new time. Its
//! tier must be chosen once for the resulting graph, including the gap.
use super::{clock::Clock, settle, Config, Index, Program, Rates, Value, Z};
use crate::{json, model::Problem, scramble, Code, Op, N};
use std::collections::{BTreeMap, BTreeSet};

// Residual price of a value on each tier before and after the edit.
// For a crossing with one modified birth and one modified terminal,
// old + both price differences predicts the joint cost on that tier.
struct Sensitivity {
    old: [f64; Z],
    now: [f64; Z],
}
impl Sensitivity {
    fn centered(mut fees: [f64; Z]) -> [f64; Z] {
        let min = fees[1..].iter().copied().fold(f64::INFINITY, f64::min);
        for x in &mut fees {
            *x -= min
        }
        fees
    }
    fn changed(&self) -> bool {
        (1..Z).any(|z| (self.now[z] - self.old[z]).abs() > 1e-6)
    }
    fn credit(&self, right: &Self) -> f64 {
        (1..Z)
            .map(|z| self.old[z] - self.now[z] - right.now[z])
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

struct Patch {
    lo: usize,
    hi: usize,
    name: Vec<usize>,
    ops: Vec<Op>,
    tiers: Vec<usize>,
    map: Vec<usize>,
    a: usize,
    b: usize,
    local: Vec<[f64; Z]>,
    gain: i32,
    upper: i32,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    impact: BTreeMap<usize, Sensitivity>,
    bound: f64,
}
impl Patch {
    fn delta(&self) -> isize {
        self.ops.len() as isize - (self.hi - self.lo) as isize
    }
    fn lift(&self, v: usize) -> Option<usize> {
        if v < N + self.lo {
            Some(v)
        } else if v < N + self.hi {
            let x = self.map[v - N - self.lo];
            (x != usize::MAX).then_some(x)
        } else {
            v.checked_add_signed(self.delta())
        }
    }
    fn compose(&self, p: &Program, r: &Patch) -> Option<Program> {
        if self.hi > r.lo {
            return None;
        }
        let mut q = Program {
            ops: p.ops[..self.lo].to_vec(),
            tiers: p.tiers[..N + self.lo].to_vec(),
            outputs: vec![],
        };
        q.ops.extend_from_slice(&self.ops);
        q.tiers.extend_from_slice(&self.tiers);
        let mut pass = |items: &[Op], tiers: &[usize], twice: bool| -> Option<()> {
            let lift = |x: usize| self.lift(if twice { r.lift(x)? } else { x });
            for old in items {
                let a = lift(old.a)?;
                let b = if old.code == Code::Copy {
                    a
                } else {
                    lift(old.b)?
                };
                if a >= N + q.ops.len() || b >= N + q.ops.len() {
                    return None;
                }
                q.ops.push(Op {
                    code: old.code,
                    a,
                    b,
                });
            }
            q.tiers.extend_from_slice(tiers);
            Some(())
        };
        pass(
            &p.ops[self.hi..r.lo],
            &p.tiers[N + self.hi..N + r.lo],
            false,
        )?;
        pass(&r.ops, &r.tiers, false)?;
        pass(&p.ops[r.hi..], &p.tiers[N + r.hi..], true)?;
        for &v in &p.outputs {
            q.outputs.push(self.lift(r.lift(v)?)?)
        }
        q.verify().ok()?;
        Some(q)
    }
    fn summary(&self) -> Value {
        json!({"cuts":[self.lo,self.hi],"names":self.name,"gain":self.gain,"upper":self.upper,"delta":self.delta()})
    }
}
#[derive(Default)]
pub(super) struct Pool {
    list: Vec<Patch>,
    sensitive: bool,
}
impl Pool {
    pub fn new(c: &Config) -> Self {
        Self {
            list: vec![],
            sensitive: c.sensitive,
        }
    }
    pub fn record(
        &mut self,
        t: &Index<'_>,
        m: &Problem,
        q: &Program,
        map: &[usize],
        clock: &Clock<'_>,
        upper: i32,
    ) {
        let lo = m.lo;
        let hi = m.hi;
        let end = hi + q.ops.len() - t.p.ops.len();
        let mut inputs = vec![];
        for op in t.p.ops[lo..hi].iter().chain(&q.ops[lo..end]) {
            if op.a < N + lo {
                inputs.push(op.a)
            }
            if op.code != Code::Copy && op.b < N + lo {
                inputs.push(op.b)
            }
        }
        inputs.sort_unstable();
        inputs.dedup();
        let mut outputs = (N + lo..N + hi)
            .filter(|&j| t.lives[j].1 > hi)
            .collect::<Vec<_>>();
        let mut impact = BTreeMap::new();
        let mut bound = upper as f64;
        if self.sensitive {
            let lives = q.lives();
            bound = t.p.score() as f64 - clock.bound(&lives);
            let rates = t.pricing.unwrap();
            for (v, &(a, b, r)) in t.lives.iter().enumerate() {
                if r == 0 || b <= clock.a || a >= clock.b || a >= clock.a && b <= clock.b {
                    continue;
                }
                let Some(&(s, e, w)) = lives.get(map[v]) else {
                    continue;
                };
                if a < clock.a && b > clock.b && r == w && s == a && e >= clock.d {
                    continue;
                }
                let changes = Sensitivity {
                    old: Sensitivity::centered(std::array::from_fn(|z| {
                        (r * z) as f64 + rates.total(a, b, z)
                    })),
                    now: Sensitivity::centered(std::array::from_fn(|z| {
                        (w * z) as f64 + clock.at(e)[z] - clock.at(s)[z]
                    })),
                };
                if !changes.changed() {
                    continue;
                }
                impact.insert(v, changes);
                if a < clock.a {
                    inputs.push(v)
                }
                if b > clock.b {
                    outputs.push(v)
                }
            }
            inputs.sort_unstable();
            inputs.dedup();
            outputs.sort_unstable();
            outputs.dedup();
        }
        self.list.push(Patch {
            lo,
            hi,
            name: m.names.clone(),
            ops: q.ops[lo..end].to_vec(),
            tiers: q.tiers[N + lo..N + end].to_vec(),
            map: map[N + lo..N + hi].to_vec(),
            a: clock.a,
            b: clock.b,
            local: clock.local.clone(),
            gain: t.p.score() as i32 - q.score() as i32,
            upper,
            inputs,
            outputs,
            impact,
            bound,
        })
    }
    fn pairs(&self, c: &Config) -> Vec<(usize, usize, usize)> {
        let mut writers = BTreeMap::<usize, Vec<usize>>::new();
        let mut symbols = BTreeMap::<usize, Vec<usize>>::new();
        let mut order = (0..self.list.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&j| (self.list[j].lo, j));
        let mut all = vec![];
        let mut prior = vec![];
        for &b in &order {
            let y = &self.list[b];
            let mut candidates = BTreeMap::<usize, usize>::new();
            if c.mode & 1073741824 == 0 {
                for v in &y.inputs {
                    if let Some(list) = writers.get(v) {
                        for &j in list {
                            *candidates.entry(j).or_default() += 1;
                        }
                    }
                }
                if c.mode & 2147483648 != 0 {
                    for v in &y.name {
                        if let Some(list) = symbols.get(v) {
                            for &j in list {
                                candidates.entry(j).or_default();
                            }
                        }
                    }
                }
            } else {
                for &j in prior.iter().rev() {
                    let old: &Patch = &self.list[j];
                    if old.hi + c.spread < y.lo && old.lo + c.spread + 1024 < y.lo {
                        break;
                    }
                    candidates.insert(j, 0);
                }
            }
            let mut choices = vec![];
            for (a, shared) in candidates {
                let x = &self.list[a];
                if x.b > y.a
                    || x.hi + c.spread < y.lo
                    || !self.sensitive && x.upper + y.upper < -(c.slack as i32)
                {
                    continue;
                }
                let salt = scramble(c.seed ^ ((a as u64) << 32) ^ b as u64);
                let key = if self.sensitive {
                    let mut credit = 0.;
                    let mut touches = 0;
                    for (&v, p) in &x.impact {
                        if let Some(q) = y.impact.get(&v) {
                            credit += p.credit(q);
                            touches += 1;
                        }
                    }
                    let joint = x.bound + y.bound + credit;
                    if joint + 1e-5 < f64::from(!c.keep) {
                        continue;
                    }
                    let nonlinear = if credit > 1e-5 {
                        2
                    } else if touches > 0 {
                        1
                    } else {
                        0
                    };
                    (
                        -nonlinear,
                        -((credit * 1000.).round() as i32 + touches),
                        salt,
                    )
                } else if c.mode & 4294967296 != 0 {
                    (0, 0, salt)
                } else {
                    (-(x.upper + y.upper).min(1), -((shared as i32).min(2)), salt)
                };
                choices.push((key, a, b, shared));
            }
            if c.mode & 1073741824 != 0 && choices.len() > 8 {
                choices.select_nth_unstable_by_key(8, |e| e.0);
                choices.truncate(8)
            }
            all.extend(choices);
            prior.push(b);
            for &v in &y.outputs {
                writers.entry(v).or_default().push(b)
            }
            for &v in &y.name {
                symbols.entry(v).or_default().push(b)
            }
        }
        all.sort_unstable();
        all.into_iter().map(|(_, a, b, k)| (a, b, k)).collect()
    }
    pub fn run(
        &self,
        t: &Index<'_>,
        c: &Config,
        rates: &Rates,
    ) -> Result<(Option<(Program, Value)>, Value), String> {
        let mut hits = 0;
        let mut solved = 0;
        let mut broken = 0;
        let mut trials = 0;
        let mut benefit = 0;
        let mut best = None;
        let score = t.p.score();
        let mut grade = (score, usize::MAX, 0usize);
        let mut counts = BTreeMap::<String, usize>::new();
        let mut details = vec![];
        let mut distinct = BTreeSet::new();
        let pairs = self.pairs(c);
        let target = score - usize::from(!c.keep);
        for &(i, j, shared) in pairs.iter().take(c.join) {
            let x = &self.list[i];
            let y = &self.list[j];
            let Some(q) = x.compose(t.p, y) else {
                broken += 1;
                continue;
            };
            let clock = Clock::join(rates, x.a, [x.b, y.a], y.b, &x.local, &y.local);
            let lives = q.lives();
            let mut d = settle::Detail::default();
            let (lower, child) = d.run(&q, &lives, c, &clock, target, c.mode & 67108864 != 0)?;
            let upper = (score as f64 - lower + 1e-6).floor() as i32;
            trials += 1;
            if upper > x.upper + y.upper {
                benefit += 1
            }
            if lower > target as f64 + 1e-5 {
                continue;
            }
            hits += 1;
            let mut accepted = false;
            if let Some(child) = child {
                solved += 1;
                let g = (
                    child.score(),
                    child.ops.len(),
                    if c.mode & 134217728 == 0 {
                        0
                    } else {
                        usize::MAX - d.changed - d.rewired
                    },
                );
                if g < grade && child != *t.p {
                    grade = g;
                    accepted = true;
                    let edits = &d.edits;
                    best = Some((
                        child,
                        json!({"left":x.summary(),"right":y.summary(),"lower":lower,
                    "assignment":d.json(),"shared":shared,"tiers":edits,"pair":[i,j]}),
                    ));
                }
            }
            *counts.entry(d.outcome.clone()).or_default() += 1;
            distinct.insert(x.lo);
            distinct.insert(y.lo);
            if c.detail || accepted || details.len() < 4 {
                details.push(json!({"left":x.summary(),"right":y.summary(),"lower":lower,"assignment":d.json(),"shared":shared,"pair":[i,j]}))
            }
            if accepted && grade.0 < score && c.mode & 8388608 == 0 {
                break;
            }
        }
        Ok((
            best,
            json!({"patches":self.list.len(),"possible":pairs.len(),"paired":trials,"broken":broken,
            "overlap_credit":benefit,"promising":hits,"distinct":distinct.len(),"outcomes":counts,"solved":solved,"details":details}),
        ))
    }
}
