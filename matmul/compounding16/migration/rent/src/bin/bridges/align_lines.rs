//! Permute a pair of contraction labels across overlapping output
//! lines. A raw input can lose and gain several reads in one proposal.
//! Compute all of its suppliers together before checking cut capacity.
#[path = "align_footprint.rs"]
pub(super) mod footprint;
#[path = "align_pack.rs"]
mod pack;
#[path = "align_shapes.rs"]
mod shapes;
use super::{json, scramble, slot, Code, Config, Index, Patch, Plan, Port, Program, Value, N};
use crate::{pricing::Prices, Z};
use footprint::{Alternative, Catalog, Demand, RangeMin};
use std::collections::HashMap;

#[derive(Default)]
struct Counts {
    groups: usize,
    tried: usize,
    repeated: usize,
    cached: usize,
    feasible: usize,
    blanks: usize,
    rejected: usize,
    candidates: usize,
    nodes: usize,
    valid: usize,
    checks: usize,
    recovered: usize,
    stopped: usize,
    limited: usize,
    max_gain: i32,
    max_removed: usize,
}
struct Study<'a, 'b> {
    c: &'a Config,
    t: &'a Index<'b>,
    cat: Catalog<'a, 'b>,
    count: Counts,
    min: RangeMin,
    keys: HashMap<Vec<Demand>, usize>,
    options: Vec<Vec<Alternative>>,
    packing: pack::Pool,
    best: Option<Patch>,
    target: i32,
    tie: u64,
    detail: Value,
}
impl Study<'_, '_> {
    fn reset(&mut self) {
        self.keys.clear();
        self.options.clear();
        self.count.groups += 1;
    }
    fn lookup(&mut self, demands: &[Demand]) -> usize {
        if let Some(&v) = self.keys.get(demands) {
            self.count.cached += 1;
            return v;
        }
        let v = self.options.len();
        let alts = self.cat.options(demands);
        self.count.blanks += usize::from(alts.is_empty());
        self.keys.insert(demands.to_vec(), v);
        self.options.push(alts);
        v
    }
    fn study(&mut self, moves: &mut [Demand], key: &[usize]) -> Result<(), String> {
        self.count.tried += 1;
        let tags = &self.t.tags;
        let name = |d: &Demand| tags[d.old.src] as usize % N;
        moves.sort_unstable_by_key(|d| (name(d), d.old.at));
        let mut keys = Vec::with_capacity(moves.len());
        let mut extra = self.cat.prices.as_ref().map_or(0, |p| p.gap);
        let mut repeated = 0;
        for group in moves.chunk_by(|a, b| name(a) == name(b)) {
            let idx = self.lookup(group);
            let Some(top) = self.options[idx].first() else {
                return Ok(());
            };
            extra += top.estimate;
            repeated += usize::from(group.len() > 1);
            keys.push(idx);
        }
        self.count.feasible += 1;
        self.count.repeated += usize::from(repeated != 0);
        if extra < self.target
            || self.c.align_drop > 0
                && !keys
                    .iter()
                    .any(|&i| self.options[i].iter().any(|a| !a.removed.is_empty()))
        {
            self.count.rejected += 1;
            return Ok(());
        }
        self.count.candidates += 1;
        self.count.max_gain = self.count.max_gain.max(extra);
        keys.sort_unstable_by_key(|&k| (self.options[k].len(), k));
        let mut solver =
            footprint::Solver::new(&self.min, &self.options, &keys, self.c.align_limit);
        let seed = key.iter().fold(self.c.stream.seed as u64, |code, &x| {
            scramble(code ^ x as u64)
        });
        let mut scratch = Result::Ok(());
        solver.solve(extra, self.target, |est, choice| {
            let mut tie = choice
                .iter()
                .fold(seed, |code, &x| scramble(code ^ x as u64));
            if self.c.align_drop > 0 {
                let deleted = keys
                    .iter()
                    .zip(choice)
                    .map(|(&id, &n)| self.options[id][n].removed.len())
                    .sum::<usize>();
                if deleted == 0 {
                    return Some(self.target);
                }
                self.count.max_removed = self.count.max_removed.max(deleted);
                tie = ((deleted as u64) << 48) | (tie >> 16);
            }
            self.count.valid += 1;
            if self.c.align_stage > 0 && est == 0 {
                self.packing.offer(
                    self.c,
                    key,
                    tie,
                    keys.iter()
                        .zip(choice)
                        .map(|(&id, &n)| &self.options[id][n]),
                );
                return Some(self.target);
            }
            if est < self.target || est == self.target && tie <= self.tie {
                return Some(self.target);
            }
            if self.cat.prices.is_some() && self.count.checks >= self.c.align_checks {
                self.count.stopped += 1;
                return None;
            }
            if let Err(e) = self.install(key, &keys, choice, tie, est) {
                scratch = Err(e);
                return None;
            }
            Some(self.target)
        });
        self.count.nodes += solver.nodes;
        self.count.limited += usize::from(solver.clipped);
        scratch
    }
    fn install(
        &mut self,
        key: &[usize],
        keys: &[usize],
        choice: &[usize],
        tie: u64,
        estimate: i32,
    ) -> Result<(), String> {
        let t = self.t;
        let mut edits = vec![];
        let mut removed = vec![];
        let mut nominal = 0;
        for (&id, &n) in keys.iter().zip(choice) {
            let edge = &self.options[id][n];
            nominal += edge.nominal;
            edits.extend_from_slice(&edge.edits);
            removed.extend_from_slice(&edge.removed);
        }
        let mut ranges = edits.iter().map(|d| d[0]).collect::<Vec<_>>();
        ranges.extend_from_slice(&removed);
        ranges.sort_unstable();
        let lo = ranges[0];
        let hi = ranges.last().unwrap() + 1;
        ranges.retain(|&at| t.p.ops[at].code == Code::Mul);
        let first = ranges[0];
        let last = *ranges.last().unwrap();
        let mut ops = t.p.ops[lo..hi].to_vec();
        for &[at, x, y] in &edits {
            let op = &mut ops[at - lo];
            if op.a == x {
                op.a = y;
                if op.code == Code::Copy {
                    op.b = y;
                }
            } else if op.b == x && op.code == Code::Mul {
                op.b = y;
            } else {
                return Err("unmatched raw k transposition".into());
            }
        }
        let order = (lo..hi)
            .filter(|i| !removed.contains(i))
            .collect::<Vec<_>>();
        let mut patch = Patch {
            plan: Plan {
                left: t.chain(first, 0),
                right: t.chain(last, 0),
                source: edits[0][1],
                extra: None,
                double: None,
                plain: true,
                rotate: false,
                closed: true,
                split: 170 + self.c.align_shape,
                gap: lo,
                invert: false,
                offset: 0,
            },
            lo,
            hi,
            ops: order.iter().map(|&i| ops[i - lo]).collect(),
            tiers: order.iter().map(|&i| t.p.tiers[N + i]).collect(),
            order,
            saving: nominal,
            remote: 0,
            flips: vec![],
            balanced: vec![],
        };
        let mut gain = nominal;
        if let Some(dual) = &self.cat.prices {
            self.count.checks += 1;
            let [a, b] = self.c.align_pool;
            let mut q = patch.draft(t.p);
            let original = q.tiers.clone();
            if self.c.loan.reflow > 0 {
                dual.recover(&mut q, &[&patch], 0, 0, false)?;
            } else {
                crate::assign::assign(&mut q, a, b, 0, 0)?;
            }
            gain = t.p.score() as i32 - q.score() as i32;
            if gain > estimate {
                return Err("joint raw pricing underestimated recovered gain".into());
            }
            if gain < self.target || gain == self.target && tie <= self.tie {
                return Ok(());
            }
            self.count.recovered += 1;
            patch.balanced = q
                .tiers
                .iter()
                .enumerate()
                .filter_map(|(i, &z)| (original[i] != z).then_some((i, z)))
                .collect();
            patch.saving = gain;
        }
        self.target = gain;
        self.tie = tie;
        self.detail = json!({"shape":self.c.align_shape,"key":key,"saving":gain,"nominal":nominal,"upper":estimate,
            "cuts":[lo,hi],"rank":[t.rank[first]+1,t.rank[last]+1],"changed":edits.len(),"reassigned":patch.balanced.len(),
            "raw":t.tags[edits[0][1]]as usize%N,"edits":edits});
        if !removed.is_empty() {
            self.detail["removed"] = json!(removed);
        }
        self.best = Some(patch);
        Ok(())
    }
}

fn solve(p: &Program, c: &Config) -> Result<(Option<Patch>, Value, pack::Pool), String> {
    let mut t = Index::new(p)?;
    let [a, b] = c.align_pool;
    let prices = if a > 0 {
        for free in &mut t.free {
            free[a] += free[b];
        }
        Some(Prices::select(p, a, b, c.loan.smooth))
    } else {
        None
    };
    let mut study = Study {
        t: &t,
        c,
        cat: Catalog::new(&t, c, prices),
        min: RangeMin::new(&t),
        count: Counts::default(),
        keys: HashMap::new(),
        options: vec![],
        packing: pack::Pool::default(),
        best: None,
        target: i32::from(!c.neutral),
        tie: 0,
        detail: Value::Null,
    };
    if c.align_shape >= 2 {
        shapes::direct(&mut study)?;
    } else {
        shapes::branches(&mut study)?;
    }
    let n = study.count;
    let mut stats = json!({"pairs":n.groups,"tried":n.tried,"eligible":n.feasible,"ordered":n.valid,"nodes":n.nodes,
        "move":study.detail,"lines":{"repeat":n.repeated,"empty":n.blanks,"cached":n.cached,"bound":n.rejected,
        "possible":n.candidates,"gain":n.max_gain,"clipped":n.limited}});
    if c.align_drop > 0 {
        stats["lines"]["max_removed"] = json!(n.max_removed);
    }
    if let Some(dual) = study.cat.prices {
        stats["pool"] = json!({"tiers":c.align_pool,"gap":dual.gap,"assignments":n.checks,"recovered":n.recovered,"stopped":n.stopped});
    }
    Ok((study.best, stats, study.packing))
}

pub(super) fn run(p: &Program, c: &Config) -> Result<(Option<Patch>, Value), String> {
    let (best, stats, _) = solve(p, c)?;
    Ok((best, stats))
}
pub(super) fn prepare(p: &Program, c: &Config, seed: u64) -> Result<(Program, Vec<Value>), String> {
    let mut trial = c.clone();
    trial.neutral = true;
    trial.stream.seed = seed as usize;
    let (best, stats, pack) = solve(p, &trial)?;
    if let Some(q) = best {
        return Ok((q.apply(p)?, vec![stats["move"].clone()]));
    }
    pack.assemble(p, c)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Program {
        Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap()
    }
    #[test]
    fn line_and_rectangle_ties_reconstruct_exactly() {
        let p = seed();
        for shape in [2, 3] {
            let c = Config {
                axis: 3,
                align: 1,
                align_lines: 2,
                align_shape: shape,
                align_gap: 8,
                align_span: 6,
                neutral: true,
                ..Config::default()
            };
            let (best, s) = run(&p, &c).unwrap();
            let q = best.unwrap().apply(&p).unwrap();
            assert!(s["lines"]["repeat"].as_u64().unwrap() > 0);
            let changed = p
                .tags()
                .unwrap()
                .iter()
                .zip(q.tags().unwrap())
                .enumerate()
                .filter(|(i, (old, new))| {
                    *i >= N && p.ops[*i - N].code == Code::Mul && **old != *new
                })
                .count();
            assert_eq!(changed, if shape == 2 { 4 } else { 8 });
        }
    }
    #[test]
    fn packed_lines_respect_disjointness_and_shared_slots() {
        let p = seed();
        let c = Config {
            axis: 3,
            align: 1,
            align_lines: 2,
            align_shape: 2,
            align_gap: 8,
            align_span: 6,
            align_stage: 12,
            align_bias: 3,
            ..Config::default()
        };
        let (q, rows) = prepare(&p, &c, 91837).unwrap();
        let (r, again) = prepare(&p, &c, 91837).unwrap();
        assert_eq!(rows, again);
        assert!(rows.len() > 1);
        assert_eq!(q.emit().unwrap(), r.emit().unwrap());
        assert_eq!(q.verify().unwrap(), p.score());
        assert_eq!(p.tiers, q.tiers);
        let before = p
            .ops
            .iter()
            .zip(&q.ops)
            .filter(|(x, y)| x.a != y.a || x.b != y.b)
            .count();
        assert_eq!(before, 4 * rows.len());
    }

    #[test]
    fn contract_three_rows_and_remove_one_supplier() {
        let p = seed();
        let mut c = Config {
            axis: 2,
            align: 1,
            align_lines: 3,
            align_shape: 2,
            align_gap: 96,
            align_span: 6,
            low: 394,
            high: 400,
            align_pool: [1, 2],
            align_drop: 4,
            neutral: true,
            ..Config::default()
        };
        c.loan.smooth = 12;
        c.loan.reflow = 1;
        let (p0, s) = run(&p, &c).unwrap();
        let q = p0.unwrap().apply(&p).unwrap();
        assert_eq!(q.ops.len() + 1, p.ops.len());
        assert_eq!(q.score(), p.score());
        assert_eq!(s["move"]["removed"], json!([987]));
        c.align_pool = [0, 0];
        c.loan.smooth = 0;
        c.loan.reflow = 0;
        assert!(run(&p, &c).unwrap().0.is_none());
    }
    #[test]
    fn removed_alias_can_make_its_parent_obsolete() {
        let p = seed();
        let mut c = Config {
            axis: 3,
            align: 1,
            align_lines: 2,
            align_shape: 2,
            align_gap: 8,
            align_span: 6,
            neutral: true,
            ..Config::default()
        };
        let (_, s) = run(&p, &c).unwrap();
        let read = &s["move"]["edits"][0];
        let at = read[0].as_u64().unwrap() as usize;
        let old = read[1].as_u64().unwrap() as usize;
        let mut b = p.clone();
        let map = |v: usize| if v >= N + at { v + 2 } else { v };
        for op in &mut b.ops[at..] {
            op.a = map(op.a);
            op.b = map(op.b);
        }
        for id in &mut b.outputs {
            *id = map(*id);
        }
        let op = &mut b.ops[at];
        if op.a == old {
            op.a = N + at + 1;
        } else {
            assert_eq!(op.b, old);
            op.b = N + at + 1;
        }
        for (i, x) in [old, N + at].into_iter().enumerate() {
            b.ops.insert(
                at + i,
                sutro16::Op {
                    code: Code::Copy,
                    a: x,
                    b: x,
                },
            );
            b.tiers.insert(N + at + i, 30 + i);
        }
        b.addresses().unwrap();
        assert_eq!(p.score() + 61, b.verify().unwrap());
        c.align_drop = 2;
        c.align_gap = 16;
        c.low = s["move"]["rank"][0].as_u64().unwrap() as usize - 1;
        c.high = s["move"]["rank"][1].as_u64().unwrap() as usize;
        c.axis = s["move"]["key"][0].as_u64().unwrap() as usize;
        c.align_checks = 100000;
        c.neutral = false;
        for pair in [[0, 0], [1, 2]] {
            c.align_pool = pair;
            let (best, s) = run(&b, &c).unwrap();
            let q = best
                .unwrap_or_else(|| panic!("missing synthetic option {pair:?} {s}"))
                .apply(&b)
                .unwrap();
            assert!(q.ops.len() <= p.ops.len());
            assert!(q.score() <= p.score());
            assert!(s["move"]["removed"].as_array().unwrap().len() >= 2);
        }
    }
}
