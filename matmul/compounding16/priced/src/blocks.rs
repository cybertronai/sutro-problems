//! Reassign arbitrary tiers at block boundaries. Inside each block first
//! keep the incumbent order. If it overflows, enumerate reachable order
//! ideals. Infeasibility yields a cut on all incident assigned values that
//! could change an obstruction. A block accumulating too many conflicts
//! falls back to fixed ordering. The outer relaxation remains heuristic.
use crate::{
    rents::Prices,
    trace::{sources, Trace, N, STEP, U},
    Config,
};
use highs::{Col, HighsModelStatus, HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use sutro16::{Op, Program};

#[path = "repair.rs"]
pub mod repair;
const K: usize = 41;
const LIMIT: usize = 21;
const EPS: f64 = 1e-7;
#[derive(Clone, Copy, Default)]
struct Event {
    z: usize,
    dep: u32,
    release: [(usize, u32); 2],
}

#[derive(Default)]
struct Search {
    events: [Event; LIMIT],
    full: u32,
    seen: Vec<u32>,
    token: u32,
    order: [usize; LIMIT],
    failed: u64,
    frontier: Vec<(u32, usize)>,
    attempts: usize,
}
impl Search {
    fn init(&mut self, f: &Trace, tiers: &[usize], left: usize, right: usize) {
        let size = right - left;
        self.full = (1 << size) - 1;
        if self.seen.len() < 1 << size {
            self.seen.resize(1 << size, 0)
        }
        self.token += 1;
        self.failed = 0;
        self.frontier.clear();
        let base = N + left;
        for v in base..base + size {
            let mut item = Event {
                z: tiers[v],
                ..Default::default()
            };
            for (j, u) in sources(f.p.ops[v - N]).enumerate() {
                if u >= base {
                    item.dep |= 1 << (u - base)
                }
                if f.lives[u].b <= right * STEP {
                    let mut mask = 0;
                    for &consumer in &f.uses[u] {
                        if consumer >= base {
                            mask |= 1 << (consumer - base)
                        }
                    }
                    item.release[j] = (tiers[u], mask)
                }
            }
            self.events[v - base] = item;
        }
    }

    fn visit(&mut self, free: &mut [i32; K], done: u32) -> bool {
        if done == self.full {
            return true;
        }
        if self.seen[done as usize] == self.token {
            return false;
        }
        self.seen[done as usize] = self.token;
        self.attempts += 1;
        let mut candidates = self.full ^ done;
        while candidates != 0 {
            let i = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let e = self.events[i];
            if e.dep & !done != 0 {
                continue;
            }
            let next = done | (1 << i);
            let mut give = [0; 2];
            for (k, &(z, mask)) in e.release.iter().enumerate() {
                if z != 0 && mask & !next == 0 {
                    give[k] = z;
                    free[z] += 1
                }
            }
            if free[e.z] > 0 {
                free[e.z] -= 1;
                self.order[done.count_ones() as usize] = i;
                if self.visit(free, next) {
                    return true;
                }
                free[e.z] += 1;
            } else {
                self.failed |= 1u64 << e.z;
                self.frontier.push((next, e.z));
            }
            for z in give {
                if z != 0 {
                    free[z] -= 1
                }
            }
        }
        false
    }
}

struct Variable {
    v: usize,
    z: usize,
    delta: i32,
    col: Col,
}
struct Allocation {
    vars: Vec<Variable>,
    by_v: Vec<Vec<usize>>,
    checks: Vec<usize>,
    block_end: Vec<usize>,
}
impl Allocation {
    fn new(f: &Trace, rent: &Prices, cfg: &Config) -> Result<(Self, RowProblem), String> {
        let mut pb = RowProblem::new();
        let n = f.p.ops.len();
        let mut checks = vec![0];
        let offset = cfg.seed as usize % cfg.block;
        if offset > 0 && offset < n {
            checks.push(offset)
        }
        while *checks.last().unwrap() < n {
            checks.push((checks.last().unwrap() + cfg.block).min(n))
        }
        let mut block_end = vec![0; n + 1];
        for (i, pair) in checks.windows(2).enumerate() {
            block_end[pair[0] + 1..=pair[1]].fill(i + 1)
        }
        let mut out = Self {
            vars: vec![],
            by_v: vec![vec![]; f.lives.len()],
            checks,
            block_end,
        };
        let mut events = vec![vec![]; f.k + 1];
        let near = |t: usize| {
            (cfg.first.saturating_sub(cfg.padding)..cfg.stop.saturating_add(cfg.padding))
                .contains(&t)
        };
        for &q in &f.lives {
            let z = f.p.tiers[q.v];
            if !(cfg.low..=cfg.high).contains(&z) {
                continue;
            }
            if !near(q.a / STEP) && !near(q.b / STEP) {
                continue;
            }
            let a = out.block_end[q.a / STEP];
            let b = if q.b == f.exit {
                out.checks.len()
            } else {
                out.block_end[q.b / STEP]
            };
            if a == b {
                continue;
            }
            let best = rent.best(q);
            let mut cand = (cfg.low..=cfg.high.min(f.k))
                .filter(|&w| {
                    w != z
                        && w.abs_diff(z) <= cfg.radius
                        && rent.fee(q, w) <= best + cfg.slack + EPS
                })
                .collect::<Vec<_>>();
            cand.sort_unstable_by(|&w, &k| {
                rent.fee(q, w)
                    .total_cmp(&rent.fee(q, k))
                    .then(w.abs_diff(z).cmp(&k.abs_diff(z)))
                    .then(w.cmp(&k))
            });
            for &w in cand.iter().take(cfg.choices) {
                let delta = (w as i32 - z as i32) * q.w as i32;
                let penalty = if cfg.neutral { -0.00001 } else { 0.00001 };
                let col = pb.add_column_with_integrality(delta as f64 + penalty, 0..=1, !cfg.lp);
                let id = out.vars.len();
                out.vars.push(Variable {
                    v: q.v,
                    z: w,
                    delta,
                    col,
                });
                out.by_v[q.v].push(id);
                for (u, s) in [(z, -1), (w, 1)] {
                    events[u].push((a, id, s));
                    events[u].push((b, id, -s));
                }
            }
            if out.by_v[q.v].len() > 1 {
                pb.add_row(..=1, out.by_v[q.v].iter().map(|&i| (out.vars[i].col, 1.)))
            }
        }
        let mut nnz = 0;
        for (z, row) in events.iter_mut().enumerate().skip(1) {
            row.sort_unstable();
            let mut active = BTreeMap::<usize, i32>::new();
            let mut pos = 0;
            let mut prev = 0;
            for &(t, i, d) in row.iter() {
                if t > prev && pos > 0 {
                    let free = out.checks[prev..t]
                        .iter()
                        .map(|&t| f.free[z][t * STEP])
                        .min()
                        .unwrap();
                    if pos > free {
                        nnz += active.len();
                        if nnz > 15_000_000 {
                            return Err("block problem too dense, reduce the tier radius".into());
                        }
                        pb.add_row(
                            ..=free,
                            active.iter().map(|(&j, &v)| (out.vars[j].col, v as f64)),
                        )
                    }
                }
                let x = active.entry(i).or_default();
                pos -= (*x).max(0);
                *x += d;
                pos += (*x).max(0);
                if *x == 0 {
                    active.remove(&i);
                }
                prev = t
            }
        }
        Ok((out, pb))
    }

    /// Enforce capacity on every original interior gap of one block.
    fn restore(&self, f: &Trace, h: &mut highs::Model, block: usize) -> usize {
        let l = self.checks[block];
        let r = self.checks[block + 1];
        let ids = self
            .vars
            .iter()
            .filter(|x| {
                let q = f.lives[x.v];
                q.a < r * STEP && q.b > (l + 1) * STEP
            })
            .collect::<Vec<_>>();
        let mut count = 0;
        let mut free = vec![vec![]; f.k + 1];
        let mut pos = [0; K];
        for t in l + 1..r {
            for &x in &ids {
                let q = f.lives[x.v];
                if q.a <= t * STEP && q.b > t * STEP {
                    free[x.z].push((x.col, 1.));
                    free[f.p.tiers[x.v]].push((x.col, -1.));
                    pos[x.z] += 1
                }
            }
            for z in 1..=f.k {
                let cap = f.free[z][t * STEP];
                if pos[z] > cap {
                    h.add_row(..=cap, free[z].iter().copied());
                    count += 1;
                }
                free[z].clear();
                pos[z] = 0
            }
        }
        count
    }

    /// Other assignments must enable at least one transition leaving
    /// the reachable set. Keeping all incident occupants in each blocked
    /// tier would preserve every obstruction on this frontier.
    fn exclude(
        &self,
        f: &Trace,
        h: &mut highs::Model,
        tiers: &[usize],
        search: &Search,
        block: usize,
    ) -> Result<(), String> {
        let l = self.checks[block];
        let r = self.checks[block + 1];
        let mut terms = vec![];
        let mut rhs = -1;
        let mut inside = [0u32; K];
        let mut common = [u32::MAX; K];
        for &(mask, z) in &search.frontier {
            inside[z] |= mask;
            common[z] &= mask
        }
        for (v, vars) in self.by_v.iter().enumerate() {
            if vars.is_empty() {
                continue;
            }
            let z = tiers[v];
            let q = f.lives[v];
            if search.failed & (1u64 << z) == 0 || q.a > r * STEP || q.b <= l * STEP {
                continue;
            }
            if q.a > l * STEP && inside[z] & (1 << (v - N - l)) == 0 {
                continue;
            }
            if q.b <= r * STEP
                && f.uses[v]
                    .iter()
                    .all(|&u| u < N + l || common[z] & (1 << (u - N - l)) != 0)
            {
                continue;
            }
            if z == f.p.tiers[v] {
                for &i in vars {
                    terms.push((self.vars[i].col, -1.))
                }
            } else {
                let i = vars
                    .iter()
                    .copied()
                    .find(|&i| self.vars[i].z == z)
                    .ok_or("missing occupied column")?;
                terms.push((self.vars[i].col, 1.));
                rhs += 1
            }
        }
        // The original program schedules every block, so a failed assignment
        // must have changed at least one contributing variable.
        if rhs < 0 {
            return Err("empty scheduling conflict".into());
        }
        h.add_row(..=rhs, terms);
        Ok(())
    }
}

fn reorder(
    p: &Program,
    tiers: &[usize],
    orders: &[(usize, Vec<usize>)],
) -> Result<Program, String> {
    let mut order = (N..p.tiers.len()).collect::<Vec<_>>();
    for (l, local) in orders {
        for (i, &j) in local.iter().enumerate() {
            order[l + i] = N + l + j
        }
    }
    let mut ids = vec![U; p.tiers.len()];
    for (i, x) in ids[..N].iter_mut().enumerate() {
        *x = i
    }
    let mut out = Program {
        tiers: tiers[..N].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    for v in order {
        let op = p.ops[v - N];
        if ids[op.a] == U || ids[op.b] == U {
            return Err("forward dependency after scheduling".into());
        }
        ids[v] = out.tiers.len();
        out.tiers.push(tiers[v]);
        out.ops.push(Op {
            a: ids[op.a],
            b: ids[op.b],
            code: op.code,
        });
    }
    out.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
    out.verify()?;
    out.addresses()?;
    Ok(out)
}

pub fn search(f: &Trace, p: &Prices, cfg: &Config) -> Result<(Program, Value), String> {
    let start = Instant::now();
    let (a, pb) = Allocation::new(f, p, cfg)?;
    let mut info = json!({"blocks":a.checks.len()-1,"variables":a.vars.len(),"width":cfg.block,
        "selected":{"count":0,"tiers":0,"delta":0}});
    if a.vars.is_empty() {
        return Ok((f.p.clone(), info));
    }
    let mut h = pb
        .try_optimise(Sense::Minimise)
        .map_err(|e| format!("HiGHS create: {e:?}"))?;
    h.make_quiet();
    h.set_option("threads", 1);
    h.set_option("random_seed", (cfg.seed % 1_000_000) as i32);
    h.set_option("time_limit", cfg.seconds);
    h.set_option("mip_rel_gap", 0.);
    if cfg.lp {
        h.set_option("solver", "simplex")
    }
    if cfg.verbose {
        h.set_option("output_flag", true);
        h.set_option("log_to_console", true)
    }
    info["setup_s"] = json!(start.elapsed().as_secs_f64());
    let mut history = vec![];
    let mut search = Search::default();
    let mut child = f.p.clone();
    let mut coloring = Coloring::default();
    let mut color_states = 0;
    let mut color_success = 0;
    let mut failures = vec![0; a.checks.len()];
    let mut rounds = 0;
    let mut conflicts = 0;
    let mut fixed = 0;
    let clock = Instant::now();
    for _ in 0..cfg.rounding + 250 {
        let s = h.try_solve().map_err(|e| format!("HiGHS solve: {e:?}"))?;
        let status = s.status();
        let primal = s.primal_solution_status();
        let solution = s.get_solution();
        let values = solution.columns();
        let price = values
            .iter()
            .zip(&a.vars)
            .map(|(&x, v)| x * v.delta as f64)
            .sum::<f64>();
        let mut frac = values
            .iter()
            .enumerate()
            .filter(|(_, x)| (**x - x.round()).abs() > 1e-6)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        history.push(
            json!({"round":rounds,"status":format!("{status:?}"),"primal":format!("{primal:?}"),
            "delta":price,"fractional":frac.len(),"seconds":clock.elapsed().as_secs_f64()}),
        );
        if primal != HighsSolutionStatus::Feasible || price > EPS {
            break;
        }
        h = s.into();
        if !frac.is_empty() {
            if !cfg.lp
                || status != HighsModelStatus::Optimal
                || rounds >= cfg.rounding
                || clock.elapsed().as_secs_f64() > cfg.seconds
            {
                break;
            }
            rounds += 1;
            frac.sort_unstable_by(|&i, &j| values[i].total_cmp(&values[j]).then(i.cmp(&j)));
            for &i in &frac[..(frac.len() / 5).max(1)] {
                h.change_column_bounds(a.vars[i].col, 0..=0)
            }
            continue;
        }
        let mut tiers = f.p.tiers.clone();
        let mut free = vec![[0i32; K]; f.p.ops.len() + 2];
        let mut switches = vec![];
        for (&amount, x) in values.iter().zip(&a.vars) {
            if amount < 0.5 {
                continue;
            }
            let q = f.lives[x.v];
            let z = tiers[x.v];
            if z != f.p.tiers[x.v] {
                return Err("duplicate reassignment".into());
            }
            tiers[x.v] = x.z;
            switches.push((x.v, z, x.z));
            for (u, s) in [(z, 1), (x.z, -1)] {
                free[q.a / STEP][u] += s;
                free[q.b / STEP][u] -= s;
            }
        }
        let mut bad = BTreeSet::new();
        let mut delta = [0; K];
        for (t, row) in free.iter_mut().enumerate().take(f.p.ops.len() + 1) {
            for z in 1..=f.k {
                delta[z] += row[z];
                row[z] = f.free[z][t * STEP] + delta[z];
                if row[z] < 0 {
                    if a.checks[a.block_end[t]] == t {
                        return Err("boundary overload".into());
                    }
                    bad.insert(a.block_end[t] - 1);
                }
            }
        }
        let mut orders = vec![];
        let mut rejected = 0;
        let mut cost_adjust = 0;
        for &idx in &bad {
            let l = a.checks[idx];
            let r = a.checks[idx + 1];
            search.init(f, &tiers, l, r);
            let mut avail = free[l];
            if search.visit(&mut avail, 0) {
                orders.push((l, search.order[..r - l].to_vec()));
            } else {
                if cfg.flex >= 2 {
                    coloring.setup(f, &tiers, l, r, &search, cfg);
                    let mut avail = free[l];
                    let cost = coloring.visit(&mut avail, 0, 0, 0);
                    color_states += coloring.visits;
                    if let Some(d) = cost {
                        color_success += 1;
                        cost_adjust += d;
                        for i in 0..r - l {
                            let v = N + l + i;
                            if tiers[v] != coloring.tiers[i] {
                                switches.push((v, tiers[v], coloring.tiers[i]));
                                tiers[v] = coloring.tiers[i];
                            }
                        }
                        orders.push((l, coloring.order[..r - l].to_vec()));
                        continue;
                    }
                }
                rejected += 1;
                if failures[idx] < cfg.retry {
                    a.exclude(f, &mut h, &tiers, &search, idx)?;
                    conflicts += 1;
                } else if failures[idx] == cfg.retry {
                    a.restore(f, &mut h, idx);
                    fixed += 1
                } else {
                    return Err("fixed-order cut did not restore feasibility".into());
                }
                failures[idx] += 1;
            }
        }
        let row = history.last_mut().unwrap();
        row["overloads"] = json!(bad.len());
        row["rejected"] = json!(rejected);
        if rejected == 0 {
            child = reorder(&f.p, &tiers, &orders)?;
            let price = price + cost_adjust as f64;
            if (child.score() as f64 - f.p.score() as f64 - price).abs() > 1e-5 {
                return Err("block objective mismatch".into());
            }
            info["selected"] =
                json!({"count":orders.len(),"tiers":switches.len(),"delta":price.round() as i32});
            info["edits"] = json!(orders);
            info["changed_tiers"] = json!(switches);
            break;
        }
        if clock.elapsed().as_secs_f64() > cfg.seconds {
            break;
        }
    }
    info["solutions"] = json!(history);
    info["conflicts"] = json!(conflicts);
    info["fixed"] = json!(fixed);
    info["states"] = json!(search.attempts);
    info["color_states"] = json!(color_states);
    info["color_success"] = json!(color_success);
    Ok((child, info))
}

/// Extra repair after the fixed-tier order search fails. The key records
/// completed instructions and the tiers of live internal values. A cheaper
/// partial schedule with the same key dominates any later arrival.
#[derive(Clone, Copy, Default)]
struct Flexible {
    dep: u32,
    old: usize,
    options: [usize; 4],
    reads: i32,
    release: [(usize, usize, u32); 2],
}
#[derive(Default)]
struct Coloring {
    events: [Flexible; LIMIT],
    full: u32,
    visits: usize,
    budget: usize,
    target: i32,
    memo: std::collections::HashMap<(u32, u64), i32>,
    tiers: [usize; LIMIT],
    order: [usize; LIMIT],
}
impl Coloring {
    fn setup(
        &mut self,
        f: &Trace,
        tiers: &[usize],
        left: usize,
        right: usize,
        s: &Search,
        cfg: &Config,
    ) {
        self.full = s.full;
        self.memo.clear();
        self.visits = 0;
        self.budget = cfg.nodes;
        let base = N + left;
        for (i, &tier) in tiers[base..N + right].iter().enumerate() {
            let v = base + i;
            let x = s.events[i];
            let mut item = Flexible {
                dep: x.dep,
                old: x.z,
                reads: f.lives[v].w as i32,
                ..Default::default()
            };
            self.tiers[i] = tier;
            item.options[0] = x.z;
            if x.z <= cfg.flex && f.lives[v].b <= right * STEP {
                let mut j = 1;
                for u in 1..=cfg.flex {
                    if u != x.z {
                        item.options[j] = u;
                        j += 1
                    }
                }
            }
            for (j, u) in sources(f.p.ops[v - N]).enumerate() {
                let (z, mask) = x.release[j];
                if z != 0 {
                    item.release[j] = (if u >= base { u - base } else { U }, z, mask)
                }
            }
            self.events[i] = item
        }
    }
    fn visit(&mut self, free: &mut [i32; K], done: u32, colors: u64, cost: i32) -> Option<i32> {
        if self.visits >= self.budget {
            return None;
        }
        if done == self.full {
            return (cost <= self.target).then_some(cost);
        }
        let x = self.memo.entry((done, colors)).or_insert(i32::MAX);
        if *x <= cost {
            return None;
        }
        *x = cost;
        self.visits += 1;
        let mut candidates = self.full ^ done;
        while candidates != 0 {
            let i = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let e = self.events[i];
            if e.dep & !done != 0 {
                continue;
            }
            let next = done | (1 << i);
            let mut leave = colors;
            let mut give = [0; 2];
            for (k, &(j, z, mask)) in e.release.iter().enumerate() {
                if z != 0 && mask & !next == 0 {
                    let u = if j != U {
                        leave &= !(7u64 << (3 * j));
                        self.tiers[j]
                    } else {
                        z
                    };
                    give[k] = u;
                    free[u] += 1
                }
            }
            for z in e.options {
                if z == 0 {
                    break;
                }
                if free[z] <= 0 {
                    continue;
                }
                let updated = if z == e.old {
                    leave
                } else {
                    leave | ((z as u64) << (3 * i))
                };
                let delta = (z as i32 - e.old as i32) * e.reads;
                self.tiers[i] = z;
                self.order[done.count_ones() as usize] = i;
                free[z] -= 1;
                if let Some(out) = self.visit(free, next, updated, cost + delta) {
                    return Some(out);
                }
                free[z] += 1;
            }
            for z in give {
                if z != 0 {
                    free[z] -= 1
                }
            }
            if self.visits >= self.budget {
                break;
            }
        }
        None
    }
}
