//! Joint selection in signed differences from the incumbent. A changed
//! lifetime has an anchor tier and optional substitutions. Its anchor term
//! appears in every edit creating it. A switch may fire only if the life
//! exists, so a single tier menu can be shared by many candidate edits.
use crate::{
    offers,
    rents::Prices,
    trace::{Life, Patch, Trace, STEP},
    Config,
};
use highs::{Col, HighsModelStatus, HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::{collections::BTreeMap, time::Instant};
use sutro16::Program;

mod inventory;
mod polish;
use inventory::Inventory;
const EPS: f64 = 1e-7;
#[derive(Default)]
struct Row {
    lock: Vec<usize>,
    retire: Vec<usize>,
    tiers: Vec<usize>,
}
struct Fresh {
    base: usize,
    enabled: Vec<usize>,
}
#[derive(Clone)]
struct Menu {
    fee: i32,
    delta: Vec<(Life, usize, i32)>,
}
impl Menu {
    fn new() -> Self {
        Self {
            fee: 0,
            delta: vec![],
        }
    }
    fn change(&mut self, q: Life, z: usize, d: i32) {
        self.delta.push((q, z, d));
        self.fee += d * (z * q.w) as i32;
    }
}
struct Model {
    inventory: Inventory,
    patches: Vec<Patch>,
    vars: Vec<Menu>,
    tiers: Vec<(Life, usize)>,
    rows: Vec<(Vec<usize>, Vec<usize>, i32)>,
    defaults: BTreeMap<Life, usize>,
}
fn choices(p: &Prices, q: Life, inc: usize, k: usize, cfg: &Config) -> Vec<usize> {
    let low = p.best(q);
    let mut list = (1..=k)
        .filter(|&z| {
            (inc == 0 || z.abs_diff(inc) <= cfg.radius) && p.fee(q, z) <= low + cfg.slack + EPS
        })
        .collect::<Vec<_>>();
    list.sort_unstable_by(|&z, &w| {
        p.fee(q, z)
            .total_cmp(&p.fee(q, w))
            .then(z.abs_diff(inc).cmp(&w.abs_diff(inc)))
            .then(z.cmp(&w))
    });
    list.truncate(cfg.choices);
    list
}
impl Model {
    fn switch(&mut self, q: Life, z: usize, w: usize) -> usize {
        let mut var = Menu::new();
        var.change(q, z, -1);
        var.change(q, w, 1);
        let id = self.vars.len();
        self.vars.push(var);
        self.tiers.push((q, w));
        id
    }
    fn generate(f: &Trace, p: &Prices, cfg: &Config, info: &mut Value) -> Self {
        let mut tried = BTreeMap::new();
        let mut kept = BTreeMap::new();
        let mut patches = vec![];
        let mut reduced = 0;
        let mut least = 0f64;
        if cfg.inventory == 0 {
            offers::generate(f, p, cfg, |patch| {
                *tried.entry(patch.kind).or_insert(0usize) += 1;
                let old = patch
                    .retire
                    .iter()
                    .map(|&v| p.fee(f.lives[v], f.p.tiers[v]))
                    .sum::<f64>();
                let new = patch.create.iter().map(|&q| p.best(q)).sum::<f64>();
                if new - old > cfg.limit + EPS {
                    return;
                }
                if new < old - EPS {
                    reduced += 1
                }
                least = least.min(new - old);
                *kept.entry(patch.kind).or_insert(0usize) += 1;
                patches.push(patch)
            });
        }
        info["proposals"] = json!({"tried":tried,"kept":kept,"negative":reduced,"least":least});
        let mut fresh = BTreeMap::<Life, Fresh>::new();
        let mut local = (0..f.lives.len() + f.exit + 768)
            .map(|_| Row::default())
            .collect::<Vec<_>>();
        let mut vars = vec![];
        for (i, patch) in patches.iter().enumerate() {
            let mut var = Menu::new();
            for &v in &patch.locks {
                local[v].lock.push(i)
            }
            for &v in &patch.retire {
                local[v].retire.push(i);
                var.change(f.lives[v], f.p.tiers[v], -1)
            }
            for &q in &patch.create {
                let x = fresh.entry(q).or_insert_with(|| {
                    let z = if q.v < f.lives.len() {
                        f.p.tiers[q.v]
                    } else {
                        0
                    };
                    let mut opts = choices(p, q, 0, f.k, cfg);
                    if let Some(pos) = opts.iter().position(|&w| w == z) {
                        opts.swap(0, pos)
                    }
                    Fresh {
                        base: opts[0],
                        enabled: vec![],
                    }
                });
                x.enabled.push(i);
                var.change(q, x.base, 1)
            }
            vars.push(var)
        }
        let mut model = Self {
            inventory: Inventory::select(f, cfg),
            patches,
            vars,
            tiers: vec![],
            rows: vec![],
            defaults: BTreeMap::new(),
        };
        for &q in &f.lives {
            if model.inventory.owners.contains(&f.owner[q.v]) {
                continue;
            }
            let z = f.p.tiers[q.v];
            let j = q.a / STEP;
            let u = q.b / STEP;
            let near = |t: usize| {
                (cfg.first.saturating_sub(cfg.padding)..cfg.stop.saturating_add(cfg.padding))
                    .contains(&t)
            };
            if local[q.v].lock.is_empty() && !near(j) && !near(u) {
                continue;
            }
            for w in choices(p, q, z, f.k, cfg) {
                if w != z {
                    local[q.v].tiers.push(model.switch(q, z, w))
                }
            }
        }
        for item in local {
            if item.lock != item.retire && item.lock.len() > 1 {
                model.rows.push((item.lock, vec![], 1))
            }
            if item.retire.len() + item.tiers.len() > 1 {
                let mut row = item.retire;
                row.extend(item.tiers);
                model.rows.push((row, vec![], 1))
            }
        }
        for (q, set) in fresh {
            let mut switches = vec![];
            model.defaults.insert(q, set.base);
            for w in choices(p, q, 0, f.k, cfg) {
                if w != set.base {
                    switches.push(model.switch(q, set.base, w))
                }
            }
            if !switches.is_empty() {
                model.rows.push((switches, set.enabled, 0))
            }
        }
        model.inventory.fill(f, p, cfg, &mut model.vars, info);
        model
    }

    fn problem(
        &self,
        f: &Trace,
        prices: &Prices,
        cfg: &Config,
        info: &mut Value,
    ) -> Result<(RowProblem, Vec<Col>, Deferred), String> {
        let mut pb = RowProblem::new();
        let mut costs = vec![];
        let mut cols = Vec::new();
        let mut events = vec![vec![]; f.k + 1];
        for (i, var) in self.vars.iter().enumerate() {
            let weight = if i < self.patches.len() { 2. } else { 1. };
            let bonus = if cfg.focus && i < self.patches.len() {
                -50.
            } else if cfg.neutral {
                -1.
            } else {
                1.
            };
            let obj = var.fee as f64 + weight * bonus * 1e-5;
            let col = pb.add_column_with_integrality(obj, 0..=1, !cfg.lp);
            cols.push(col);
            costs.push(obj);
            for &(q, z, d) in &var.delta {
                events[z].push((q.a, i, d));
                events[z].push((q.b, i, -d))
            }
        }
        let mut nz = self.inventory.add_rows(&mut pb, &cols);
        for (pos, neg, cap) in &self.rows {
            pb.add_row(
                ..=*cap,
                pos.iter()
                    .map(|&j| (cols[j], 1.))
                    .chain(neg.iter().map(|&j| (cols[j], -1.))),
            );
            nz += pos.len() + neg.len()
        }
        let mut cuts = 0;
        let mut skip = vec![vec![]; f.k + 1];
        // When the signed loads remain constant on a run of subintervals,
        // only the minimum remaining capacity over the entire run matters.
        for (z, row) in events.iter_mut().enumerate().skip(1) {
            row.sort_unstable();
            let mut active = BTreeMap::<usize, i32>::new();
            let mut pos = 0;
            let mut prev = 0;
            for &(t, i, d) in row.iter() {
                if t > prev && pos > 0 {
                    let free = *f.free[z][prev..t].iter().min().unwrap();
                    if pos > free {
                        let rate = prices.paid[z][t] - prices.paid[z][prev];
                        if cfg.cuts > 0 && active.len() > cfg.cuts && rate < EPS {
                            skip[z].push((prev, free));
                        } else {
                            nz += active.len();
                            if nz > 28_000_000 {
                                return Err(
                                    "more than 28M coefficients, reduce the region or tier menu"
                                        .into(),
                                );
                            }
                            let linear = active.iter().map(|(&j, &w)| (cols[j], w as f64));
                            if cfg.shift && rate > EPS {
                                // Lagrangian cost shift with explicit slack. For
                                // every feasible choice this adds rate * free,
                                // a constant depending only on the parent.
                                let slack = pb.add_column(rate, 0..);
                                for (&j, &w) in &active {
                                    costs[j] += w as f64 * rate
                                }
                                pb.add_row(free..=free, linear.chain([(slack, 1.)]));
                            } else {
                                pb.add_row(..=free, linear);
                            }
                            cuts += 1
                        }
                    }
                }
                let a = active.entry(i).or_default();
                pos -= (*a).max(0);
                *a += d;
                pos += (*a).max(0);
                if *a == 0 {
                    active.remove(&i);
                }
                prev = t
            }
            assert!(active.is_empty());
        }
        if cfg.shift {
            for (&col, cost) in cols.iter().zip(costs) {
                pb.change_column_cost(col, cost)
            }
        }
        info["model"] = json!({"patches":self.patches.len(),"switches":self.tiers.len(),"states":self.defaults.len(),
            "constraints":self.rows.len(),"cuts":cuts,"nonzero":nz,"deferred":skip.iter().map(Vec::len).sum::<usize>()});
        Ok((pb, cols, Deferred { events, skip }))
    }

    fn apply(&self, f: &Trace, indices: &[usize], info: &mut Value) -> Result<Program, String> {
        let mut used = BTreeMap::new();
        let mut tiers = BTreeMap::new();
        let mut patches = vec![];
        let mut delta = 0;
        let mut switches = vec![];
        let mut details = vec![];
        for &i in indices {
            delta += self.vars[i].fee;
            if i < self.patches.len() {
                let patch = &self.patches[i];
                *used.entry(patch.kind).or_insert(0) += 1;
                patches.push(patch);
                details.push(json!([
                    patch.kind,
                    patch
                        .changes
                        .iter()
                        .map(|c| [c.v, c.at, c.op.a, c.op.b])
                        .collect::<Vec<_>>()
                ]));
                for &q in &patch.create {
                    tiers.insert(q, self.defaults[&q]);
                }
            } else {
                let Some(&(q, w)) = self.tiers.get(i - self.patches.len()) else {
                    continue;
                };
                if self.defaults.contains_key(&q) && !tiers.contains_key(&q) {
                    return Err("inactive tier switch".into());
                }
                switches.push((q.v, q.a, q.b, w));
                tiers.insert(q, w);
            }
        }
        info["selected"] =
            json!({"actions":used,"count":patches.len(),"tiers":switches.len(),"delta":delta});
        info["edits"] = json!(details);
        info["changed_tiers"] = json!(switches);
        let out = if self.inventory.owners.is_empty() || indices.is_empty() {
            f.build(&patches, &tiers)?
        } else {
            self.inventory.apply(f, indices, &tiers, info)?
        };
        if out.score() as i32 != f.p.score() as i32 + delta {
            return Err("inconsistent signed objective".into());
        }
        Ok(out)
    }
}

pub fn search(f: &Trace, p: &Prices, cfg: &Config) -> Result<(Program, Value), String> {
    let mut info = json!({"selected":{"count":0,"tiers":0,"delta":0}});
    let start = Instant::now();
    let model = Model::generate(f, p, cfg, &mut info);
    info["generated_s"] = json!(start.elapsed().as_secs_f64());
    let (pb, cols, mut deferred) = model.problem(f, p, cfg, &mut info)?;
    if cols.is_empty() {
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
        h.set_option("solver", "simplex");
    }
    if cfg.verbose {
        eprintln!("{}", info);
        h.set_option("output_flag", true);
        h.set_option("log_to_console", true);
    }
    info["setup_s"] = json!(start.elapsed().as_secs_f64());
    let mut history = vec![];
    let mut use_cols = vec![];
    let mut active = vec![false; cols.len()];
    let mut promising = false;
    let clock = Instant::now();
    let mut round = 0;
    for _ in 0..cfg.rounding + 120 {
        let s = h.try_solve().map_err(|e| format!("HiGHS solve: {e:?}"))?;
        let status = s.status();
        let primal = s.primal_solution_status();
        let solution = s.get_solution();
        let values = &solution.columns()[..cols.len()];
        let mut frac = values
            .iter()
            .enumerate()
            .filter(|(_, x)| (**x - x.round()).abs() > 1e-6)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let price = values
            .iter()
            .zip(&model.vars)
            .map(|(&x, v)| x * v.fee as f64)
            .sum::<f64>();
        history.push(
            json!({"round":round,"status":format!("{status:?}"),"primal":format!("{primal:?}"),
            "delta":price,"fractional":frac.len(),"seconds":clock.elapsed().as_secs_f64()}),
        );
        if primal != HighsSolutionStatus::Feasible {
            break;
        }
        h = s.into();
        if cfg.cuts > 0 {
            let added = deferred.repair(&mut h, &cols, values);
            history.last_mut().unwrap()["added"] = json!(added);
            if added > 0 {
                if clock.elapsed().as_secs_f64() > cfg.seconds {
                    break;
                }
                continue;
            }
        }
        if cfg.polish && cfg.lp {
            promising |= price <= -1. + EPS;
            for (flag, &x) in active.iter_mut().zip(values) {
                *flag |= x > EPS;
            }
        }
        if frac.is_empty() {
            if price < EPS {
                use_cols = values
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &x)| (x > 0.5).then_some(i))
                    .collect();
            }
            break;
        }
        if !cfg.lp
            || status != HighsModelStatus::Optimal
            || round == cfg.rounding
            || clock.elapsed().as_secs_f64() > cfg.seconds
        {
            break;
        }
        round += 1;
        frac.sort_unstable_by(|&i, &j| values[i].total_cmp(&values[j]).then(i.cmp(&j)));
        for &i in &frac[..(frac.len() / 6).max(1)] {
            h.change_column_bounds(cols[i], 0..=0)
        }
    }
    info["solutions"] = json!(history);
    if promising && use_cols.iter().map(|&i| model.vars[i].fee).sum::<i32>() >= 0 {
        if let Some(improving) = model.polish(f, p, cfg, active, &mut info)? {
            use_cols = improving
        }
    }
    let out = model.apply(f, &use_cols, &mut info)?;
    Ok((out, info))
}
/// Recompute signed loads at every omitted cut from sorted changes. Insert
/// one constraint at the peak of each contiguous run of violated cuts.
struct Deferred {
    events: Vec<Vec<(usize, usize, i32)>>,
    skip: Vec<Vec<(usize, i32)>>,
}
impl Deferred {
    fn repair(&mut self, h: &mut highs::Model, cols: &[Col], values: &[f64]) -> usize {
        let mut count = 0;
        for (events, skip) in self.events.iter().zip(&mut self.skip) {
            if skip.is_empty() {
                continue;
            }
            let mut j = 0;
            let mut run = 0.;
            let mut chosen = vec![];
            let mut peak = None;
            let mut best = EPS;
            for (i, &(t, cap)) in skip.iter().enumerate() {
                while j < events.len() && events[j].0 <= t {
                    let (_, id, d) = events[j];
                    run += values[id] * d as f64;
                    j += 1;
                }
                let over = run - cap as f64;
                if over > best {
                    peak = Some(i);
                    best = over
                }
                if over <= EPS {
                    if let Some(v) = peak.take() {
                        chosen.push(v);
                        best = EPS
                    }
                }
            }
            if let Some(v) = peak {
                chosen.push(v)
            }
            if chosen.is_empty() {
                continue;
            }
            j = 0;
            let mut active = BTreeMap::<usize, i32>::new();
            for &i in &chosen {
                let (t, cap) = skip[i];
                while j < events.len() && events[j].0 <= t {
                    let (_, id, d) = events[j];
                    let a = active.entry(id).or_default();
                    *a += d;
                    if *a == 0 {
                        active.remove(&id);
                    }
                    j += 1
                }
                h.add_row(..=cap, active.iter().map(|(&j, &w)| (cols[j], w as f64)));
                count += 1
            }
            let mut i = 0;
            let mut add = chosen.into_iter().peekable();
            skip.retain(|_| {
                let keep = add.peek() != Some(&i);
                if !keep {
                    add.next();
                }
                i += 1;
                keep
            });
        }
        count
    }
}
