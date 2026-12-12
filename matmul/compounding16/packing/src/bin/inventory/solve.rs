//! Optimize a sparse model and add missing capacity constraints on demand.
//! Every fix in a fractional relaxation keeps the original witness feasible.
use super::*;
use highs::{Col, HighsModelStatus, HighsSolutionStatus, RowProblem, Sense};
use std::collections::BTreeSet;
const EPS: f64 = 1e-6;

struct Cuts {
    spans: Vec<Vec<(usize, usize, usize)>>,
    known: Vec<BTreeSet<usize>>,
}
impl Cuts {
    fn new(task: &Task) -> Self {
        let mut spans = vec![vec![]; task.prices.k + 1];
        for (i, v) in task.vars.iter().enumerate() {
            if v.a < v.b {
                spans[v.z].push((v.a, v.b, i))
            }
        }
        let known = vec![BTreeSet::new(); spans.len()];
        Self { spans, known }
    }
    fn terms(
        &mut self,
        task: &Task,
        z: usize,
        t: usize,
        cols: &[Col],
    ) -> Result<Option<(i32, Vec<(Col, f64)>)>, String> {
        if !self.known[z].insert(t) {
            return Err(format!("repeated violated capacity {z} {t}"));
        }
        let cap = (2 * z - 1) as i32 - task.fixed[z][t];
        let mut terms = vec![];
        let mut used = 0;
        for &(a, b, v) in &self.spans[z] {
            if a <= t && t < b {
                terms.push((cols[v], 1.));
                used += i32::from(task.vars[v].original)
            }
        }
        if used > cap {
            return Err(format!("parent capacity {z} {t}"));
        }
        Ok((terms.len() > cap as usize).then_some((cap, terms)))
    }
    /// Keep a row at a strict drop in capacity or the first cut after a
    /// start. A row is also redundant if a tighter cut is reached before
    /// the first release. Any omitted row is checked again after solving.
    fn initial(&self, task: &Task, z: usize) -> Vec<usize> {
        if self.spans[z].is_empty() {
            return vec![];
        }
        let mut start = vec![false; task.horizon + 1];
        let mut stop = vec![false; task.horizon + 1];
        let mut active = vec![0i32; task.horizon + 1];
        for &(a, b, _) in &self.spans[z] {
            start[a] = true;
            stop[b] = true;
            active[a] += 1;
            active[b] -= 1;
        }
        let mut low = i32::MAX;
        let mut columns = 0;
        let mut keep = vec![false; task.horizon];
        for t in 0..task.horizon {
            if start[t] {
                low = i32::MAX
            }
            columns += active[t];
            let room = (2 * z - 1) as i32 - task.fixed[z][t];
            if room < low {
                keep[t] = room < columns;
                low = room;
            }
        }
        let mut chosen = vec![];
        low = i32::MAX;
        for t in (0..task.horizon).rev() {
            if stop[t + 1] {
                low = i32::MAX
            }
            let room = (2 * z - 1) as i32 - task.fixed[z][t];
            if keep[t] && room <= low {
                chosen.push(t)
            }
            low = low.min(room)
        }
        chosen.reverse();
        chosen
    }
    fn violations(&self, task: &Task, x: &[f64]) -> Vec<(usize, usize)> {
        let mut added = vec![];
        let mut delta = vec![0.; task.horizon + 1];
        for z in 1..self.spans.len() {
            if self.spans[z].is_empty() {
                continue;
            }
            delta.fill(0.);
            let mut last = 0;
            let mut first = task.horizon;
            for &(a, b, i) in &self.spans[z] {
                if x[i].abs() < 1e-12 {
                    continue;
                }
                delta[a] += x[i];
                delta[b] -= x[i];
                first = first.min(a);
                last = last.max(b);
            }
            let mut peak = None;
            let mut used = 0.;
            let mut largest = EPS;
            for t in first..last {
                used += delta[t];
                let excess = used + task.fixed[z][t] as f64 - (2 * z - 1) as f64;
                if excess > largest {
                    peak = Some(t);
                    largest = excess
                }
                if excess <= EPS {
                    if let Some(t) = peak.take() {
                        added.push((z, t))
                    }
                    largest = EPS;
                }
            }
            if let Some(t) = peak {
                added.push((z, t))
            }
        }
        added
    }
}
pub(super) fn run(task: &Task, cfg: &Config, info: &mut Value) -> Result<Vec<bool>, String> {
    let clock = Instant::now();
    let mut pb = RowProblem::new();
    let mut rng = Mt::native((cfg.seed >> 2) as u32);
    let mut costs = vec![];
    let mut cols = vec![];
    // Every feasible integer solution selects fewer than 100,000 variables
    // (one level per fixed value, one node per birth, one source per read).
    // The total tie-break spread stays below a single energy point.
    for v in &task.vars {
        let penalty = if cfg.neutral {
            rng.below(16) as f64
        } else if v.original {
            0.
        } else {
            8.
        };
        let cost = v.cost as f64 + penalty / 2097152.;
        costs.push(cost);
        cols.push(if cfg.integer {
            pb.add_integer_column(cost, 0..=1)
        } else {
            pb.add_column(cost, 0..=1)
        })
    }
    let initial = task.parent();
    if cols.is_empty() {
        info["termination"] = json!("fixed");
        return Ok(initial);
    }
    for row in &task.rows {
        pb.add_row(
            row.lo..=row.hi,
            row.terms.iter().map(|&(i, a)| (cols[i], a as f64)),
        );
    }
    let mut cuts = Cuts::new(task);
    let mut prices = 0;
    for z in 1..=task.prices.k {
        let starting = if cfg.separated {
            task.prices.paid(z).collect()
        } else {
            cuts.initial(task, z)
        };
        for t in starting {
            if let Some((cap, terms)) = cuts.terms(task, z, t, &cols)? {
                pb.add_row(..=cap, terms);
                prices += 1;
            }
        }
    }
    info["initial_cuts"] = json!(prices);
    let mut h = pb
        .try_optimise(Sense::Minimise)
        .map_err(|e| format!("HiGHS model error {e:?}"))?;
    h.make_quiet();
    h.set_option("threads", 1);
    h.set_option("random_seed", (cfg.seed % 1000000) as i32);
    h.set_option("mip_rel_gap", 0.);
    if !cfg.integer {
        h.set_option("solver", "simplex");
    }
    if cfg.verbose {
        eprintln!("inventory setup took {:.4}s", clock.elapsed().as_secs_f64())
    }
    let mut history = vec![];
    let mut rounds = 0;
    let mut reason = "limit";
    let mut result = initial.clone();
    for _ in 0..(200 + cfg.rounding) {
        let remain = cfg.seconds - clock.elapsed().as_secs_f64();
        if remain <= 0. {
            reason = "budget";
            break;
        }
        h.set_option("time_limit", cfg.seconds);
        let s = h
            .try_solve()
            .map_err(|e| format!("HiGHS solve error {e:?}"))?;
        let status = s.status();
        let primal = s.primal_solution_status();
        if status == HighsModelStatus::Infeasible {
            return Err("solver deemed a checked witness infeasible".into());
        }
        if primal != HighsSolutionStatus::Feasible {
            history.push(json!({"status":format!("{status:?}"),"primal":format!("{primal:?}")}));
            reason = "no primal";
            break;
        }
        let solution = s.get_solution();
        let x = solution.columns();
        if x.len() != cols.len()
            || x.iter()
                .any(|&v| !v.is_finite() || v < -EPS || v > 1. + EPS)
        {
            return Err("invalid binary assignment domain".into());
        }
        let raw = x.iter().zip(&costs).map(|(&x, &c)| x * c).sum::<f64>();
        if (s.objective_value() - raw).abs() > 1e-4 {
            return Err("solver objective disagrees with returned vector".into());
        }
        let estimated = task.base as f64
            + x.iter()
                .zip(&task.vars)
                .map(|(&value, v)| value * v.cost as f64)
                .sum::<f64>();
        let mut frac = x
            .iter()
            .enumerate()
            .filter(|(_, v)| (**v - v.round()).abs() > EPS)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let add = cuts.violations(task, x);
        let entry = json!({"status":format!("{status:?}"),"energy":estimated,"fractional":frac.len(),"add":add.len(),"elapsed":clock.elapsed().as_secs_f64()});
        if cfg.verbose {
            eprintln!("{entry}")
        }
        history.push(entry);
        h = s.into();
        if !add.is_empty() {
            for (z, t) in add {
                let (cap, terms) = cuts
                    .terms(task, z, t, &cols)?
                    .ok_or("trivial violated cut")?;
                h.add_row(..=cap, terms);
            }
            continue;
        }
        if frac.is_empty() {
            let found = x.iter().map(|&v| v > 0.5).collect::<Vec<_>>();
            if (task.energy(&found) as f64 - estimated).abs() > 1e-3 {
                return Err("rounded energy mismatch".into());
            }
            if task.energy(&found) <= task.energy(&initial) {
                result = found;
                reason = "integral";
            } else if status == HighsModelStatus::Optimal {
                return Err("solver optimum lost against provided witness".into());
            } else {
                reason = "budget"
            }
            break;
        }
        if cfg.integer || rounds == cfg.rounding || status != HighsModelStatus::Optimal {
            reason = "fractional";
            break;
        }
        if !cfg.neutral && estimated > task.energy(&initial) as f64 - 0.98 {
            reason = "no strict gain";
            break;
        }
        rounds += 1;
        rng.shuffle(&mut frac);
        let distance = |i: usize| if initial[i] { 1. - x[i] } else { x[i] };
        frac.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
        let n = if rounds == cfg.rounding {
            frac.len()
        } else {
            (frac.len() / 16).max(1)
        };
        for &idx in &frac[..n] {
            let value = i32::from(initial[idx]);
            h.change_column_bounds(cols[idx], value..=value)
        }
    }
    info["solve_s"] = json!(clock.elapsed().as_secs_f64());
    info["history"] = json!(history);
    info["termination"] = json!(reason);
    Ok(result)
}
