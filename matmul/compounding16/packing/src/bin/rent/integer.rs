//! Recover whole programs from a fractional master solution. First try
//! just its support, then enlarge by reduced cost. These finite subproblems
//! propose schedules only. Exact price verification of the full relaxation
//! remains separate.
use super::*;
use highs::{HighsSolutionStatus, RowProblem};
use serde_json::Value;

pub(super) struct ResultSet {
    pub x: Vec<f64>,
    pub savings: i64,
    pub trials: Vec<Value>,
}
impl Columns {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn integral(
        &self,
        p: &Program,
        live: &[Life],
        prices: &Prices,
        x: &[f64],
        rc: &[f64],
        gain: f64,
        seconds: f64,
    ) -> Result<ResultSet, String> {
        let mut result = ResultSet {
            x: vec![0.; x.len()],
            savings: 0,
            trials: vec![],
        };
        let scale = if self.trees.compact {
            compact::SCALE
        } else {
            1
        };
        let goal = ((gain + 1e-6) * scale as f64).floor() as i64;
        if goal <= 0 || seconds <= 0. {
            return Ok(result);
        }
        let clock = Instant::now();
        // Expand toward alternatives involving the same values or nearby
        // changes in the same tier. Allow more expensive proposals as the
        // neighborhood grows. This avoids starting with the entire MIP.
        let mut distances = vec![usize::MAX; x.len()];
        for runs in self.by_tier.iter().skip(1) {
            let mut active = vec![];
            for &(col, a, b, _) in runs {
                let i = col.index() - prices.col_base();
                if (x[i] - x[i].round()).abs() > 1e-6 {
                    active.push(a);
                    active.push(b);
                }
            }
            if active.is_empty() {
                continue;
            }
            active.sort_unstable();
            active.dedup();
            for &(col, a, b, _) in runs {
                let i = col.index() - prices.col_base();
                for t in [a, b] {
                    let j = active.partition_point(|&z| z < t);
                    if j > 0 {
                        distances[i] = distances[i].min(t - active[j - 1]);
                    }
                    if j < active.len() {
                        distances[i] = distances[i].min(active[j] - t);
                    }
                }
            }
        }
        let mut previous = 0;
        let tight = (gain - goal as f64 / scale as f64).max(0.);
        let available = (gain - 1. / scale as f64).max(0.);
        for (range, allowance) in [
            (0, -1.),
            (0, tight),
            (1, tight),
            (6, tight),
            (18, available.min(1.)),
            (55, available),
            (180, available),
            (usize::MAX, available),
        ] {
            if result.savings == goal || clock.elapsed().as_secs_f64() > seconds {
                break;
            }
            let mut vars = vec![];
            let mut prob = RowProblem::default();
            let mut ids = vec![None; x.len()];
            let mut owners = vec![vec![]; live.len()];
            let mut matching = vec![vec![]; p.ops.len() + 2];
            let mut traffic = BTreeMap::<usize, Vec<(Col, f64)>>::new();
            for (i, &(route, tier)) in self.items.iter().enumerate() {
                if x[i] < EPS
                    && (distances[i] > range || allowance < 0. || rc[i] < -allowance - 1e-6)
                {
                    continue;
                }
                let saving = if route == relays::RELAY {
                    let path = &self.relays.plans[tier];
                    (p.tiers[path.v] * live[path.v].2) as i64 - path.reads as i64
                } else if route == blocks::BLOCK {
                    let plan = &self.blocks.plans[tier];
                    let before = plan
                        .intervals
                        .iter()
                        .map(|(arc, _)| p.tiers[arc.owner + 511])
                        .sum::<usize>();
                    let inputs = self.blocks.inputs[tier]
                        .iter()
                        .map(|alt| {
                            let g = &self.trees.group[alt.root];
                            let before = g
                                .members
                                .iter()
                                .map(|&v| p.tiers[v] * live[v].2)
                                .sum::<usize>();
                            let after = alt
                                .values
                                .iter()
                                .map(|&(_, z, _, _, w)| z * w)
                                .sum::<usize>();
                            before as i64 - after as i64
                        })
                        .sum::<i64>();
                    before as i64 - self.blocks.physical_cost(tier) as i64
                        + inputs
                        + self.blocks.incentive(tier)
                } else if route == trees::TREE {
                    let alt = &self.trees.variants[tier];
                    let g = &self.trees.group[alt.root];
                    let before = g
                        .members
                        .iter()
                        .map(|&v| p.tiers[v] * live[v].2)
                        .sum::<usize>();
                    let after = alt
                        .values
                        .iter()
                        .map(|&(_, z, _, _, w)| z * w)
                        .sum::<usize>();
                    before as i64 - after as i64
                } else {
                    if route >= self.standard {
                        return Err("integer repair requires whole-tree input columns".into());
                    }
                    let v = self.routes[route].0;
                    (p.tiers[v] as i64 - tier as i64) * live[v].2 as i64
                };
                let deletes = if self.trees.compact && route == trees::TREE {
                    let alt = &self.trees.variants[tier];
                    self.trees.group[alt.root].members.len() as i64 - alt.values.len() as i64
                } else {
                    0
                };
                let saving = saving * scale + deletes;
                let col = prob.add_integer_column(saving as f64, 0..=1);
                ids[i] = Some(col);
                vars.push((i, col, saving));
                if route == relays::RELAY {
                    let plan = &self.relays.plans[tier];
                    let old = live[plan.v].1;
                    owners[plan.v].push((col, 1.));
                    if old != plan.end {
                        matching[old].push((col, -1.));
                        matching[plan.end].push((col, 1.));
                    }
                } else if route == blocks::BLOCK {
                    // Preserve the very same coupling rows as block_column.
                    // Otherwise the MIP can pick just one side of an exchange
                    // or leave a retimed raw input without its products.
                    for &(idx, _, sign) in self.blocks.coupling(tier) {
                        traffic.entry(idx).or_default().push((col, sign));
                    }
                    for alt in &self.blocks.inputs[tier] {
                        for &v in &self.trees.group[alt.root].members {
                            owners[v].push((col, 1.));
                        }
                    }
                    for (arc, _) in &self.blocks.plans[tier].intervals {
                        owners[arc.owner + 511].push((col, 1.));
                        if self.blocks.bundle {
                            continue;
                        }
                        if let Some(ports) = self.ports[arc.from] {
                            for (idx, _) in ports {
                                traffic.entry(idx).or_default().push((col, -1.));
                            }
                        }
                    }
                } else if route == trees::TREE {
                    for &(idx, _) in &self.trees.binding[tier] {
                        traffic
                            .entry(idx)
                            .or_default()
                            .push((col, self.trees.sign(self.trees.variants[tier].root, idx)))
                    }
                    let g = &self.trees.group[self.trees.variants[tier].root];
                    for &v in &g.members {
                        owners[v].push((col, 1.))
                    }
                } else {
                    let (v, end) = self.routes[route];
                    owners[v].push((col, 1.));
                    let start = self.birth.get(route).copied().unwrap_or(live[v].0);
                    if let Some(&Some((idx, _, d))) = self.tie.get(start) {
                        traffic.entry(idx).or_default().push((col, d));
                    }
                    if let Some(Some(ports)) = self.ports.get(start) {
                        for &(idx, _) in ports {
                            traffic.entry(idx).or_default().push((col, -1.))
                        }
                    } else if start != live[v].0 {
                        matching[live[v].0].push((col, 2.));
                        matching[start].push((col, -2.));
                    }
                    let old = live[v].1;
                    if end != old {
                        matching[old].push((col, -1.));
                        matching[end].push((col, 1.))
                    }
                }
            }
            if vars.len() <= previous {
                continue;
            }
            previous = vars.len();
            for row in owners {
                if row.len() > 1 {
                    prob.add_row(..=1, row);
                }
            }
            for row in matching.into_iter().chain(traffic.into_values()) {
                if !row.is_empty() {
                    prob.add_row(0..=0, row);
                }
            }
            let mut cuts = 0;
            for (z, runs) in self.by_tier.iter().enumerate().skip(1) {
                let mut endpoints = vec![];
                for &(col, a, b, d) in runs {
                    let i = col.index() - prices.col_base();
                    if ids[i].is_none() {
                        continue;
                    }
                    endpoints.push((a, i, d as i32));
                    endpoints.push((b, i, -(d as i32)));
                }
                endpoints.sort_unstable();
                let mut active = BTreeMap::<usize, i32>::new();
                let mut t = 0;
                for (u, i, d) in endpoints {
                    if t < u && !active.is_empty() {
                        let slack = *prices.space[z][t..u].iter().min().unwrap();
                        let possible = active.values().map(|v| (*v).max(0)).sum::<i32>();
                        if possible > slack {
                            cuts += 1;
                            prob.add_row(
                                ..=slack,
                                active
                                    .iter()
                                    .map(|(&idx, &amt)| (ids[idx].unwrap(), amt as f64)),
                            );
                        }
                    }
                    t = u;
                    let a = active.entry(i).or_default();
                    *a += d;
                    if *a == 0 {
                        active.remove(&i);
                    }
                }
                assert!(active.is_empty())
            }
            let mut model = prob
                .try_optimise(Sense::Maximise)
                .map_err(|e| format!("integer repair setup failed: {e:?}"))?;
            model.make_quiet();
            model.set_option(
                "time_limit",
                (seconds - clock.elapsed().as_secs_f64())
                    .max(0.1)
                    .min(if range < 180 { seconds * 0.18 } else { seconds }),
            );
            model.set_option("threads", 1);
            model.set_option("mip_rel_gap", 0.);
            let sol = model
                .try_solve()
                .map_err(|e| format!("integer repair failed: {e:?}"))?;
            let feasible = sol.primal_solution_status() == HighsSolutionStatus::Feasible;
            let mut saved = 0i64;
            let mut chosen = vec![];
            if feasible {
                let y = sol.get_solution();
                for &(i, col, d) in &vars {
                    if (y[col] - y[col].round()).abs() > 1e-5 {
                        return Err("non-integral repair".into());
                    }
                    if y[col] > 0.5 {
                        chosen.push(i);
                        saved += d
                    }
                }
                if (sol.objective_value() - saved as f64).abs() > 1e-5 || saved > goal {
                    return Err("unsupported integer repair objective".into());
                }
                if saved > result.savings {
                    result.savings = saved;
                    result.x.fill(0.);
                    for &i in &chosen {
                        result.x[i] = 1.
                    }
                }
            }
            if sol.status() == HighsModelStatus::Infeasible {
                return Err("integer repair rejected a known zero solution".into());
            }
            result.trials.push(json!({"range":range,"allowance":allowance,"columns":vars.len(),"cuts":cuts,"feasible":feasible,"status":format!("{:?}",sol.status()),"chosen":chosen.len(),"saved":saved,"seconds":clock.elapsed().as_secs_f64()}));
        }
        Ok(result)
    }
}

/// Re-use the simplex basis to search for realizable schedules. Price
/// generation has already finished. Branch on a fractional move from
/// that finite pool and add violated time cuts at every new solution.
/// The node budget, branching choices and omitted zero-reduced-cost
/// columns mean this search cannot certify an integer lower bound.
impl Columns {
    fn fork(&self, x: &[f64], path: &[(usize, u8)], pending: &mut Vec<Vec<(usize, u8)>>) -> bool {
        let choice = x
            .iter()
            .enumerate()
            .filter(|(_, v)| (**v - v.round()).abs() > 1e-6)
            .max_by_key(|&(i, v)| {
                let (route, _) = self.items[i];
                let kind = if route == relays::RELAY {
                    4
                } else if route == blocks::BLOCK {
                    3
                } else if route == trees::TREE {
                    2
                } else if route != self.routes[route].0 {
                    1
                } else {
                    0
                };
                (kind, (v.min(1. - v) * 1000.).round() as i32, i)
            });
        if let Some((i, &v)) = choice {
            let high = u8::from(v > 0.5);
            for edge in [1 - high, high] {
                let mut next = path.to_vec();
                next.push((i, edge));
                pending.push(next)
            }
            true
        } else {
            false
        }
    }
    pub(super) fn dive(
        &self,
        mut lp: Model,
        prices: &mut Prices,
        base: &[f64],
        gain: f64,
        budget: usize,
        result: &mut ResultSet,
    ) -> Result<(), String> {
        let clock = Instant::now();
        let target = (gain + 1e-6).floor() as i64;
        let mut pending = vec![];
        self.fork(base, &[], &mut pending);
        let mut previous = Vec::<(usize, u8)>::new();
        let (mut explored, mut solves, mut separated, mut dead) = (0, 0, 0, 0);
        'node: while let Some(path) = pending.pop() {
            if explored >= budget || result.savings == target {
                break;
            }
            explored += 1;
            let shared = path
                .iter()
                .zip(&previous)
                .take_while(|(a, b)| a == b)
                .count();
            for &(i, _) in &previous[shared..] {
                lp.change_column_bounds(self.ids[i], 0..)
            }
            for &(i, edge) in &path[shared..] {
                let v = edge as i32;
                lp.change_column_bounds(self.ids[i], v..=v);
            }
            previous = path;
            loop {
                solves += 1;
                let final_lp = lp
                    .try_solve()
                    .map_err(|e| format!("rounding LP failed: {e:?}"))?;
                let status = final_lp.status();
                if status == HighsModelStatus::Infeasible {
                    lp = final_lp.into();
                    dead += 1;
                    continue 'node;
                }
                if status == HighsModelStatus::ReachedTimeLimit {
                    break 'node;
                }
                if status != HighsModelStatus::Optimal {
                    return Err(format!("rounding status {status:?}"));
                }
                let saving = final_lp.objective_value() + prices.allowance;
                let solution = final_lp.get_solution();
                lp = final_lp.into();
                if saving + 1e-6 < (result.savings + 1) as f64 {
                    dead += 1;
                    continue 'node;
                }
                let x = &solution.columns()[prices.col_base()..];
                let cuts = prices.violations(self, x);
                if !cuts.is_empty() {
                    separated += cuts.len();
                    for (z, t) in cuts {
                        self.cut(&mut lp, prices, z, t)
                    }
                    continue;
                }
                if !self.fork(x, &previous, &mut pending) {
                    if (saving - saving.round()).abs() > 1e-5 || saving > gain + 1e-5 {
                        return Err("inconsistent rounded cost".into());
                    }
                    result.savings = saving.round() as i64;
                    result.x.clone_from_slice(x)
                }
                continue 'node;
            }
        }
        result.trials.push(json!({"nodes":explored,"solves":solves,"cuts":separated,"pruned":dead,"saved":result.savings,"seconds":clock.elapsed().as_secs_f64()}));
        Ok(())
    }
}
