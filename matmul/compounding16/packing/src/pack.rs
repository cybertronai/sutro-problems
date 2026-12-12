//! Sweep occupancy differences. Two adjacent cuts with the same active
//! columns need only the tighter capacity constraint. For each selected
//! candidate its coefficient is the signed occupancy change from its base.
//! Presolve discards an offer if even the largest possible releases by
//! other owners cannot make room for it. Excluding the offer's own owner
//! matters because at most one alternative per owner can be selected.
use crate::{
    columns::{Candidate, GROUPS},
    Config,
};
use highs::{HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;
use sutro_copy_search::Room;
type Cut = BTreeMap<usize, i32>;
struct Sweep {
    events: Vec<Vec<(usize, usize, i32)>>,
}
impl Sweep {
    fn new(pool: &[Candidate], k: usize) -> Self {
        let mut events = vec![vec![]; k + 1];
        for (i, cand) in pool.iter().enumerate() {
            for r in &cand.runs {
                events[r.z].push((r.a, i, r.diff));
                events[r.z].push((r.b, i, -r.diff));
            }
        }
        for tier in &mut events {
            tier.sort_unstable()
        }
        Self { events }
    }
    fn cuts(
        &self,
        room: &Room,
        alive: &[bool],
        mut visit: impl FnMut(&Cut, i32) -> Result<(), String>,
    ) -> Result<(), String> {
        for (z, events) in self.events.iter().enumerate().skip(1) {
            let mut active = Cut::new();
            let (mut prev, mut positive) = (0, 0i32);
            for &(t, col, change) in events {
                if !alive[col] {
                    continue;
                }
                if t > prev && positive > 0 {
                    let cap = room.minimum(z, prev, t, positive as usize) as i32;
                    if cap < positive {
                        visit(&active, cap)?
                    }
                }
                let curr = active.entry(col).or_default();
                positive -= (*curr).max(0);
                *curr += change;
                positive += (*curr).max(0);
                if *curr == 0 {
                    active.remove(&col);
                }
                prev = t;
            }
            assert!(active.is_empty())
        }
        Ok(())
    }
    fn reduce(
        &self,
        room: &Room,
        alive: &mut Vec<bool>,
        pool: &[Candidate],
    ) -> Result<usize, String> {
        let mut best = [0i32; GROUPS];
        let mut touched = vec![];
        let mut passes = 0;
        for _ in 0..10 {
            let mut valid = alive.clone();
            self.cuts(room, alive, |cut, cap| {
                let mut room = cap;
                for (&i, &v) in cut {
                    if v >= 0 {
                        continue;
                    }
                    let g = pool[i].group;
                    if best[g] == 0 {
                        touched.push(g)
                    }
                    let old = best[g];
                    best[g] = old.min(v);
                    room += old - best[g];
                }
                for (&i, &v) in cut {
                    if v > 0 && v > room + best[pool[i].group] {
                        valid[i] = false
                    }
                }
                for g in touched.drain(..) {
                    best[g] = 0
                }
                Ok(())
            })?;
            passes += 1;
            if *alive == valid {
                break;
            }
            *alive = valid;
        }
        Ok(passes)
    }
}
pub fn solve(room: &Room, pool: &[Candidate], cfg: &Config) -> Result<(Vec<usize>, Value), String> {
    let clock = Instant::now();
    let sweep = Sweep::new(pool, room.k);
    let mut alive = vec![true; pool.len()];
    let passes = sweep.reduce(room, &mut alive, pool)?;
    let mut chosen = vec![];
    let mut rows = 0;
    let mut nonzeros = 0;
    let mut status = String::from("empty");
    let mut primal = String::from("none");
    let mut objective = 0.;
    let mut variables = 0;
    let mut negative = 0;
    let mut mip = 0.;
    let mut setup = 0.;
    let mut pb = RowProblem::default();
    let mut by_owner = vec![vec![]; GROUPS];
    let mut columns = vec![None; pool.len()];
    for (i, col) in pool.iter().enumerate().filter(|(i, _)| alive[*i]) {
        // An integer point of energy exceeds the total tie-breaking
        // bonus for modifying any number of owners.
        let reward = if cfg.neutral { -1. } else { 1. };
        let j = pb.add_integer_column(col.price as f64 * 1024. + reward, 0..=1);
        columns[i] = Some(j);
        by_owner[col.group].push((j, 1.));
        variables += 1;
        if col.price < 0 {
            negative += 1
        }
    }
    for owners in by_owner.iter().filter(|v| v.len() > 1) {
        pb.add_row(..=1, owners.iter().copied());
        rows += 1;
        nonzeros += owners.len();
    }
    if variables > 0 && (negative > 0 || cfg.neutral) {
        let mut occupied = vec![];
        let mut owner_cap = [0; GROUPS];
        sweep.cuts(room, &alive, |cut, cap| {
            let mut worst = 0;
            for (&i, &amount) in cut {
                if amount <= 0 {
                    continue;
                }
                let g = pool[i].group;
                if owner_cap[g] == 0 {
                    occupied.push(g)
                }
                let old = owner_cap[g];
                owner_cap[g] = old.max(amount);
                worst += owner_cap[g] - old;
                if worst > cap {
                    break;
                }
            }
            for g in occupied.drain(..) {
                owner_cap[g] = 0
            }
            if worst > cap {
                nonzeros += cut.len();
                if nonzeros > 25_000_000 {
                    return Err("more than 25M nonzero terms, use a lower --cap".into());
                }
                pb.add_row(
                    ..=cap,
                    cut.iter()
                        .map(|(&i, &coef)| (columns[i].unwrap(), coef as f64)),
                );
                rows += 1;
            }
            Ok(())
        })?;
        let mut model = pb
            .try_optimise(Sense::Minimise)
            .map_err(|e| format!("construct model: {e:?}"))?;
        model.make_quiet();
        model.set_option("threads", 1);
        model.set_option("random_seed", (cfg.seed % 1_000_000) as i32);
        model.set_option("mip_rel_gap", 0.);
        model.set_option("time_limit", cfg.seconds);
        if std::env::var_os("SUTRO_PACK_LOG").is_some() {
            model.set_option("output_flag", true);
            model.set_option("log_to_console", true);
        }
        // Avoid a supplied incumbent. On one preprocessed 4,658-variable
        // instance the supplied all-zero vector and objective disagreed.
        if !cfg.presolve {
            model.set_option("presolve", "off");
        }
        setup = clock.elapsed().as_secs_f64();
        let solve = Instant::now();
        let solved = model
            .try_solve()
            .map_err(|e| format!("integer selection: {e:?}"))?;
        mip = solve.elapsed().as_secs_f64();
        status = format!("{:?}", solved.status());
        primal = format!("{:?}", solved.primal_solution_status());
        objective = solved.objective_value();
        if solved.primal_solution_status() == HighsSolutionStatus::Feasible {
            let result = solved.get_solution();
            if std::env::var_os("SUTRO_PACK_LOG").is_some() {
                eprintln!(
                    "sum x {} objective {objective} status {status} {primal}",
                    result.columns().iter().sum::<f64>()
                );
            }
            for (i, col) in columns.iter().enumerate() {
                if let Some(j) = col {
                    let val = result[*j];
                    if (val - val.round()).abs() > 1e-5 {
                        return Err("nonintegral plan".into());
                    }
                    if val > 0.5 {
                        chosen.push(i)
                    }
                }
            }
        }
    }
    let obj = chosen.iter().map(|&i| pool[i].price).sum::<i32>();
    let expected = 1024. * (obj as f64)
        + if cfg.neutral {
            -(chosen.len() as f64)
        } else {
            chosen.len() as f64
        };
    if primal == "Feasible" && (!objective.is_finite() || (expected - objective).abs() > 1e-4) {
        return Err(format!(
            "solver output {objective} does not match reconstructed objective {expected}, {primal}"
        ));
    }
    if obj > 0 {
        chosen.clear()
    }
    let info = json!({"status":status,"variables":variables,"negative":negative,"passes":passes,
        "rows":rows,"nonzeros":nonzeros,"changes":chosen.len(),"setup":setup,"mip":mip,"delta":obj,
        "total":clock.elapsed().as_secs_f64(),"primal":primal,"objective":objective});
    Ok((chosen, info))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columns::{PlanEdit, Run};
    use sutro_copy_search::{Cell, Mt};
    #[test]
    fn exact_subset_control() {
        // Compare all 256 masks on each of 100 small signed occupancy
        // problems, varying shared owners, capacities and tie policy.
        let mut rng = Mt::native(487);
        for case in 0..100 {
            let mut r = Room::new(4, 17);
            for z in 1..=4 {
                for t in 0..17 {
                    for _ in 0..rng.below(z * 2) {
                        r.change(Cell { z, a: t, b: t + 1 }, false)
                    }
                }
            }
            let options = (0..8)
                .map(|v| {
                    let mut runs = vec![];
                    for z in 1..=4 {
                        let a = rng.below(17);
                        let b = a + 1 + rng.below(17 - a);
                        let diff = rng.below(5) as i32 - 2;
                        if diff != 0 {
                            runs.push(Run { z, a, b, diff })
                        }
                    }
                    Candidate {
                        group: rng.below(6),
                        price: rng.below(7) as i32 - 4,
                        runs,
                        action: PlanEdit::Price { v, z: 1 },
                        pressure: 0,
                    }
                })
                .collect::<Vec<_>>();
            let cfg = Config {
                neutral: case % 2 == 0,
                ..Default::default()
            };
            let (chosen, _) = solve(&r, &options, &cfg).unwrap();
            let price = |i: usize| options[i].price * 1024 + if cfg.neutral { -1 } else { 1 };
            let got = chosen.iter().copied().map(price).sum::<i32>();
            let mut best = 0;
            'mask: for mask in 0..256 {
                let mut load = [[0; 17]; 5];
                let mut seen = [false; 6];
                let mut val = 0;
                for (i, c) in options.iter().enumerate() {
                    if mask & (1 << i) == 0 {
                        continue;
                    }
                    if seen[c.group] {
                        continue 'mask;
                    }
                    seen[c.group] = true;
                    val += price(i);
                    for run in &c.runs {
                        for t in run.a..run.b {
                            load[run.z][t] += run.diff
                        }
                    }
                }
                for (z, row) in load.iter().enumerate().skip(1) {
                    for (t, &x) in row.iter().enumerate() {
                        if x > r.count(z, t) as i32 {
                            continue 'mask;
                        }
                    }
                }
                best = best.min(val)
            }
            assert_eq!(got, best, "case {case}");
        }
    }
}
