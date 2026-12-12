//! Fit integer credit hints via a small LP. A one-date bound for A and
//! its partner for B share one variable with opposite signs. Eliminate
//! that variable unless a multi-date witness actually uses the arc.
//! After rounding we must reprice every input before drawing conclusions.
use super::*;
use highs::{HighsModelStatus, RowProblem, Sense};
use std::collections::BTreeMap;

pub(super) fn fit(data: &Problem, args: &[String]) -> Result<(), String> {
    let clock = Instant::now();
    if args.len() < 2 {
        return Err("shuffle DIR fit initial|CREDITS OUTPUT [WITNESS...]".into());
    }
    let prior = data.credits(&args[0])?;
    let mut keys = BTreeMap::<(usize, Vec<Arc>), i64>::new();
    let mut touched = BTreeSet::<Arc>::new();
    for file in &args[2..] {
        let d = read(file)?;
        if d["prices"] != data.prices || d["sha"] != data.key || d["unit"] != data.unit {
            return Err("witness and prices disagree".into());
        }
        for item in d["rows"].as_array().ok_or("no rows")? {
            if item["clipped"] == true {
                continue;
            }
            let r = item["root"].as_u64().ok_or("root")? as usize;
            let mut edits: Vec<Arc> =
                serde_json::from_value(item["edits"].clone()).map_err(|e| e.to_string())?;
            if edits.len() <= 1 {
                continue;
            }
            edits.sort();
            let c = item["change"].as_i64().ok_or("cost")?;
            if r >= 512
                || edits.len() > 16
                || edits.iter().any(|&[cell, k, d]| {
                    cell >= 256
                        || k != label(r)
                        || d >= 16
                        || k == d
                        || if r < 256 {
                            r / 16 != cell / 16
                        } else {
                            r % 16 != cell % 16
                        }
                })
                || edits.windows(2).any(|p| p[0][0] == p[1][0])
                || c.unsigned_abs() > data.unit as u64 * 5000
            {
                return Err("bad changes".into());
            }
            touched.extend(edits.iter().copied());
            if keys.insert((r, edits), c).is_some_and(|v| v != c) {
                return Err("price conflict".into());
            }
        }
    }
    let mut pb = RowProblem::new();
    let debt = (0..512).map(|_| pb.add_column(1., 0..)).collect::<Vec<_>>();
    let regular = 0.00001;
    let mut q = Vec::new();
    for _ in 0..4096 + touched.len() {
        q.push([
            pb.add_column(regular, 0..=5000),
            pb.add_column(regular, 0..=5000),
        ]);
    }
    let index = touched
        .iter()
        .enumerate()
        .map(|(i, &a)| (a, i + 4096))
        .collect::<BTreeMap<_, _>>();
    let mut sources = vec![];
    let mut lp = pb.optimise(Sense::Minimise);
    lp.make_quiet();
    lp.set_option("solver", "simplex");
    lp.set_option("threads", 1);
    let mut post = |roots: &[usize], edits: &[Arc], fee: i64| {
        let mut row = roots.iter().map(|&r| (debt[r], -1.)).collect::<Vec<_>>();
        let mut rhs = fee;
        for &e @ [c, k, d] in edits {
            for &r in roots {
                rhs -= prior.amount(r, e);
            }
            if roots.len() == 1 {
                let [pos, neg] = q[index[&e]];
                let sign = if roots[0] < 256 { 1. } else { -1. };
                row.extend([(pos, sign), (neg, -sign)]);
            }
            if roots.iter().any(|&r| r >= 256) {
                let [pos, neg] = q[c * 16 + d];
                row.extend([(pos, 1.), (neg, -1.)]);
                let [pos, neg] = q[c * 16 + k];
                row.extend([(pos, -1.), (neg, 1.)]);
            }
        }
        lp.add_row(..=rhs as f64 / data.unit as f64, row);
        sources.push((roots.to_vec(), edits.to_vec(), fee));
    };
    for c in 0..256 {
        let (i, j) = (c / 16, c % 16);
        for k in 0..16 {
            let (a, b) = (i * 16 + k, 256 + k * 16 + j);
            for d in 0..16 {
                if d == k {
                    continue;
                }
                let edge = [c, k, d];
                let (left, right) = (data.change[a][j][d], data.change[b][i][d]);
                if index.contains_key(&edge) {
                    post(&[a], &[edge], left);
                    post(&[b], &[edge], right);
                } else {
                    post(&[a, b], &[edge], left + right);
                }
            }
        }
    }
    for ((r, edits), &change) in &keys {
        post(&[*r], edits, change);
    }
    let mut sol = lp.solve();
    if sol.status() != HighsModelStatus::Optimal {
        return Err(format!("Solver {:?}", sol.status()));
    }
    let penalized = sol.get_solution().columns()[..512].iter().sum::<f64>();
    if penalized > 0.95 {
        lp = sol.into();
        for pair in &q {
            for &v in pair {
                lp.change_column_cost(v, 0.);
            }
        }
        sol = lp.solve();
        if sol.status() != HighsModelStatus::Optimal {
            return Err("Unregularized price problem".into());
        }
    }
    let solution = sol.get_solution();
    let x = solution.columns();
    let gap = x[..512].iter().sum::<f64>();
    let inc = |i: usize| ((x[512 + 2 * i] - x[513 + 2 * i]) * data.unit as f64).round() as i64;
    let mut fees = prior.clone();
    for i in 0..4096 {
        fees.h[i] += inc(i);
    }
    let mut sides = [0i128; 2];
    let mut pairs = [0; 2];
    for c in 0..256 {
        let (i, j) = (c / 16, c % 16);
        let mut costs = vec![vec![vec![0i128; 16]; 16]; 2];
        for k in 0..16 {
            let a = i * 16 + k;
            let b = 256 + k * 16 + j;
            for d in 0..16 {
                if d == k {
                    continue;
                }
                let edge = [c, k, d];
                let left = data.change[a][j][d];
                let right = data.change[b][i][d];
                costs[0][k][d] = left as i128;
                costs[1][k][d] = right as i128;
                if let Some(&v) = index.get(&edge) {
                    fees.a[id(edge)] += inc(v);
                } else {
                    let need = fees.h[c * 16 + d] - fees.h[c * 16 + k];
                    let hi = left + (x[a] * data.unit as f64).round() as i64;
                    let lo = need - right - (x[b] * data.unit as f64).round() as i64;
                    fees.a[id(edge)] = prior.a[id(edge)].max(lo).min(hi);
                }
            }
        }
        for z in 0..2 {
            sides[z] += matching::optimal(&costs[z])?.cost;
            for k in 0..16 {
                for l in k + 1..16 {
                    pairs[z] += usize::from(costs[z][k][l] + costs[z][l][k] < 0);
                }
            }
        }
    }
    let blob = json!({"sha":data.key,"prices":data.prices,"a":fees.a,"h":fees.h,"unit":data.unit});
    std::fs::write(&args[1], blob.to_string()).map_err(|e| e.to_string())?;
    let mut support = vec![];
    let mut arcs = BTreeSet::new();
    let mut joint = BTreeSet::new();
    for (i, &w) in solution.dual_rows().iter().enumerate() {
        if w.abs() < 1e-6 {
            continue;
        }
        let (roots, edits, cost) = &sources[i];
        support.push(json!({"roots":roots,"edits":edits,"cost":cost,"weight":-w}));
        arcs.extend(edits.iter().copied());
        if edits.len() > 1 {
            joint.insert(edits);
        }
    }
    println!(
        "{}",
        json!({"sha":data.key,"prices":data.prices,"unit":data.unit,"gap":gap,"stabilized":penalized,"witnesses":keys.len(),"active":index.len(),"arcs":arcs,"joint":joint,"support":support,"side_pairs":pairs,"side_loss":sides,"seconds":clock.elapsed().as_secs_f64()})
    );
    Ok(())
}
