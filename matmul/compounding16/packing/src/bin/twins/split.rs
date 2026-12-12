//! Split the price of assigning k to slot d between the A and B tree
//! affected by that assignment. The desired sum is h[d] - h[k] per
//! output. These potentials cancel on every permutation. Alpha and beta
//! discount the two individual change prices. Both must be nonnegative.
//! A tree that changes two reads can require a larger combined discount.
use super::{cell, raw, Arc, Tables};
use highs::{HighsModelStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::BTreeSet;

const N: usize = 65536;
fn id([c, k, d]: Arc) -> usize {
    256 * c + 16 * k + d
}
fn term(i: usize) -> Arc {
    [i / 256, i / 16 % 16, i % 16]
}
fn signs(a: Arc) -> [usize; 2] {
    [16 * a[0] + a[1], 16 * a[0] + a[2]]
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Rule {
    side: usize,
    a: usize,
    b: usize,
    need: i64,
}

fn rules(tab: &Tables, side: usize) -> Vec<Rule> {
    let mut list = vec![];
    for n in 0..16 {
        for k in 0..16 {
            let r = raw(side, n, k);
            if tab.double[r].is_empty() {
                continue;
            }
            for x in 0..15 {
                for y in x + 1..16 {
                    for i in 0..16 {
                        if i == k {
                            continue;
                        }
                        for j in 0..16 {
                            if j == k {
                                continue;
                            }
                            let need = -tab.adjust(r, x, y, i, j).unwrap();
                            if need > 0 {
                                let a = id([cell(side, n, x), k, i]);
                                let b = id([cell(side, n, y), k, j]);
                                list.push(Rule { side, a, b, need })
                            }
                        }
                    }
                }
            }
        }
    }
    list
}

fn result(tab: &Tables, price: &[i64], transfers: &[Rule], x: &[f64]) -> Option<Value> {
    for scale in [1i64, 2, 6, 12, 24, 120, 720, 5040, 40320, 362880, 3628800] {
        let alpha = x[..N]
            .iter()
            .map(|&v| (v * scale as f64).round() as i64)
            .collect::<Vec<_>>();
        let h = x[N..N + 4096]
            .iter()
            .map(|&v| (v * scale as f64).round() as i64)
            .collect::<Vec<_>>();
        let beta = (0..N)
            .map(|i| {
                let [a, b] = signs(term(i));
                price[i] * scale + h[a] - h[b] - alpha[i]
            })
            .collect::<Vec<_>>();
        let terms = [&alpha, &beta];
        if alpha.iter().chain(&beta).all(|&v| v >= 0)
            && transfers.iter().all(|r| {
                let z = terms[r.side];
                z[r.a] + z[r.b] >= r.need * scale
            })
        {
            return Some(
                json!({"sha":tab.key,"unit":tab.unit,"scale":scale,"alpha":alpha,"potential":h}),
            );
        }
    }
    None
}

pub(super) fn split(tab: &Tables, out: &std::path::Path, axis: usize) -> Result<Value, String> {
    let mut pb = RowProblem::new();
    let share = (0..N).map(|_| pb.add_column(0., 0..)).collect::<Vec<_>>();
    let pot = (0..4096)
        .map(|j| {
            if j % 16 == 0 {
                pb.add_column(0., 0..=0)
            } else {
                pb.add_column(0., -1000000..=1000000)
            }
        })
        .collect::<Vec<_>>();
    let slack = pb.add_column(1., 0..);
    let mut price = vec![0; N];
    let mut single = vec![];
    for (i, p) in price.iter_mut().enumerate() {
        let arc = term(i);
        let [c, k, d] = arc;
        *p = tab.arc(c, k, d);
        let [a, b] = signs(arc);
        if k == d {
            continue;
        }
        pb.add_row(..=*p as f64, [(share[i], 1.), (pot[b], 1.), (pot[a], -1.)]);
        single.push(arc);
    }
    let mut patterns = vec![];
    for side in 0..2 {
        if axis & (1 << side) != 0 {
            patterns.extend(rules(tab, side));
        }
    }
    let mut lp = pb.optimise(Sense::Minimise);
    lp.make_quiet();
    lp.set_option("solver", "simplex");
    lp.set_option("threads", 1);
    let mut accepted = Vec::<usize>::new();
    let mut inserted = BTreeSet::new();
    let mut track = vec![];
    for pass in 0..180 {
        let sol = lp.solve();
        if sol.status() != HighsModelStatus::Optimal {
            return Err(format!("price split status {:?}", sol.status()));
        }
        let s = sol.get_solution();
        let gap = sol.objective_value();
        let x = s.columns();
        let a = &x[..N];
        let h = &x[N..N + 4096];
        let b = (0..N)
            .map(|i| {
                let [l, r] = signs(term(i));
                price[i] as f64 + h[l] - h[r] - a[i]
            })
            .collect::<Vec<_>>();
        let values = [a, &b];
        let mut worst = vec![(0f64, 0usize); 2 * N];
        let mut count = 0;
        for (i, r) in patterns.iter().enumerate() {
            let v = values[r.side];
            let diff = r.need as f64 - v[r.a] - v[r.b] - gap;
            if diff > 1e-6 {
                count += 1;
                for k in [r.a, r.b] {
                    let p = &mut worst[k + r.side * N];
                    if diff > p.0 {
                        *p = (diff, i);
                    }
                }
            }
        }
        let mut add = worst
            .into_iter()
            .filter(|v| v.0 > 0.)
            .map(|v| v.1)
            .collect::<Vec<_>>();
        add.sort_unstable();
        add.dedup();
        eprintln!(
            "Pass {pass}, largest charge deficit {gap:.6}, {count}/{} violations, {} additions",
            patterns.len(),
            add.len()
        );
        track.push((pass, gap, count, add.len()));
        // A nonzero minimum on a subset already excludes a split at
        // these prices. Supply only the support of the dual witness
        // for the next exact reprice.
        if gap > 1e-6 || add.is_empty() {
            let mut arcs = BTreeSet::new();
            let mut joint = BTreeSet::new();
            let mut weight = 0f64;
            for (i, &w) in s.dual_rows().iter().enumerate() {
                if w.abs() < 1e-7 {
                    continue;
                }
                if i < single.len() {
                    arcs.insert(single[i]);
                } else {
                    let r = patterns[accepted[i - single.len()]];
                    let both = [term(r.a), term(r.b)];
                    arcs.extend(both);
                    joint.insert(both);
                    weight += w.abs();
                }
            }
            let mut closed = false;
            if gap <= 1e-6 && count == 0 {
                if let Some(mut answer) = result(tab, &price, &patterns, x) {
                    answer["axis"] = json!(axis);
                    answer["prices"] = json!(tab.price_key);
                    answer["trees"] = json!(tab.double.iter().filter(|r| !r.is_empty()).count());
                    std::fs::write(out, answer.to_string()).map_err(|e| e.to_string())?;
                    closed = true;
                }
            }
            return Ok(
                json!({"sha":tab.key,"unit":tab.unit,"trees":tab.double.iter().filter(|r|!r.is_empty()).count(),"axis":axis,
                "measurements":track,"closed":closed,"gap":gap,"active":patterns.len(),"enforced":accepted.len(),"weight":weight,
                "arcs":arcs,"joint":joint}),
            );
        }
        lp = sol.into();
        for index in add {
            if !inserted.insert(index) {
                return Err("already enforced constraint".into());
            }
            let r = patterns[index];
            accepted.push(index);
            if r.side == 0 {
                lp.add_row(
                    r.need as f64..,
                    [(share[r.a], 1.), (share[r.b], 1.), (slack, 1.)],
                );
            } else {
                let [i, j] = signs(term(r.a));
                let [v, w] = signs(term(r.b));
                let rhs = r.need - price[r.a] - price[r.b];
                lp.add_row(
                    rhs as f64..,
                    [
                        (share[r.a], -1.),
                        (share[r.b], -1.),
                        (pot[i], 1.),
                        (pot[j], -1.),
                        (pot[v], 1.),
                        (pot[w], -1.),
                        (slack, 1.),
                    ],
                );
            }
        }
    }
    Err("price split iteration limit".into())
}

#[path = "split/paths.rs"]
pub(super) mod paths;
