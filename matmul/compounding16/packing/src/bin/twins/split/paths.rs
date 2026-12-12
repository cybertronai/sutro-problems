//! Eliminate splitting variables by projecting constraints along alternating
//! paths. A rule requires its two endpoints to spend a given amount on
//! the A side (or B side). Adding alternating rules consumes each node
//! at most once per side, counting repeated nodes with multiplicity.
//! Thus every path needs at most the sum of its vertices' budgets.
//! Conversely fixed-point propagation gives feasible charges by averaging
//! the lower and upper endpoints. Verify any final proof with integers.
use super::*;
use std::collections::BTreeMap;

struct Cut {
    edges: Vec<usize>,
    reqs: Vec<usize>,
}
struct Link {
    edge: usize,
    prev: usize,
    req: usize,
}
enum Step {
    Cuts(Vec<Cut>),
    Fit(Vec<f64>),
}
fn propagate(rule: &[Rule], room: &[f64]) -> Result<Step, String> {
    let mut bounds = vec![0.0; 2 * N];
    let mut via = vec![usize::MAX; 2 * N];
    let mut links = vec![];
    let mut next = vec![(0f64, 0usize, 0usize); 2 * N];
    for pass in 0..(2 * N) {
        next.fill((0., 0, 0));
        for (index, r) in rule.iter().enumerate() {
            let at = N * r.side;
            let other = N - at;
            let av = r.need as f64 - room[r.b] + bounds[other + r.b];
            let bv = r.need as f64 - room[r.a] + bounds[other + r.a];
            if av > next[at + r.a].0 {
                next[at + r.a] = (av, r.b, index)
            }
            if bv > next[at + r.b].0 {
                next[at + r.b] = (bv, r.a, index)
            }
        }
        let mut changed = 0;
        let old = via.clone();
        for (i, &(charge, edge, req)) in next.iter().enumerate() {
            if charge > bounds[i] + 1e-7 {
                changed += 1;
                bounds[i] = charge;
                via[i] = links.len();
                links.push(Link {
                    edge,
                    req,
                    prev: old[edge + if i < N { N } else { 0 }],
                });
            }
        }
        let mut todo = vec![];
        for i in 0..N {
            if bounds[i] + bounds[i + N] > room[i] + 1e-6 {
                let mut cut = Cut {
                    edges: vec![i],
                    reqs: vec![],
                };
                for s in [i, i + N] {
                    let mut idx = via[s];
                    while idx != usize::MAX {
                        let hop = &links[idx];
                        cut.edges.push(hop.edge);
                        cut.reqs.push(hop.req);
                        idx = hop.prev;
                    }
                }
                if cut.reqs.is_empty() {
                    return Err("Negative unary budget".into());
                }
                cut.edges.sort_unstable();
                cut.reqs.sort_unstable();
                todo.push(cut);
            }
        }
        if !todo.is_empty() {
            return Ok(Step::Cuts(todo));
        }
        if changed == 0 {
            eprintln!("{} propagation passes", pass + 1);
            return Ok(Step::Fit(
                (0..N)
                    .map(|i| (room[i] + bounds[i] - bounds[N + i]) / 2.)
                    .collect(),
            ));
        }
    }
    Err("Alternating charge propagation did not settle".into())
}
fn middle(price: &[i64]) -> Vec<f64> {
    let mut x = vec![];
    for cell in 0..256 {
        let mut d = price[cell * 256..cell * 256 + 256].to_vec();
        for k in 0..16 {
            for i in 0..16 {
                for j in 0..16 {
                    d[16 * i + j] = d[16 * i + j].min(d[16 * i + k] + d[16 * k + j]);
                }
            }
        }
        for j in 0..16 {
            x.push((0..16).map(|i| d[16 * i + j] - d[16 * i]).sum::<i64>() as f64 / 16.);
        }
    }
    x
}

pub(crate) fn project(tab: &Tables, out: &std::path::Path, axis: usize) -> Result<Value, String> {
    let mut pb = RowProblem::new();
    let pot = (0..4096)
        .map(|i| {
            if i % 16 == 0 {
                pb.add_column(0., 0..=0)
            } else {
                pb.add_column(0., -1000000..=1000000)
            }
        })
        .collect::<Vec<_>>();
    let slack = pb.add_column(1., 0..);
    let price = (0..N)
        .map(|i| {
            let [c, k, d] = term(i);
            tab.arc(c, k, d)
        })
        .collect::<Vec<_>>();
    let center = middle(&price);
    let mut h = center.clone();
    let mut unary = vec![];
    let mut req = vec![];
    for s in 0..2 {
        if axis & (1 << s) != 0 {
            req.extend(rules(tab, s));
        }
    }
    for i in 0..N {
        let [a, b] = signs(term(i));
        if a == b {
            continue;
        }
        pb.add_row(
            ..=price[i] as f64 + center[a] - center[b],
            [(pot[b], 1.), (pot[a], -1.)],
        );
        unary.push(term(i));
    }
    // Favor the interior shortest-path center unless prices require a
    // change. This keeps unconstrained outputs from drifting to unrelated
    // corners of their polytope after a separation pass. If a positive
    // deficit is found, remove this preference before reporting it.
    let mut regular = true;
    let mut shifts = vec![];
    for &p in &pot {
        let v = pb.add_column(0.00001, 0..);
        pb.add_row(..=0., [(p, 1.), (v, -1.)]);
        pb.add_row(..=0., [(p, -1.), (v, -1.)]);
        shifts.push(v);
    }
    let mut lp = pb.optimise(Sense::Minimise);
    lp.make_quiet();
    lp.set_option("solver", "simplex");
    lp.set_option("threads", 1);
    let mut inserted = BTreeSet::new();
    let mut accepted: Vec<Cut> = vec![];
    let mut history = vec![];
    let trees = tab.double.iter().filter(|r| !r.is_empty()).count();
    let mut closed = false;
    let mut gap = 0.;
    let mut arcs = BTreeSet::new();
    let mut joint = BTreeSet::new();
    for pass in 0..200 {
        let room = (0..N)
            .map(|i| {
                let [a, b] = signs(term(i));
                price[i] as f64 + h[a] - h[b]
            })
            .collect::<Vec<_>>();
        let mut count = 0;
        match propagate(&req, &room)? {
            Step::Fit(mut alpha) => {
                alpha.extend_from_slice(&h);
                if let Some(mut proof) = result(tab, &price, &req, &alpha) {
                    proof["axis"] = json!(axis);
                    proof["trees"] = json!(trees);
                    proof["prices"] = json!(tab.price_key);
                    std::fs::write(out, proof.to_string()).map_err(|e| e.to_string())?;
                    closed = true;
                }
                history.push((pass, 0., 0, 0));
                break;
            }
            Step::Cuts(cuts) => {
                let mut longest = 0;
                for cut in cuts {
                    let need = cut.reqs.iter().map(|&i| req[i].need).sum::<i64>();
                    if !inserted.insert((cut.edges.clone(), need)) {
                        continue;
                    }
                    longest = longest.max(cut.edges.len());
                    let mut coeff = BTreeMap::<usize, i32>::new();
                    let mut rhs = -(need as f64);
                    for &edge in &cut.edges {
                        let [a, b] = signs(term(edge));
                        rhs += price[edge] as f64 + center[a] - center[b];
                        *coeff.entry(a).or_default() -= 1;
                        *coeff.entry(b).or_default() += 1;
                    }
                    let mut row = vec![(slack, -1.)];
                    for (id, m) in coeff {
                        if m != 0 {
                            row.push((pot[id], m as f64));
                        }
                    }
                    lp.add_row(..=rhs, row);
                    count += 1;
                    accepted.push(cut);
                }
                if count == 0 {
                    return Err("no new path constraints".into());
                }
                eprintln!("Pass {pass}, adding {count} paths, longest {longest} arcs");
            }
        }
        let mut sol = lp.solve();
        if regular
            && sol.status() == HighsModelStatus::Optimal
            && sol.get_solution().columns()[4096] > 1e-6
        {
            lp = sol.into();
            for &v in &shifts {
                lp.change_column_cost(v, 0.);
            }
            regular = false;
            sol = lp.solve();
        }
        if sol.status() != HighsModelStatus::Optimal {
            return Err(format!("path LP status {:?}", sol.status()));
        }
        let s = sol.get_solution();
        gap = s.columns()[4096];
        history.push((pass, gap, count, accepted.len()));
        if gap > 1e-6 {
            for (i, &v) in s.dual_rows().iter().enumerate() {
                if v.abs() < 1e-8 {
                    continue;
                }
                if i < unary.len() {
                    arcs.insert(unary[i]);
                } else if i >= unary.len() + 8192 {
                    let cut = &accepted[i - unary.len() - 8192];
                    arcs.extend(cut.edges.iter().map(|&e| term(e)));
                    for &r in &cut.reqs {
                        joint.insert([term(req[r].a), term(req[r].b)]);
                    }
                }
            }
            break;
        }
        for i in 0..4096 {
            h[i] = s.columns()[i] + center[i];
        }
        lp = sol.into();
    }
    Ok(
        json!({"sha":tab.key,"unit":tab.unit,"trees":trees,"axis":axis,"measurements":history,"closed":closed,"gap":gap,"active":req.len(),"enforced":accepted.len(),"arcs":arcs,"joint":joint,"exact":tab.exact}),
    )
}
