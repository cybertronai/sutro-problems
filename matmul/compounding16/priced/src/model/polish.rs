//! Try an integer solve in the union of LP solutions seen before rounding.
//! Keep alternative tiers for the same lifetimes. Dropping every other
//! variable is safe here because variables encode changes from a feasible
//! parent, and every dropped change is fixed to zero.
use super::{
    json, BTreeMap, Config, HighsSolutionStatus, Instant, Model, Prices, Sense, Trace, Value,
};
use std::collections::BTreeSet;

impl Model {
    pub(super) fn polish(
        &self,
        f: &Trace,
        p: &Prices,
        cfg: &Config,
        mut active: Vec<bool>,
        info: &mut Value,
    ) -> Result<Option<Vec<usize>>, String> {
        let start = Instant::now();
        let touched = active
            .iter()
            .zip(&self.vars)
            .filter(|(yes, _)| **yes)
            .flat_map(|(_, m)| m.delta.iter().map(|t| t.0))
            .collect::<BTreeSet<_>>();
        let offset = self.patches.len();
        for (i, (q, _)) in self.tiers.iter().enumerate() {
            if touched.contains(q) {
                active[offset + i] = true
            }
        }
        let mut ids = vec![];
        let mut map = vec![None; active.len()];
        for (j, yes) in active.into_iter().enumerate() {
            if yes {
                map[j] = Some(ids.len());
                ids.push(j)
            }
        }
        if ids.is_empty() {
            return Ok(None);
        }
        let keep = |v: &[usize]| v.iter().filter_map(|&i| map[i]).collect::<Vec<_>>();
        let reduced = Model {
            inventory: self.inventory.project(&map),
            patches: vec![],
            vars: ids.iter().map(|&j| self.vars[j].clone()).collect(),
            tiers: vec![],
            rows: self
                .rows
                .iter()
                .filter_map(|(a, b, r)| {
                    let pos = keep(a);
                    (!pos.is_empty()).then(|| (pos, keep(b), *r))
                })
                .collect(),
            defaults: BTreeMap::new(),
        };
        let settings = Config {
            lp: false,
            ..Config::default()
        };
        let solve = |presolve: bool| {
            let (mut pb, cols, _) = reduced.problem(f, p, &settings, &mut json!({}))?;
            let cost = cols
                .iter()
                .zip(&reduced.vars)
                .filter(|(_, m)| m.fee != 0)
                .map(|(&c, m)| (c, m.fee as f64));
            pb.add_row(..=-1., cost);
            let mut h = pb
                .try_optimise(Sense::Minimise)
                .map_err(|e| format!("HiGHS subproblem: {e:?}"))?;
            if !cfg.verbose {
                h.make_quiet();
            } else {
                h.set_option("output_flag", true);
                h.set_option("log_to_console", true);
            }
            if !presolve {
                h.set_option("presolve", "off");
            }
            h.set_option("threads", 1);
            h.set_option("random_seed", (cfg.seed % 1_000_000) as i32);
            h.set_option("mip_rel_gap", 0.);
            let left = cfg.seconds.min(2.) - start.elapsed().as_secs_f64();
            h.set_option("time_limit", left.max(0.));
            Ok::<_, String>(h.try_solve())
        };
        // HiGHS may report a solve error on a presolved, infeasible MIP.
        // Retry the same constraints directly under the original time limit.
        // An unsuccessful optional refinement cannot certify infeasibility.
        let mut retries = vec![];
        let solved = match solve(true)? {
            Ok(sol) => sol,
            Err(error) => {
                retries.push(format!("{error:?}"));
                match solve(false)? {
                    Ok(sol) => sol,
                    Err(error) => {
                        retries.push(format!("{error:?}"));
                        info["polish"] = json!({"variables":ids.len(),"status":"Error","errors":retries,"seconds":start.elapsed().as_secs_f64()});
                        return Ok(None);
                    }
                }
            }
        };
        info["polish"] = json!({"variables":ids.len(),"status":format!("{:?}",solved.status()),"errors":retries,"seconds":start.elapsed().as_secs_f64()});
        if solved.primal_solution_status() != HighsSolutionStatus::Feasible {
            return Ok(None);
        }
        let sol = solved.get_solution();
        let cols = sol.columns();
        if cols.iter().any(|x| (*x - x.round()).abs() > 1e-6) {
            return Ok(None);
        }
        Ok(Some(
            ids.into_iter()
                .zip(cols)
                .filter_map(|(i, &x)| (x > 0.5).then_some(i))
                .collect(),
        ))
    }
}

#[test]
fn projected_integer_model_recovers_expensive_lifetime() {
    use crate::trace::{N, STEP};
    use sutro16::{sha256, Code, Program};
    let source = include_str!("../../../seeds/best_62036.ir");
    let certificate = include_str!("../../../seeds/best_62036.certificate.json");
    let mut program = Program::parse(source).unwrap();
    let reference = program.clone();
    let t = program
        .ops
        .iter()
        .position(|op| op.code == Code::Mul)
        .unwrap();
    program.tiers[N + t] = 30;
    let f = Trace::new(program).unwrap();
    let prices =
        Prices::from_certificate(&f, &reference, &sha256(source), certificate, STEP).unwrap();
    for inventory in [0, 1] {
        let cfg = Config {
            inventory,
            first: t + 1,
            stop: t + 2,
            moves: String::new(),
            radius: 31,
            ..Config::default()
        };
        let mut info = json!({});
        let model = Model::generate(&f, &prices, &cfg, &mut info);
        let active = model
            .vars
            .iter()
            .map(|x| {
                x.delta
                    .iter()
                    .any(|(life, _, _)| life.a == f.lives[N + t].a)
            })
            .collect();
        let cols = model
            .polish(&f, &prices, &cfg, active, &mut info)
            .unwrap()
            .expect("restore an affordable tier");
        let trial = model.apply(&f, &cols, &mut info).unwrap();
        assert!(trial.verify().unwrap() < f.p.score());
    }
}
