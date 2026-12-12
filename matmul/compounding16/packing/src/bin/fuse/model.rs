//! Exact integer constraints over the aligned value plans. Check every
//! input donor against the same rows as the solver result. The solver
//! objective never substitutes for the cost of the reconstructed program.
use super::{Network, Settings, Symbol, N};
use highs::{HighsModelStatus, HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::BTreeSet;

type Row = Vec<(usize, i32)>;
#[derive(Default)]
pub struct Model {
    terms: Vec<(usize, i32)>,
    rows: Vec<(usize, i32, i32)>,
    costs: Vec<i64>,
    fallback: Vec<bool>,
    fixed: Vec<Option<bool>>,
}
const WEIGHT: i64 = 131072;
const SCALE: f64 = 1024.;
impl Model {
    fn constrain(&mut self, terms: impl IntoIterator<Item = (usize, i32)>, low: i32, high: i32) {
        self.terms.extend(terms);
        self.rows.push((self.terms.len(), low, high));
    }
    fn check(&self, v: &[bool]) -> Result<(), String> {
        let mut a = 0;
        for (i, &(end, l, h)) in self.rows.iter().enumerate() {
            let actual: i32 = self.terms[a..end]
                .iter()
                .filter_map(|&(j, w)| v[j].then_some(w))
                .sum();
            if actual < l || actual > h {
                return Err(format!(
                    "invalid selection row {i} {actual} not in {l}..{h}"
                ));
            }
            a = end;
        }
        Ok(())
    }
    fn objective(&self, v: &[bool]) -> i64 {
        self.costs
            .iter()
            .zip(v)
            .filter(|(_, b)| **b)
            .map(|p| p.0)
            .sum()
    }
    pub fn new(net: &Network, cfg: &Settings) -> Result<Self, String> {
        let mut m = Self::default();
        let size = net.symbols.len();
        if cfg.bias != 0 && size >= WEIGHT as usize {
            return Err("secondary objective may overflow".into());
        }
        let mut demands = vec![[Row::new(), Row::new()]; size + 256];
        let mut prods = vec![Row::new(); 4096];
        let mut tiers = vec![vec![]; 70];
        let mut seed = cfg.seed;
        for (i, v) in net.options.iter().enumerate() {
            let slot = v.source;
            let act = net.symbols[slot];
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bias = match cfg.bias {
                1 => i64::from(v.mask & 1 != 0),
                -1 => (seed >> 63) as i64,
                _ => 0,
            };
            m.costs
                .push((v.plan.tier * v.plan.uses.len()) as i64 * WEIGHT + bias);
            m.fixed.push(if let Some(uses) = net.mobile.get(&slot) {
                if &v.plan.uses == uses {
                    None
                } else {
                    Some(false)
                }
            } else if net.pinned[slot] {
                Some(v.mask & 1 != 0)
            } else if v.mask == net.full && net.at[slot].len() == 1 && !cfg.widen {
                Some(true)
            } else {
                None
            });
            match act {
                Symbol::Mul(id) => {
                    prods[id].push((i, 1));
                    demands[slot][0].push((i, -1));
                    demands[slot][1].push((i, -1));
                }
                Symbol::Copy(_) => demands[slot][0].push((i, -1)),
                Symbol::Add(_) => demands[slot][0].push((i, -2)),
                Symbol::Input(_) => {}
            }
            if act.owner() >= N && v.plan.uses.len() != 1 {
                return Err("nonlinear sum use".into());
            }
            for &(t, port) in &v.plan.uses {
                if t <= slot {
                    return Err("illegal operand times".into());
                }
                let owner = if t >= size {
                    N + t - size
                } else {
                    match net.symbols[t] {
                        Symbol::Mul(id) if port == 0 => id / 256 * 16 + id % 16,
                        Symbol::Mul(id) => 256 + id % 16 * 16 + (id / 16) % 16,
                        other => other.owner(),
                    }
                };
                if owner != act.owner() {
                    return Err("operand type mismatch".into());
                }
                demands[t][port].push((i, 1));
            }
            let until = v.plan.uses.last().unwrap().0;
            tiers[v.plan.tier].push((slot, true, i));
            tiers[v.plan.tier].push((until.min(size), false, i));
        }
        // Every input exists at entry. Products have one active occurrence.
        // All other births are optional. A selected tree has exactly one
        // root at exit, giving 15 binary additions and no dangling values.
        for (slot, opts) in net.at.iter().enumerate() {
            if slot < N || opts.len() > 1 {
                m.constrain(opts.iter().map(|&i| (i, 1)), i32::from(slot < N), 1);
            }
        }
        for r in prods {
            m.constrain(r, 1, 1)
        }
        for (i, ports) in demands.into_iter().enumerate() {
            for row in ports {
                if !row.is_empty() {
                    let need = i32::from(i >= size);
                    m.constrain(row, need, need)
                }
            }
        }
        // A last read frees a cell before this instruction's birth.
        // Only births can increase occupancy. Input births can be
        // staggered because no consumer precedes the final input.
        for (z, mut events) in tiers.into_iter().enumerate().skip(1) {
            let limit = (2 * z - 1) as i32;
            events.sort_unstable();
            let mut active = BTreeSet::new();
            for (idx, &(t, add, v)) in events.iter().enumerate() {
                if add {
                    active.insert(v);
                } else {
                    active.remove(&v);
                }
                if add
                    && t >= N - 1
                    && active.len() > limit as usize
                    && events.get(idx + 1).is_none_or(|x| x.0 != t)
                {
                    m.constrain(active.iter().map(|&v| (v, 1)), 0, limit);
                }
            }
            // If this tier has only input births before the first
            // operation, its final birth need not be the last input.
            let initial = net
                .options
                .iter()
                .enumerate()
                .take_while(|(_, v)| v.source < N)
                .filter_map(|(i, v)| (v.plan.tier == z).then_some((i, 1)))
                .collect::<Row>();
            if initial.len() > limit as usize {
                m.constrain(initial, 0, limit)
            }
        }
        for (i, &score) in net.score.iter().enumerate() {
            let candidate = net
                .options
                .iter()
                .map(|p| p.mask & (1 << i) != 0)
                .collect::<Vec<_>>();
            m.check(&candidate)?;
            let objective = m.objective(&candidate);
            if objective / WEIGHT != score as i64 {
                return Err("donor objective mismatch".into());
            }
            // The unfixed graph includes every donor. When pinning the
            // outside of a region, use the primary as the feasible witness.
            if m.fallback.is_empty() || (!cfg.local && objective < m.objective(&m.fallback)) {
                m.fallback = candidate;
            }
        }
        // Only constrain these births after validating each unpinned
        // donor, since some of the donors have no action at this slot.
        for slot in net.mobile.keys() {
            m.constrain(net.at[*slot].iter().map(|&i| (i, 1)), 1, 1);
        }
        m.check(&m.fallback)?;
        m.reduce()?;
        Ok(m)
    }
    // Bound propagation on short equality rows removes most unchanged
    // addresses before the integer solver sees the model.
    fn reduce(&mut self) -> Result<(), String> {
        for _ in 0..64 {
            let mut progress = false;
            let mut from = 0;
            for &(end, lo, hi) in &self.rows {
                let r = &self.terms[from..end];
                from = end;
                if r.len() > 25 {
                    continue;
                }
                let (mut l, mut h) = (0, 0);
                for &(i, w) in r {
                    match self.fixed[i] {
                        Some(true) => {
                            l += w;
                            h += w
                        }
                        Some(false) => {}
                        None => {
                            l += w.min(0);
                            h += w.max(0)
                        }
                    }
                }
                if l > hi || h < lo {
                    return Err("infeasible restriction".into());
                }
                if l >= lo && h <= hi {
                    continue;
                }
                for &(i, w) in r {
                    if self.fixed[i].is_some() {
                        continue;
                    }
                    let exclude = l - w.min(0) > hi || h - w.max(0) < lo;
                    let include = l + w.max(0) > hi || h + w.min(0) < lo;
                    if include || exclude {
                        if include && exclude || self.fallback[i] != exclude {
                            return Err("inconsistent implication".into());
                        }
                        self.fixed[i] = Some(exclude);
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
        }
        Ok(())
    }
    pub fn solve(&self, cfg: &Settings) -> Result<(Vec<bool>, Value), String> {
        match self.optimise(cfg, true) {
            Ok(v) => Ok(v),
            Err(error) => {
                let (solution, mut data) = self.optimise(cfg, false)?;
                data["retry"] = json!(error);
                Ok((solution, data))
            }
        }
    }
    fn optimise(&self, cfg: &Settings, presolve: bool) -> Result<(Vec<bool>, Value), String> {
        let mut pb = RowProblem::default();
        let mut constant = 0;
        let mut mapping = vec![];
        for (i, val) in self.fixed.iter().enumerate() {
            if let Some(b) = val {
                if *b {
                    constant += self.costs[i]
                }
                mapping.push(None);
            } else {
                mapping.push(Some(
                    pb.add_integer_column(self.costs[i] as f64 / SCALE, 0..=1),
                ));
            }
        }
        let mut first = 0;
        let mut coeff = vec![];
        for &(end, low, high) in &self.rows {
            coeff.clear();
            let (mut l, mut h, mut shift) = (0, 0, 0);
            for &(i, w) in &self.terms[first..end] {
                if let Some(c) = mapping[i] {
                    coeff.push((c, w as f64));
                    l += w.min(0);
                    h += w.max(0);
                } else if self.fixed[i] == Some(true) {
                    shift += w
                }
            }
            first = end;
            if l < low - shift || h > high - shift {
                pb.add_row(low - shift..=high - shift, coeff.iter().copied());
            }
        }
        let mut data = json!({"checked":self.rows.len(),"columns":pb.num_cols(),"rows":pb.num_rows(),"presolve":presolve});
        if pb.num_cols() == 0 {
            data["status"] = json!("Fixed");
            return Ok((self.fallback.clone(), data));
        }
        let mut solver = pb.optimise(Sense::Minimise);
        solver.make_quiet();
        if !presolve {
            solver.set_option("presolve", "off");
        }
        solver.set_option("threads", 1);
        solver.set_option("time_limit", cfg.seconds);
        solver.set_option("mip_rel_gap", 0.);
        solver.set_option("mip_abs_gap", 0.);
        let solved = solver.try_solve().map_err(|e| format!("{e:?}"))?;
        let status = solved.status();
        data["status"] = json!(format!("{status:?}"));
        if status == HighsModelStatus::Infeasible {
            return Err("solver rejected feasible donor".into());
        }
        if solved.primal_solution_status() != HighsSolutionStatus::Feasible {
            data["fallback"] = json!(true);
            return Ok((self.fallback.clone(), data));
        }
        let sol = solved.get_solution();
        let result = mapping
            .iter()
            .enumerate()
            .map(|(i, opt)| opt.map_or_else(|| self.fixed[i].unwrap(), |col| sol[col] > 0.5))
            .collect::<Vec<_>>();
        self.check(&result)?;
        let exact = self.objective(&result);
        if (solved.objective_value() * SCALE - (exact - constant) as f64).abs() > 1e-3 {
            return Err("solver objective mismatch".into());
        }
        if exact > self.objective(&self.fallback) {
            if status == HighsModelStatus::Optimal {
                return Err("missed integral donor".into());
            }
            data["fallback"] = json!(true);
            return Ok((self.fallback.clone(), data));
        }
        Ok((result, data))
    }
}
