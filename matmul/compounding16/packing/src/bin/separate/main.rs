//! Fit prices to one attainable schedule, minimizing the change from an
//! existing certificate. The search uses only cuts saturated in that
//! schedule. Violations are priced as whole alternative input and output
//! assignments. Unlike rent, this program does not build a replacement
//! schedule or certify a floating-point solution as an executable win.
//!
//! A witness is optimal in the selected scope if there exist nonnegative
//! saturated-cut rents making every replacement at least as expensive.
//! We search for such rents by adding violated assignment inequalities,
//! and add new price variables where dual demand exceeds the cost of
//! moving one unit from zero. Each owner's maximum remaining violation
//! is allowed at a high penalty. Any resulting price table is usable by
//! the independent integer verifier, even when the LP is capped.
mod cumulative;
mod oracle;
use highs::{Col, ColProblem, HighsModelStatus, Model, Sense};
use oracle::{Instance, Row};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;
use sutro16::{Archive, Program};
use sutro_pack::{expanded::project_prices, fraction::fraction};
const UNIT: i64 = 1_000_000_000;
const EPS: f64 = 0.0000005;
struct Args {
    key: String,
    center: PathBuf,
    out: PathBuf,
    jobs: usize,
    steps: usize,
    alpha: f64,
    seconds: f64,
    strategy: i32,
    raw: bool,
    paths: bool,
    forks: [bool; 512],
    all: bool,
    many: bool,
    cumulative: bool,
    legs: bool,
}
fn parse() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut cfg = Args {
        key: args.next().ok_or("need key")?,
        center: args.next().ok_or("need path to relay center")?.into(),
        out: args.next().ok_or("need output path")?.into(),
        jobs: 1,
        steps: 240,
        alpha: 2000.,
        seconds: 900.,
        strategy: 1,
        raw: false,
        paths: false,
        forks: [false; 512],
        all: false,
        many: false,
        cumulative: false,
        legs: false,
    };
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("bad {k}"))?
            };
        }
        match k.as_str() {
            "--jobs" => cfg.jobs = read!(),
            "--steps" => cfg.steps = read!(),
            "--alpha" => cfg.alpha = read!(),
            "--seconds" => cfg.seconds = read!(),
            "--simplex" => cfg.strategy = read!(),
            "--raw" => cfg.raw = true,
            "--paths" => cfg.paths = true,
            "--all" => cfg.all = true,
            "--many" => {
                cfg.many = true;
                cfg.forks.fill(true);
            }
            "--cumulative" => cfg.cumulative = true,
            "--legs" => cfg.legs = true,
            "--many-inputs" | "--forks" => {
                if k == "--many-inputs" {
                    cfg.many = true;
                }
                let list = args.next().ok_or("need a list of input IDs")?;
                if list == "all" {
                    cfg.forks.fill(true)
                } else {
                    for num in list.split(',') {
                        let j = num.parse::<usize>().map_err(|e| e.to_string())?;
                        if j >= 512 {
                            return Err("invalid input number".into());
                        }
                        cfg.forks[j] = true;
                    }
                }
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if !(1..=32).contains(&cfg.jobs)
        || !(1..=5000).contains(&cfg.steps)
        || !(1.0..=1e7).contains(&cfg.alpha)
        || !(0..=4).contains(&cfg.strategy)
        || !(0.1..=86400.).contains(&cfg.seconds)
        || cfg.center == cfg.out
    {
        return Err("invalid solve limits or output path".into());
    }
    Ok(cfg)
}
#[derive(Clone, Copy)]
struct Price {
    plus: Col,
    minus: Option<Col>,
    center: f64,
}
struct Search {
    cumulative: Option<cumulative::Cumulative>,
    eta: Vec<Col>,
    keys: HashSet<Row>,
    index: Vec<BTreeMap<usize, Price>>,
    cuts: Vec<highs::Row>,
    changes: Vec<Vec<(usize, usize, usize, i32)>>,
    horizon: usize,
    anchor: Vec<Vec<f64>>,
}
impl Search {
    fn new(model: &mut Model, cfg: &Args, inst: &Instance, data: &Value) -> Result<Self, String> {
        let eta = (0..768)
            .map(|_| model.add_col(cfg.alpha, 0.., []))
            .collect();
        let k = inst.k;
        let h = inst.horizon;
        let rows: Vec<(usize, usize, i64, i64)> =
            serde_json::from_value(data["relay_paths"]["expanded_prices"].clone())
                .map_err(|e| e.to_string())?;
        let mut p = Self {
            cumulative: None,
            eta,
            keys: HashSet::new(),
            index: vec![BTreeMap::new(); k + 2],
            cuts: vec![],
            changes: vec![vec![]; k + 2],
            horizon: h,
            anchor: vec![vec![0.; h + 1]; k + 2],
        };
        for (z, t, n, d) in rows {
            if z == 0 || z > k || t >= h || d <= 0 || n < 0 {
                return Err("invalid rent entry".into());
            }
            if inst.full[z][t] {
                p.anchor[z][t + 1] += n as f64 / d as f64;
            }
        }
        for z in 1..=k {
            for t in 0..h {
                let c = p.anchor[z][t + 1];
                if !cfg.cumulative && (c > 0. || cfg.all && inst.full[z][t]) {
                    p.variable(model, z, t, c);
                }
                p.anchor[z][t + 1] += p.anchor[z][t];
            }
        }
        if cfg.cumulative {
            p.cumulative = Some(cumulative::Cumulative::new(model, inst, &p.anchor));
        }
        Ok(p)
    }
    fn variable(&mut self, model: &mut Model, z: usize, t: usize, center: f64) {
        let terms = self.changes[z]
            .iter()
            .filter_map(|&(idx, a, b, d)| (a <= t && t < b).then_some((self.cuts[idx], d as f64)));
        let plus = model.add_col(1., 0.., terms);
        let minus = (center > 0.).then(|| {
            assert!(self.cuts.is_empty());
            model.add_col(1., 0.0..=center, [])
        });
        assert!(self.index[z]
            .insert(
                t,
                Price {
                    plus,
                    minus,
                    center
                }
            )
            .is_none())
    }
    fn impose(&mut self, model: &mut Model, row: Row) -> bool {
        if self.keys.contains(&row) {
            return false;
        }
        if let Some(steps) = self.cumulative.as_mut() {
            steps.impose(model, &row, self.eta[row.group]);
            self.keys.insert(row);
            return true;
        }
        let mut rhs = row.saving as f64;
        let mut entries = vec![(self.eta[row.group], 1.)];
        for &(z, a, b, d) in &row.cells {
            self.changes[z].push((self.cuts.len(), a, b, d));
            rhs -= (self.anchor[z][b] - self.anchor[z][a]) * d as f64;
            for x in self.index[z].range(a..b).map(|(_, x)| x) {
                entries.push((x.plus, d as f64));
                if let Some(y) = x.minus {
                    entries.push((y, -(d as f64)))
                }
            }
        }
        self.cuts.push(model.add_row(rhs.., entries));
        self.keys.insert(row);
        true
    }
    fn absent(&self, inst: &Instance, y: &[f64]) -> Vec<(usize, usize)> {
        assert_eq!(y.len(), self.cuts.len());
        let mut add = vec![];
        let mut price = vec![0.; self.horizon + 1];
        for z in 1..=inst.k {
            price.fill(0.);
            for &(i, a, b, d) in &self.changes[z] {
                let slope = y[i] * d as f64;
                price[a] += slope;
                price[b] -= slope;
            }
            let mut value = 0.;
            let mut peak = None;
            let mut high = 1. + EPS;
            for (t, &dx) in price.iter().enumerate().take(self.horizon) {
                value += dx;
                if value > 1. + EPS && inst.full[z][t] && !self.index[z].contains_key(&t) {
                    if value > high {
                        peak = Some(t);
                        high = value
                    }
                } else if let Some(cut) = peak.take() {
                    add.push((z, cut));
                    high = 1. + EPS;
                }
            }
            if let Some(cut) = peak {
                add.push((z, cut))
            }
        }
        add
    }
    fn table(&self, values: &[f64]) -> Vec<Vec<i64>> {
        if let Some(steps) = self.cumulative.as_ref() {
            if values.is_empty() {
                return self
                    .anchor
                    .iter()
                    .map(|v| v.iter().map(|x| (x * UNIT as f64).round() as i64).collect())
                    .collect();
            }
            return steps.table(values);
        }
        let mut prefix = vec![vec![0; self.horizon + 1]; self.index.len()];
        for (z, group) in self.index.iter().enumerate() {
            for (&t, v) in group {
                let value = v.center
                    + if values.is_empty() {
                        0.
                    } else {
                        values[v.plus.index()] - v.minus.map_or(0., |c| values[c.index()])
                    };
                assert!(value >= -EPS && value < 1e6);
                prefix[z][t + 1] = (value.max(0.) * UNIT as f64).round() as i64;
            }
            for t in 1..=self.horizon {
                prefix[z][t] += prefix[z][t - 1]
            }
        }
        prefix
    }
    fn size(&self) -> usize {
        self.cumulative
            .as_ref()
            .map_or_else(|| self.index.iter().map(|g| g.len()).sum(), |s| s.size())
    }
}
fn proof(cfg: &Args, inst: &Instance, table: &[Vec<i64>]) -> Result<Value, String> {
    let k = inst.k;
    let mut rows = vec![];
    for (z, prices) in table.iter().enumerate().take(k + 1).skip(1) {
        for (t, gap) in prices.windows(2).enumerate() {
            if gap[1] <= gap[0] {
                continue;
            }
            let (n, d) = fraction((gap[1] - gap[0]) as f64 / UNIT as f64);
            if n > 0 {
                rows.push((z, t, n, d))
            }
        }
    }
    if cfg.many {
        sutro_pack::fraction::common_unit(&mut rows)?;
    }
    let project = (0..inst.horizon).map(|i| i / 2).collect::<Vec<_>>();
    let reduced = project_prices(&rows, &project)?;
    let mut spec = json!({"owners":[],"scope":if cfg.raw{"both"}else{"sums"},"expanded_prices":rows,"stripped_ops":inst.horizon/2});
    if cfg.paths {
        spec["input_paths"] = json!(true);
    }
    let ids = (0..512).filter(|&j| cfg.forks[j]).collect::<Vec<_>>();
    if !ids.is_empty() {
        spec["fork_inputs"] = json!(ids);
        if cfg.many {
            spec["unlimited"] = json!(true);
        }
    }
    Ok(
        json!({"ir_sha256":cfg.key,"modeled_tiers":k,"capacity_prices":reduced,
        "input_trees":{"first":0,"count":512},"allows_sums":true,"relay_paths":spec}),
    )
}
fn main() -> Result<(), String> {
    let mut cfg = parse()?;
    let mut db = Archive::open()?;
    let start = Instant::now();
    cfg.key = db.identify(&cfg.key)?;
    let p = Program::parse(&db.fetch(&cfg.key)?)?;
    let data: Value =
        serde_json::from_slice(&std::fs::read(&cfg.center).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if data["ir_sha256"] != cfg.key
        || !data["relay_paths"]["motion"].is_null()
        || data["relay_paths"].get("sites").is_some()
    {
        return Err("unexpected warm program or timing".into());
    }
    let inst = Instance::new(
        &p,
        data["modeled_tiers"].as_u64().ok_or("missing tier count")? as usize,
    )?;
    let mut model = ColProblem::new().optimise(Sense::Minimise);
    model.make_quiet();
    model.set_option("threads", 1);
    model.set_option("solver", "simplex");
    model.set_option("simplex_strategy", cfg.strategy);
    model.set_option("presolve", "off");
    model.set_option("time_limit", cfg.seconds);
    let mut search = Search::new(&mut model, &cfg, &inst, &data)?;
    let mut table = search.table(&[]);
    let mut current = vec![0.; 768];
    let mut best = i64::MAX;
    let mut history = vec![];
    let mut expanded = 0;
    let mut solve_time = 0.;
    let mut stop = "limit";
    for i in 0..cfg.steps {
        let time = Instant::now();
        let results = inst.assess(&cfg, &table, &current);
        let price_seconds = time.elapsed().as_secs_f64();
        let gain = results.iter().map(|r| r.loss).sum::<i64>();
        let violations = results.iter().filter(|r| r.loss > 500).count();
        let estimate = gain as f64 / UNIT as f64;
        if gain < best {
            let data = proof(&cfg, &inst, &table)?;
            let tmp = cfg
                .out
                .with_extension(format!("{}.tmp", std::process::id()));
            std::fs::write(&tmp, format!("{data}\n")).map_err(|e| e.to_string())?;
            std::fs::rename(tmp, &cfg.out).map_err(|e| e.to_string())?;
            best = gain;
        }
        let mut added = 0;
        for result in results {
            for r in result.rows {
                if search.impose(&mut model, r) {
                    added += 1
                }
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!("{elapsed:.3}s #{i} loss {estimate:.8} for {violations} owners, {added} rows, {expanded} prices, {price_seconds:.3}s pricing, {solve_time:.3}s solver");
        history.push(json!({"elapsed":elapsed,"step":i,"loss":estimate,"violations":violations,"added":added,"expanded":expanded,"rows":search.keys.len(),"variables":search.size(),"pricing":price_seconds,"solver":solve_time}));
        if violations == 0 {
            stop = "fit";
            break;
        }
        if added == 0 && expanded == 0 {
            stop = "stable";
            break;
        }
        if elapsed >= cfg.seconds || i + 1 == cfg.steps {
            break;
        }
        let clock = Instant::now();
        let solved = model.try_solve().map_err(|e| format!("LP {e:?}"))?;
        if solved.status() != HighsModelStatus::Optimal {
            eprintln!("Stopped solving at {:?}", solved.status());
            stop = "capped";
            break;
        }
        let values = solved.get_solution();
        table = search.table(values.columns());
        for (x, col) in current.iter_mut().zip(&search.eta) {
            *x = values.columns()[col.index()];
        }
        let mut support = vec![];
        if !cfg.all && !cfg.cumulative {
            support = search.absent(&inst, values.dual_rows());
        }
        model = solved.into();
        expanded = support.len();
        for (z, t) in support {
            search.variable(&mut model, z, t, 0.)
        }
        solve_time = clock.elapsed().as_secs_f64();
    }
    let best_price = best as f64 / UNIT as f64;
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"key":cfg.key,"score":inst.score,"jobs":cfg.jobs,"stop":stop,"alpha":cfg.alpha,"simplex":cfg.strategy,
        "cumulative":cfg.cumulative,"many":cfg.many,"legs":cfg.legs,"seconds":seconds,"gap_estimate":best_price,"history":history})
    );
    Ok(())
}
