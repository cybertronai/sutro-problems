//! Separation over full input schedules. Split directed product costs
//! into A and B quotations. Quotations on the two ends of an assignment
//! always sum to a vertex potential difference, which vanishes for each
//! permutation. The LP asks for new splits when some raw input can beat
//! its quote. Only the integer demand DP evaluates the resulting bound.
use super::{read, solve, Answer, Instance, Reserve};
use highs::{HighsModelStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

const N: usize = 65536;
type Arc = [usize; 3];

#[derive(Debug, Clone)]
struct Pattern {
    r: usize,
    edits: Vec<Arc>,
    cost: i64,
}
fn id([c, k, d]: Arc) -> usize {
    (c * 16 + k) * 16 + d
}
fn cell(r: usize, x: usize) -> usize {
    if r < 256 {
        r / 16 * 16 + x
    } else {
        x * 16 + r % 16
    }
}
fn label(r: usize) -> usize {
    if r < 256 {
        r % 16
    } else {
        r / 16 - 16
    }
}
fn arc(r: usize, i: usize) -> Arc {
    let k = label(r);
    let mut d = i % 15;
    if d >= k {
        d += 1;
    }
    [cell(r, i / 15), k, d]
}
fn rate(r: usize, e: Arc) -> usize {
    id(e) + usize::from(r >= 256) * N
}
/// Reprice a concrete assignment using the forward solver. Only read
/// dates and copy opportunities affect price. Ports and member IDs are
/// used for rewriting, which this checker never does.
fn exact(data: &Instance, r: usize, edits: &[Arc]) -> Result<i64, String> {
    use sutro_pack::forest::{Event, Group, Stats};
    if r >= 512 {
        return Err("invalid raw tree".into());
    }
    let mut slot = [label(r); 16];
    for &[c, k, d] in edits {
        let x = if r < 256 { c % 16 } else { c / 16 };
        if c >= 256 || cell(r, x) != c || k != label(r) || d >= 16 || k == d || slot[x] != k {
            return Err("invalid raw choice".into());
        }
        slot[x] = d;
    }
    let mut events = vec![];
    for e in &data.offer[r] {
        let copy = e.local >= 16;
        if copy
            || slot[e.local]
                == if e.change == super::EMPTY {
                    label(r)
                } else {
                    e.change % 16
                }
        {
            events.push(Event {
                copy,
                time: e.time,
                port: 0,
                input: 0,
            });
        }
    }
    while events.last().is_some_and(|e| e.copy) {
        events.pop();
    }
    if events.iter().filter(|e| !e.copy).count() != 16 {
        return Err("incomplete raw schedule".into());
    }
    let g = Group {
        root: r,
        members: vec![],
        events,
    };
    let plan = g
        .price(
            &data.price.prefix,
            data.price.unit,
            super::MAX,
            &mut Stats::default(),
        )
        .ok_or("no forward solution")?;
    let original = data
        .sources
        .iter()
        .filter(|s| s.root == r)
        .map(|s| s.base)
        .sum::<i64>();
    Ok(plan.fee - original)
}

fn infer(r: usize, edits: Vec<Arc>, delta: i64, prices: &Reserve) -> Result<Pattern, String> {
    if r >= 512
        || edits.iter().any(|&[c, k, d]| {
            c >= 256
                || d >= 16
                || k != label(r)
                || k == d
                || cell(r, if r < 256 { c % 16 } else { c / 16 }) != c
        })
    {
        return Err("incompatible raw choices".into());
    }
    let amount = edits
        .iter()
        .map(|&e| prices.charged[rate(r, e)])
        .sum::<i64>()
        + delta;
    if amount % prices.scale != 0 {
        return Err("nonintegral tree cost".into());
    }
    Ok(Pattern {
        r,
        edits,
        cost: amount / prices.scale,
    })
}
impl Pattern {
    fn weights(&self) -> BTreeMap<usize, i32> {
        let mut row = BTreeMap::new();
        for &e in &self.edits {
            let [c, k, d] = e;
            if self.r < 256 {
                *row.entry(id(e)).or_default() += 1;
            } else {
                *row.entry(id(e)).or_default() -= 1;
                *row.entry(N + 16 * c + d).or_default() += 1;
                *row.entry(N + 16 * c + k).or_default() -= 1;
            }
        }
        row
    }
    fn amount(&self, f: &Reserve) -> i64 {
        self.edits.iter().map(|&e| f.charged[rate(self.r, e)]).sum()
    }
}
struct Prices {
    rows: Vec<Vec<i64>>,
    single: Vec<Vec<i64>>,
    conservative: BTreeSet<usize>,
    refreshed: BTreeSet<(usize, usize)>,
}
impl Prices {
    fn new(dir: &str, key: &Value, cfg: &Value) -> Result<Self, String> {
        let table = read(&format!("{dir}/singles.json"))?;
        if table["name"] != *key {
            return Err("mismatched double prices".into());
        }
        let mut rows = vec![];
        let mut single = vec![];
        let mut conservative = BTreeSet::new();
        let singles_only = cfg["singles_only"] == true;
        let allow_lower = cfg["allow_lower"] == true;
        for r in 0..512 {
            if !singles_only {
                let row = read(&format!("{dir}/{r}.json"))?;
                // Charging at lower bounds may overconstrain this exploratory LP.
                // Every proposed solution still faces exact demand separation.
                // A restricted LP failure is not an impossibility certificate.
                if row["lower_bound"] == true && allow_lower {
                    conservative.insert(r);
                }
                let pairs: Vec<i64> =
                    serde_json::from_value(row["pairs"].clone()).map_err(|e| e.to_string())?;
                if row["name"] != *key
                    || row["input"] != r
                    || (!row["lower_bound"].is_null() && !conservative.contains(&r))
                    || pairs.len() != 27000
                {
                    return Err("unavailable exact prices".into());
                }
                rows.push(pairs);
            }
            let one = (0..240)
                .map(|i| {
                    table["inputs"][r]["change"][i / 15][arc(r, i)[2]]
                        .as_i64()
                        .ok_or("missing read price")
                })
                .collect::<Result<Vec<_>, _>>()?;
            single.push(one);
        }
        Ok(Self {
            rows,
            single,
            conservative,
            refreshed: BTreeSet::new(),
        })
    }
    fn short(
        &mut self,
        data: &Instance,
        r: usize,
        x: &[i64],
        scale: i64,
        allowed: i64,
        out: &mut Vec<Pattern>,
    ) -> Result<(), String> {
        let refresh = self.conservative.contains(&r);
        let mut best = [(0i64, 0usize, 0usize, 0i64); 240];
        for i in 0..240 {
            let gap = x[i] - scale * self.single[r][i];
            if gap > allowed {
                best[i] = (gap, i, 240, self.single[r][i]);
            }
        }
        if !self.rows.is_empty() {
            let mut at = 0;
            for i in 0..15 {
                for j in i + 1..16 {
                    for first in i * 15..i * 15 + 15 {
                        for second in j * 15..j * 15 + 15 {
                            if refresh
                                && x[first] + x[second] - scale * self.rows[r][at] > allowed
                                && self.refreshed.insert((r, at))
                            {
                                let cost = exact(data, r, &[arc(r, first), arc(r, second)])?;
                                if cost < self.rows[r][at] {
                                    return Err(format!("invalid inherited bound for {r}"));
                                }
                                self.rows[r][at] = cost;
                            }
                            let cost = self.rows[r][at];
                            at += 1;
                            let gap = x[first] + x[second] - scale * cost;
                            if gap > allowed {
                                let cand = (gap, first, second, cost);
                                best[first] = best[first].max(cand);
                                best[second] = best[second].max(cand);
                            }
                        }
                    }
                }
            }
        }
        for (gap, a, b, cost) in best {
            if gap > allowed {
                let mut edits = vec![arc(r, a)];
                if b < 240 {
                    edits.push(arc(r, b));
                }
                out.push(Pattern { r, edits, cost });
            }
        }
        Ok(())
    }
}

fn save(
    path: &str,
    table: &Prices,
    fees: &Reserve,
    key: &Value,
    center: &Value,
) -> Result<(), String> {
    let mut alpha = vec![0i64; N];
    for r in 0..256 {
        for i in 0..240 {
            let code = id(arc(r, i));
            alpha[code] = fees.scale * table.single[r][i] - fees.charged[code];
        }
    }
    let body = json!({"sha":center["ir_sha256"],"unit":center["unit"].as_i64().unwrap_or(fees.unit/fees.scale),
        "prices":key,"alpha":alpha,"potential":fees.potential,"scale":fees.scale,"trees":512,"axis":3});
    let temp = format!("{path}.tmp");
    std::fs::write(&temp, body.to_string()).map_err(|e| e.to_string())?;
    std::fs::rename(temp, path).map_err(|e| e.to_string())
}

pub(crate) fn run(
    data: &Instance,
    center: &Value,
    dir: &str,
    config: &str,
    radius: usize,
    jobs: usize,
) -> Result<Value, String> {
    if !(3..=16).contains(&radius) || !(1..=16).contains(&jobs) {
        return Err("Use 3..16 reads and 1..16 workers".into());
    }
    let cfg = read(config)?;
    let base = Reserve::new(data, dir, center)?;
    let key = json!(sutro16::sha256(&center.to_string()));
    let mut table = Prices::new(cfg["pairs"].as_str().unwrap_or(dir), &key, &cfg)?;
    let target = cfg["out"].as_str().ok_or("output file")?;
    let limit = cfg["limit"].as_u64().unwrap_or(3_000_000) as usize;
    let passes = cfg["passes"].as_u64().unwrap_or(100) as usize;
    let full_precision = cfg["exact"].as_bool().unwrap_or(false);
    let margin = if full_precision { 0 } else { 32 };
    let mut regular = cfg["penalty"].as_f64().unwrap_or(0.00001);
    let factor = cfg["factor"].as_i64().unwrap_or(120);
    let scale = base.scale * factor;
    if !(1..=10_000_000).contains(&scale) {
        return Err("unsupported scale".into());
    }
    let unit = data.price.unit * scale;
    let mut prices = Reserve {
        scale,
        unit,
        charged: vec![0; 2 * N],
        base: base.base.iter().map(|v| v * factor).collect(),
        potential: vec![0; 4096],
    };
    let mut archive = vec![];
    let mut pending = vec![];
    let mut used = BTreeSet::new();
    if let Some(paths) = cfg["seed"].as_array() {
        for file in paths {
            let item = read(file.as_str().ok_or("notice path")?)?;
            let a = item["rows"].as_array().ok_or("invalid warm input")?;
            if item["sha"] != center["ir_sha256"]
                || item["unit"] != base.unit
                || (!item["prices"].is_null() && item["prices"] != key)
                || (!item["charge"].is_null()
                    && item["charge"]
                        != sutro16::sha256(&read(&format!("{dir}/charge.json"))?.to_string()))
            {
                return Err("wrong pricing seed".into());
            }
            for row in a {
                let r = row["root"].as_u64().ok_or("input")? as usize;
                let delta = row["delta"].as_i64().ok_or("delta")?;
                if delta < 0 {
                    let edits: Vec<Arc> =
                        serde_json::from_value(row["edits"].clone()).map_err(|e| e.to_string())?;
                    if edits.len() <= radius {
                        pending.push(infer(r, edits, delta, &base)?);
                    }
                }
            }
        }
    }
    let mut patterns = BTreeSet::new();
    if let Some(paths) = cfg["refresh"].as_array() {
        for file in paths {
            let item = read(file.as_str().ok_or("pattern path")?)?;
            if item["sha"] != center["ir_sha256"] {
                return Err("wrong price parent".into());
            }
            let list = item["rows"]
                .as_array()
                .or_else(|| item["patterns"].as_array())
                .ok_or("missing patterns")?;
            for row in list {
                let r = row["root"].as_u64().ok_or("pattern root")? as usize;
                let edits: Vec<Arc> =
                    serde_json::from_value(row["edits"].clone()).map_err(|e| e.to_string())?;
                if !edits.is_empty() && edits.len() <= radius && patterns.insert((r, edits.clone()))
                {
                    let cost = exact(data, r, &edits)?;
                    pending.push(Pattern { r, edits, cost });
                }
            }
        }
        eprintln!("Repriced {} input choices", patterns.len());
    }
    let watch = Instant::now();
    let mut pb = RowProblem::new();
    let debt = (0..512).map(|_| pb.add_column(1., 0..)).collect::<Vec<_>>();
    let mut q = vec![];
    for _ in 0..N + 4096 {
        q.push([
            pb.add_column(regular, 0..=5000),
            pb.add_column(regular, 0..=5000),
        ]);
    }
    let mut lp = pb.optimise(Sense::Minimise);
    lp.make_quiet();
    lp.set_option("solver", "simplex");
    lp.set_option("threads", 1);
    let mut last = vec![vec![]; 512];
    let mut scored = (0..512).map(|_| Answer::default()).collect::<Vec<_>>();
    let mut log = vec![];
    let mut closed = false;
    let mut amount = 0;
    let mut best = i64::MAX;
    let mut rounds = 0;
    let mut witness = vec![];
    let mut arcs = BTreeSet::new();
    let mut joint = BTreeSet::new();
    for pass in 0..passes {
        let start = Instant::now();
        let added_before = archive.len();
        for p in std::mem::take(&mut pending) {
            if !used.insert((p.r, p.edits.clone())) {
                continue;
            }
            let mut list = vec![(debt[p.r], -1.)];
            for (i, c) in p.weights() {
                if c != 0 {
                    list.push((q[i][0], c as f64));
                    list.push((q[i][1], -c as f64));
                }
            }
            let rhs = p.cost as f64 - p.amount(&base) as f64 / base.scale as f64;
            lp.add_row(..=rhs, list);
            archive.push(p);
        }
        if pass > 0 && archive.len() == added_before {
            eprintln!("No new assignments at this precision");
            break;
        }
        let mut sol = lp.solve();
        if sol.status() != HighsModelStatus::Optimal {
            return Err(format!("price request LP: {:?}", sol.status()));
        }
        let mut gap = sol.get_solution().columns()[..512].iter().sum::<f64>();
        if gap >= data.price.unit as f64 - 1e-6 && regular > 0. {
            lp = sol.into();
            regular = 0.;
            for pair in &q {
                for &v in pair {
                    lp.change_column_cost(v, 0.)
                }
            }
            sol = lp.solve();
            if sol.status() != HighsModelStatus::Optimal {
                return Err("unstabilized price problem".into());
            }
            gap = sol.get_solution().columns()[..512].iter().sum::<f64>();
        }
        let solution = sol.get_solution();
        let x = solution.columns();
        if gap >= data.price.unit as f64 - 1e-6 {
            for (i, &w) in solution.dual_rows().iter().enumerate() {
                if w.abs() < 1e-7 {
                    continue;
                }
                let p = &archive[i];
                witness.push(json!({"root":p.r,"edits":p.edits,"cost":p.cost,"weight":w,"refreshed":p.edits.len()==2 && table.conservative.contains(&p.r)}));
                arcs.extend(p.edits.iter().copied());
                if p.edits.len() > 1 {
                    joint.insert(p.edits.clone());
                }
            }
            eprintln!(
                "Restricted dual support at {gap}, {} patterns",
                witness.len()
            );
            log.push(json!({"pass":pass,"gap":gap,"support":witness.len()}));
            break;
        }
        let inc = |i: usize| ((x[512 + 2 * i] - x[513 + 2 * i]) * scale as f64).round() as i64;
        for i in 0..4096 {
            prices.potential[i] = base.potential[i] * factor + inc(N + i);
        }
        for i in 0..N {
            prices.charged[i] = base.charged[i] * factor + inc(i);
            prices.charged[i + N] = prices.potential[i / 256 * 16 + i % 16]
                - prices.potential[i / 16]
                - prices.charged[i];
        }
        let mut work = vec![];
        let mut short = 0;
        for r in 0..512 {
            let charges = (0..240)
                .map(|i| prices.charged[rate(r, arc(r, i))])
                .collect::<Vec<_>>();
            let allowed = (x[r] * scale as f64).ceil() as i64 + margin;
            let n = pending.len();
            table.short(data, r, &charges, scale, allowed, &mut pending)?;
            if n < pending.len() {
                short += 1;
            }
            if last[r] != charges {
                work.push((r, charges));
            }
        }
        if short > 0 {
            eprintln!(
                "Pass {pass}, deficit {gap:.6}, {} patterns, {short} short violations, {:.2}s",
                archive.len(),
                watch.elapsed().as_secs_f64()
            );
            log.push(json!({"pass":pass,"gap":gap,"short":short,"patterns":archive.len()}));
            lp = sol.into();
            continue;
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let worker = || {
            let mut list = vec![];
            loop {
                let id = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if id >= work.len() {
                    break;
                }
                let r = work[id].0;
                let a = solve(data, &prices, r, radius, limit);
                list.push((r, a));
            }
            list
        };
        std::thread::scope(|s| -> Result<(), String> {
            let handles = (0..jobs).map(|_| s.spawn(worker)).collect::<Vec<_>>();
            for h in handles {
                for (r, a) in h.join().map_err(|_| "worker failed")? {
                    if a.clipped {
                        return Err(format!("cap exhausted for tree {r} at {} states", a.peak));
                    }
                    scored[r] = a;
                }
            }
            Ok(())
        })?;
        let problems = work.len();
        for (r, charges) in work {
            last[r] = charges;
        }
        amount = 0;
        rounds += 1;
        let mut rejected = 0;
        for r in 0..512 {
            let a = &scored[r];
            if a.delta < 0 {
                rejected += 1;
                amount -= a.delta;
                if -a.delta > (x[r] * scale as f64).ceil() as i64 + margin {
                    let p = infer(r, a.edits.clone(), a.delta, &prices)?;
                    if exact(data, r, &p.edits)? != p.cost {
                        return Err(format!("forward price mismatch on tree {r}"));
                    }
                    pending.push(p);
                }
            }
        }
        if amount < best {
            best = amount;
            save(target, &table, &prices, &key, center)?;
        }
        let n = archive.len();
        eprintln!("Pass {pass}, LP {gap:.6}, {n} patterns, {problems} solves, {rejected} deficits summing to {amount}/{unit}, {:.2}s, total {:.2}s",start.elapsed().as_secs_f64(),watch.elapsed().as_secs_f64());
        log.push(json!({"pass":pass,"gap":gap,"solves":problems,"negative":rejected,"amount":amount,"patterns":n,"seconds":start.elapsed().as_secs_f64()}));
        if amount < unit {
            closed = true;
            if amount == 0 || !full_precision {
                break;
            }
        }
        if pending.is_empty() {
            break;
        }
        lp = sol.into();
    }
    Ok(
        json!({"sha":center["ir_sha256"],"prices":key,"unit":unit,"radius":radius,"closed":closed,"deficit":amount,
        "rounds":rounds,"steps":log,"elapsed":watch.elapsed().as_secs_f64(),"witness":witness,"arcs":arcs,"joint":joint,"best":(best!=i64::MAX).then_some(best),"lower_tables":table.conservative.len(),"recomputed":table.refreshed.len(),"patterns": archive.iter().filter(|p|p.edits.len()>2).map(|p|json!({"root":p.r,"edits":p.edits})).collect::<Vec<_>>()}),
    )
}
