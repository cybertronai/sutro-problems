//! Price whole output reductions against nonnegative storage rents.
//!
//! The optional linkage price per shifted product port is charged to
//! its input tree and credited on the output path. Dropping equality
//! therefore computes a lower bound. Unlike the additive relaxation,
//! no addition-balance, pair, or incidence prices are needed.
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Program};
use sutro_pack::{
    clock,
    expanded::{project_prices, Timeline},
    forest::{groups_skipping, Stats},
};

use sutro_pack::clock::exact::{scale, Row};

fn prices(data: &Value) -> Result<Vec<Row>, String> {
    serde_json::from_value(data.clone()).map_err(|e| e.to_string())
}

fn report(db: &mut Archive, path: &Path) -> Result<Value, String> {
    let start = Instant::now();
    let data: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let key = data["ir_sha256"].as_str().ok_or("missing program hash")?;
    let body = db.fetch(key)?;
    if sha256(&body) != key {
        return Err("wrong program hash".into());
    }
    let original = Program::parse(&body)?;
    let score = original.verify()?;
    let spec = &data["addition_timing"];
    let slots: Vec<(usize, usize)> =
        serde_json::from_value(spec["slots"].clone()).map_err(|e| e.to_string())?;
    let products = spec
        .get("products")
        .unwrap_or(&Value::Bool(false))
        .as_bool()
        .ok_or("invalid product flag")?;
    let carry = spec
        .get("carry")
        .unwrap_or(&Value::Bool(false))
        .as_bool()
        .ok_or("invalid carry flag")?;
    let trees = data.get("input_trees").is_some();
    if data.get("regrouping").is_some()
        || data.get("input_routing").is_some()
        || (trees && data["input_trees"] != json!({"first":0, "count":512}))
        || (products && !trees)
    {
        return Err("unsupported timing scope".into());
    }
    let dummy = slots.iter().map(|&(a, _)| (a, 0)).collect::<Vec<_>>();
    let Timeline {
        program: p,
        lives,
        lift,
        project,
    } = Timeline::new(&original, &dummy)?;
    let extra = clock::options(&original, &lift, &slots, products, carry)?;
    let dots = clock::reductions(&p, &lives, &extra, carry)?;
    let k = data["modeled_tiers"].as_u64().ok_or("missing tier count")? as usize;
    if !(1..=62).contains(&k) {
        return Err("unsupported number of priced tiers".into());
    }
    let full = prices(&spec["expanded_prices"])?;
    let links = if let Some(v) = spec.get("traffic") {
        prices(v)?
    } else {
        vec![]
    };
    let unit = scale(&full, &links)?;
    let n = p.ops.len() + 1;
    let mut prefix = vec![vec![0i64; n + 1]; k + 2];
    let mut deduction = 0;
    let mut unique = BTreeSet::new();
    for &(z, t, a, b) in &full {
        if z == 0 || z > k || t >= n || a < 0 || !unique.insert((z, t)) {
            return Err("invalid or duplicate price".into());
        }
        let fee = a * (unit / b);
        prefix[z][t + 1] = fee;
        deduction += fee * (2 * z - 1) as i64;
    }
    if data["capacity_prices"] != json!(project_prices(&full, &project)?) {
        return Err("inconsistent time projection".into());
    }
    for r in &mut prefix {
        for t in 0..n {
            r[t + 1] += r[t];
        }
    }
    let mut credits = vec![0; n + 1];
    let mut charge = vec![[0i64; 2]; n + 1];
    let mut ports = vec![false; n + 1];
    let mut skip = vec![false; n - 1];
    for (i, &(gap, old)) in slots.iter().enumerate() {
        ports[gap + i + 1] = original.ops[old - 1].code == Code::Mul;
        skip[gap + i] = true;
    }
    unique.clear();
    for &(t, port, a, b) in &links {
        if t >= n || !ports[t] || port >= 2 || !unique.insert((t, port)) {
            return Err("invalid or duplicate port price".into());
        }
        charge[t][port] = a * (unit / b);
        credits[t] += charge[t][port];
    }
    let fixed_price = |v: usize| {
        let (a, b, w) = lives[v];
        prefix
            .iter()
            .enumerate()
            .skip(1)
            .map(|(z, r)| (z * w) as i64 * unit + r[b] - r[a])
            .min()
            .unwrap()
    };
    let mut bound = -deduction;
    let mut fixed = -deduction;
    let mut changed = vec![];
    let mut input_advantage = vec![];
    let mut stats = Stats::default();
    let inputs = groups_skipping(&p, &skip)?;
    let mut scenarios = 0;
    let mut input_requests = vec![];
    for g in &inputs {
        let original = g.members.iter().map(|&v| fixed_price(v)).sum::<i64>();
        fixed += original;
        let mut best = original;
        let mut request = None;
        if trees {
            best = g
                .price(&prefix, unit, best + 1, &mut stats)
                .ok_or("original input plan missing")?
                .fee;
            for (j, e) in g.events.iter().enumerate().filter(|(_, e)| !e.copy) {
                for &t in &extra[e.time] {
                    let fee = charge[t][e.port];
                    scenarios += 1;
                    if fee >= best {
                        continue;
                    }
                    let mut moved = g.clone();
                    moved.events[j].time = t;
                    moved.events.sort_unstable_by_key(|event| event.time);
                    while moved.events.last().unwrap().copy {
                        moved.events.pop();
                    }
                    if let Some(plan) = moved.price(&prefix, unit, best - fee, &mut stats) {
                        best = plan.fee + fee;
                        request = Some((g.root, t, e.port));
                    }
                }
            }
        }
        if let Some(k) = request {
            input_requests.push(k);
        }
        if best < original {
            input_advantage.push((g.root, original - best));
        }
        bound += best;
    }
    let mut sum_moves = vec![];
    for (j, dot) in dots.iter().enumerate() {
        let baseline = dot
            .events
            .iter()
            .map(|e| fixed_price(511 + e.time))
            .sum::<i64>();
        fixed += baseline;
        let plan = dot.price(&prefix, unit, &credits);
        if plan.price > baseline {
            return Err("original reduction missing".into());
        }
        if plan.price < baseline {
            changed.push((j, baseline - plan.price));
        }
        for (arc, _) in &plan.intervals {
            if arc.owner != arc.from {
                sum_moves.push((j, project[arc.owner], project[arc.from]));
            }
        }
        bound += plan.price;
    }
    if bound > fixed || fixed > score as i64 * unit {
        return Err("invalid energy bound".into());
    }
    Ok(
        json!({"sha":key,"unit":unit,"score":score,"bound":bound,"ceil":-(-bound).div_euclid(unit),"fixed":fixed,
      "gap":score as i64+(-bound).div_euclid(unit),"output_loss":changed,"moves":sum_moves,"input_loss":input_advantage,
      "requests":input_requests,"input_cases":scenarios,"trees":trees,"products":products,"carry":carry,
      "slots":slots.len(),"states":dots.iter().map(|d|d.states).sum::<usize>(),
      "transitions":dots.iter().map(|d|d.transitions()).sum::<usize>(),"depth":dots.iter().map(|d|d.max_depth).max(),
      "expanded":stats.expanded,"elapsed":start.elapsed().as_secs_f64()}),
    )
}
fn main() -> Result<(), String> {
    let mut db = Archive::open()?;
    let files = std::env::args_os().skip(1).collect::<Vec<_>>();
    if files.is_empty() {
        return Err("usage: clock-bound FILE.timed.json [...]".into());
    }
    for file in files {
        let path = Path::new(&file);
        let mut result =
            report(&mut db, path).map_err(|why| format!("{}: {why}", path.display()))?;
        result["case"] = json!(path
            .parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str()));
        println!("{result}");
    }
    Ok(())
}
