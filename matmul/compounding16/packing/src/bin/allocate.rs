//! Seek exact integer schedules attaining a supplied allocation bound.
//! When the target equals the dual, every occupied interval must choose
//! a minimum adjusted-price tier and every priced cut has to be full.
//! Floating-point calculations here propose a program only. Re-evaluate
//! the certificate with exact arithmetic on the resulting IR separately.
use highs::{HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::time::Instant;
use sutro16::{sha256, work, Archive, Program};
use sutro_copy_search::{Cell, Room};

type Lives = Vec<(usize, usize, usize)>;
struct Instance {
    p: Program,
    live: Lives,
    room: Room,
    choices: Vec<Vec<usize>>,
    fixed: Vec<bool>,
    priced: Vec<Vec<usize>>,
    lower: f64,
}
impl Instance {
    fn new(p: Program, cert: &Value) -> Result<Self, String> {
        let k = cert["modeled_tiers"].as_u64().ok_or("missing tiers")? as usize;
        let n = p.ops.len() + 1;
        if !(1..31).contains(&k) {
            return Err("unexpected number of tiers".into());
        }
        let mut price = vec![vec![0.; n + 1]; k + 1];
        let mut priced = vec![vec![]; k + 1];
        let mut lower = 0.;
        let live = p.lives();
        for row in cert["capacity_prices"]
            .as_array()
            .ok_or("missing price rows")?
        {
            let z = row[0].as_u64().ok_or("invalid price tier")? as usize;
            let t = row[1].as_u64().ok_or("invalid price gap")? as usize;
            let fee = row[2].as_f64().ok_or("invalid price numerator")?
                / row[3].as_f64().ok_or("invalid price denominator")?;
            if z == 0 || z > k || t >= n || fee <= 0. || !fee.is_finite() {
                return Err("invalid positive price".into());
            }
            price[z][t + 1] += fee;
            priced[z].push(t);
            lower -= fee * (2 * z - 1) as f64;
        }
        for z in 1..=k {
            for t in 0..n {
                price[z][t + 1] += price[z][t]
            }
            priced[z].sort_unstable();
            priced[z].dedup();
        }
        let mut choices = vec![];
        for &(a, b, w) in &live {
            if w == 0 {
                return Err("unused operation".into());
            }
            let cost = |z: usize| (w * z) as f64 + price[z][b] - price[z][a];
            let best = (1..=k).map(cost).fold(f64::INFINITY, f64::min);
            lower += best;
            choices.push(
                (1..=k)
                    .filter(|&z| cost(z) <= best + 1e-7)
                    .collect::<Vec<_>>(),
            );
        }
        let fixed = vec![false; live.len()];
        Ok(Self {
            p,
            live,
            room: Room::new(k, n),
            choices,
            fixed,
            priced,
            lower,
        })
    }
    fn reduce(&mut self) -> Result<usize, String> {
        let k = self.room.k;
        let n = self.room.n;
        let mut passes = 0;
        loop {
            passes += 1;
            let mut changed = false;
            for (v, opt) in self.choices.iter().enumerate() {
                if self.fixed[v] || opt.len() != 1 {
                    continue;
                }
                let z = opt[0];
                let (a, b, _) = self.live[v];
                if self.room.end(z, a) < b {
                    return Err("overfull forced tier".into());
                }
                self.room.change(Cell { z, a, b }, false);
                self.fixed[v] = true;
                self.p.tiers[v] = z;
                changed = true;
            }
            let mut avail = vec![vec![0i32; n + 1]; k + 1];
            for (v, opt) in self.choices.iter_mut().enumerate() {
                if self.fixed[v] {
                    continue;
                }
                let (a, b, _) = self.live[v];
                let before = opt.len();
                opt.retain(|&z| self.room.end(z, a) >= b);
                if opt.is_empty() {
                    return Err("no available tier".into());
                }
                if opt.len() < before {
                    changed = true
                }
                for &z in opt.iter() {
                    avail[z][a] += 1;
                    avail[z][b] -= 1;
                }
            }
            let mut required = vec![vec![]; k + 1];
            for z in 1..=k {
                let mut count = 0;
                let mut cursor = 0;
                for &t in &self.priced[z] {
                    let need = self.room.count(z, t) as i32;
                    if need == 0 {
                        continue;
                    }
                    while cursor <= t {
                        count += avail[z][cursor];
                        cursor += 1
                    }
                    if count < need {
                        return Err("cannot saturate a priced cut".into());
                    }
                    if count == need {
                        required[z].push(t)
                    }
                }
            }
            for (v, opt) in self.choices.iter_mut().enumerate() {
                if opt.len() < 2 {
                    continue;
                }
                let (a, b, _) = self.live[v];
                let mut forced = None;
                for &z in opt.iter() {
                    let row = &required[z];
                    if row
                        .get(row.partition_point(|&t| t < a))
                        .is_some_and(|&t| t < b)
                        && forced.replace(z).is_some()
                    {
                        return Err("contradictory saturation rules".into());
                    }
                }
                if let Some(z) = forced {
                    opt.clear();
                    opt.push(z);
                    changed = true
                }
            }
            if !changed {
                break;
            }
        }
        Ok(passes)
    }
    fn solve(&mut self, sec: f64) -> Result<Value, String> {
        let passes = self.reduce()?;
        let mut pb = RowProblem::default();
        let k = self.room.k;
        let mut profile = vec![vec![]; k + 1];
        let mut vars = vec![];
        let mut uncertain = 0;
        let mut cuts = 0;
        for (v, opt) in self.choices.iter().enumerate() {
            if self.fixed[v] {
                continue;
            }
            let (a, b, _) = self.live[v];
            uncertain += 1;
            let mut row = vec![];
            for &z in opt {
                let j = pb.add_integer_column(f64::from(u8::from(z != self.p.tiers[v])), 0..=1);
                profile[z].push((a, vars.len(), true));
                profile[z].push((b, vars.len(), false));
                vars.push((v, z, j));
                row.push((j, 1.));
            }
            pb.add_row(1..=1, row);
        }
        let mut status = String::from("propagation");
        if !vars.is_empty() {
            for (z, list) in profile.iter_mut().enumerate().skip(1) {
                list.sort_unstable();
                let mut prev = 0;
                let mut active = BTreeSet::<usize>::new();
                let price = &self.priced[z];
                for &(t, idx, start) in list.iter() {
                    if t > prev && !active.is_empty() {
                        let cap = self.room.minimum(z, prev, t, active.len());
                        let priced = price
                            .get(price.partition_point(|&at| at < prev))
                            .is_some_and(|&at| at < t);
                        let row = active.iter().map(|&i| (vars[i].2, 1.));
                        if priced {
                            pb.add_row(cap as i32..=cap as i32, row);
                            cuts += 1;
                        } else if cap < active.len() {
                            pb.add_row(..=cap as i32, row);
                            cuts += 1
                        }
                    }
                    if start {
                        active.insert(idx);
                    } else {
                        active.remove(&idx);
                    }
                    prev = t;
                }
            }
            let mut model = pb
                .try_optimise(Sense::Minimise)
                .map_err(|e| format!("{e:?}"))?;
            model.make_quiet();
            model.set_option("time_limit", sec);
            model.set_option("threads", 1);
            model.set_option("mip_rel_gap", 0.);
            let solved = model.try_solve().map_err(|e| format!("{e:?}"))?;
            if solved.primal_solution_status() != HighsSolutionStatus::Feasible {
                return Err(format!("solver found no schedule {:?}", solved.status()));
            }
            status = format!("{:?}", solved.status());
            let sol = solved.get_solution();
            let mut selected = 0;
            let mut edited = 0;
            for &(v, z, j) in &vars {
                if sol[j] > 0.5 {
                    assert!(!self.fixed[v]);
                    self.fixed[v] = true;
                    if self.p.tiers[v] != z {
                        edited += 1
                    }
                    self.p.tiers[v] = z;
                    selected += 1;
                }
            }
            if selected != uncertain || (edited as f64 - solved.objective_value()).abs() > 1e-6 {
                return Err("inconsistent occupancy solution".into());
            }
        }
        if (self.p.verify()? as f64 - self.lower).abs() > 1e-5 {
            return Err("proposed assignment misses the exact target".into());
        }
        Ok(
            json!({"status":status,"passes":passes,"uncertain":uncertain,"variables":vars.len(),"cuts":cuts}),
        )
    }
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut db = Archive::open()?;
    let key = db.identify(&args.next().ok_or("usage: allocate PARENT [--submit]")?)?;
    let publish = args.any(|a| a == "--submit");
    let file = work()
        .join("certs")
        .join(format!("{}.certificate.json", &key[..16]));
    let cert: Value = serde_json::from_slice(
        &std::fs::read(&file).map_err(|e| format!("{} {e}", file.display()))?,
    )
    .map_err(|e| e.to_string())?;
    if cert["ir_sha256"] != key {
        return Err("wrong certificate".into());
    }
    let start = Instant::now();
    let p = Program::parse(&db.fetch(&key)?)?;
    let score = p.verify()?;
    let old = p.tiers.clone();
    let mut instance = Instance::new(p, &cert)?;
    eprintln!("input {score}, requested target {:.6}", instance.lower);
    let stats = instance.solve(30.)?;
    let cost = instance.p.score();
    let moved = old
        .iter()
        .zip(&instance.p.tiers)
        .filter(|(l, r)| l != r)
        .count();
    let ir = instance.p.emit()?;
    let elapsed = start.elapsed().as_secs_f64();
    let sha = sha256(&ir);
    if publish {
        let note=format!("Reassign {moved} intervals using minimum adjusted costs and saturation of priced tiers. Keep every instruction and dependency.");
        db.submit(&ir, &key, "rust_allocate", &note, elapsed)?;
    } else if db.official(&ir)?["score"] != cost {
        return Err("scorer mismatch".into());
    }
    println!(
        "{}",
        json!({"parent":key,"score":cost,"before":score,"sha":sha,"stats":stats,"moved":moved,"elapsed":elapsed})
    );
    Ok(())
}
