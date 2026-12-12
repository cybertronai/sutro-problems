//! Permute all sixteen contraction indices at any number of output
//! cells, moving at most one product read per raw input over the whole
//! schedule. Retain the original optional copy sites for each raw value.
//! Integer capacity prices separate the trees. The additive change at
//! each product uses two different input trees, so summing arc deltas is
//! exact in the one-read domain. Ignoring global conflicts between cells
//! gives independent minimum-cost matchings and a valid lower bound.
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Program};
use sutro_pack::{
    clock::{
        self,
        exact::{strip, Prices},
    },
    expanded::{interleave, Timeline},
    forest::{groups_skipping, Group, Stats},
    matching, relay,
};

#[path = "twist/paired.rs"]
mod paired;

struct Problem {
    price: Prices,
    any: Option<sutro_pack::unlimited::Rents>,
    trees: Vec<Group>,
    outputs: i64,
    times: Vec<[usize; 16]>,
}

fn read(arg: &str) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(arg).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

impl Problem {
    fn new(parent: &Program, d: &Value) -> Result<Self, String> {
        let (original, _) = strip(parent)?;
        let (dummy, _) = interleave(original.ops.len(), &[], &[], 2)?;
        let table = Timeline::new(&original, &dummy)?;
        let p = &table.program;
        let price = Prices::from_relay(d, &table)?;
        let skip = (0..p.ops.len()).map(|i| i % 2 == 0).collect::<Vec<_>>();
        let trees = groups_skipping(p, &skip)?;
        let tags = p.tags()?;
        let mut times = vec![[0; 16]; 256];
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Mul {
                continue;
            }
            let x = (tags[op.a] & 511) as usize;
            let y = (tags[op.b] & 511) as usize;
            let (a, b) = (x.min(y), x.max(y));
            if a >= 256 || b < 256 || a % 16 != (b - 256) / 16 || i % 2 == 0 {
                return Err("invalid product on clock".into());
            }
            let at = &mut times[a / 16 * 16 + b % 16][a % 16];
            if *at != 0 {
                return Err("repeated product".into());
            }
            *at = i + 1;
        }
        if times.iter().any(|row| row.contains(&0)) {
            return Err("missing product".into());
        }
        // Unrestricted same-output regrouping and transfers do not depend
        // on the assignment of k's, only on the output labels at each slot.
        let len = p.ops.len() + 2;
        let dots = clock::reductions_spaced(p, &table.lives, &vec![vec![]; len], false, 2)?;
        let rents = relay::Rents::new(&price.prefix, price.unit);
        let credits = vec![0; len];
        let outputs = dots
            .iter()
            .map(|dot| {
                let fees = dot
                    .intervals
                    .iter()
                    .map(|iv| {
                        let p = rents.private(iv.from, &[iv.until]);
                        (p.fee, p.legs[0].tier)
                    })
                    .collect::<Vec<_>>();
                dot.choose(&fees, &credits).price
            })
            .sum();
        Ok(Self {
            any: None,
            price,
            trees,
            outputs,
            times,
        })
    }

    fn price(&self, g: &Group, base: i64, s: &mut Stats) -> Result<i64, String> {
        let unit = self.price.unit;
        let max = 16 * (self.price.k + 1) as i64 * unit;
        for extra in [0, 4, 20, 1024] {
            let cap = (base + extra * unit).min(max);
            if let Some(plan) = g.price(&self.price.prefix, unit, cap + 1, s) {
                if let Some(any) = &self.any {
                    let reads = g
                        .events
                        .iter()
                        .filter(|e| !e.copy)
                        .map(|e| e.time)
                        .collect::<Vec<_>>();
                    let candidate = any.solve(&reads, plan.fee, 1_000_000);
                    if candidate.clipped {
                        return Err("Incomplete transfer pricing".into());
                    }
                    return Ok(candidate.cost);
                }
                return Ok(plan.fee);
            }
            if cap == max {
                break;
            }
        }
        Err("Missing unpriced-tier plan".into())
    }

    fn one(&self, g: &Group, s: &mut Stats) -> Result<Row, String> {
        let mut out = Row::default();
        out.value = self.price(g, 160 * self.price.unit, s)?;
        let a = g.root;
        let k = if a < 256 { a % 16 } else { (a - 256) / 16 };
        for x in 0..16 {
            let c = if a < 256 {
                a / 16 * 16 + x
            } else {
                x * 16 + a % 16
            };
            let t = self.times[c][k];
            let j = g
                .events
                .iter()
                .position(|e| !e.copy && e.time == t)
                .ok_or("Product lacks original input")?;
            for dest in 0..16 {
                if dest == k {
                    continue;
                }
                let mut h = g.clone();
                h.events[j].time = self.times[c][dest];
                h.events.sort_unstable_by_key(|e| e.time);
                while h.events.last().unwrap().copy {
                    h.events.pop();
                }
                out.change[x][dest] = self.price(&h, out.value, s)? - out.value;
            }
        }
        Ok(out)
    }

    fn scan(
        &self,
        jobs: usize,
        paired: Option<&Value>,
        export: Option<(&str, &Value)>,
        digest: &str,
    ) -> Result<Value, String> {
        let start = Instant::now();
        let stride = self.price.unit;
        let mut rows = vec![Row::default(); 512];
        let progress = sutro_pack::progress::Report::series(digest, "singles", 512);
        let progress = &progress;
        let mut work = 0;
        std::thread::scope(|s| -> Result<(), String> {
            let handles = (0..jobs)
                .map(|id| {
                    s.spawn(move || -> Result<_, String> {
                        let mut stats = Stats::default();
                        let mut list = vec![];
                        for i in (id..512).step_by(jobs) {
                            if id == 0 && i % (32 * jobs) == 0 {
                                eprintln!("Tree {i}/512 in {:.2}s", start.elapsed().as_secs_f64());
                            }
                            list.push((i, self.one(&self.trees[i], &mut stats)?));
                            progress.finish_input();
                        }
                        Ok((list, stats.expanded))
                    })
                })
                .collect::<Vec<_>>();
            for h in handles {
                let (list, n) = h.join().map_err(|_| "worker failed")??;
                work += n;
                for (i, x) in list {
                    rows[i] = x;
                }
            }
            Ok(())
        })?;
        if let Some((file, center)) = export {
            let inputs = rows
                .iter()
                .map(|r| json!({"base":r.value,"change":r.change}))
                .collect::<Vec<_>>();
            let doc = json!({"name":sha256(&center.to_string()),"sha":center["ir_sha256"],"unit":self.price.unit,"inputs":inputs,"unlimited":self.any.is_some()});
            std::fs::write(file, doc.to_string()).map_err(|e| e.to_string())?;
        }
        let inputs = rows.iter().map(|v| v.value).sum::<i64>();
        let base = inputs + self.outputs - self.price.deduction;
        let mut loss = 0i64;
        let mut count = 0;
        let mut pairs = Vec::new();
        let mut bad = Vec::new();
        let mut matrix = Vec::new();
        let mut equal = 0usize;
        for c in 0..256 {
            let (i, j) = (c / 16, c % 16);
            let mut cost = vec![vec![0i128; 16]; 16];
            for (k, row) in cost.iter_mut().enumerate() {
                for (dest, v) in row.iter_mut().enumerate() {
                    let a = &rows[16 * i + k];
                    let b = &rows[256 + k * 16 + j];
                    *v = (a.change[j][dest] + b.change[i][dest]) as i128;
                }
            }
            for k in 0..16 {
                for l in k + 1..16 {
                    let delta = (cost[k][l] + cost[l][k]) as i64;
                    if delta < 0 {
                        pairs.push((delta, c, k, l))
                    }
                    if delta == 0 {
                        equal += 1
                    }
                }
            }
            let opt = matching::optimal(&cost)?;
            if opt.cost > 0 {
                return Err("identity not available".into());
            }
            if opt.cost < 0 {
                count += 1;
                bad.push((opt.cost as i64, c, opt.row.clone()))
            }
            loss += opt.cost as i64;
            matrix.push(cost.iter().flatten().map(|&x| x as i64).collect::<Vec<_>>());
        }
        pairs.sort_unstable();
        bad.sort_unstable();
        let lower = base + loss;
        let mut result = json!({"unit":stride,"base":base,"inputs":inputs,"outputs":self.outputs,
            "capacity":self.price.deduction,"raw_changes":512*16*15,"states":work,
            "negative_cells":count,"negative_pairs":pairs.len(),"tied_pairs":equal,
            "permutations":bad,"pairs":pairs,"lower":lower,"ceiling":-(-lower).div_euclid(stride),
            "arc_sha256":sha256(&serde_json::to_string(&matrix).unwrap())});
        if let Some(proof) = paired {
            result["paired"] = paired::check(self, proof, &rows, jobs)?;
        }
        Ok(result)
    }
}

#[derive(Clone, Default)]
struct Row {
    value: i64,
    change: [[i64; 16]; 16],
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut db = Archive::open()?;
    let key = db.identify(&args.next().ok_or("Supply an archive program")?)?;
    let name = args.next().ok_or("Supply a capacity certificate")?;
    let jobs = args
        .next()
        .unwrap_or_else(|| "1".into())
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let mut unrestricted = false;
    let pair = match args.next() {
        Some(f) if f == "--all-copies" => {
            unrestricted = true;
            None
        }
        None => None,
        Some(f) if f == "--pairs" => Some(read(&args.next().ok_or("need proof")?)?),
        _ => return Err("unexpected option".into()),
    };
    let table = match args.next() {
        Some(flag) if flag == "--table" => Some(args.next().ok_or("need table path")?),
        Some(_) => return Err("unexpected option".into()),
        None => None,
    };
    if !(1..=16).contains(&jobs) || args.next().is_some() {
        return Err("Use 1 to 16 jobs".into());
    }
    let body = db.fetch(&key)?;
    let parent = Program::parse(&body)?;
    let score = parent.verify()?;
    let data = read(&name)?;
    if data["ir_sha256"] != key || sha256(&body) != key {
        return Err("wrong parent".into());
    }
    let mut task = Problem::new(&parent, &data)?;
    if unrestricted {
        let spec = &data["relay_paths"];
        if task.price.k > 30 || spec.get("sites").is_some() || spec.get("motion").is_some() {
            return Err("Supply prices on the original timeline for at most 30 tiers".into());
        }
        task.any = Some(sutro_pack::unlimited::Rents::new(
            &task.price.prefix,
            task.price.unit,
        ));
    }
    if let Some(doc) = &pair {
        if doc["sha"] != key || doc["prices"] != sha256(&data.to_string()) {
            return Err("wrong price file for pairs".into());
        }
    }
    let mut report = task.scan(
        jobs,
        pair.as_ref(),
        table.as_deref().map(|f| (f, &data)),
        &key,
    )?;
    if pair.is_some() && report["base"] != score as i64 * task.price.unit {
        return Err("input and output price bound is not tight".into());
    }
    if report["base"].as_i64().unwrap() > score as i64 * task.price.unit {
        return Err("unperturbed bound exceeds original".into());
    }
    if unrestricted {
        report["unlimited"] = json!(true);
    }
    report["score"] = json!(score);
    report["sha"] = json!(key);
    println!("{report}");
    Ok(())
}
