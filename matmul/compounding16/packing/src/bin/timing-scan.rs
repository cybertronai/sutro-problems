//! Rank changes of execution time by the exact *relaxed* price of the
//! affected output plus both input trees. Capacity is relaxed using an
//! existing certificate. The printed improvements are proposal scores.
//! The regular verifier must check the program after joint optimization.
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Instant;
use std::{cmp::Reverse, collections::HashMap};
use sutro16::{sha256, work, Archive, Code, Program};
use sutro_pack::relay::Rents;
use sutro_pack::{
    clock::{self, motion::Motion, Dot},
    expanded::Timeline,
    forest::{groups_skipping, Group, Stats},
};

const UNIT: i64 = 1_000_000;
#[derive(Clone, Debug)]
struct Offer {
    gap: usize,
    owner: usize,
    output: usize,
    rank: usize,
    dot: i64,
    raw: [i64; 2],
    physical: i64,
}
impl Offer {
    fn gain(&self) -> i64 {
        self.dot + self.raw.iter().sum::<i64>()
    }
}

fn raw_cost(
    g: &Group,
    idx: usize,
    time: usize,
    base: i64,
    prefix: &[Vec<i64>],
    stats: &mut Stats,
    arbitrary: Option<&sutro_pack::unlimited::Rents>,
) -> Result<(i64, i64), String> {
    let mut next = g.clone();
    next.events[idx].time = time;
    next.events.sort_unstable_by_key(|e| e.time);
    while next.events.last().unwrap().copy {
        next.events.pop();
    }
    // The highest unpriced tier can serve all 16 products itself.
    let max = 16 * (prefix.len() - 1) as i64 * UNIT;
    for more in [0, 2, 7, 30, 1024] {
        let cap = (base + more * UNIT).min(max) + 1;
        if let Some(plan) = next.price(prefix, UNIT, cap, stats) {
            if let Some(any) = arbitrary {
                let reads = next
                    .events
                    .iter()
                    .filter(|e| !e.copy)
                    .map(|e| e.time)
                    .collect::<Vec<_>>();
                let best = any.price(&reads, plan.fee, 1_000_000);
                if best.clipped {
                    return Err("Incomplete raw movement scan".into());
                }
                if best.cost < plan.fee {
                    if best.actions.is_empty() {
                        return Err("Missing alternative copy route".into());
                    }
                    let read = best.actions.iter().map(|x| x.source as i64).sum();
                    return Ok((best.cost, read));
                }
            }
            let read = next
                .decode(&plan)
                .values
                .iter()
                .map(|&(_, z, _, _, w)| (z * w) as i64)
                .sum();
            return Ok((plan.fee, read));
        }
        if cap > max {
            break;
        }
    }
    Err("missing unpriced-tier proposal".into())
}

use sutro_pack::clock::exact::strip;

type Memo = HashMap<(usize, usize), (i64, usize, i64)>;

/// Use a private path between each candidate pair of arithmetic
/// operations when the center allows sum transfers. Cache unchanged
/// intervals across moves of other events of the same output.
fn reduce_cost(
    dot: &Dot,
    prefix: &[Vec<i64>],
    credits: &[i64],
    rents: Option<&Rents>,
    cache: &mut Memo,
) -> (i64, i64) {
    let Some(rents) = rents else {
        let plan = dot.price(prefix, UNIT, credits);
        return (plan.price, plan.physical_cost() as i64);
    };
    let fees = dot
        .intervals
        .iter()
        .map(|arc| {
            let (fee, z, _) = *cache.entry((arc.from, arc.until)).or_insert_with(|| {
                let path = rents.private(arc.from, &[arc.until]);
                (
                    path.fee,
                    path.legs[0].tier,
                    path.legs.iter().map(|leg| leg.tier as i64).sum(),
                )
            });
            (fee, z)
        })
        .collect::<Vec<_>>();
    let plan = dot.choose(&fees, credits);
    let cost = plan
        .intervals
        .iter()
        .map(|(arc, _)| cache[&(arc.from, arc.until)].2)
        .sum();
    (plan.price, cost)
}

struct Control {
    key: String,
    file: Option<PathBuf>,
    out: PathBuf,
    jobs: usize,
    motion: Motion,
    many: bool,
    limit: usize,
    per: usize,
    minimum: i64,
    lo: usize,
    hi: usize,
}

fn scan(cfg: Control) -> Result<(), String> {
    let started = Instant::now();
    let mut db = Archive::open()?;
    let key = db.identify(&cfg.key)?;
    let body = db.fetch(&key)?;
    if sha256(&body) != key {
        return Err("program hash mismatch".into());
    }
    let original = Program::parse(&body)?;
    let score = original.verify()?;
    let path = cfg.file.unwrap_or_else(|| {
        work()
            .join("certs")
            .join(format!("{}.trees.json", &key[..16]))
    });
    let buf = std::fs::read(path).map_err(|e| e.to_string())?;
    let data: Value = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
    if data["ir_sha256"] != key {
        return Err("prices refer to another program".into());
    }
    let k = data["modeled_tiers"].as_u64().ok_or("missing tiers")? as usize;
    if !(1..=62).contains(&k) {
        return Err("invalid price scope".into());
    }
    let relay = !data["relay_paths"].is_null();
    if relay
        && (data["relay_paths"]["motion"].is_object()
            || !matches!(data["relay_paths"]["scope"].as_str(), Some("sums" | "both"))
            || data["relay_paths"]["owners"] != json!([]))
    {
        return Err("select a center covering every sum without motion".into());
    }
    if cfg.many && (!relay || k > 30 || data["relay_paths"]["sites"].is_array()) {
        return Err("Supply all sums on the original timeline and at most 30 priced tiers".into());
    }
    let stride = 1 + usize::from(relay);
    let (original, additional) = if relay {
        strip(&original)?
    } else {
        (original, [0; 256])
    };
    let mut ranks = vec![0];
    for op in &original.ops {
        ranks.push(*ranks.last().unwrap() + usize::from(op.code == Code::Mul));
    }
    let carry = cfg.motion.carry;
    let products = cfg.motion.products;
    let step = if carry { 2 } else { 1 };
    let slots = cfg
        .motion
        .positions(&original)?
        .chunks_exact(step)
        .filter(|chunk| (cfg.lo..cfg.hi).contains(&ranks[chunk[0].1]))
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let mut dummy = slots
        .iter()
        .flat_map(|&(gap, _)| std::iter::repeat_n((gap, 0), stride))
        .collect::<Vec<_>>();
    if relay {
        dummy.extend((0..original.ops.len()).map(|g| (g, 0)));
        dummy.sort_unstable();
    }
    let Timeline {
        program: p,
        lives,
        lift,
        ..
    } = Timeline::new(&original, &dummy)?;
    let total = p.ops.len() + 1;
    let mut prefix = vec![vec![0i64; total + 1]; k + 2];
    let prices: Vec<(usize, usize, i64, i64)> = serde_json::from_value(if relay {
        data["relay_paths"]["expanded_prices"].clone()
    } else {
        data["capacity_prices"].clone()
    })
    .map_err(|e| e.to_string())?;
    let mut deduction = 0;
    for (z, t, n, d) in prices {
        if z == 0
            || z > k
            || t > original.ops.len() * stride
            || !(0..=1_000_000_000).contains(&n)
            || !(1..=1_000_000_000).contains(&d)
        {
            return Err("invalid capacity price".into());
        }
        let fee = (n * UNIT + d / 2) / d;
        if fee > 50_000 * UNIT {
            return Err("price too large".into());
        }
        let time = if relay {
            sutro_pack::relay::lift_cut(&lift, t)
        } else {
            lift[t]
        };
        prefix[z][time + 1] += fee;
        deduction += fee * (2 * z - 1) as i64;
    }
    for r in &mut prefix {
        for j in 0..total {
            r[j + 1] += r[j];
        }
    }
    let (_, mut skip) = clock::motion::expand_spaced(&slots, &lift, p.ops.len(), stride);
    if relay {
        for i in (0..skip.len()).step_by(2) {
            skip[i] = true;
        }
    }
    let rents = relay.then(|| Rents::new(&prefix, UNIT));
    let any = cfg
        .many
        .then(|| sutro_pack::unlimited::Rents::new(&prefix, UNIT));
    let groups = groups_skipping(&p, &skip)?;
    let dots = clock::reductions(&p, &lives, &vec![vec![]; total + 1], false)?;
    let fixed = |v: usize| {
        let (a, b, w) = lives[v];
        prefix
            .iter()
            .enumerate()
            .skip(1)
            .map(|(z, r)| (z * w) as i64 * UNIT + r[b] - r[a])
            .min()
            .unwrap()
    };
    let mut requests = vec![[(usize::MAX, 0); 2]; total + 1];
    let mut stats = Stats::default();
    let mut raw = vec![];
    let mut bound = -deduction;
    for g in &groups {
        for (j, e) in g.events.iter().enumerate() {
            if !e.copy {
                requests[e.time][e.port] = (g.root, j)
            }
        }
        let max = g.members.iter().map(|&v| fixed(v)).sum::<i64>();
        let fee = g
            .price(&prefix, UNIT, max + 1, &mut stats)
            .ok_or("missing original tree")?
            .fee;
        let fee = if let Some(arbitrary) = &any {
            let reads = g
                .events
                .iter()
                .filter(|e| !e.copy)
                .map(|e| e.time)
                .collect::<Vec<_>>();
            let best = arbitrary.solve(&reads, fee, 1_000_000);
            if best.clipped {
                return Err("Incomplete raw input scan".into());
            }
            best.cost
        } else {
            fee
        };
        let paid = g
            .members
            .iter()
            .map(|&v| (p.tiers[v] * lives[v].2) as i64)
            .sum::<i64>();
        raw.push((fee, paid));
        bound += fee;
    }
    let credits = vec![0; total + 1];
    let mut locations = vec![(usize::MAX, 0); total + 1];
    let mut reduce = vec![];
    let mut base_cache = Memo::new();
    for (q, dot) in dots.iter().enumerate() {
        for (j, e) in dot.events.iter().enumerate() {
            locations[e.time] = (q, j)
        }
        let (base, _) = reduce_cost(dot, &prefix, &credits, rents.as_ref(), &mut base_cache);
        let paid = dot
            .events
            .iter()
            .map(|e| p.tiers[e.time + 511] as i64)
            .sum::<i64>();
        reduce.push((base, paid + additional[q]));
        bound += base;
    }
    let jobs = cfg.jobs.min((slots.len() / step).max(1));
    let lane = |job: usize| -> Result<_, String> {
        let mut results = vec![];
        let mut cache = base_cache.clone();
        let mut stats = Stats::default();
        for j in (job * step..slots.len()).step_by(jobs * step) {
            let (gap, owner) = slots[j];
            let t = (gap + j + 1) * stride;
            let source = lift[owner];
            let (output, pos) = locations[source];
            if output >= 256 {
                return Err("missing timing owner".into());
            }
            let mut events = dots[output].events.clone();
            for d in 0..step {
                let e = &mut events[pos + d];
                if e.time != lift[owner + d] {
                    return Err("bad pair owner".into());
                }
                e.time = t + d * stride;
                e.choices[0] = t + d * stride;
            }
            let (price, reads) = reduce_cost(
                &Dot::new(events, total)?,
                &prefix,
                &credits,
                rents.as_ref(),
                &mut cache,
            );
            let mut fees = [0; 2];
            let mut physical = reduce[output].1 - reads;
            if products {
                for port in 0..2 {
                    let (r, index) = requests[source][port];
                    let (price, paid) = raw_cost(
                        &groups[r],
                        index,
                        t,
                        raw[r].0,
                        &prefix,
                        &mut stats,
                        any.as_ref(),
                    )?;
                    fees[port] = raw[r].0 - price;
                    physical += raw[r].1 - paid;
                }
            }
            results.push(Offer {
                gap,
                owner,
                output,
                rank: ranks[owner],
                dot: reduce[output].0 - price,
                raw: fees,
                physical,
            });
        }
        Ok((results, stats.expanded))
    };
    let mut offers = vec![];
    for result in std::thread::scope(|s| {
        let tasks = (0..jobs)
            .map(|j| s.spawn(move || lane(j)))
            .collect::<Vec<_>>();
        tasks
            .into_iter()
            .map(|task| task.join().unwrap())
            .collect::<Vec<_>>()
    }) {
        let (mut list, cnt) = result?;
        offers.append(&mut list);
        stats.expanded += cnt;
    }
    offers.sort_unstable_by_key(|r| {
        (
            Reverse(r.gain()),
            Reverse(r.physical),
            r.owner.abs_diff(r.gap),
            r.owner,
            r.gap,
        )
    });
    let mut selected = vec![];
    let mut hits = [0; 256];
    let mut keep = vec![false; ranks.len()];
    let mut metadata = vec![];
    let mut detail = vec![];
    let mut profitable = 0;
    let mut ties = 0;
    for e in &offers {
        let gain = e.gain();
        profitable += usize::from(gain > 0);
        ties += usize::from(gain == 0);
        let active = hits[e.output] < cfg.per
            && gain >= cfg.minimum
            && !keep[e.owner]
            && metadata.len() < cfg.limit;
        if active {
            hits[e.output] += 1;
            keep[e.owner] = true;
            for d in 0..step {
                selected.push((e.gap, e.owner + d));
            }
            metadata.push(json!([
                e.gap, e.owner, e.output, e.rank, gain, e.physical, e.dot, e.raw
            ]));
        }
        detail.push(json!([
            e.gap, e.owner, e.output, e.rank, gain, e.physical, e.dot, e.raw, active
        ]));
    }
    selected.sort_unstable();
    let mut report = json!({"sha":key,"score":score,"unit":UNIT,"bound":bound,"carry":carry,"products":products,
        "deltas":cfg.motion.deltas,"trials":offers.len(),"positive":profitable,"zero":ties,
        "minimum":cfg.minimum,"per_output":cfg.per,"limit":cfg.limit,"slots":selected,"selected":metadata,
        "expanded":stats.expanded,"jobs":jobs,"seconds":started.elapsed().as_secs_f64()});
    println!(
        "{}",
        json!({"trials":offers.len(),"positive":profitable,"zero":ties,
        "kept":metadata.len(),"samples":&metadata[..metadata.len().min(3)],
        "score":score,"base":bound as f64/UNIT as f64,"seconds":report["seconds"]})
    );
    if relay {
        report["relay"] = json!(true);
        report["stripped_ops"] = json!(original.ops.len());
        report["center"] = json!(sha256(&String::from_utf8_lossy(&buf)));
    }
    if cfg.many {
        report["unlimited"] = json!(true);
    }
    report["detail"] = json!(detail);
    std::fs::write(cfg.out, report.to_string()).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut cfg = Control {
        key: args
            .next()
            .ok_or("usage: timing-scan KEY --out FILE [--kind sum|mul|carry]")?,
        file: None,
        out: PathBuf::new(),
        jobs: 1,
        limit: 128,
        per: 2,
        minimum: 1,
        lo: 0,
        hi: 4097,
        many: false,
        motion: Motion {
            count: 4096,
            deltas: vec![-1, 1, -2, 2, -3, 3, -4, 4, -6, 6, -8, 8, -12, 12, -20, 20],
            ..Default::default()
        },
    };
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--all-copies" => cfg.many = true,
            "--kind" => {
                let v: String = read!();
                if !matches!(v.as_str(), "sum" | "mul" | "carry") {
                    return Err("invalid kind".into());
                }
                cfg.motion.products = v != "sum";
                cfg.motion.carry = v == "carry";
            }
            "--out" => cfg.out = read!(),
            "--prices" => cfg.file = Some(read!()),
            "--jobs" => cfg.jobs = read!(),
            "--limit" => cfg.limit = read!(),
            "--per-output" => cfg.per = read!(),
            "--minimum" => cfg.minimum = read!(),
            "--lo" => cfg.lo = read!(),
            "--hi" => cfg.hi = read!(),
            "--deltas" => {
                let v: String = read!();
                cfg.motion.deltas = v
                    .split(',')
                    .map(|s| s.parse().map_err(|_| "invalid offset".to_string()))
                    .collect::<Result<_, _>>()?;
            }
            _ => return Err(format!("unknown argument {k}")),
        }
    }
    if cfg.out.as_os_str().is_empty()
        || !(1..=32).contains(&cfg.jobs)
        || !(1..=16).contains(&cfg.motion.deltas.len())
        || cfg.per == 0
        || cfg.limit == 0
        || cfg.lo >= cfg.hi
    {
        return Err("invalid motion probe options".into());
    }
    scan(cfg)
}
