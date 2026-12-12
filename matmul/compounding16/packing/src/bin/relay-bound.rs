//! Exact pricing for complete raw input trees and sum transfer paths.
//! The price vector may be unfinished. Its provenance and any floating
//! solver objective are irrelevant to the bound computed here.
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Program};
use sutro_pack::{
    clock::{
        self,
        exact::{strip, transfer_scope, Prices},
        Dot,
    },
    expanded::{interleave, Site, Timeline},
    forest::{groups_skipping, Group, Stats},
    pairpath, relay,
};
#[path = "relay-bound/moving.rs"]
mod moving;
use moving::{Moves, Scope};
struct Context {
    moves: Moves,
    timeline: Timeline,
    sites: Vec<Site>,
    inputs: Vec<Group>,
    outputs: Vec<Dot>,
    reads: Vec<Vec<usize>>,
    transferred: [i64; 256],
    score: usize,
}

fn subset(v: &Value, end: usize) -> Result<BTreeSet<usize>, String> {
    let ids: Vec<usize> = serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
    let set = ids.iter().copied().collect::<BTreeSet<_>>();
    if ids.len() != set.len() || ids.iter().any(|&x| x >= end) {
        return Err("duplicate or unknown owner".into());
    }
    Ok(set)
}
impl Context {
    fn new(parent: &Program, sites: Vec<Site>, domain: Scope) -> Result<Self, String> {
        let score = parent.verify()?;
        parent.addresses()?;
        let (p, transferred) = strip(parent)?;
        clock::validate_slots(&p, &domain.slots, domain.products, domain.carry)?;
        let (dummy, private) = interleave(p.ops.len(), &sites, &domain.slots, 2)?;
        let timeline = Timeline::new(&p, &dummy)?;
        let q = &timeline.program;
        let mut reads = vec![vec![]; q.tiers.len()];
        let mut skip = vec![false; q.ops.len()];
        let mut moves = Moves::prepare(domain, &private, &timeline, &mut skip)?;
        for (i, op) in q.ops.iter().enumerate() {
            if i % 2 == 0 {
                skip[i] = true;
                continue;
            }
            if op.code != Code::Add && timeline.lives[512 + i].2 != 0 {
                reads[op.a].push(i + 1);
                if op.code == Code::Mul {
                    reads[op.b].push(i + 1);
                }
            }
        }
        let inputs = groups_skipping(q, &skip)?;
        moves.setup(&inputs)?;
        for (r, g) in inputs.iter().enumerate() {
            if g.root != r
                || g.events.iter().filter(|e| !e.copy).count() != 16
                || g.members
                    .iter()
                    .any(|&v| reads[v].len() != timeline.lives[v].2)
            {
                return Err("invalid original usage".into());
            }
        }
        // Every optional copy is before a remaining product, and is
        // dormant in the baseline. Its lifetime and demand count are zero.
        for (i, &(after, r)) in sites.iter().enumerate() {
            let at = 2 * (after + i + 1 + moves.scope.slots.partition_point(|&(g, _)| g < after));
            if timeline.lives[511 + at] != (at, at, 0)
                || inputs[r].events.last().unwrap().time <= at
            {
                return Err("unavailable optional input copy".into());
            }
        }
        let outputs =
            clock::reductions_spaced(q, &timeline.lives, &moves.options, moves.scope.carry, 2)?;
        Ok(Self {
            moves,
            timeline,
            sites,
            inputs,
            outputs,
            reads,
            transferred,
            score,
        })
    }
    fn check(
        &self,
        d: &Value,
        jobs: usize,
        links: &[clock::exact::Row],
        branch: &[(usize, bool)],
        charge: i64,
    ) -> Result<Value, String> {
        let start = Instant::now();
        transfer_scope(
            d,
            self.timeline.lift.len() - 2,
            self.transferred.iter().any(|&x| x > 0),
        )?;
        let spec = &d["relay_paths"];
        let (first, count) = match d.get("input_trees") {
            Some(tree) => {
                let a = tree["first"].as_u64().ok_or("missing first")? as usize;
                let b = tree["count"].as_u64().ok_or("missing count")? as usize;
                if a >= 512 || !(1..=512).contains(&b) || *tree != json!({"first":a,"count":b}) {
                    return Err("invalid tree scope".into());
                }
                (a, b)
            }
            None => (0, 0),
        };
        if self
            .sites
            .iter()
            .any(|&(_, r)| (r + 512 - first) % 512 >= count)
        {
            return Err("copy site is outside the selected input range".into());
        }
        let scope = spec["scope"].as_str().ok_or("absent scope")?;
        if !matches!(scope, "sums" | "raw" | "both") {
            return Err("unknown mode".into());
        }
        let all = subset(&spec["owners"], 768)?;
        let enabled = |j| {
            (scope == "both" || (j < 512) == (scope == "raw"))
                && (all.is_empty() || all.contains(&j))
        };
        let forks = spec
            .get("fork_inputs")
            .map(|v| subset(v, 512))
            .transpose()?
            .unwrap_or_default();
        let many = spec.get("unlimited").is_some();
        if many && (forks.is_empty() || spec["unlimited"] != true) {
            return Err("Invalid unrestricted input list".into());
        }
        let paths = spec.get("input_paths").is_some();
        let price = Prices::with_traffic(d, &self.timeline, links)?;
        if count != 512 && !self.moves.scope.slots.is_empty() {
            return Err("timing requires complete input trees".into());
        }
        let (charges, mut credits) = self.moves.fees(price.unit, links)?;
        let constant = self.moves.condition(
            branch,
            price.unit,
            charge,
            &self.timeline.lift,
            &mut credits,
        )?;
        if (!forks.is_empty() && (count != 512 || price.k > 30))
            || (paths && (spec["input_paths"] != true || count == 0))
        {
            return Err("invalid complete input alternatives".into());
        }
        let line = relay::Rents::new(&price.prefix, price.unit);
        let any = many.then(|| sutro_pack::unlimited::Rents::new(&price.prefix, price.unit));
        let pair =
            (!many && !forks.is_empty()).then(|| pairpath::Rents::new(&price.prefix, price.unit));
        let unit = price.unit;
        let input = |worker: usize| {
            let mut stats = Stats::default();
            let mut value = 0;
            let mut extra = [0; 3];
            let mut costs = vec![];
            for g in self.inputs.iter().skip(worker).step_by(jobs) {
                let j = g.root;
                let mut best = g
                    .members
                    .iter()
                    .map(|&v| {
                        let (a, b, w) = self.timeline.lives[v];
                        price.fixed(a, b, w).0
                    })
                    .sum::<i64>();
                if enabled(j) {
                    let alt = g
                        .members
                        .iter()
                        .map(|&v| line.private(self.timeline.lives[v].0, &self.reads[v]).fee)
                        .sum::<i64>();
                    if alt < best {
                        extra[0] += best - alt;
                        best = alt
                    }
                }
                if (j + 512 - first) % 512 < count {
                    let cap = (16 * (price.k + 1)) as i64 * unit;
                    let tree = g
                        .price(&price.prefix, unit, best.min(cap), &mut stats)
                        .map_or(best.min(cap), |p| p.fee);
                    if tree < best {
                        extra[1] += best - tree;
                        best = tree
                    }
                    if paths || forks.contains(&j) {
                        let uses = g
                            .events
                            .iter()
                            .filter(|e| !e.copy)
                            .map(|e| e.time)
                            .collect::<Vec<_>>();
                        let alt = if forks.contains(&j) {
                            if let Some(any) = &any {
                                let result = any.solve(&uses, best, 1_000_000);
                                assert!(
                                    !result.clipped,
                                    "Incomplete arbitrary transfer verification"
                                );
                                result.cost
                            } else {
                                pair.as_ref().unwrap().fee(&uses)
                            }
                        } else {
                            line.private(0, &uses).fee
                        };
                        if many {
                            costs.push((j, best, best.min(alt)));
                        }
                        if alt < best {
                            extra[2] += best - alt;
                            best = alt
                        }
                    }
                }
                for (links, next) in &self.moves.groups[j] {
                    let toll = links.iter().map(|&(t, b)| charges[t][b]).sum::<i64>();
                    if best > toll {
                        if let Some(tree) = next.price(&price.prefix, unit, best - toll, &mut stats)
                        {
                            best = best.min(toll + tree.fee);
                        }
                    }
                }
                value += best;
            }
            (value, extra, stats.expanded, costs)
        };
        let prices = std::thread::scope(|s| {
            let handles = (0..jobs)
                .map(|n| s.spawn(move || input(n)))
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|x| x.join().map_err(|_| "input pricing panic".to_owned()))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let (mut value, mut stats, mut extra) = (-price.deduction, 0, [0i64; 3]);
        let mut detail = vec![];
        for (v, x, s, costs) in prices {
            detail.extend(costs);
            value += v;
            stats += s;
            for (dst, t) in extra.iter_mut().zip(x) {
                *dst += t
            }
        }
        let input_s = start.elapsed().as_secs_f64();
        value += constant;
        for (j, dot) in self.outputs.iter().enumerate() {
            let transfer = enabled(512 + j);
            if !transfer && self.transferred[j] > 0 {
                return Err("excluded parent transfer".into());
            }
            let fees = dot
                .intervals
                .iter()
                .map(|iv| {
                    if transfer {
                        let p = line.private(iv.from, &[iv.until]);
                        (p.fee, p.legs[0].tier)
                    } else {
                        price.fixed(iv.from, iv.until, 1)
                    }
                })
                .collect::<Vec<_>>();
            value += dot.choose(&fees, &credits).price;
        }
        if constant == 0 && value > self.score as i64 * unit {
            return Err("bound above feasible parent".into());
        }
        let whole = -(-value).div_euclid(unit);
        let mut result = json!({"sha":d["ir_sha256"],"score":self.score,"unit":unit,"bound":value,"ceiling":whole,"tight":constant==0 && whole==self.score as i64,
        "motion_slots":self.moves.scope.slots.len(),"moves_per_input":self.moves.scope.limit,"conditional":!branch.is_empty(),"branch":branch,"charge":charge,
        "scope":scope,"sites":self.sites.len(),"forks":forks.len(),"owners":all.len(),"seconds":start.elapsed().as_secs_f64(),"input_s":input_s,"states":stats,"adjusted_deltas":extra});
        if many {
            result["unlimited"] = json!(true);
            detail.sort_unstable();
            result["raw_prices"] = json!(detail);
        }
        Ok(result)
    }
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut files = vec![];
    let mut jobs = 1;
    let mut branch = vec![];
    let mut charge = 0i64;
    while let Some(k) = args.next() {
        match k.as_str() {
            "--branch" => {
                for item in args.next().ok_or("missing conditions")?.split(',') {
                    let value = item.parse::<i64>().map_err(|_| "invalid conditions")?;
                    branch.push((value.unsigned_abs() as usize, value > 0));
                }
            }
            "--charge" => {
                charge = args
                    .next()
                    .ok_or("missing branch weight")?
                    .parse()
                    .map_err(|_| "invalid weight")?
            }
            "--jobs" => {
                jobs = args
                    .next()
                    .ok_or("missing job count")?
                    .parse::<usize>()
                    .map_err(|_| "bad job count")?
            }
            _ => files.push(k),
        }
    }
    if files.is_empty() || !(1..=32).contains(&jobs) {
        return Err("relay-bound [--jobs N] FILE ...".into());
    }
    if branch.is_empty() && charge != 0
        || !branch.is_empty() && (!(1..=1000).contains(&charge) || branch.len() > 512)
    {
        return Err("use --branch with --charge 1..1000".into());
    }
    let mut db = Archive::read_only()?;
    let mut active = String::new();
    let mut ctx: Option<Context> = None;
    for file in files {
        let d: Value = serde_json::from_slice(&std::fs::read(&file).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let key = d["ir_sha256"].as_str().ok_or("missing key")?;
        let sites = match d["relay_paths"].get("sites") {
            Some(data) => {
                let sites: Vec<Site> =
                    serde_json::from_value(data.clone()).map_err(|e| e.to_string())?;
                if sites.is_empty() {
                    return Err("empty copy extension".into());
                }
                sites
            }
            None => vec![],
        };
        let (domain, links) = Scope::parse(&d["relay_paths"])?;
        if key != active
            || ctx
                .as_ref()
                .is_none_or(|c| c.sites != sites || c.moves.scope != domain)
        {
            let ir = db.fetch(key)?;
            if sha256(&ir) != key {
                return Err("incorrect IR key".into());
            }
            active = key.to_owned();
            ctx = Some(Context::new(&Program::parse(&ir)?, sites, domain)?);
        }
        let mut report = ctx
            .as_ref()
            .unwrap()
            .check(&d, jobs, &links, &branch, charge)?;
        report["file"] = json!(file);
        println!("{report}");
    }
    Ok(())
}
