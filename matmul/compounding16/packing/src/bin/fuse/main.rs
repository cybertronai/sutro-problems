//! Cross over expression graphs at individual operation boundaries.
//!
//! Align instructions, never physical addresses. Every donor embeds as
//! a feasible integral choice in the common time line. A candidate may
//! inherit a different producer at every read. A product triple occurs
//! exactly once. Every intermediate arithmetic value has just one use,
//! an addition combines two values of its output, and a single value of
//! each output reaches the exit. These properties also allow additions
//! to consume a new partition of K, subject to symbolic verification.
mod align;
mod extras;
mod model;
mod prices;
use align::Axis;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Op, Program};

const N: usize = 512;
const END: usize = usize::MAX;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Symbol {
    Input(usize),
    Mul(usize),
    Add(usize),
    Copy(usize),
}
impl Symbol {
    fn id(self) -> usize {
        match self {
            Self::Mul(t) => t,
            Self::Add(g) => 4864 + g,
            Self::Copy(g) => 4096 + g,
            Self::Input(n) => 5120 + n,
        }
    }
    fn owner(self) -> usize {
        match self {
            Self::Input(n) | Self::Copy(n) => n,
            Self::Mul(t) => N + t / 16,
            Self::Add(g) => N + g,
        }
    }
}
/// Ports 0 and 1 are distinct on products. An addition takes two reads
/// from the same pool, ordered deterministically after assembly.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Plan {
    tier: usize,
    uses: Vec<(usize, usize)>,
}
struct ValuePlan {
    source: usize,
    plan: Plan,
    mask: u64,
}
struct Network {
    symbols: Vec<Symbol>,
    options: Vec<ValuePlan>,
    at: Vec<Vec<usize>>,
    full: u64,
    score: Vec<usize>,
    pinned: Vec<bool>,
    // For these sources the consumers are fixed while storage may vary.
    mobile: BTreeMap<usize, Vec<(usize, usize)>>,
    centers: Vec<usize>,
}
#[derive(Clone)]
struct Settings {
    centers: Vec<usize>,
    span: usize,
    draw: usize,
    links: bool,
    sums: bool,
    horizon: usize,
    shape: usize,
    radius: usize,
    slack: usize,
    prices: Option<prices::Source>,
    phase: usize,
    remote: usize,
    outer_slack: usize,
    widen: bool,
    local: bool,
    graft: bool,
    seed: u64,
    bias: i32,
    seconds: f64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            centers: vec![],
            span: 8,
            draw: 0,
            links: false,
            sums: false,
            horizon: 12,
            shape: 0,
            radius: 0,
            slack: 0,
            prices: None,
            phase: 0,
            remote: 0,
            outer_slack: 0,
            widen: false,
            local: false,
            graft: false,
            seed: 1,
            bias: 0,
            seconds: 10.,
        }
    }
}
impl Network {
    fn new(list: &[Program], cfg: &Settings) -> Result<Self, String> {
        if list.is_empty() || list.len() > 26 {
            return Err("choose between 1 and 26 donors".into());
        }
        let axis = Axis::new(list, cfg.shape)?;
        let m = axis.symbols.len();
        let mut choices = vec![BTreeMap::<Plan, u64>::new(); m];
        let mut score = vec![];
        for (d, p) in list.iter().enumerate() {
            score.push(p.verify()?);
            let path = &axis.positions[d];
            let mut reads = vec![vec![]; p.tiers.len()];
            for (j, op) in p.ops.iter().enumerate() {
                let at = path[j + N];
                reads[op.a].push((at, 0));
                if op.code != Code::Copy {
                    reads[op.b].push((at, usize::from(op.code == Code::Mul)));
                }
            }
            for (g, &v) in p.outputs.iter().enumerate() {
                reads[v].push((m + g, 0));
            }
            for (j, uses) in reads.into_iter().enumerate() {
                if uses.is_empty() || p.tiers[j] > 64 {
                    return Err("dead value or outlying tier".into());
                }
                let plan = Plan {
                    tier: p.tiers[j],
                    uses,
                };
                *choices[path[j]].entry(plan).or_default() |= 1u64 << d;
            }
        }
        let full = (1u64 << list.len()) - 1;
        let mut options = Vec::new();
        let mut at = vec![vec![]; m];
        let region = extras::Region::new(&axis, &choices, cfg);
        let rents = cfg
            .prices
            .as_ref()
            .map(|p| prices::Prices::new(p, &axis, &region.touched, cfg))
            .transpose()?;
        let mut mobile = BTreeMap::new();
        let mut pinned = vec![false; m];
        for (i, mut bucket) in choices.into_iter().enumerate() {
            pinned[i] = cfg.local
                && !region.touched[i]
                && !bucket
                    .keys()
                    .any(|p| p.uses.iter().any(|u| region.touched[u.0]));
            let altered = bucket.len() > 1 || bucket.values().next() != Some(&full);
            if altered || cfg.widen {
                region.expand(i, axis.symbols[i], cfg, rents.as_ref(), &mut bucket);
            }
            if pinned[i] && cfg.remote > 0 {
                let rent = rents.as_ref().ok_or("missing prices for exterior tiers")?;
                if let Some((p, _)) = bucket.iter().find(|(_, d)| **d & 1 != 0) {
                    if cfg.remote == 2 || rent.touches(i, p) {
                        let p = p.clone();
                        rent.expand(i, &p, cfg.outer_slack, &mut bucket);
                        if bucket.keys().any(|q| q.uses == p.uses && q.tier != p.tier) {
                            mobile.insert(i, p.uses);
                        }
                    }
                }
            }
            for (plan, mask) in bucket {
                at[i].push(options.len());
                options.push(ValuePlan {
                    source: i,
                    plan,
                    mask,
                });
            }
        }
        Ok(Self {
            symbols: axis.symbols,
            options,
            at,
            full,
            score,
            centers: region.centers,
            pinned,
            mobile,
        })
    }
    fn rebuild(&self, choice: &[bool]) -> Result<Program, String> {
        let m = self.symbols.len();
        let mut groups = vec![vec![]; m + 256];
        let mut tiers = vec![0; m];
        for (v, on) in self.options.iter().zip(choice) {
            if !on {
                continue;
            }
            if std::mem::replace(&mut tiers[v.source], v.plan.tier) != 0 {
                return Err("overlapping variants".into());
            }
            for &(t, port) in &v.plan.uses {
                if t <= v.source {
                    return Err("read before write".into());
                }
                groups[t].push((port, v.source))
            }
        }
        let mut p = Program {
            ops: vec![],
            tiers: vec![],
            outputs: vec![],
        };
        let mut ids = vec![END; m];
        for (i, &s) in self.symbols.iter().enumerate() {
            let uses = &mut groups[i];
            if tiers[i] == 0 {
                if i < N || !uses.is_empty() {
                    return Err("read of inactive event".into());
                }
                continue;
            }
            ids[i] = p.tiers.len();
            p.tiers.push(tiers[i]);
            uses.sort_unstable();
            let op = match (s, &uses[..]) {
                (Symbol::Input(_), []) => continue,
                (Symbol::Mul(_), [(0, a), (1, b)]) => Op {
                    code: Code::Mul,
                    a: ids[*a],
                    b: ids[*b],
                },
                (Symbol::Add(_), [(0, a), (0, b)]) => Op {
                    code: Code::Add,
                    a: ids[*a],
                    b: ids[*b],
                },
                (Symbol::Copy(_), [(0, a)]) => Op {
                    code: Code::Copy,
                    a: ids[*a],
                    b: ids[*a],
                },
                _ => return Err(format!("invalid demand at {i} {s:?} {uses:?}")),
            };
            p.ops.push(op);
        }
        for g in &groups[m..] {
            let [(0, v)] = &g[..] else {
                return Err("missing output".into());
            };
            p.outputs.push(ids[*v]);
        }
        let cost = self
            .options
            .iter()
            .zip(choice)
            .filter(|x| *x.1)
            .map(|(v, _)| v.plan.tier * v.plan.uses.len())
            .sum::<usize>();
        if p.verify()? != cost {
            return Err("reconstruction score mismatch".into());
        }
        p.addresses()?;
        Ok(p)
    }
}
struct Recipe {
    choices: String,
    changes: Value,
}
fn run(list: &[Program], cfg: &Settings) -> Result<(Program, Value, Recipe), String> {
    let t0 = Instant::now();
    let graph = Network::new(list, cfg)?;
    let t = t0.elapsed().as_secs_f64();
    let model = model::Model::new(&graph, cfg)?;
    let t1 = t0.elapsed().as_secs_f64();
    let (pick, mut report) = model.solve(cfg)?;
    let q = graph.rebuild(&pick)?;
    let select = graph
        .options
        .iter()
        .zip(&pick)
        .filter(|v| *v.1)
        .map(|v| v.0.mask)
        .collect::<Vec<_>>();
    report["centers"] = json!(graph.centers);
    report["inheritance"] = json!((0..list.len())
        .map(|i| select.iter().filter(|&&m| m & (1 << i) != 0).count())
        .collect::<Vec<_>>());
    report["novel"] = json!(select.iter().filter(|&&m| m == 0).count());
    report["unchanged"] = json!(select.iter().filter(|&&m| m == graph.full).count());
    report["donors"] = json!(graph.score);
    report["slots"] = json!(graph.symbols.len() - N);
    report["options"] = json!(graph.options.len());
    report["mobile"] = json!(graph.mobile.len());
    report["score"] = json!(q.score());
    report["alignment"] = json!(t);
    report["setup"] = json!(t1 - t);
    report["seconds"] = json!(t0.elapsed().as_secs_f64());
    let mut codes = vec![b'.'; graph.symbols.len()];
    let mut extra = vec![];
    for (v, on) in graph.options.iter().zip(&pick) {
        if !on {
            continue;
        }
        if v.mask == 0 {
            extra.push(json!([v.source, v.plan.tier, v.plan.uses]));
            codes[v.source] = b'*';
        } else {
            codes[v.source] = b'A' + v.mask.trailing_zeros() as u8;
        }
    }
    let recipe = Recipe {
        choices: String::from_utf8(codes).unwrap(),
        changes: Value::Array(extra),
    };
    Ok((q, report, recipe))
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut donors = vec![];
    let mut cfg = Settings::default();
    let mut out = None;
    let mut submit = false;
    let (mut rounds, mut band, mut pool, mut take) = (1usize, 2usize, 1400usize, 0usize);
    let mut chain = false;
    let mut shuffle = false;
    let mut lane = String::from("rust_fusion");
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
            "--submit" => submit = true,
            "--local" => cfg.local = true,
            "--links" => cfg.links = true,
            "--sums" => cfg.sums = true,
            "--draw" => cfg.draw = read!(),
            "--span" => cfg.span = read!(),
            "--horizon" => cfg.horizon = read!(),
            "--focus" => {
                cfg.centers = args
                    .next()
                    .ok_or("missing ranks")?
                    .split(',')
                    .map(|s| s.parse().map_err(|_| "invalid ranks"))
                    .collect::<Result<Vec<_>, _>>()?
            }
            "--chain" => chain = true,
            "--shape-sweep" => shuffle = true,
            "--rounds" => rounds = read!(),
            "--pool" => pool = read!(),
            "--band" => band = read!(),
            "--take" => take = read!(),
            "--lane" => lane = read!(),
            "--shape" => cfg.shape = read!(),
            "--radius" => cfg.radius = read!(),
            "--slack" => cfg.slack = read!(),
            "--prices" => {
                cfg.prices = Some(prices::Source::load(&args.next().ok_or("missing prices")?)?)
            }
            "--phase" => cfg.phase = read!(),
            "--remote" => cfg.remote = read!(),
            "--outer-slack" => cfg.outer_slack = read!(),
            "--graft" => cfg.graft = true,
            "--widen" => cfg.widen = true,
            "--bias" => cfg.bias = read!(),
            "--seed" => cfg.seed = read!(),
            "--seconds" => cfg.seconds = read!(),
            "--out" => out = Some(args.next().ok_or("missing output")?),
            other if other.starts_with('-') => return Err(format!("unknown option {k}")),
            _ => donors.push(k),
        }
    }
    if rounds == 0
        || (cfg.local && cfg.centers.is_empty() && cfg.draw == 0)
        || pool > 100000
        || band > 100000
        || take + donors.len().max(1) > 26
        || (rounds > 1 && out.is_some())
        || pool < take
        || take > 16
        || cfg.span > 4096
        || cfg.draw > 4096
        || cfg.horizon > 20000
        || cfg.centers.iter().any(|c| !(1..=4096).contains(c))
        || (chain && !submit)
        || cfg.shape >= 16
        || cfg.radius > 4
        || cfg.remote > 2
        || cfg.outer_slack > 64
        || cfg.phase > 3
        || (cfg.remote > 0 && (!cfg.local || cfg.prices.is_none()))
        || (chain && cfg.prices.is_some())
        || cfg.slack > 64
        || !(0.01..=1800.).contains(&cfg.seconds)
        || !(-1..=1).contains(&cfg.bias)
    {
        return Err("invalid fusion options".into());
    }
    let mut db = Archive::open()?;
    let donors = donors
        .iter()
        .map(|k| db.identify(k))
        .collect::<Result<Vec<_>, _>>()?;
    let mut pinned = donors;
    if pinned.is_empty() {
        pinned.push(db.best()?);
    }
    if cfg.prices.as_ref().is_some_and(|p| p.key != pinned[0]) {
        return Err("price hash differs from primary".into());
    }
    let first = cfg.seed;
    for round in 0..rounds {
        cfg.seed = first.wrapping_add(round as u64 * 9517);
        let mut rng = sutro_copy_search::Mt::python(cfg.seed ^ 1840571);
        if shuffle {
            cfg.shape = rng.below(16)
        }
        let mut donors = pinned.clone();
        if take > 0 {
            let mut candidates = db.leaders(pool)?;
            let best = candidates[0].1;
            candidates.retain(|(k, y)| *y <= best + band && !donors.contains(k));
            if candidates.len() < take {
                return Err("insufficient alternate donors".into());
            }
            for _ in 0..take {
                let d = rng.below(candidates.len());
                donors.push(candidates.swap_remove(d).0);
            }
        }
        let list = donors
            .iter()
            .map(|k| Program::parse(&db.fetch(k)?))
            .collect::<Result<Vec<_>, _>>()?;
        let (p, mut report, recipe) = run(&list, &cfg)?;
        let ir = p.emit()?;
        report["sha"] = json!(sha256(&ir));
        report["keys"] = json!(donors);
        report["config"] = json!({"alignment":cfg.shape,"radius":cfg.radius,"slack":cfg.slack,"seed":cfg.seed,"widen":cfg.widen,"graft":cfg.graft,"bias":cfg.bias,"seconds":cfg.seconds,"local":cfg.local,"links":cfg.links,"sums":cfg.sums,"horizon":cfg.horizon,"span":cfg.span,"priced":cfg.prices.is_some(),"phase":cfg.phase,"remote":cfg.remote,"outer_slack":cfg.outer_slack});
        if submit {
            let rec=db.submit_fusion(&ir,&lane,&format!("Combine individual storage lifetimes across {} layouts. Alignment {}, tier range {}, seed {}. Tested {} options.",donors.len(),cfg.shape,cfg.radius,cfg.seed,report["options"]),report["seconds"].as_f64().unwrap(),
            sutro16::Fusion{donors:&donors,alignment:cfg.shape,choices:&recipe.choices,changes:&recipe.changes})?;
            if rec.score != p.score() || rec.sha != sha256(&ir) {
                return Err("unexpected fusion receipt".into());
            }
            if chain && !pinned[1..].contains(&rec.sha) {
                pinned[0] = rec.sha.clone()
            }
            report["seq"] = json!(rec.seq);
            report["receipt"] = json!(rec.status);
        } else if db.official(&ir)?["score"] != p.score() {
            return Err("official score differs".into());
        }
        if let Some(path) = &out {
            std::fs::write(path, ir).map_err(|e| e.to_string())?
        }
        println!("{report}");
    }
    Ok(())
}
