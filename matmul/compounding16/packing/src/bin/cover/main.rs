//! Jointly price all selected shifts of a product with its next
//! addition. Keep one bit per shift. The input and output calculations
//! read the very same bit, so the link equalities hold integrally.
//! For any fixed occupancy rents this gives a lower bound for each
//! retained bit vector, independently of how those rents were obtained.
mod eliminate;
use eliminate::{Factor, INF};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;
use sutro16::{Archive, Program};
use sutro_pack::{
    clock::{
        self,
        exact::{strip, transfer_scope, Prices},
        Dot,
    },
    expanded::Timeline,
    forest::{groups_skipping, Group, Stats},
    relay::Rents,
};

struct Context {
    sites: Vec<(usize, usize)>,
    limit: usize,
    slots: Vec<(usize, usize)>,
    owners: Vec<usize>,
    timeline: Timeline,
    inputs: Vec<Group>,
    outputs: Vec<Dot>,
    /// Original expanded product times to a decision bit and a move time.
    alternatives: BTreeMap<usize, (usize, usize)>,
}
impl Context {
    fn new(
        input: &Program,
        slots: Vec<(usize, usize)>,
        sites: Vec<(usize, usize)>,
        limit: usize,
    ) -> Result<Self, String> {
        clock::validate_slots(input, &slots, true, true)?;
        let (dummy, times) = sutro_pack::expanded::interleave(input.ops.len(), &sites, &slots, 2)?;
        let timeline = Timeline::new(input, &dummy)?;
        let Timeline {
            program: p,
            lift,
            lives,
            ..
        } = &timeline;
        let mut skip = vec![false; p.ops.len()];
        for i in (0..skip.len()).step_by(2) {
            skip[i] = true
        }
        let mut extra = vec![vec![]; p.ops.len() + 2];
        for (&(_, owner), t) in slots.iter().zip(times) {
            skip[t - 1] = true;
            extra[lift[owner]].push(t);
        }
        let mut alternatives = BTreeMap::new();
        let mut owners = vec![];
        for (i, pair) in slots.chunks_exact(2).enumerate() {
            let a = pair[0].1;
            if extra[lift[a]].len() != 1 {
                return Err("expected one move per product".into());
            }
            owners.push(a);
            alternatives.insert(lift[a], (i, extra[lift[a]][0]));
        }
        let outputs = clock::reductions_spaced(p, lives, &extra, true, 2)?;
        let inputs = groups_skipping(p, &skip)?;
        Ok(Self {
            sites,
            limit,
            slots,
            owners,
            timeline,
            inputs,
            outputs,
            alternatives,
        })
    }
    fn evaluate(&self, data: &Value, keep: &[usize]) -> Result<Value, String> {
        let start = Instant::now();
        let k = data["modeled_tiers"].as_u64().ok_or("missing tier count")? as usize;
        let spec = &data["relay_paths"];
        if !(1..=62).contains(&k)
            || spec["scope"] != "sums"
            || spec["owners"] != json!([])
            || spec.get("input_paths").is_some()
            || spec.get("fork_inputs").is_some()
            || if self.sites.is_empty() {
                spec.get("sites").is_some()
            } else {
                spec["sites"] != json!(self.sites)
            }
            || spec["motion"]
                .get("moves_per_input")
                .map_or(Some(1), |x| x.as_u64())
                != Some(self.limit as u64)
            || spec["motion"]
                .as_object()
                .ok_or("missing motion scope")?
                .keys()
                .any(|k| {
                    !matches!(
                        k.as_str(),
                        "slots" | "products" | "carry" | "traffic" | "moves_per_input"
                    )
                })
            || spec["motion"]["products"] != true
            || spec["motion"]["carry"] != true
            || spec["motion"]["slots"] != json!(self.slots)
            || data["input_trees"] != json!({"first":0,"count":512})
        {
            return Err("unsupported motion domain".into());
        }
        let n = self.timeline.program.ops.len() + 1;
        let Prices {
            unit,
            prefix,
            deduction,
            ..
        } = Prices::from_relay(data, &self.timeline)?;
        let mut factors = vec![];
        let mut constant = -deduction;
        let mut stats = Stats::default();
        let mut ports = vec![0; self.owners.len()];
        let mut excluded = BTreeSet::new();
        for g in &self.inputs {
            // The unpriced tier can serve all 16 products, regardless
            // of intermediate copies. A fixed trace supplies a cheaper cap.
            let cap = 16 * (k + 1) as i64 * unit;
            let bound = g
                .members
                .iter()
                .map(|&v| {
                    let (a, b, w) = self.timeline.lives[v];
                    prefix
                        .iter()
                        .enumerate()
                        .skip(1)
                        .map(|(z, r)| (z * w) as i64 * unit + r[b] - r[a])
                        .min()
                        .unwrap()
                })
                .sum::<i64>()
                .min(cap);
            let base = g
                .price(&prefix, unit, bound + 1, &mut stats)
                .ok_or("no input plan")?
                .fee;
            constant += base;
            let active = g
                .events
                .iter()
                .enumerate()
                .filter_map(|(j, e)| self.alternatives.get(&e.time).map(|&(bit, t)| (bit, t, j)))
                .collect::<Vec<_>>();
            if active.is_empty() {
                continue;
            }
            // A whole input tree is one small factor. Price every allowed
            // subset of its participating product requests at once. All
            // other patterns are infeasible for this domain.
            if active.len() > 16 {
                return Err("duplicate moved input".into());
            }
            let ids = active.iter().map(|&(bit, _, _)| bit).collect::<Vec<_>>();
            for &bit in &ids {
                ports[bit] += 1;
            }
            if self.limit == 1 {
                for (i, &bit) in ids.iter().enumerate() {
                    for &other in &ids[..i] {
                        excluded.insert((bit.min(other), bit.max(other)));
                    }
                }
            }
            let mut table = vec![INF; 1 << ids.len()];
            table[0] = 0;
            for (mask, entry) in table.iter_mut().enumerate().skip(1) {
                if mask.count_ones() as usize > self.limit {
                    continue;
                }
                let mut next = g.clone();
                for (i, &(_, t, j)) in active.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        next.events[j].time = t;
                    }
                }
                next.events.sort_unstable_by_key(|u| u.time);
                while next.events.last().unwrap().copy {
                    next.events.pop();
                }
                let mut value = None;
                for extra in [0, 4, 20, 4096] {
                    let stop = (base + extra * unit).min(cap);
                    if let Some(plan) = next.price(&prefix, unit, stop + 1, &mut stats) {
                        value = Some(plan.fee);
                        break;
                    }
                    if stop == cap {
                        break;
                    }
                }
                *entry = value.ok_or("no shifted input plan")? - base;
            }
            factors.push(Factor::new(ids, table));
        }
        if ports.iter().any(|&v| v != 2) {
            return Err("missing input port".into());
        }
        let input_seconds = start.elapsed().as_secs_f64();
        let rents = Rents::new(&prefix, unit);
        let credits = vec![0; n + 1];
        let mut cache = BTreeMap::new();
        let mut blocks = 0;
        for dot in &self.outputs {
            let mut ids = vec![];
            let mut events = vec![];
            for (j, e) in dot.events.iter().enumerate() {
                if e.product && e.choices.len() == 2 {
                    ids.push(self.alternatives[&e.time].0);
                    events.push(j);
                }
            }
            if ids.len() > 8 {
                return Err("too many choices at one output".into());
            }
            let mut costs = vec![];
            for mask in 0..1usize << ids.len() {
                let mut ev = dot.events.clone();
                for (idx, &t) in events.iter().enumerate() {
                    for e in &mut ev[t..t + 2] {
                        e.time = e.choices[(mask >> idx) & 1];
                        e.choices = vec![e.time];
                        e.paired = false;
                    }
                }
                let path = Dot::spaced(ev, n, 2)?;
                let fees = path
                    .intervals
                    .iter()
                    .map(|u| {
                        *cache.entry((u.from, u.until)).or_insert_with(|| {
                            let p = rents.private(u.from, &[u.until]);
                            (p.fee, p.legs[0].tier)
                        })
                    })
                    .collect::<Vec<_>>();
                costs.push(path.choose(&fees, &credits).price);
                blocks += 1;
            }
            if ids.is_empty() {
                constant += costs[0]
            } else {
                factors.push(Factor::new(ids, costs))
            }
        }
        let base = constant + factors.iter().map(|c| c.costs[0]).sum::<i64>();
        let bits = keep
            .iter()
            .map(|x| {
                self.owners
                    .iter()
                    .position(|v| v == x)
                    .ok_or("unknown retained operation")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let dot_seconds = start.elapsed().as_secs_f64() - input_seconds;
        let (values, width) = eliminate::solve(factors, self.owners.len(), &bits)?;
        let values = values
            .into_iter()
            .map(|c| if c == INF { None } else { Some(c + constant) })
            .collect::<Vec<_>>();
        Ok(
            json!({"unit":unit,"base":base,"width":width,"exclusions":excluded.len(),"choices":self.owners.len(),"sites":self.sites.len(),"moves_per_input":self.limit,
            "keep":keep,"cost":values,"blocks":blocks,"input_s":input_seconds,"dot_s":dot_seconds,
            "seconds":start.elapsed().as_secs_f64(),"states":stats.expanded}),
        )
    }
}
fn load(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let list = args
        .next()
        .ok_or("expected comma-separated original indices or -")?;
    let keep = if list == "-" {
        vec![]
    } else {
        list.split(',')
            .map(|x| x.parse::<usize>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?
    };
    let files = args.collect::<Vec<_>>();
    let data = load(Path::new(files.first().ok_or("missing motion prices")?))?;
    let key = data["ir_sha256"].as_str().ok_or("missing hash")?;
    let mut db = Archive::read_only()?;
    let parent = Program::parse(&db.fetch(key)?)?;
    let score = parent.verify()?;
    let p = strip(&parent)?.0;
    let slots = serde_json::from_value(data["relay_paths"]["motion"]["slots"].clone())
        .map_err(|e| e.to_string())?;
    let sites = data["relay_paths"]
        .get("sites")
        .map(|v| serde_json::from_value(v.clone()))
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or_default();
    let limit = data["relay_paths"]["motion"]
        .get("moves_per_input")
        .map_or(Some(1), |v| v.as_u64())
        .ok_or("bad request limit")? as usize;
    if !(1..=16).contains(&limit) {
        return Err("invalid shifting scope".into());
    }
    let ctx = Context::new(&p, slots, sites, limit)?;
    for file in files {
        let path = Path::new(&file);
        let data = load(path)?;
        transfer_scope(&data, p.ops.len(), p.ops.len() != parent.ops.len())?;
        if data["ir_sha256"] != key || data["input_trees"] != json!({"first":0,"count":512}) {
            return Err("unexpected parent".into());
        }
        let mut report = ctx.evaluate(&data, &keep)?;
        if report["base"].as_i64().unwrap() > score as i64 * report["unit"].as_i64().unwrap() {
            return Err("bound above known score".into());
        }
        report["name"] = json!(path
            .parent()
            .and_then(Path::file_name)
            .and_then(|v| v.to_str()));
        report["sha"] = json!(key);
        report["score"] = json!(score);
        println!("{report}");
    }
    Ok(())
}
