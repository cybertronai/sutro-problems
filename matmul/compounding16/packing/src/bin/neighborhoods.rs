//! Run a finite set of nearby exchange trials. A trial prices the listed
//! swaps or rotations together, letting disjoint sets of outputs move simultaneously.
//! Logs distinguish checked assignments, fractional estimates and limits.
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn why(e: impl ToString) -> String {
    e.to_string()
}
fn read(path: &str) -> Result<Value, String> {
    serde_json::from_slice(&fs::read(path).map_err(why)?).map_err(why)
}
#[derive(Default)]
struct Region {
    index: usize,
    choices: BTreeSet<Vec<usize>>,
    outputs: BTreeMap<Vec<usize>, BTreeSet<usize>>,
    cheapest: i64,
    sum: i64,
}
impl Region {
    /// Split by the lexicographically first exchange taken. Every integral
    /// combination uses disjoint reductions, so later choices touching any
    /// of its outputs cannot coexist. The all-unchanged order is the parent.
    fn keep(&self, index: usize) -> Result<BTreeSet<Vec<usize>>, String> {
        let first = self
            .choices
            .iter()
            .nth(index.checked_sub(1).ok_or("zero choice")?)
            .ok_or("absent choice")?;
        let owners = self.outputs.get(first).ok_or("no affected outputs")?;
        Ok(self
            .choices
            .range(first.clone()..)
            .filter(|x| *x == first || self.outputs[*x].is_disjoint(owners))
            .cloned()
            .collect())
    }
}
type Proposal = (i64, Vec<usize>, [i64; 2], Vec<usize>, Vec<usize>);

fn valid_order(positions: &[usize], n: usize) -> bool {
    positions.len() == n
        && positions[0] > 0
        && positions[1..].iter().all(|&x| x > positions[0])
        && (n == 2 || positions[1] != positions[2])
}

fn divide(input: &Value, width: usize) -> Result<Vec<Region>, String> {
    let rows: Vec<Proposal> = serde_json::from_value(input["negative"].clone()).map_err(why)?;
    let n = if input["cycles"].is_array() { 3 } else { 2 };
    let mut groups = BTreeMap::<usize, Region>::new();
    for (delta, pair, changes, labels, ranks) in rows {
        if delta >= 0
            || changes[0].checked_add(changes[1]) != Some(delta)
            || !valid_order(&pair, n)
            || !valid_order(&ranks, n)
            || ranks.iter().any(|&r| r > 7936)
            || (n == 3 && (pair[1] < pair[2]) != (ranks[1] < ranks[2]))
            || labels.len() != n
            || labels.iter().any(|&x| x >= 17 * 256)
            || labels.iter().collect::<BTreeSet<_>>().len() != n
            || (n == 2 && labels[0] / 17 == labels[1] / 17)
        {
            return Err("invalid schedule".into());
        }
        let index = (ranks[0] - 1) / width;
        let area = groups.entry(index).or_default();
        area.index = index;
        area.outputs
            .insert(pair.clone(), labels.into_iter().map(|x| x / 17).collect());
        if !area.choices.insert(pair) {
            return Err("duplicate swap".into());
        }
        area.cheapest = area.cheapest.min(delta);
        area.sum = area.sum.checked_add(delta).ok_or("sum overflow")?;
    }
    let mut list = groups.into_values().collect::<Vec<_>>();
    list.sort_unstable_by_key(|r| (r.cheapest, r.sum, r.index));
    Ok(list)
}

/// For insertion moves, keep a multiplication and its optional
/// immediately following addition in one group. Offsets in this mode
/// are stripped instruction positions, including input copies.
fn insertions(input: &Value, width: usize, carry: bool) -> Result<Vec<Region>, String> {
    let slots: Vec<[usize; 2]> = serde_json::from_value(input["slots"].clone()).map_err(why)?;
    let stride = if carry { 2 } else { 1 };
    if slots.is_empty() || slots.len() % stride != 0 {
        return Err("missing motion slots".into());
    }
    let mut groups = BTreeMap::<usize, Region>::new();
    for pair in slots.chunks_exact(stride) {
        let [after, first] = pair[0];
        if first == 0 || (carry && pair[1] != [after, first + 1]) {
            return Err("broken motion pairing".into());
        }
        let index = (first - 1) / width;
        let area = groups.entry(index).or_default();
        area.index = index;
        for &s in pair {
            if !area.choices.insert(s.to_vec()) {
                return Err("duplicate slot".into());
            }
        }
    }
    Ok(groups.into_values().collect())
}

struct Context {
    key: String,
    prices: PathBuf,
    solver: PathBuf,
    submit: bool,
    screen: bool,
    seeded: bool,
    motion: Option<bool>,
    deltas: String,
    multiple: bool,
    separate: bool,
    radius: usize,
    simplex: usize,
    out: PathBuf,
    width: usize,
}

impl Context {
    fn run(&self, index: usize, group: &Region, branch: &[i64]) -> Result<Value, String> {
        let start = Instant::now();
        let signed = branch
            .iter()
            .map(|k| k.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut name = format!("{index:04}");
        if !branch.is_empty() {
            name.push('_');
            name.push_str(&signed);
        }
        let dir = self.out.join(name);
        fs::create_dir(&dir).map_err(why)?;
        let choices = dir.join("choices.json");
        let keep;
        let active = if self.separate {
            let &[id] = branch else {
                return Err("select one exchange".into());
            };
            keep = group.keep(usize::try_from(id).map_err(why)?)?;
            &keep
        } else {
            &group.choices
        };
        let mut specification = if let Some(carry) = self.motion {
            json!({"sha":self.key,"carry":carry,"slots":group.choices})
        } else if group.choices.first().is_some_and(|s| s.len() == 3) {
            json!({"sha":self.key,"cycles":active})
        } else {
            json!({"sha":self.key,"exchanges":active})
        };
        if self.separate {
            specification["neighborhood"] =
                json!(group.choices.iter().flatten().collect::<BTreeSet<_>>());
        }
        fs::write(&choices, specification.to_string()).map_err(why)?;
        let mut cmd = Command::new(&self.solver);
        cmd.arg(&self.key).args([
            "--trees",
            "--all-cuts",
            "--tight",
            "--pool",
            "--relays",
            "sums",
            "--many-inputs",
            "all",
        ]);
        if let Some(carry) = self.motion {
            if carry {
                cmd.arg("--carry");
            }
            cmd.args([
                "--blocks",
                "--product-motion",
                "4096",
                "--deltas",
                &self.deltas,
                "--moves-per-input",
                if self.multiple { "2" } else { "1" },
                "--motion-file",
            ]);
        } else {
            if self.seeded {
                cmd.arg("--seed-swaps");
            }
            cmd.arg("--twists");
        }
        cmd.arg(choices)
            .arg("--center")
            .arg(&self.prices)
            .arg("--out")
            .arg(&dir)
            .args([
                "--jobs",
                "1",
                "--mip",
                "5",
                "--dive",
                "30",
                "--rounds",
                if self.screen { "800" } else { "360" },
                "--seconds",
                "300",
            ])
            .arg("--nearby")
            .arg(self.radius.to_string())
            .arg("--simplex")
            .arg(self.simplex.to_string());
        if self.screen {
            cmd.args(["--screen", "--defer", "--stabilize", "0.00005"]);
        }
        if !branch.is_empty() {
            cmd.args([
                if self.motion.is_some() {
                    "--branch"
                } else {
                    "--pair-case"
                },
                if self.separate { "1" } else { &signed },
                "--charge",
                "4",
            ]);
        }
        if self.submit {
            cmd.arg("--submit");
        }
        let result = cmd.output().map_err(why)?;
        fs::write(dir.join("log"), &result.stderr).map_err(why)?;
        let mut row = json!({"sha":self.key,"trial":index,"offset":group.index*self.width,
            "width":self.width,"radius":self.radius,"simplex":self.simplex,"submit":self.submit,"screen":self.screen,
            "exchanges":group.choices.len(),"seconds":start.elapsed().as_secs_f64()});
        if specification["cycles"].is_array() {
            row["rotation"] = json!(true);
        }
        if !branch.is_empty() {
            if self.separate {
                row["active"] = json!(active.len());
                row["first"] = json!(branch[0]);
                row["required"] = json!(active.first());
            } else {
                row["branch"] = json!(branch);
            }
            row["charge"] = json!(4);
        }
        if let Some(carry) = self.motion {
            row["carry"] = json!(carry);
            row["multiple"] = json!(self.multiple);
            row.as_object_mut().unwrap().remove("exchanges");
            row["moves"] = json!(group.choices.len() / if carry { 2 } else { 1 });
        } else if self.seeded {
            row["seeded"] = json!(true);
        }
        if !result.status.success() {
            let log = String::from_utf8_lossy(&result.stderr);
            let error = log.lines().last().unwrap_or("run failed");
            row["failed"] = json!(error);
            row["capped"] = json!(
                error.contains("time limit")
                    || error.contains("exceeded")
                    || error.contains("TimeLimit")
            );
        } else {
            let report: Value = serde_json::from_slice(&result.stdout).map_err(why)?;
            if report["sha"] != self.key || report["nearby"] != self.radius {
                return Err("mismatched result".into());
            }
            fs::write(dir.join("report.json"), &result.stdout).map_err(why)?;
            row["estimate"] = report["estimated_saving"].clone();
            row["screen_estimate"] = report["screen_estimate"].clone();
            row["fork_passes"] = report["fork_passes"].clone();
            row["fractional"] = report["fractional"].clone();
            row["assignment"] = report["assignment"].clone();
            for key in ["exchange_weights", "relaxed_timing"] {
                if report[key].as_array().is_some_and(|v| !v.is_empty()) {
                    row[key] = report[key].clone();
                }
            }
            row["rounds"] = json!(report["rounds"].as_array().ok_or("no rounds")?.len());
            row["inputs"] = json!(report["fork_inputs"]
                .as_array()
                .ok_or("no input set")?
                .len());
        }
        Ok(row)
    }
}

/// Check the first selected cycle in every split against the full group.
/// Rerunning the LP can change tie decisions. The replay here checks the
/// partition, branch order and outcomes. It is not a storage certificate.
fn audit_rotations(data: &Value, lines: &str, width: usize, skip: usize) -> Result<Value, String> {
    if skip >= data["width"].as_u64().ok_or("rotation span")? as usize {
        return Err("empty span".into());
    }
    let mut scoped = data.clone();
    let mut pairs = Vec::new();
    let mut filtered = Vec::new();
    let rows = data["negative"].as_array().ok_or("missing list")?;
    let cycles = data["cycles"].as_array().ok_or("missing rotations")?;
    if rows.len() != cycles.len() {
        return Err("missing cycle".into());
    }
    for (row, rotation) in rows.iter().zip(cycles) {
        let ranks: [usize; 3] = serde_json::from_value(row[4].clone()).map_err(why)?;
        if row[1] != *rotation || ranks[1].min(ranks[2]) <= ranks[0] {
            return Err("cycle mismatch".into());
        }
        if ranks[1].max(ranks[2]) - ranks[0] > skip {
            pairs.push(rotation.clone());
            filtered.push(row.clone());
        }
    }
    scoped["negative"] = Value::Array(filtered);
    scoped["cycles"] = json!(pairs);
    let regions = divide(&scoped, width)?;
    let mut base = BTreeSet::new();
    let mut need = BTreeSet::new();
    let mut done = BTreeSet::new();
    let (mut capped, mut unknown, mut fractional, mut rounds, mut passes) = (0, 0, 0, 0u64, 0u64);
    for line in lines.lines() {
        let row: Value = serde_json::from_str(line).map_err(why)?;
        let i = row["trial"].as_u64().ok_or("trial")? as usize;
        let g = regions.get(i).ok_or("missing rotation group")?;
        if row["rotation"] != true
            || row["width"] != width
            || row["offset"] != g.index * width
            || row["sha"] != data["sha"]
            || row["exchanges"] != g.choices.len()
            || row["radius"] != 2
            || row["screen"] != true
            || row["simplex"] != 1
            || row["seeded"] != true
            || row["submit"] != true
            || !row["assignment"].is_null()
            || row["seconds"].as_f64().is_none_or(|x| x <= 0.)
        {
            return Err(format!("invalid rotation group {i}"));
        }
        let split = row.get("first").is_some();
        if split {
            let k = row["first"].as_u64().ok_or("invalid case")? as usize;
            let active = g.keep(k)?;
            if row["charge"] != 4
                || row["active"] != active.len()
                || row["required"] != json!(active.first())
                || !done.insert((i, k))
            {
                return Err("wrong, missing or repeated rotation case".into());
            }
        } else if !base.insert(i)
            || ["required", "active", "charge", "branch"]
                .iter()
                .any(|k| row.get(k).is_some())
        {
            return Err("duplicate or misclassified primary run".into());
        }
        if let Some(msg) = row.get("failed") {
            if msg == "Error: \"price generation exceeded 800 rounds\"" && row["capped"] == true {
                capped += 1;
            } else if msg == "Error: \"rounding status Unknown\"" && row["capped"] == false {
                unknown += 1;
            } else {
                return Err(format!("unclassified failure {i}"));
            }
        } else {
            let n = row["rounds"].as_u64().ok_or("rounds")?;
            let k = row["fork_passes"].as_u64().ok_or("passes")?;
            if n == 0 || k == 0 || k > n {
                return Err(format!("invalid pricing counters {i}"));
            }
            rounds = rounds.checked_add(n).ok_or("round count overflow")?;
            passes = passes.checked_add(k).ok_or("pass count overflow")?;
            if let Some(s) = row["screen_estimate"].as_f64() {
                if s >= 0.95 || !row["estimate"].is_null() {
                    return Err("invalid exit".into());
                }
                continue;
            }
            if row["estimate"].as_f64().is_none_or(|v| v < 0.99999)
                || row["fractional"].as_u64().unwrap_or(0) == 0
            {
                return Err("missing fractional estimate".into());
            }
            let weights: Vec<(Vec<usize>, f64)> =
                serde_json::from_value(row["exchange_weights"].clone()).map_err(why)?;
            if weights.is_empty()
                || weights
                    .iter()
                    .any(|(x, w)| !g.choices.contains(x) || *w <= 0. || *w > 1.00001)
            {
                return Err("unexpected rotation weight".into());
            }
            fractional += 1;
        }
        if split {
            return Err("unresolved case".into());
        }
        need.extend((1..=g.choices.len()).map(|k| (i, k)));
    }
    if need != done || base.len() != regions.len() {
        return Err("missing rotation receipts".into());
    }
    Ok(
        json!({"groups":base.len(),"rotations":pairs.len(),"fractional":fractional,
        "round_limits":capped,"rounding_unknown":unknown,"cases":done.len(),"rounds":rounds,"fork_passes":passes}),
    )
}

/// Verify the saved search receipts against a fresh partition. A check
/// audits the coverage and classification, without rerunning the LPs.
fn check(data: &Value, path: &str, width: usize, skip: usize) -> Result<Value, String> {
    if width == 0 || width > 512 {
        return Err("invalid width".into());
    }
    if data["cycles"].is_array() {
        return audit_rotations(data, &fs::read_to_string(path).map_err(why)?, width, skip);
    }
    if skip != 0 {
        return Err("span filter requires rotations".into());
    }
    let regions = divide(data, width)?;
    let mut groups = BTreeSet::new();
    let (mut pairs, mut splits, mut retries, mut rounds, mut passes) = (0, 0, 0, 0, 0);
    for line in fs::read_to_string(path).map_err(why)?.lines() {
        let row: Value = serde_json::from_str(line).map_err(why)?;
        let i = usize::try_from(row["trial"].as_u64().ok_or("trial")?).map_err(why)?;
        let region = regions.get(i).ok_or("group number")?;
        if !groups.insert(i)
            || (row["rotation"] == true) != data["cycles"].is_array()
            || row["width"] != width
            || row["offset"] != region.index * width
            || row["sha"] != data["sha"]
            || row["exchanges"] != region.choices.len()
            || row["radius"] != 2
            || row["screen"] != true
            || !row["assignment"].is_null()
            || row.get("failed").is_some()
        {
            return Err(format!("invalid group {i}"));
        }
        let count = row["rounds"].as_u64().ok_or("rounds")?;
        let n = row["fork_passes"].as_u64().ok_or("pricing calls")?;
        if count == 0 || n == 0 || n > count || row["seconds"].as_f64().is_none_or(|x| x <= 0.) {
            return Err("invalid counters".into());
        }
        rounds += count;
        passes += n;
        if let Some(first) = row.get("original") {
            if first["limit"] != 800
                || row["seeded"] != true
                || first["reason"]
                    .as_str()
                    .is_none_or(|s| !s.contains("800 rounds"))
            {
                return Err("unidentified retry".into());
            }
            retries += 1;
        }
        if let Some(estimate) = row["screen_estimate"].as_f64() {
            if estimate >= 0.95 || !row["estimate"].is_null() || row.get("branches").is_some() {
                return Err("invalid early exit".into());
            }
        } else {
            let [(pair, weight)]: [(Vec<usize>, f64); 1] =
                serde_json::from_value(row["exchange_weights"].clone()).map_err(why)?;
            let [yes, no]: [Value; 2] =
                serde_json::from_value(row["branches"].clone()).map_err(why)?;
            let index = region
                .choices
                .iter()
                .position(|p| p == &pair)
                .ok_or("unknown exchange")? as i64
                + 1;
            if yes["case"] != index
                || no["case"] != -index
                || (weight - 0.5).abs() > 1e-6
                || (row["estimate"].as_f64().ok_or("estimate")? - 1.).abs() > 1e-6
                || row["fractional"].as_u64().unwrap_or(0) == 0
                || [&yes, &no].iter().any(|arm| {
                    arm["charge"] != 2
                        || arm["rounds"].as_u64().unwrap_or(0) == 0
                        || arm["screen_estimate"].as_f64().is_none_or(|n| n >= 0.95)
                })
            {
                return Err("invalid split".into());
            }
            splits += 1;
        }
        pairs += region.choices.len();
    }
    if groups.len() != regions.len() {
        return Err("missing groups".into());
    }
    Ok(
        json!({"groups":groups.len(),"pairs":pairs,"retries":retries,"splits":splits,"rounds":rounds,"fork_passes":passes}),
    )
}

/// Split fractional product dates into the signed alternatives. Multiple
/// decisions can refer to the same input but must each control a unique
/// target gap. Only split at most three dates in one pass. Every complete
/// assignment still appears in one of these branches.
fn branches(row: &Value, group: &Region, motion: Option<bool>) -> Result<Vec<Vec<i64>>, String> {
    let mut ids = BTreeSet::<i64>::new();
    if row[if motion.is_some() {
        "relaxed_timing"
    } else {
        "exchange_weights"
    }]
    .is_null()
    {
        return Ok(vec![vec![]]);
    }
    if let Some(carry) = motion {
        let subset: Vec<(usize, usize, f64)> =
            serde_json::from_value(row["relaxed_timing"].clone()).map_err(why)?;
        for (after, source, mass) in subset {
            if mass < 1e-6 || mass > 1. - 1e-6 {
                continue;
            }
            if !group.choices.contains(&[after, source][..]) {
                return Err("unmatched motion".into());
            }
            if !group
                .choices
                .iter()
                .step_by(1 + usize::from(carry))
                .any(|item| item.as_slice() == [after, source])
            {
                continue;
            }
            if group.choices.iter().filter(|s| s[1] == source).count() == 1 {
                ids.insert(source as i64);
            }
            if ids.len() == 3 {
                break;
            }
        }
    } else {
        let subset: Vec<(Vec<usize>, f64)> =
            serde_json::from_value(row["exchange_weights"].clone()).map_err(why)?;
        for (pair, mass) in subset {
            if mass < 1e-6 || mass > 1. - 1e-6 {
                continue;
            }
            let n = group
                .choices
                .iter()
                .position(|q| q == &pair)
                .ok_or("unmatched swap")?;
            ids.insert(n as i64 + 1);
            break;
        }
    }
    if ids.is_empty() {
        return Ok(vec![vec![]]);
    }
    Ok((0..1 << ids.len())
        .map(|mask| {
            ids.iter()
                .enumerate()
                .map(|(i, &n)| if mask & (1 << i) == 0 { -n } else { n })
                .collect()
        })
        .collect())
}

fn refine(
    path: &str,
    regions: &[Region],
    ctx: &Context,
    range: std::ops::Range<usize>,
) -> Result<Vec<(usize, Vec<i64>)>, String> {
    let mut tasks = vec![];
    let mut seen = BTreeSet::new();
    for line in fs::read_to_string(path).map_err(why)?.lines() {
        let row: Value = serde_json::from_str(line).map_err(why)?;
        let index = row["trial"].as_u64().ok_or("no index")? as usize;
        if !range.contains(&index) {
            continue;
        }
        let group = &regions[index];
        if row["sha"] != ctx.key
            || row["width"] != ctx.width
            || row["offset"] != group.index * ctx.width
            || !seen.insert(index)
            || row["carry"].as_bool() != ctx.motion
            || (row["rotation"] == true) != group.choices.first().is_some_and(|s| s.len() == 3)
        {
            return Err("unmatched original run".into());
        }
        if ctx.separate {
            if row["exchanges"] != group.choices.len() {
                return Err("mismatched exchanges".into());
            }
            if row.get("failed").is_some()
                || (row["estimate"].as_f64().is_some_and(|x| x >= 0.99999)
                    && row["assignment"].is_null())
            {
                for id in 1..=group.choices.len() {
                    tasks.push((index, vec![id as i64]));
                }
            }
        } else if row.get("failed").is_some() {
            tasks.push((index, vec![]));
        } else if row["estimate"].as_f64().is_some_and(|x| x >= 0.99999)
            && row["assignment"].is_null()
        {
            for case in branches(&row, group, ctx.motion)? {
                tasks.push((index, case));
            }
        }
    }
    Ok(tasks)
}
fn main() -> Result<(), String> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let separate = args.len() >= 11 && args[args.len() - 2] == "--separate";
    let previous = if separate || (args.len() >= 11 && args[args.len() - 2] == "--refine") {
        let path = args.pop();
        args.pop();
        path
    } else {
        None
    };
    if (4..=5).contains(&args.len()) && args[0] == "check" {
        println!(
            "{}",
            check(
                &read(&args[1])?,
                &args[2],
                args[3].parse().map_err(why)?,
                args.get(4)
                    .map_or(Ok(0), |s| s.parse::<usize>())
                    .map_err(why)?
            )?
        );
        return Ok(());
    }
    if args.len() == 3 && args[0] == "plan" {
        let data = read(&args[1])?;
        let width: usize = args[2].parse().map_err(why)?;
        if !(1..=512).contains(&width) {
            return Err("width must be in 1..512".into());
        }
        let groups = divide(&data, width)?
            .into_iter()
            .map(|g| (g.index * width, g.choices.len(), g.cheapest))
            .collect::<Vec<_>>();
        println!(
            "{}",
            json!({"sha":data["sha"],"unit":data["unit"],"distance":data["width"],"width":width,"groups":groups})
        );
        return Ok(());
    }
    if !(9..=12).contains(&args.len())
        || args[9..].iter().any(|a| {
            !matches!(
                a.as_str(),
                "--submit" | "--screen" | "--seed-swaps" | "--double"
            )
        })
        || args[9..].iter().collect::<BTreeSet<_>>().len() != args.len() - 9
    {
        return Err(
            "neighborhoods SCAN PRICES DIR FIRST COUNT JOBS WIDTH PADDING SIMPLEX [--screen] [--seed-swaps|--double] [--submit] [--refine LOG | --separate LOG]"
                .into(),
        );
    }
    let n = |i: usize| args[i].parse::<usize>().map_err(why);
    let (first, count, jobs, width, radius, simplex) = (n(3)?, n(4)?, n(5)?, n(6)?, n(7)?, n(8)?);
    if !(1..=12).contains(&jobs)
        || !(1..=512).contains(&width)
        || simplex > 4
        || radius > 2048
        || count == 0
    {
        return Err("bad trial configuration".into());
    }
    let data = read(&args[0])?;
    let prices = read(&args[1])?;
    if data["sha"] != prices["ir_sha256"] {
        return Err("wrong parent".into());
    }
    let motion = data["carry"].as_bool();
    if separate && motion.is_some() {
        return Err("separate requires exchanges".into());
    }
    let seeded = args[9..].iter().any(|a| a == "--seed-swaps");
    let multiple = args[9..].iter().any(|a| a == "--double");
    if (multiple && motion.is_none()) || (seeded && motion.is_some()) {
        return Err("double for motion slots only, seed-swaps for exchanges only".into());
    }
    let mut deltas = String::new();
    let regions = if let Some(carry) = motion {
        let span: Vec<i32> = serde_json::from_value(data["deltas"].clone()).map_err(why)?;
        deltas = span
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(",");
        insertions(&data, width, carry)?
    } else {
        divide(&data, width)?
    };
    let stop = first.saturating_add(count).min(regions.len());
    if first >= stop {
        return Err("empty region".into());
    }
    let batch = Context {
        key: data["sha"].as_str().ok_or("sha")?.into(),
        prices: Path::new(&args[1]).into(),
        solver: std::env::current_exe().map_err(why)?.with_file_name("rent"),
        submit: args[9..].iter().any(|a| a == "--submit"),
        screen: args[9..].iter().any(|a| a == "--screen"),
        seeded,
        motion,
        multiple,
        separate,
        deltas,
        radius,
        simplex,
        width,
        out: PathBuf::from(&args[2]),
    };
    let tasks = if let Some(ref source) = previous {
        refine(source, &regions, &batch, first..stop)?
    } else {
        (first..stop).map(|i| (i, vec![])).collect()
    };
    let tasks = &tasks;
    let kind = if separate || previous.is_some() {
        "branches"
    } else if motion.is_some() {
        "insertions"
    } else if data["cycles"].is_array() {
        "rotations"
    } else {
        "swaps"
    };
    let progress = sutro_pack::progress::Report::series(&batch.key, kind, tasks.len());
    let progress = &progress;
    fs::create_dir(&batch.out).map_err(why)?;
    let batch = &batch;
    let regions = &regions;
    eprintln!("Running windows {first}..{stop} of {}", regions.len());
    eprintln!("{} trials", tasks.len());
    let seq = std::sync::atomic::AtomicUsize::new(0);
    let next = &seq;
    let mut failed = 0;
    std::thread::scope(|s| -> Result<(), String> {
        let jobs = (0..jobs)
            .map(|_| {
                s.spawn(move || -> Result<usize, String> {
                    let mut errors = 0;
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((i, branch)) = tasks.get(k) else {
                            break;
                        };
                        let row = batch.run(*i, &regions[*i], branch)?;
                        println!("{row}");
                        progress.finish_input();
                        std::io::stdout().flush().map_err(why)?;
                        if row.get("failed").is_some() {
                            errors += 1;
                        }
                    }
                    Ok(errors)
                })
            })
            .collect::<Vec<_>>();
        for job in jobs {
            failed += job.join().map_err(|_| "worker")??;
        }
        Ok(())
    })?;
    if failed > 0 {
        return Err(format!("{failed} trials need review"));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_choice_excludes_earlier_and_intersecting_reductions() {
        let a = json!([-1, [1, 2], [-1, 0], [0, 17], [1, 2]]);
        let b = json!([-1, [2, 4], [-1, 0], [17, 34], [2, 4]]);
        let c = json!([-1, [3, 5], [-1, 0], [51, 68], [3, 5]]);
        let regions = divide(&json!({"negative":[a,b,c]}), 16).unwrap();
        let r = &regions[0];
        assert_eq!(r.keep(1).unwrap(), BTreeSet::from([vec![1, 2], vec![3, 5]]));
        assert_eq!(r.keep(2).unwrap(), BTreeSet::from([vec![2, 4], vec![3, 5]]));
        assert_eq!(r.keep(3).unwrap(), BTreeSet::from([vec![3, 5]]));
        assert!(r.keep(4).is_err());
    }
    #[test]
    fn distinct_cycles_sort_by_slots_and_preserve_direction() {
        let a = json!([-2, [21, 24, 23], [-3, 1], [0, 1, 17], [16, 18, 17]]);
        let b = json!([-1, [21, 23, 24], [-1, 0], [0, 17, 1], [16, 17, 18]]);
        let input = json!({"negative":[a,b],"cycles":[[21,24,23],[21,23,24]]});
        let groups = divide(&input, 16).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].index, 0);
        let row = json!({"exchange_weights":[[[21,24,23],0.5]]});
        assert_eq!(
            branches(&row, &groups[0], None).unwrap(),
            vec![vec![-2], vec![2]]
        );
        assert_eq!(
            branches(&json!({}), &groups[0], None).unwrap(),
            vec![Vec::<i64>::new()]
        );
        for bad in [json!([21, 21, 24]), json!([21, 23]), json!([21, 23, 24])] {
            let mut corrupted = input.clone();
            corrupted["negative"][0][1] = bad;
            assert!(divide(&corrupted, 16).is_err());
        }
    }
    #[test]
    fn branch_on_products_once() {
        let data = json!({"slots":[[14,16],[14,17],[16,18],[16,19]]});
        let regions = insertions(&data, 32, true).unwrap();
        let row = json!({"relaxed_timing":[[14,16,0.5],[14,17,0.5],[16,18,0.2],[16,19,0.2]]});
        assert_eq!(
            branches(&row, &regions[0], Some(true)).unwrap(),
            vec![vec![-16, -18], vec![16, -18], vec![-16, 18], vec![16, 18]]
        );
        let row = json!({"exchange_weights":[[[16,19],0.5]]});
        assert_eq!(
            branches(&row, &regions[0], None).unwrap(),
            vec![vec![-4], vec![4]]
        );
    }
    #[test]
    fn paired_insertion_stays_together() {
        let data = json!({"slots":[[14,16],[14,17],[16,18],[16,19]]});
        let split = insertions(&data, 16, true).unwrap();
        assert_eq!(split.len(), 2);
        assert!(split.iter().all(|r| r.choices.len() == 2));
        assert!(insertions(&json!({"slots":[[14,16],[16,17]]}), 16, true).is_err());
    }
    #[test]
    fn partition_uses_first_arithmetic_rank() {
        let a = json!([-2, [21, 22], [-2, 0], [12, 20], [16, 17]]);
        let b = json!([-3, [23, 26], [-2, -1], [16, 32], [17, 20]]);
        let c = json!([-1, [1, 3], [0, -1], [16, 33], [1, 2]]);
        let groups = divide(&json!({"negative":[a,b,c]}), 16).unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].index, 1);
        assert_eq!(groups[1].choices.len(), 2);
        assert!(divide(&json!({"negative":[a,a]}), 16).is_err());
    }
}
