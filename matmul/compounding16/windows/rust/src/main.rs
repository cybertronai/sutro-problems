//! Native driver for the 16x16 physical window experiments.
mod copies;
use sutro_windows::{experiment, pack, rng};

use experiment::{DOWN, LANE, Plan, UP};
use pack::Candidate;
use rng::Rng;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use sutro16::Archive;

const HELP: &str = r#"sutro-windows [sweep|chain|campaign|copies|spread|benchmark] [options]

The default input is the included 62,036 seed. Supply --parent best, a
SHA prefix or an IR file. Only --submit writes to the live archive.

  --seed N --jobs N --rounds N --parent ID --output FOLDER
  --width N --budget N --stride N --offset N --stop N --count N --paired-radius N
  --extra N --limit N --jitter N --policy CSV --submit
  --kind input|sum|both --distance N --uphill-only --remote-only
  --repair W/BUDGET/STARTS,... --repair-policy CSV --diverse --flow FIRST/LAST/WIDTH --rotate N
  --focus LO-HI,... --follow W/BUDGET/RADIUS,...
  sweep accepts --kind dense --count N to prioritize repeated inputs and expensive sums
  copies accepts --kind split|contract|both|partial --tiers N --toll N --probes N --pair
  spread accepts --kind order|pairs|boundary|fees|edges|remote|dense|cluster|both --walk --siblings N --recompute

Campaign varies the settings across rounds. Benchmark repeats one offline
sweep from the same input and records timings and verification digests.
"#;

struct Args {
    values: BTreeMap<String, String>,
    flags: BTreeSet<String>,
}
impl Args {
    fn parse(iter: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut args = Self {
            values: BTreeMap::new(),
            flags: BTreeSet::new(),
        };
        let mut it = iter;
        while let Some(k) = it.next() {
            let key = k
                .strip_prefix("--")
                .ok_or_else(|| format!("unexpected argument {k}"))?
                .to_owned();
            match key.as_str() {
                "submit" | "uphill-only" | "remote-only" | "diverse" | "pair" | "walk"
                | "recompute" => {
                    args.flags.insert(key);
                }
                "seed" | "jobs" | "rounds" | "parent" | "output" | "width" | "budget"
                | "stride" | "offset" | "stop" | "count" | "paired-radius" | "extra" | "limit"
                | "jitter" | "policy" | "kind" | "distance" | "repair" | "repair-policy"
                | "tiers" | "toll" | "probes" | "siblings" | "flow" | "rotate" | "focus"
                | "follow" => {
                    let value = it.next().ok_or_else(|| format!("missing value for {k}"))?;
                    args.values.insert(key, value);
                }
                _ => return Err(format!("unknown option {k}")),
            }
        }
        Ok(args)
    }
    fn flag(&self, key: &str) -> bool {
        self.flags.contains(key)
    }
    fn get<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        self.values.get(key).map(String::as_str).unwrap_or(default)
    }
    fn num(&self, key: &str, default: usize) -> Result<usize, String> {
        self.values.get(key).map_or(Ok(default), |s| {
            s.parse().map_err(|_| format!("integer expected for {key}"))
        })
    }
    fn phases(&self, key: &str, default: &str) -> Result<Vec<experiment::Phase>, String> {
        let mut repair = Vec::new();
        for part in self.get(key, default).split(',').filter(|s| !s.is_empty()) {
            let sizes = part
                .split('/')
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            if sizes.len() != 3 {
                return Err("expected width/budget/starts".into());
            }
            repair.push((sizes[0], sizes[1], sizes[2]));
        }
        Ok(repair)
    }
    fn plan(&self, chain: bool) -> Result<Plan, String> {
        let repair = self.phases("repair", "25/44000/220,37/101000/128,49/180000/80")?;
        let follow = self.phases("follow", "")?;
        let mut focus = Vec::new();
        for pair in self.get("focus", "").split(',').filter(|s| !s.is_empty()) {
            let (lo, hi) = pair.split_once('-').ok_or("expected --focus LO-HI")?;
            let lo = lo.parse::<usize>().map_err(|e| e.to_string())?;
            let hi = hi.parse::<usize>().map_err(|e| e.to_string())?;
            if lo > hi {
                return Err("empty focus region".into());
            }
            focus.push((lo, hi));
        }
        let flow = if let Some(spec) = self.values.get("flow") {
            let values = spec
                .split('/')
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            if let [first, last, width] = values[..]
                && first > 0
                && last > first
                && width > 0
            {
                Some((first, last, width))
            } else {
                return Err("expected --flow FIRST/LAST/WIDTH".into());
            }
        } else {
            None
        };
        Ok(Plan {
            seed: self.num("seed", if chain { 1218 } else { 721 })?,
            width: self.num("width", if chain { 19 } else { 12 })?,
            budget: self.num("budget", if chain { 14000 } else { 6000 })?,
            jobs: self.num("jobs", 4)?,
            stride: self.num("stride", if chain { 5 } else { 1 })?,
            offset: self.num("offset", 0)?,
            stop: self.num("stop", 0)?,
            limit: self.num("limit", if chain { 20 } else { 0 })?,
            extra: self
                .get("extra", "0")
                .parse()
                .map_err(|_| "invalid extra")?,
            jitter: self.num("jitter", if chain { 1 } else { 0 })?,
            policy: self
                .get("policy", if chain { UP } else { "0,0,0,0" })
                .to_owned(),
            kind: self.get("kind", "both").to_owned(),
            distance: self.num("distance", 24)?,
            chain,
            spread: false,
            uphill_only: self.flag("uphill-only"),
            remote_only: self.flag("remote-only"),
            count: self.num("count", 0)?,
            paired_radius: self.num("paired-radius", 0)?,
            flow,
            focus,
            follow,
            rotate: self.num("rotate", 0)?,
            repair,
            repair_policy: self.get("repair-policy", DOWN).to_owned(),
        })
    }
}
fn campaign(base: &Plan, rng: &mut Rng, idx: usize) -> Plan {
    let mut p = base.clone();
    p.seed = rng.below(1_000_000_000);
    p.width = 14 + rng.below(11);
    p.stride = 3 + rng.below(5);
    p.budget = 18000 + rng.below(18000);
    p.extra = 1;
    p.uphill_only = true;
    p.limit = 2 + rng.below(6);
    p.distance = 12 + rng.below(60);
    p.jitter = 2 + rng.below(3);
    p.kind = if idx % 4 == 3 { "both" } else { "input" }.to_owned();
    let eager = [1, 2, 4, 4, 5][rng.below(5)];
    p.policy = UP.replacen("0,1,", &format!("0,{eager},"), 1);
    p.repair_policy = DOWN.replacen("0,1,", &format!("0,{eager},"), 1);
    p.repair = vec![
        (22 + rng.below(6), 44000, 240),
        (31 + rng.below(10), 97000, 110),
    ];
    if idx % 5 == 4 {
        p.repair.push((45 + rng.below(16), 175000, 84));
    }
    p
}
fn load_parent(
    parent: &str,
    archive: &mut Option<Archive>,
    rng: &mut Rng,
    diverse: bool,
) -> Result<Candidate, String> {
    if parent == "seed" {
        return Candidate::parse(include_str!("../../../seeds/best_62036.ir").to_owned());
    }
    if Path::new(parent).is_file() {
        return Candidate::parse(fs::read_to_string(parent).map_err(|e| e.to_string())?);
    }
    let db = archive.as_mut().ok_or("archive unavailable")?;
    let key = if parent == "best" {
        if diverse && rng.below(4) == 0 {
            let recent = db.leaders(32)?;
            recent[rng.below(recent.len())].0.clone()
        } else {
            db.best()?
        }
    } else {
        parent.to_owned()
    };
    Candidate::parse(db.fetch(&key)?)
}
fn run() -> Result<(), String> {
    let mut cli = std::env::args().skip(1);
    let command = cli.next().unwrap_or_else(|| "help".to_owned());
    if matches!(command.as_str(), "help" | "--help" | "-h") {
        print!("{HELP}");
        return Ok(());
    }
    if !matches!(
        command.as_str(),
        "sweep" | "chain" | "benchmark" | "campaign" | "copies" | "spread"
    ) {
        return Err(format!("unknown mode {command}"));
    }
    let args = Args::parse(cli)?;
    let submit = args.flag("submit");
    if command == "benchmark" && submit {
        return Err("benchmark is an offline comparison".into());
    }
    let parent = args.get("parent", if submit { "best" } else { "seed" });
    let mut base = args.plan(matches!(command.as_str(), "campaign" | "chain" | "spread"))?;
    if command == "spread" {
        base.spread = true;
        base.limit = args.num("limit", if base.extra > 0 { 3 } else { 0 })?;
        base.jitter = args.num("jitter", 2)?;
        base.stride = args.num("stride", 3)?;
        base.budget = args.num("budget", 22000)?;
        if !matches!(
            base.kind.as_str(),
            "order"
                | "pairs"
                | "boundary"
                | "both"
                | "fees"
                | "edges"
                | "remote"
                | "dense"
                | "cluster"
        ) {
            return Err("unknown spread objective".into());
        }
    }
    if command == "copies" {
        base.width = args.num("width", 24)?;
        base.count = args.num("count", 512)?;
        base.budget = args.num("budget", 29000)?;
        base.extra = args
            .get("extra", "-1")
            .parse()
            .map_err(|_| "invalid extra")?;
        base.policy = args.get("policy", DOWN).to_owned();
        if !matches!(
            base.kind.as_str(),
            "split" | "contract" | "both" | "partial"
        ) {
            return Err("unknown copy proposal type".into());
        }
    }
    let mut db = if submit || (parent != "seed" && !Path::new(parent).is_file()) {
        Some(Archive::open()?)
    } else {
        None
    };
    let mut rng = Rng::new(base.seed as u64);
    let rounds = args.num("rounds", if command == "benchmark" { 10 } else { 1 })?;
    let siblings = args.num("siblings", 1)?;
    if siblings != 1 && !base.spread {
        return Err("--siblings needs spread".into());
    }
    if base.rotate > 0 && !base.chain {
        return Err("--rotate needs chain, campaign or spread".into());
    }
    let folder = args.values.get("output").map(Path::new);
    if let Some(dir) = folder {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?
    }
    let mut attempts = 0;
    let mut intervals = 0u64;
    let mut improved = 0;
    let mut previous: Option<Candidate> = None;
    let started = Instant::now();
    for i in 0..rounds {
        let start = Instant::now();
        let source = if let Some(prior) = previous.take() {
            if parent == "best" {
                let latest = load_parent(parent, &mut db, &mut rng, false)?;
                if latest.score < prior.score {
                    latest
                } else {
                    prior
                }
            } else {
                prior
            }
        } else {
            load_parent(parent, &mut db, &mut rng, args.flag("diverse"))?
        };
        let mut plan = base.clone();
        if command == "campaign" {
            plan = campaign(&base, &mut rng, i)
        } else if command != "benchmark" {
            plan.seed += i;
        }
        let archive = if submit { db.as_mut() } else { None };
        let results = if command == "copies" {
            copies::expand(
                &source,
                &plan,
                archive,
                copies::Options {
                    tiers: args.num("tiers", 8)?,
                    toll: args
                        .get("toll", "2")
                        .parse()
                        .map_err(|_| "invalid price ceiling")?,
                    probes: args.num("probes", 2)?,
                    pair: args.flag("pair"),
                },
            )?
        } else if plan.spread && siblings != 1 {
            experiment::siblings(&source, &plan, archive, siblings, args.flag("recompute"))?
        } else {
            experiment::expand(&source, &plan, archive)?
        };
        let elapsed = start.elapsed().as_secs_f64();
        for mut step in results {
            let row = &mut step.row;
            row["round"] = json!(i);
            row["round_seconds"] = json!(elapsed);
            intervals += row["stats"]["tested"].as_u64().unwrap_or(0);
            if let Some(candidate) = &step.candidate {
                attempts += 1;
                if candidate.score < source.score {
                    improved += 1
                }
                if let Some(dir) = folder {
                    fs::write(dir.join(format!("{}.ir", candidate.sha)), &candidate.text)
                        .map_err(|e| e.to_string())?;
                }
            }
            if let Some(dir) = folder {
                let mut file = OpenOptions::new()
                    .append(true)
                    .create(true)
                    .open(dir.join("steps.jsonl"))
                    .map_err(|e| e.to_string())?;
                writeln!(file, "{row}").map_err(|e| e.to_string())?;
            }
            println!("{row}");
            if args.flag("walk")
                && command == "spread"
                && let Some(candidate) = step.candidate.take()
                && previous
                    .as_ref()
                    .is_none_or(|old| candidate.score <= old.score)
            {
                previous = Some(candidate);
            }
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"summary":true,"rounds":rounds,"candidates":attempts,"below_origin":improved,
      "intervals":intervals,"seconds":elapsed,"starts_per_second":intervals as f64/elapsed})
    );
    if submit {
        let archive = db.as_mut().unwrap();
        let leader = archive.best()?;
        archive.brief(
            LANE,
            "complete",
            &format!(
                "Rust evaluated {intervals} intervals and replayed {attempts} complete candidates."
            ),
            Some(&leader),
        )?;
    }
    Ok(())
}
fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(1)
    }
}
