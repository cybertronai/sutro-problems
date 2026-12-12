mod blocks;
mod bridge;
mod donor;
mod model;
mod offers;
mod panels;
mod product;
mod rents;
mod trace;

use rents::Prices;
use serde_json::json;
use std::{fs, io::Write, path::PathBuf, time::Instant};
use sutro16::{home, sha256, work, Archive, Program};
use trace::Trace;

const LANE: &str = "rust_priced";
const SEED: &str = "f975e0d3ef376c5a";

#[derive(Clone, Debug)]
struct Config {
    donors: Vec<Program>,
    donor_keys: Vec<String>,
    donor_files: Vec<PathBuf>,
    reference_file: Option<PathBuf>,
    polish: bool,
    aggregate: bool,
    align: bool,
    focus: bool,
    inventory: usize,
    threshold: usize,
    both: bool,
    mask: u8,
    length: usize,
    first: usize,
    stop: usize,
    distance: usize,
    size: usize,
    keep: usize,
    padding: usize,
    width: usize,
    moves: String,
    repair: usize,
    samples: usize,
    loss: i32,
    flex: usize,
    nodes: usize,
    block: usize,
    low: usize,
    high: usize,
    retry: usize,
    choices: usize,
    slack: f64,
    limit: f64,
    radius: usize,
    phase: usize,
    lane: String,
    cuts: usize,
    shift: bool,
    seed: u64,
    rounds: usize,
    step: usize,
    seconds: f64,
    rounding: usize,
    lp: bool,
    neutral: bool,
    verbose: bool,
    chain: bool,
    submit: bool,
    brief: bool,
    parent: Option<String>,
    file: Option<PathBuf>,
    cert: Option<PathBuf>,
    reference: Option<String>,
    out: Option<PathBuf>,
    expect: Option<String>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            donors: vec![],
            donor_keys: vec![],
            donor_files: vec![],
            reference_file: None,
            polish: false,
            aggregate: false,
            align: false,
            focus: false,
            inventory: 0,
            threshold: 3,
            both: false,
            mask: 0,
            length: 3,
            first: 1,
            stop: usize::MAX / 2,
            distance: 100,
            size: 2,
            keep: 24,
            padding: 15,
            width: 2,
            moves: "rsw".into(),
            repair: 0,
            samples: 30000,
            loss: 0,
            flex: 0,
            nodes: 30000,
            block: 0,
            low: 3,
            high: 32,
            retry: 3,
            choices: 5,
            slack: 0.,
            limit: 0.,
            radius: 3,
            phase: 4,
            lane: LANE.into(),
            cuts: 0,
            shift: false,
            seed: 34562,
            rounds: 1,
            step: 0,
            seconds: 10.,
            rounding: 20,
            lp: true,
            neutral: false,
            verbose: false,
            chain: false,
            submit: false,
            brief: false,
            parent: None,
            file: None,
            cert: None,
            reference: None,
            out: None,
            expect: None,
        }
    }
}

fn options() -> Result<Config, String> {
    let mut c = Config::default();
    let mut args = std::env::args().skip(1);
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or_else(|| format!("missing {k}"))?
                    .parse()
                    .map_err(|_| format!("malformed {k}"))?
            };
        }
        match k.as_str() {
            "--help" => {
                println!("{}", include_str!("../usage.txt"));
                std::process::exit(0)
            }
            "--donor" => c.donor_keys.extend(
                args.next()
                    .ok_or("missing --donor")?
                    .split(',')
                    .map(str::to_string),
            ),
            "--donor-file" => c.donor_files.push(read!()),
            "--reference-file" => c.reference_file = Some(read!()),
            "--focus" => c.focus = true,
            "--align" => c.align = true,
            "--aggregate" => c.aggregate = true,
            "--polish" => c.polish = true,
            "--first" => c.first = read!(),
            "--inventory" => c.inventory = read!(),
            "--mask" => c.mask = read!(),
            "--threshold" => c.threshold = read!(),
            "--both" => c.both = true,
            "--length" => c.length = read!(),
            "--keep" => c.keep = read!(),
            "--size" => c.size = read!(),
            "--distance" => c.distance = read!(),
            "--stop" => c.stop = read!(),
            "--step" => c.step = read!(),
            "--rounds" => c.rounds = read!(),
            "--padding" => c.padding = read!(),
            "--width" => c.width = read!(),
            "--moves" => c.moves = read!(),
            "--tiers-only" => c.moves.clear(),
            "--choices" => c.choices = read!(),
            "--slack" => c.slack = read!(),
            "--limit" => c.limit = read!(),
            "--repair" => c.repair = read!(),
            "--samples" => c.samples = read!(),
            "--loss" => c.loss = read!(),
            "--flex" => c.flex = read!(),
            "--nodes" => c.nodes = read!(),
            "--block" => c.block = read!(),
            "--low" => c.low = read!(),
            "--high" => c.high = read!(),
            "--retry" => c.retry = read!(),
            "--radius" => c.radius = read!(),
            "--phase" => c.phase = read!(),
            "--seed" => c.seed = read!(),
            "--cuts" => c.cuts = read!(),
            "--shift" => c.shift = true,
            "--lane" => c.lane = read!(),
            "--seconds" => c.seconds = read!(),
            "--rounding" => c.rounding = read!(),
            "--integer" => c.lp = false,
            "--neutral" => c.neutral = true,
            "--verbose" => c.verbose = true,
            "--chain" => c.chain = true,
            "--submit" => c.submit = true,
            "--brief" => c.brief = true,
            "--parent" => c.parent = Some(read!()),
            "--file" => c.file = Some(read!()),
            "--cert" => c.cert = Some(read!()),
            "--reference" => c.reference = Some(read!()),
            "--out" => c.out = Some(read!()),
            "--expect" => c.expect = Some(read!()),
            _ => return Err(format!("invalid flag {k}")),
        }
    }
    if (c.file.is_some() && !c.donor_keys.is_empty())
        || (c.moves.contains('g') && (c.inventory != 0 || c.block != 0))
        || c.rounding > 100_000
        || c.keep > 100_000
        || (c.moves.contains('g') && c.donor_keys.is_empty() && c.donor_files.is_empty())
        || (c.reference.is_some() && c.reference_file.is_some())
        || c.inventory > 256
        || (c.inventory != 0 && (c.repair > 0 || c.block > 0))
        || c.mask >= 63
        || !(2..=6).contains(&c.length)
        || c.repair > 21
        || (c.repair > 0 && c.block > 0)
        || c.flex > 4
        || c.block > 21
        || c.low == 0
        || c.low > c.high
        || c.first == 0
        || c.stop <= c.first
        || c.rounds == 0
        || c.width > 512
        || !(2..=4).contains(&c.size)
        || c.distance > 20000
        || !c
            .moves
            .chars()
            .all(|m| "rswacmdfhblpjkxiovztuqgy".contains(m))
        || c.choices == 0
        || !(0.01..=7200.).contains(&c.seconds)
        || !c.slack.is_finite()
        || c.slack < 0.
        || !c.limit.is_finite()
        || c.phase > 4
        || (c.file.is_some()
            && (c.parent.is_some() || c.submit || c.brief || c.reference.is_some()))
    {
        return Err("invalid search settings, see --help".into());
    }
    Ok(c)
}
fn why(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn main() -> Result<(), String> {
    let mut cfg = options()?;
    let mut db = if cfg.file.is_some() {
        None
    } else {
        Some(Archive::open()?)
    };
    let mut ir = if let Some(ref mut a) = db {
        let key = if let Some(k) = &cfg.parent {
            a.identify(k)?
        } else {
            a.best()?
        };
        a.fetch(&key)?
    } else {
        fs::read_to_string(cfg.file.as_ref().unwrap()).map_err(why)?
    };
    let mut donor_hashes = vec![];
    for entry in cfg
        .donor_keys
        .iter()
        .map(|k| db.as_mut().unwrap().fetch(k))
        .chain(
            cfg.donor_files
                .iter()
                .map(|path| fs::read_to_string(path).map_err(why)),
        )
    {
        let body = entry?;
        let donor = Program::parse(&body)?;
        donor.verify()?;
        Trace::new(donor.clone())?;
        cfg.donors.push(donor);
        donor_hashes.push(sha256(&body))
    }
    let reference = if let Some(path) = &cfg.reference_file {
        fs::read_to_string(path).map_err(why)?
    } else if let (Some(a), Some(key)) = (&mut db, &cfg.reference) {
        a.fetch(key)?
    } else {
        ir.clone()
    };
    let key = sha256(&reference);
    let path = cfg.cert.clone().unwrap_or_else(|| {
        if key.starts_with(SEED) {
            home().join("seeds/best_62036.certificate.json")
        } else {
            let suffix = format!("{}.certificate.json", &key[..16]);
            let path = work().join("certs").join(&suffix);
            if path.exists() {
                path
            } else {
                home().join("packing/proofs").join(suffix)
            }
        }
    });
    let cert = fs::read_to_string(&path).map_err(|e| {
        format!(
            "{}: {e}. Select --reference with a stored certificate.",
            path.display()
        )
    })?;
    let reference = Program::parse(&reference)?;
    if cfg.submit && cfg.out.is_none() {
        cfg.out = Some(work().join("priced").join(format!(
            "run-{}-{}",
            std::process::id(),
            cfg.seed
        )))
    }
    let mut log = if let Some(dir) = &cfg.out {
        fs::create_dir_all(dir).map_err(why)?;
        let mut f = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(dir.join("log.jsonl"))
            .map_err(why)?;
        writeln!(f,"{}",json!({"argv":std::env::args().collect::<Vec<_>>(),"parent":sha256(&ir),"reference":key,"donors":donor_hashes,"certificate":sha256(&cert)})).map_err(why)?;
        Some(f)
    } else {
        None
    };
    let mut last = sha256(&ir);
    let mut delta = 0;
    for round in 0..cfg.rounds {
        let start = Instant::now();
        let parent = sha256(&ir);
        let trace = Trace::new(Program::parse(&ir)?)?;
        let initial = trace.p.score();
        let prices = Prices::from_certificate(&trace, &reference, &key, &cert, cfg.phase)?;
        if cfg.brief {
            let text=format!(
                "Select compatible substitutions and storage tiers at time-dependent prices. Pass {} of {}. Frozen parent cost {initial}.",
                round+1,cfg.rounds
            );
            db.as_mut()
                .unwrap()
                .brief(&cfg.lane, "active", &text, Some(&parent))?;
        }
        let (p, mut info) = match if cfg.repair > 0 {
            blocks::repair::search(&trace, &prices, &cfg)
        } else if cfg.block > 0 {
            blocks::search(&trace, &prices, &cfg)
        } else {
            model::search(&trace, &prices, &cfg)
        } {
            Ok(x) => x,
            Err(e) => {
                if let Some(ref mut w) = log {
                    writeln!(w, "{}", json!({"parent":parent,"round":round,"error":e}))
                        .map_err(why)?
                }
                return Err(e);
            }
        };
        let score = p.verify()?;
        if score > initial {
            return Err("regressive result".into());
        }
        let result = if p == trace.p { ir.clone() } else { p.emit()? };
        if Program::parse(&result)?.verify()? != score {
            return Err("physical replay mismatch".into());
        }
        last = sha256(&result);
        let duration = start.elapsed().as_secs_f64();
        delta += initial - score;
        info["parent"] = json!(parent);
        info["score"] = json!(score);
        info["before"] = json!(initial);
        info["sha"] = json!(last);
        info["seconds"] = json!(duration);
        info["round"] = json!(round);
        info["first"] = json!(cfg.first);
        info["stop"] = json!(cfg.stop);
        info["seed"] = json!(cfg.seed);
        if cfg.submit {
            let note = if cfg.inventory > 0 {
                format!("Reroute arithmetic lifetimes for {} outputs with {} outside tier switches, seed {}.",cfg.inventory,info["selected"]["tiers"],cfg.seed)
            } else if cfg.repair > 0 {
                format!("Survey {} graph edits with order and tier repair in windows of up to {} operations. Moves {}, seed {}.",info["plans"],cfg.repair,cfg.moves,cfg.seed)
            } else if cfg.block > 0 {
                format!("Reassign {} tiers at block boundaries with exact order checks inside {} blocks of up to {} operations, seed {}.",info["selected"]["tiers"],info["selected"]["count"],cfg.block,cfg.seed)
            } else if cfg.moves.is_empty() {
                format!("Reassign {} tiers at prices from {} with the graph and operation order fixed. Seed {}.",
                    info["selected"]["tiers"], &key[..16],cfg.seed)
            } else {
                format!("Pack {} graph edits and {} tier changes at transferred storage prices from {}. Moves {}, interval [{},{}), seed {}.",info["selected"]["count"],info["selected"]["tiers"],&key[..16],cfg.moves,cfg.first,cfg.stop.min(trace.p.ops.len()+1),cfg.seed)
            };
            let rec = db
                .as_mut()
                .unwrap()
                .submit(&result, &parent, &cfg.lane, &note, duration)?;
            if score != rec.score || last != rec.sha {
                return Err("submission mismatch".into());
            }
            info["status"] = json!(rec.status);
            info["seq"] = json!(rec.seq);
            info["previous"] = json!(rec.previous);
        } else if let Some(a) = &mut db {
            if result != ir && a.official(&result)?["score"] != score {
                return Err("official mismatch".into());
            }
        }
        if let Some(ref mut w) = log {
            if result != ir {
                fs::write(
                    cfg.out
                        .as_ref()
                        .unwrap()
                        .join(format!("{round}-{}.ir", &last[..16])),
                    &result,
                )
                .map_err(why)?;
            }
            writeln!(w, "{info}").map_err(why)?;
        }
        for item in ["changed_tiers", "edits"] {
            info.as_object_mut().unwrap().remove(item);
        }
        if let Some(h) = info["solutions"].as_array_mut() {
            if h.len() > 2 {
                let end = h.pop().unwrap();
                h.truncate(1);
                h.push(end)
            }
        }
        println!("{info}");
        if cfg.chain {
            ir = result
        }
        cfg.first = cfg.first.saturating_add(cfg.step);
        cfg.stop = cfg.stop.saturating_add(cfg.step);
        cfg.seed = cfg.seed.wrapping_add(17);
    }
    if cfg.brief {
        let reference = if cfg.submit { last.clone() } else { key };
        db.as_mut().unwrap().brief(
            &cfg.lane,
            "complete",
            &format!(
                "Finished {} price-guided selections. Sum of parent-relative savings {delta}.",
                cfg.rounds
            ),
            Some(&reference),
        )?;
    }
    if cfg.expect.is_some_and(|x| !last.starts_with(&x)) {
        return Err(format!("unexpected final digest {last}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
