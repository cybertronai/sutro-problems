//! Verified native search for lower-cost Sutro 16×16 input copies and product order.
use copy_search::{examples, prices, repair};
use sutro_copy_moves::{sweep, Config};

use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};

const LANE: &str = "rust_copies";

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut config = Config::default();
    let mut repair = repair::Repair::default();
    let mut submit = false;
    let mut brief = false;
    let mut file = None;
    let mut output = None;
    let mut parent = None;
    let mut expected = None;
    let mut expected_repair = None;
    let mut control = false;
    let mut repair_every = 1usize;
    let mut sample_keys = String::new();
    let mut flow: Option<[usize; 3]> = None;
    let mut price_source: Option<String> = None;
    let mut rounds = 1usize;
    let mut restart = 1usize;
    let mut seconds = 0f64;
    let mut varied = false;
    let mut cycle = false;
    let mut repeat = false;
    let mut diverse = false;
    while let Some(arg) = args.next() {
        let mut next = || {
            args.next()
                .ok_or_else(|| format!("missing value after {arg}"))
        };
        macro_rules! read {
            () => {
                next()?.parse().map_err(|_| format!("invalid {arg}"))?
            };
        }
        match arg.as_str() {
            "--seed" => config.seed = read!(),
            "--count" => config.count = read!(),
            "--width" => config.width = read!(),
            "--direction" => config.direction = next()?,
            "--where" => config.region = next()?,
            "--span" => config.span = read!(),
            "--pref" => config.pref = read!(),
            "--mode" => config.mode = read!(),
            "--kind" => config.kind = next()?,
            "--resolver" => config.resolver = next()?,
            "--blockers" => config.blockers = read!(),
            "--spend" => config.spend = read!(),
            "--resolution" => config.resolution = read!(),
            "--repair" => repair.width = read!(),
            "--repair-every" => repair_every = read!(),
            "--examples" => sample_keys = next()?,
            "--patches" => repair.patches = read!(),
            "--budget" => repair.budget = read!(),
            "--policy" => repair.policy = next()?,
            "--focus" => repair.focus = next()?,
            "--prices" => price_source = Some(next()?),
            "--trials" => config.trials = read!(),
            "--limit" => config.limit = read!(),
            "--loss" => config.loss = read!(),
            "--neutral" => config.neutral = read!(),
            "--live" => config.live = read!(),
            "--add" => config.add = read!(),
            "--rounds" => rounds = read!(),
            "--restart" => restart = read!(),
            "--seconds" => seconds = read!(),
            "--file" => file = Some(PathBuf::from(next()?)),
            "--out" => output = Some(PathBuf::from(next()?)),
            "--parent" => parent = Some(next()?),
            "--expect" => expected = Some(next()?),
            "--expect-repair" => expected_repair = Some(next()?),
            "--control" => control = true,
            "--flow" => {
                let values = next()?
                    .split(',')
                    .map(str::parse::<usize>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                flow = Some(
                    values
                        .try_into()
                        .map_err(|_| "expected --flow FIRST,LAST,WIDTH")?,
                );
            }
            "--brief" => brief = true,
            "--submit" => submit = true,
            "--repeat" => repeat = true,
            "--vary" => varied = true,
            "--cycle" => cycle = true,
            "--diverse" => diverse = true,
            "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    if file.is_some() && (parent.is_some() || submit || brief) {
        return Err("--file is an offline input".into());
    }
    if repair.width > 0 && !cfg!(feature = "repair") {
        return Err("repair requires --features repair".into());
    }
    if !matches!(
        repair.focus.as_str(),
        "uniform"
            | "rise"
            | "change"
            | "room"
            | "pressure"
            | "fees"
            | "rent"
            | "vacant"
            | "match"
            | "density"
    ) {
        return Err("unknown focus mode".into());
    }
    if repair.width == 0 && (expected_repair.is_some() || control) {
        return Err("--repair is required for a control".into());
    }
    if repair_every == 0 {
        return Err("repair interval must be positive".into());
    }
    if seconds < 0.0
        || !seconds.is_finite()
        || !(1..=16).contains(&config.resolution)
        || config.mode > 2
        || !(-1..=1).contains(&config.pref)
        || !(0.0..=1.0).contains(&config.neutral)
        || config.trials == 0
        || config.limit == 0
        || rounds == 0
    {
        return Err("invalid search parameters".into());
    }
    if config.blockers > 8
        || config.spend < 0
        || !matches!(
            config.kind.as_str(),
            "cheap" | "terms" | "short" | "chain" | "raw" | "mixed" | "band"
        )
        || !matches!(
            config.resolver.as_str(),
            "cbs" | "serial" | "blend" | "color" | "pin"
        )
    {
        return Err("invalid companion settings".into());
    }
    let directions = config
        .direction
        .split(',')
        .map(String::from)
        .collect::<Vec<_>>();
    if directions.iter().any(|d| {
        !matches!(
            d.as_str(),
            "end"
                | "gather"
                | "later"
                | "earlier"
                | "both"
                | "raw"
                | "chain"
                | "forest"
                | "fold"
                | "trees"
                | "bridge"
                | "graft"
                | "legacy"
                | "local"
                | "support"
                | "tight"
                | "stretch"
                | "slide"
                | "share"
                | "swap"
                | "trade"
                | "update"
                | "shared-update"
        )
    }) || !matches!(
        config.region.as_str(),
        "all" | "edges" | "prefix" | "suffix" | "joints" | "first" | "last"
    ) {
        return Err("unsupported direction or region".into());
    }
    let mut archive = if file.is_none() {
        Some(Archive::open()?)
    } else {
        None
    };
    if let Some(dir) = &output {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?
    }
    let pinned = if let Some(path) = file {
        Some(fs::read_to_string(path).map_err(|e| e.to_string())?)
    } else {
        None
    };
    if repair.focus == "match" {
        for item in sample_keys.split(',') {
            let (source, at) = item
                .rsplit_once('@')
                .ok_or("example focus needs --examples KEY@START,...")?;
            let at = at.parse().map_err(|_| "invalid example start")?;
            let body = if source.ends_with(".ir") {
                fs::read_to_string(source).map_err(|e| e.to_string())?
            } else {
                archive
                    .as_mut()
                    .ok_or("offline examples need local .ir files")?
                    .fetch(source)?
            };
            repair.examples.push(examples::Example::from(
                &Program::parse(&body)?,
                at,
                repair.width,
            )?);
        }
    }
    if matches!(repair.focus.as_str(), "rent" | "vacant") {
        let name = price_source
            .as_ref()
            .ok_or("price focus needs --prices KEY or --prices FILE.rents")?;
        let (body, path) = if name.ends_with(".rents") {
            let path = PathBuf::from(name);
            let body = fs::read_to_string(path.with_extension("ir")).map_err(|e| e.to_string())?;
            (body, path)
        } else {
            let ar = archive
                .as_mut()
                .ok_or("offline prices require a .rents file and matching .ir")?;
            let key = ar.identify(name)?;
            (
                ar.fetch(&key)?,
                sutro16::work()
                    .join("certs")
                    .join(format!("{}.rents", &key[..16])),
            )
        };
        let raw = fs::read_to_string(&path).map_err(|e| format!("{} {e}", path.display()))?;
        repair.prices = Some(prices::Prices::parse(&Program::parse(&body)?, &raw)?);
    }
    let mut last: Option<String> = None;
    let mut previous: Option<String> = None;
    let mut rng = sutro_copy_search::Mt::python(config.seed);
    let clock = Instant::now();
    let (mut passes, mut tested, mut accepted, mut windows) = (0usize, 0usize, 0usize, 0usize);
    for i in 0..rounds {
        if i > 0 && seconds > 0.0 && clock.elapsed().as_secs_f64() >= seconds {
            break;
        }
        let mut cfg = config.clone();
        cfg.direction = directions[i % directions.len()].clone();
        if !repeat {
            cfg.seed += 119 * i as u64
        }
        if varied {
            cfg.pref = rng.below(3) as i32 - 1;
            cfg.mode = rng.below(3);
        }
        if cycle {
            cfg.pref = (i % 3) as i32 - 1
        }
        let source = if let Some(body) = previous
            .take()
            .filter(|_| !repeat && (restart == 0 || i % restart != 0))
        {
            body
        } else if let Some(body) = &pinned {
            body.clone()
        } else {
            let ar = archive.as_mut().unwrap();
            let key = if let Some(name) = parent.as_ref().filter(|_| i == 0 || repeat) {
                ar.identify(name)?
            } else if let Some(key) = last.as_ref().filter(|_| restart == 0 || i % restart != 0) {
                key.clone()
            } else if diverse {
                let top = ar.leaders(32)?;
                let n = top.iter().take_while(|r| r.1 == top[0].1).count();
                top[rng.below(n)].0.clone()
            } else {
                ar.best()?
            };
            ar.fetch(&key)?
        };
        let ancestor = sha256(&source);
        if repeat && parent.is_none() {
            parent = Some(ancestor.clone())
        }
        let strategy = if matches!(cfg.direction.as_str(), "chain" | "forest") {
            "Exchange storage intervals across multiple tiers".to_string()
        } else if cfg.direction == "raw" {
            "Replan individual input trees".to_string()
        } else if matches!(
            cfg.direction.as_str(),
            "trees" | "bridge" | "graft" | "legacy" | "local" | "support"
        ) {
            format!(
                "Fit copy trees directly in the free slots ({})",
                cfg.direction
            )
        } else if cfg.direction == "fold" {
            "Fold successive copies onto earlier aliases".to_string()
        } else if matches!(
            cfg.direction.as_str(),
            "share" | "swap" | "trade" | "update" | "shared-update"
        ) {
            format!(
                "Exchange neighboring arithmetic operations and reroute inputs ({})",
                cfg.direction
            )
        } else if matches!(cfg.direction.as_str(), "tight" | "stretch" | "slide") {
            format!(
                "Shift a product and its consuming addition together ({})",
                cfg.direction
            )
        } else if cfg.direction == "gather" {
            format!("Move a product next to another use of either input, then jointly fit its copies and {} neighbors", cfg.blockers)
        } else if cfg.blockers > 0 {
            format!(
                "Replan a shifted product with its input trees and {} nearby values",
                cfg.blockers
            )
        } else {
            "Replan both input trees when shifting a product".to_string()
        };
        if brief && i % 5 == 0 {
            let extra = if repair.width > 0 {
                format!(
                    " Try {} nearby windows of width {}.",
                    repair.patches, repair.width
                )
            } else {
                String::new()
            };
            archive.as_mut().unwrap().brief(
                LANE,
                "active",
                &format!("Rust pass {} of {}. {strategy}.{extra}", i + 1, rounds),
                Some(&ancestor),
            )?;
        }
        let start = Instant::now();
        let p = Program::parse(&source)?;
        let before = p.score();
        let (candidate, stats) = sweep(p.clone(), &cfg);
        let score = candidate.verify()?;
        passes += 1;
        tested += stats.tested;
        accepted += stats.events.len();
        let body = candidate.emit()?;
        let elapsed = start.elapsed().as_secs_f64();
        if !submit && restart != 1 {
            previous = Some(body.clone())
        }
        let sha = sha256(&body);
        let mut log = json!({"sha":sha,"score":score,"before":before,"parent":ancestor,
            "seed":cfg.seed,"direction":cfg.direction,"region":cfg.region,"span":cfg.span,
            "width":cfg.width,"trials":cfg.trials,"pref":cfg.pref,"mode":cfg.mode,"resolution":cfg.resolution,
            "blockers":cfg.blockers,"kind":cfg.kind,"resolver":cfg.resolver,"spend":cfg.spend,
            "limit":cfg.limit,"count":cfg.count,"neutral":cfg.neutral,"loss":cfg.loss,"live":cfg.live,"add":cfg.add,
            "offers":stats.offers,"tested":stats.tested,"moves":stats.events.len(),"gain":stats.gain,
            "placements":stats.placements,"solves":stats.solves,"visits":stats.visits,
            "promising":stats.promising,"nodes":stats.nodes,"capped":stats.capped,
            "seconds":elapsed,"rate":stats.tested as f64/elapsed});
        if submit {
            let note = format!(
                "{strategy} in Rust. Tested {} moves, kept {}. Seed {}.",
                stats.tested,
                stats.events.len(),
                cfg.seed
            );
            let receipt = archive
                .as_mut()
                .unwrap()
                .submit(&body, &ancestor, LANE, &note, elapsed)?;
            assert_eq!(receipt.score, score);
            assert_eq!(receipt.sha, sha);
            log["archive"] = json!(receipt.status);
            log["seq"] = json!(receipt.seq);
            log["verify_s"] = json!(receipt.verify_s);
            last = Some(receipt.sha);
        }
        let mut repaired = None;
        if repair.width > 0 && (i + 1) % repair_every == 0 {
            log["examples"] = json!(sample_keys);
            log["repair_every"] = json!(repair_every);
            log["prices"] = json!(price_source);
            let start = Instant::now();
            let intervals = repair.intervals(&p, &candidate, &stats.anchors, cfg.seed)?;
            let n = intervals.len();
            windows += n;
            let improved = repair.run(&candidate, &intervals, cfg.seed)?;
            log["repair"] = json!({"width":repair.width,"patches":repair.patches,"budget":repair.budget,"policy":repair.policy,"tested":n,"focus":repair.focus,"counts":improved.counts,"winners":improved.winners});
            if let Some(q) = improved.best {
                let result = q.verify()?;
                assert!(result < score);
                let child = q.emit()?;
                if !submit && restart != 1 {
                    previous = Some(child.clone())
                }
                let duration = start.elapsed().as_secs_f64();
                log["repaired"] = json!(result);
                log["repair_sha"] = json!(sha256(&child));
                if submit {
                    let note=format!("Retest {n} windows of width {} beside replanned copies and products. Seed {}.",repair.width,cfg.seed);
                    let receipt = archive
                        .as_mut()
                        .unwrap()
                        .submit(&child, &sha, LANE, &note, duration)?;
                    assert_eq!(receipt.score, result);
                    log["repair_archive"] = json!(receipt.status);
                    log["repair_seq"] = json!(receipt.seq);
                    last = Some(receipt.sha);
                }
                if let Some(dir) = &output {
                    fs::write(dir.join(format!("pass-{i:04}-repair.ir")), child)
                        .map_err(|e| e.to_string())?;
                }
                repaired = Some(q);
            }
            log["repair_seconds"] = json!(start.elapsed().as_secs_f64());
            if control {
                let baseline = repair::translate(&p, &candidate, &intervals);
                let clock = Instant::now();
                let q = repair.run(&p, &baseline, cfg.seed)?.best;
                let elapsed = clock.elapsed().as_secs_f64();
                log["control_seconds"] = json!(elapsed);
                log["control_score"] = json!(before);
                if let Some(q) = q {
                    let result = q.verify()?;
                    let child = q.emit()?;
                    log["control_score"] = json!(result);
                    log["control_sha"] = json!(sha256(&child));
                    if submit {
                        let note = format!(
                            "Control using {n} matched windows on the original positions. Seed {}.",
                            cfg.seed
                        );
                        let receipt = archive
                            .as_mut()
                            .unwrap()
                            .submit(&child, &ancestor, LANE, &note, elapsed)?;
                        assert_eq!(receipt.score, result);
                        log["control_seq"] = json!(receipt.seq);
                    }
                    if let Some(dir) = &output {
                        fs::write(dir.join(format!("pass-{i:04}-control.ir")), child)
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        if let Some([first, end, width]) = flow {
            let mut q = repaired.unwrap_or(candidate);
            let parent = log["repair_sha"].as_str().unwrap_or(&sha).to_owned();
            let start = Instant::now();
            let before = q.score();
            let result = sutro16::flow::improve(&mut q, first, end, width)?;
            log["flow"] = json!({"first":first,"last":end,"width":width,"pairs":result.pairs,
                "cycles":result.cycles,"edits":result.edits.len(),"savings":result.savings,
                "seconds":start.elapsed().as_secs_f64()});
            if result.savings > 0 {
                let score = q.verify()?;
                assert_eq!(score + result.savings, before);
                let text = q.emit()?;
                let elapsed = start.elapsed().as_secs_f64();
                log["flow_score"] = json!(score);
                log["flow_sha"] = json!(sha256(&text));
                if submit {
                    let note=format!("Reassign intervals in tiers {first} through {end} after copy search using {} improving cycles.",result.cycles);
                    let receipt = archive
                        .as_mut()
                        .unwrap()
                        .submit(&text, &parent, LANE, &note, elapsed)?;
                    assert_eq!(receipt.score, score);
                    log["flow_archive"] = json!(receipt.status);
                    log["flow_seq"] = json!(receipt.seq);
                    last = Some(receipt.sha);
                } else if restart != 1 {
                    previous = Some(text.clone())
                }
                if let Some(dir) = &output {
                    fs::write(dir.join(format!("pass-{i:04}-flow.ir")), text)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        println!("{log}");
        if let Some(dir) = &output {
            let path = dir.join(format!("pass-{i:04}"));
            log["events"] = json!(stats.events);
            fs::write(path.with_extension("ir"), body.as_bytes()).map_err(|e| e.to_string())?;
            fs::write(path.with_extension("json"), log.to_string()).map_err(|e| e.to_string())?;
        }
        if let Some(key) = &expected {
            if !sha.starts_with(key) {
                return Err(format!("expected {key}, got {sha}"));
            }
        }
        if let Some(key) = &expected_repair {
            let got = log["repair_sha"].as_str().unwrap_or("no repair");
            if !got.starts_with(key) {
                return Err(format!("expected repair {key}, got {got}"));
            }
        }
    }
    if brief {
        let note = format!(
            "Rust run complete after {passes} passes. Accepted {accepted} of {tested} proposals and tested {windows} repair windows."
        );
        archive
            .as_mut()
            .unwrap()
            .brief(LANE, "complete", &note, last.as_deref())?;
    }
    Ok(())
}

const HELP: &str = r#"copy-search [--file FILE | --parent SHA] [--seed 343747]
  --direction end,gather,later,earlier,both,raw,fold,trees,chain,forest,legacy,
              bridge,graft,local,support,tight,stretch,slide,share,swap,trade,
              update,shared-update
  --where all|prefix|suffix|edges|joints|first|last    --span 80
  --count 1200   --width 5     --trials 2   --limit 9      --neutral .85
  --live 4       --add 4       --pref 0     --mode 0       --resolution 1
  --loss 2       --spend 0     --blockers 0
  --kind cheap|terms|raw|chain|mixed|short|band
  --resolver cbs|serial|blend|color|pin
  --rounds 1   --seconds 0   --restart 1   --diverse   --repeat   --vary   --cycle
  --repair WIDTH   --repair-every 1   --patches 64   --budget 60000   --policy LIST
  --focus uniform|rise|change|room|pressure|fees|rent|vacant|match|density
  --prices KEY   --examples KEY@START,...   --control   --flow 5,6,1
  --expect SHA   --expect-repair SHA   --submit   --brief   --out DIR"#;
