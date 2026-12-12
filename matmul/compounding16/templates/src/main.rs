//! Harvest and transplant local multiplication order patterns.
mod calendar;
mod carrier;
mod emit;
mod fresh;
mod graft;
mod handoff;
mod model;
mod outside;
mod replay;
mod solve;
mod sparse;
mod sweep;
mod sym;
mod trace;
mod twins;
mod vault;
mod walk;
use serde_json::{json, Value};
use solve::Settings;
use std::str::FromStr;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sweep::{sweep, Args};
const N: usize = 512;
const MAX: usize = 24;
const K: usize = 32;
type Slots = [i8; K];
const LANE: &str = "rust_templates";
fn replay_args() -> String {
    let mut params = vec![];
    let mut argv = std::env::args().skip(1);
    while let Some(a) = argv.next() {
        match a.as_str() {
            "--parent" | "--file" | "--out" | "--details" | "--scan" => {
                argv.next();
            }
            "--submit" | "--strict" | "--check" => {}
            _ => params.push(a),
        }
    }
    params.join(" ")
}
fn flag(k: &str) -> bool {
    std::env::args().any(|a| a == k)
}
fn arg(k: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != k).nth(1)
}
fn number<T: FromStr>(k: &str, d: T) -> Result<T, String> {
    if let Some(s) = arg(k) {
        s.parse().map_err(|_| format!("Invalid value for {k}"))
    } else {
        Ok(d)
    }
}
fn read_scan(parent: &str) -> Result<Vec<Value>, String> {
    if let Some(path) = arg("--scan") {
        let val: Value =
            serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if val["parent"] != parent {
            return Err("wrong scan parent".into());
        }
        Ok(val["edits"].as_array().ok_or("missing scan")?.clone())
    } else {
        Ok(vec![])
    }
}
fn main() -> Result<(), String> {
    if flag("--sparse-replay") {
        return sparse::replay::run(
            &arg("--sparse-replay").unwrap_or("quick".into()),
            arg("--sparse-reference"),
        );
    }
    if flag("--replay") {
        return replay::run(
            &arg("--replay").unwrap_or("quick".into()),
            arg("--reference"),
            arg("--recent-reference"),
        );
    }
    let mut db = Archive::open()?;
    let hash = arg("--parent").unwrap_or("best".into());
    let key = if hash == "best" {
        db.best()?
    } else {
        db.identify(&hash)?
    };
    if let Some(note) = arg("--brief") {
        db.brief(
            LANE,
            &arg("--status").unwrap_or("active".into()),
            &note,
            Some(&key),
        )?;
        return Ok(());
    }
    let ir = if let Some(file) = arg("--file") {
        if flag("--submit") {
            return Err("Use --parent when submitting".into());
        }
        std::fs::read_to_string(file).map_err(|e| e.to_string())?
    } else {
        db.fetch(&key)?
    };
    let parent = sha256(&ir);
    let p = Program::parse(&ir)?;
    let width = number("--width", 10)?;
    let bound = arg("--kind").as_deref() == Some("k-bound") && flag("--sparse");
    let args = Args {
        width,
        count: number("--count", if bound { 1820 } else { 256 })?,
        from: number("--from", 0)?,
        to: number("--to", 4096)?,
        tries: number("--tries", 3)?,
        arm: arg("--arm").unwrap_or("donor".into()),
        route: arg("--route").unwrap_or("cycle".into()),
        distance: number("--distance", 96)?,
        contracts: number("--contracts", 0)?,
        allowance: number("--allowance", 1)?,
        reroute: number("--reroute", 0)?,
        cfg: Settings {
            beam: number("--beam", 48)?,
            extra: number("--extra", -1)?,
            choices: number("--choices", 3)?,
            jitter: number("--jitter", 22)?,
            pressure: number("--pressure", 30)?,
            seed: number("--seed", 0)?,
        },
    };
    if !(1..=if flag("--graft") { 128 } else { MAX }).contains(&width)
        || args.distance < width
        || args.cfg.beam == 0
        || args.cfg.choices == 0
        || args.cfg.jitter < 0
        || args.tries == 0
    {
        return Err("invalid beam, tries, distance, jitter, choices or width".into());
    }
    let tic = Instant::now();
    let steps = number("--walk", 0)?;
    let opt = sym::Options {
        axes: number("--axis", 3)?,
        min_size: number("--min-size", 1)?,
        max_size: number("--max-size", 15)?,
        arity: number("--arity", 2)?,
        aliases: !flag("--same-alias"),
        tiers: !flag("--same-tier"),
        identity: flag("--identity"),
        limit: number("--limit", 256)?,
        budget: number("--budget", 128)?,
    };
    if !(2..=3).contains(&opt.arity)
        || opt.max_size > 16
        || opt.axes > 3
        || opt.axes == 0
        || opt.min_size > opt.max_size
    {
        return Err("invalid --swap options".into());
    }
    let c = twins::Config {
        axes: opt.axes,
        limit: number("--limit", 4096)?,
        span: number("--gap", 96)?,
        beam: args.cfg.beam,
        choices: args.cfg.choices,
        seed: args.cfg.seed,
        strict: args.cfg.extra < 0,
        aliases: opt.aliases,
        exchange: !opt.identity,
        flexible: !flag("--same-add"),
        jitter: args.cfg.jitter as usize,
        pressure: args.cfg.pressure,
        guide: number("--guide", 0)?,
        timing: number("--timing", 0)?,
        block: flag("--block"),
        guests: number("--guests", 0)?,
        matching: number("--matching", 0)?,
        alias_depth: number("--alias-depth", 0)?,
        move_copy: number("--move-copy", 0)?,
        copy_tier: number("--copy-tier", 0)?,
        home: number("--stay", 0)?,
        outputs: number("--outputs", 2)?,
        rectangle: flag("--rectangle"),
    };
    if c.rectangle && !c.block {
        return Err("select --block for --rectangle".into());
    }
    if !(2..=4).contains(&c.outputs)
        || c.outputs == 3 && c.block
        || c.outputs == 4 && c.matching != 0
    {
        return Err("select 2 to 4 outputs. Block moves support 2 or 4 and matching uses 2".into());
    }
    if c.matching > 1024
        || c.alias_depth > 2
        || c.move_copy > 24
        || c.copy_tier > 7
        || !c.block
            && (c.matching != 0 || c.alias_depth != 0 || c.move_copy != 0 || c.copy_tier != 0)
    {
        return Err(
            "select --block for matching 0..1024, alias-depth 0..2 move-copy 0..24 or copy-tier 0..7".into(),
        );
    }
    let mut bridge = None;
    let (q, data, details, note, changed) = if flag("--sparse") {
        let c = sparse::Options {
            radius: number("--radius", 6)?,
            active: number("--active", 7)?,
            edge: number("--edge", 16)?,
            min_tier: number("--min-tier", 3)?,
            gap: number("--gap", 36)?,
            kind: arg("--kind").unwrap_or("all".into()),
            detach: if flag("--static-raw") {
                0
            } else {
                number("--detach", 1)?
            },
            symbol: number("--symbol", N)?,
            depth: number("--depth", 1)?,
            exclude: if flag("--include-center") {
                (0, 0)
            } else {
                (1280, 1440)
            },
            shuffle: flag("--shuffle"),
            guide: number("--guide", 90)?,
            time: number("--time-price", 15)?,
            pairs: number("--pairs", 0)?,
            span: number("--span", 0)?,
            lock: flag("--lock-gaps"),
            carry: arg("--carry-cut")
                .map(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
                .transpose()?,
            manual: arg("--region")
                .map(|s| {
                    s.split(',')
                        .map(|j| {
                            j.parse()
                                .map_err(|e: std::num::ParseIntError| e.to_string())
                        })
                        .collect::<Result<Vec<usize>, String>>()
                })
                .transpose()?
                .unwrap_or_default(),
            first: flag("--first"),
            slab: sparse::slab::Params {
                min: number("--slab-min", 2)?,
                max: number("--slab-max", 4)?,
                axis: number("--slab-axis", 3)?,
                stage: number("--slab-stage", 7)?,
                edge: number("--slab-edge", 7)?,
                weight: number("--donor-price", 45)?,
            },
            mobile: number("--mobile", 0)?,
            defer: number("--defer", 0)?,
            late: number("--late", 0)?,
            freeze: number("--freeze", 0)?,
            bridges: number("--bridges", 0)?,
            crossing: number("--crossing", 2)?,
            relays: number("--sum-copies", 0)?,
            internal: flag("--inside-sums"),
            exact_relays: flag("--exact-copies"),
            wide: flag("--wide"),
            parks: number("--parks", 0)?,
            park_mode: number("--park-mode", 3)?,
            hold: flag("--retain"),
            debt: number("--borrow", 0)?,
            chains: sparse::cycles::Params {
                weight: number("--chain-weight", 8)?,
                attempts: number("--chain-attempts", 32)?,
                min: number("--chain-min", 2)?,
                max: number("--chain-max", 6)?,
                ban: number("--chain-ban", 1)?,
                pad: number("--chain-pad", 2)?,
            },
            gates: sparse::gates::Params {
                low: number("--gate-lower", 1)?,
                high: number("--gate-upper", 16)?,
                distance: number("--gate-width", 2)?,
                length: number("--gate-length", 3)?,
                side: number("--gate-side", 3)?,
                role: number("--gate-role", 3)?,
                show: number("--gate-show", 0)?,
                min_gain: number("--gate-benefit", 1)?,
                life: number("--gate-life", 0)?,
                extend: number("--gate-extend", 0)?,
                min_moves: number("--gate-moves", 1)?,
                plain: flag("--gate-control"),
            },
            focus: vec![],
            pool: sparse::switches::pool::Options {
                count: number("--pool", 0)?,
                width: number("--pool-width", 13)?,
                states: number("--pool-states", 120)?,
                price: number("--pool-cost", -1)?,
                role: number("--pool-role", 3)?,
                reach: number("--pool-reach", 5)?,
                only_release: flag("--pool-release"),
                extend: number("--pool-extend", 0)?,
                focus: flag("--pool-focus"),
                pin: serde_json::from_str(&arg("--pool-pin").unwrap_or("[]".into()))
                    .map_err(|e| e.to_string())?,
            },
            inner: sparse::inner::Params {
                cell: number("--cell", 256)?,
                window: number("--k-window", 4)?,
                peer: number("--k-peer", 0)?,
                width: number("--k-width", 3)?,
                level: number("--k-prune", 2)?,
                pair: serde_json::from_str(
                    &arg("--k-set")
                        .or_else(|| arg("--k-pair"))
                        .unwrap_or("[]".into()),
                )
                .map_err(|e| e.to_string())?,
                pairs: number("--k-pairs", 1)?,
                root: !flag("--k-locked"),
                min: number("--k-min", 1)?,
                graph: number("--k-graph", if bound { 7_000_000 } else { 47000 })?,
                slots: number("--k-slots", 0)?,
                cheap: number("--k-cheap", 5)?,
                spare: number("--k-spare", 0)?,
                nodes: number("--k-nodes", 256)?,
                rounds: number("--k-prices", 16)?,
                early: flag("--k-early"),
                fixed: flag("--k-fixed"),
                loans: number("--k-loans", 0)?,
                linked: flag("--k-links"),
                distance: number("--k-distance", 2)?,
                shape: number("--k-shape", 3)?,
                sign: number("--k-sign", 3)?,
                tier: number("--k-tier", 6)?,
            },
            switches: sparse::switches::Params {
                axes: number("--axis", 3)?,
                states: number("--states", 360)?,
                donors: number("--donors", 0)?,
                min_partial: number("--partial", 1)?,
                exact: flag("--same-mask"),
                identity: flag("--identity"),
                match_arms: flag("--match-arms"),
                preserve: flag("--all-tiers"),
                open: flag("--open"),
                locked: flag("--locked"),
                swing: number("--swing", K)?,
                relay: number("--switch-copy", 0)?,
                relay_kind: number("--switch-kind", 1)?,
                force: flag("--switch-force"),
                pin: serde_json::from_str(&arg("--switch-cut").unwrap_or("[]".into()))
                    .map_err(|e| e.to_string())?,
            },
            mobile_kind: number("--mobile-kind", 7)?,
            profile: sparse::profile::Params {
                count: number("--retier", 0)?,
                price: number("--tier-cost", 2)?,
                step: number("--tier-step", 1)?,
                swap: number("--tier-swap", 1)?,
                mask: number("--tier-role", 31)?,
                only: flag("--only-retier"),
                aliases: number("--aliases", 0)?,
                pairs: flag("--alias-pairs"),
                manual: serde_json::from_str(&arg("--reprice").unwrap_or("[]".into()))
                    .map_err(|e| e.to_string())?,
            },
        };
        let report = if steps > 0 {
            let band = number("--band", 4096usize)?;
            let settings = sparse::walk::Params {
                mix: sparse::mix::Batch::parse(
                    arg("--mix"),
                    number("--burst", 0)?,
                    flag("--mix-random"),
                    flag("--mix-focus"),
                )?,
                band: (
                    args.from.saturating_sub(band),
                    args.to.saturating_add(band).min(4096),
                ),
                steps,
                follow: number("--follow", 120)?,
                physical: flag("--physical"),
                full: number("--full", 0)?,
                polish: number("--polish", 0)?,
                finish: arg("--polish-kind").unwrap_or("all".into()),
                low: number("--low", 6)?,
                high: number("--high", 12)?,
                beam: number("--repair-beam", 155)?,
                span: number("--repair-span", 7)?,
                forks: flag("--forks"),
                delay: number("--delay", 1)?,
                mode: number("--repair-mode", 0)?,
                flow: number("--flow", 0)?,
                vary: flag("--vary"),
                control: arg("--control").unwrap_or("normal".into()),
                record: arg("--details").is_some(),
                trace: flag("--trace"),
            };
            let scan = read_scan(&parent)?;
            let (report, mid) = sparse::walk::search(&p, &args, &c, &settings, &scan)?;
            bridge = mid;
            report
        } else {
            sparse::search(&p, &args, &c)?
        };
        let note=format!("Replan selected reductions across fixed instructions. {} sites, {} local choices. Replay {}.",report.data.get("sites").unwrap_or(&report.data["queries"]),report.data["accepted"],replay_args());
        (report.q, report.data, report.details, note, report.changed)
    } else if let Some(keys) = arg("--graft") {
        let o = graft::Options {
            min_width: number("--min-width", 4)?,
            trim: flag("--trim"),
            only_direct: flag("--only-direct"),
            same_keys: flag("--same-keys"),
        };
        let mut donors = vec![];
        for prefix in keys.split(',') {
            let name = db.identify(prefix)?;
            let foreign = Program::parse(&db.fetch(&name)?)?;
            donors.push((name, foreign));
        }
        let x = graft::search(&p, &donors, &args, o)?;
        let changed = !x.edits.is_empty();
        let note=format!("Adapt a foreign interval at matching local dependencies, then allocate interior tiers. {} accepted out of {} candidate intervals. Replay {}.",x.edits.len(),x.data["proposals"],replay_args());
        let details = Value::Array(x.edits.into_iter().map(|e| e.details).collect());
        (x.q, x.data, details, note, changed)
    } else if flag("--vault") {
        let v = vault::Options {
            debt: number("--debt", 1)?,
            limit: number("--limit", 256)?,
            samples: number("--samples", 30)?,
            low: number("--low", 6)?,
            high: number("--high", 12)?,
            beam: number("--repair-beam", 152)?,
            span: number("--span", 6)?,
            delay: number("--delay", 0)?,
            forks: flag("--forks"),
            multi: flag("--multi"),
            endpoints: flag("--ends"),
            baseline: flag("--untouched"),
        };
        if v.low == 0
            || v.high > MAX
            || v.low > v.high
            || !(0..=4).contains(&v.debt)
            || args.contracts == 0
        {
            return Err("invalid --vault settings, select --contracts and debt 0..4".into());
        }
        let x = vault::search(&p, &args, v)?;
        let note=format!("A handoff followed by overlapping repairs. {} local moves tested, {} repair probes. Replay {}.",x.data["trials"],x.data["follow"],replay_args());
        let changed = x.q.score() < p.score();
        bridge = x.bridge;
        (x.q, x.data.clone(), x.data, note, changed)
    } else if flag("--single") {
        let b = twins::joint::Probe {
            from: args.from,
            to: args.to,
            low: number("--low", 9)?,
            high: number("--high", 12)?,
            beam: number("--repair-beam", 152)?,
            samples: number("--samples", 40)?,
            repetitions: number("--reps", 1)?,
            forks: flag("--forks"),
            span: number("--span", 6)?,
            delay: number("--delay", 0)?,
            left: number("--left", 256)?,
            right: number("--right", 256)?,
            fixed: number("--solver-seed", 0)?,
            repair_seed: number("--repair-seed", 0)?,
            pressure: number("--repair-pressure", -1)?,
        };
        if b.low == 0 || b.high > MAX || b.low > b.high || b.to > 4096 || b.to <= b.from {
            return Err("invalid --single range".into());
        }
        let x = twins::joint::search(&p, c, b)?;
        let note = format!(
            "A single output-pair permutation, followed by one strict fragment repair. Replay {}.",
            replay_args()
        );
        bridge = x.bridge;
        let changed = x.q.score() < p.score();
        (x.q, x.data.clone(), x.data, note, changed)
    } else if flag("--twins") && steps == 0 {
        let x = twins::search(&p, c)?;
        let changed = !x.changes.is_empty();
        let note=format!("Schedule complete paired outputs. Choose row or column per k, input aliases, reduction operands and tiers jointly. {} of {} paired outputs changed, {:?}.",x.data["selected"],x.data["checked"],c);
        (x.q, x.data, Value::Array(x.changes), note, changed)
    } else if flag("--swap") && steps == 0 {
        let mut r = sweep::Rng(args.cfg.seed);
        let x = sym::search(&p, opt, &mut r, args.cfg.extra < 0)?;
        let changed = !x.changes.is_empty();
        let note=format!("Rebind partial sums sharing the same contracted subset. {} rotations, {} products, seed {}, extra {}, {:?}.",x.data["accepted"],x.data["products"],args.cfg.seed,args.cfg.extra,opt);
        (x.q, x.data, Value::Array(x.changes), note, changed)
    } else if steps > 0 {
        let opts = walk::Walk {
            steps,
            follow: number("--follow", 96)?,
            funded: number("--funded", 0)?,
            fresh: number("--fresh", 0)?,
            affinity: number("--affinity", 0)?,
            remix: number("--remix", 0)?,
            trim: flag("--trim"),
            every: number("--funded-every", 1)?,
            debt: number("--debt", 1)?,
            size: number("--size", 0)?,
            beam: number("--repair-beam", 96)?,
            budget: number("--flow", 6)?,
            focus: number("--focus", 0)?,
            span: number("--span", 0)?,
            control: arg("--control").unwrap_or("normal".into()),
            record: arg("--details").is_some(),
            trace: flag("--trace"),
            windows: arg("--pin")
                .map(|s| {
                    s.split(',')
                        .map(|x| {
                            if x == "-" {
                                Ok(None)
                            } else {
                                x.parse::<usize>().map(Some).map_err(|e| e.to_string())
                            }
                        })
                        .collect::<Result<Vec<_>, String>>()
                })
                .transpose()?
                .unwrap_or_default(),
            shifts: serde_json::from_str(&arg("--tier-plan").unwrap_or("[]".into()))
                .map_err(|e| e.to_string())?,
            last: arg("--at-final")
                .map(|x| x.parse::<usize>().map_err(|e| e.to_string()))
                .transpose()?,
            fragment: flag("--fragment"),
            forks: flag("--forks"),
            delay: number("--delay", 0)?,
            low: number("--low", 8)?,
            high: number("--high", 12)?,
            full: number("--full", 0)?,
            symmetry: opt,
            twin: c,
            rotate: if flag("--twins") {
                number("--twins-every", 1)?
            } else {
                0
            },
            swap: if flag("--swap") {
                number("--swap-every", 1)?
            } else {
                0
            },
            blend: flag("--blend"),
        };
        if opts.funded > 0
            && (opts.every == 0 || !(1..=4).contains(&opts.debt) || args.contracts == 0)
        {
            return Err("select contracts, positive funded-every and debt 1..4".into());
        }
        if !(-32..=32).contains(&opts.affinity) {
            return Err("choose affinity in -32..32".into());
        }
        if opts.size > MAX
            || opts.low < 1
            || opts.high > MAX
            || opts.low > opts.high
            || opts.beam == 0
            || !matches!(
                opts.control.as_str(),
                "base"
                    | "flow"
                    | "noflow"
                    | "uniform"
                    | "normal"
                    | "noswap"
                    | "noremix"
                    | "nofresh"
                    | "nodonor"
                    | "notwins"
            )
        {
            return Err("invalid size, repair-beam or control".into());
        }
        let scan = read_scan(&parent)?;
        let w = walk::walk(&p, &args, &opts, &scan)?;
        let note=format!("Schedule templates over {} steps. {} transfers, {} paired outputs, {} rotations, {} tier changes, {} repairs. Replay with {}.",w.data["steps"],w.data["moved"],w.data["paired"],w.data["rotations"],w.data["flips"],w.data["follow"],replay_args());
        (w.q, w.data, Value::Array(w.log), note, true)
    } else {
        let r = sweep(&p, &args)?;
        let changed = !r.edits.is_empty();
        let note=format!("Rebind output patterns and price external lifetimes. {} of {} candidate windows changed. Replay with {}.",r.edits.len(),r.data["proposals"],replay_args());
        let details = Value::Array(r.edits.into_iter().map(|e| e.details).collect());
        (r.q, r.data, details, note, changed)
    };
    let output = if changed { q.emit()? } else { ir };
    let sha = sha256(&output);
    let score = q.score();
    let elapsed = tic.elapsed().as_secs_f64();
    let mut receipt = Value::Null;
    if flag("--submit") && parent != sha && (!flag("--strict") || score < p.score()) {
        let mut entry = parent.clone();
        if let Some(mid) = &bridge {
            let body = mid.emit()?;
            let b = db.submit(
                &body,
                &parent,
                LANE,
                &format!(
                    "Intermediate proposal before local repair at score {}. Replay {}.",
                    mid.score(),
                    replay_args()
                ),
                elapsed,
            )?;
            if b.score != mid.score() {
                return Err("intermediate receipt mismatch".into());
            }
            entry = b.sha;
        }
        let s = db.submit(
            &output,
            &entry,
            LANE,
            &note,
            if bridge.is_some() { 0.0 } else { elapsed },
        )?;
        if s.sha != sha || s.score != score {
            return Err("archive receipt mismatch".into());
        }
        receipt =
            json!({"seq":s.seq,"status":s.status,"previous":s.previous,"verify_s":s.verify_s});
    }
    if flag("--check") {
        if let Some(mid) = &bridge {
            eprintln!("{}", db.official(&mid.emit()?)?)
        }
        eprintln!("{}", db.official(&output)?)
    }
    if let Some(path) = arg("--out") {
        std::fs::write(path, output).map_err(|e| e.to_string())?
    }
    if let Some(path) = arg("--details") {
        let changes = details;
        std::fs::write(path,json!({"parent":parent,"sha":sha,"score":score,"edits":changes,"args":format!("{args:?}")}).to_string()).map_err(|e|e.to_string())?
    }
    println!(
        "{}",
        json!({"arm":args.arm,"width":args.width,"route":args.route,"seed":args.cfg.seed,"beam":args.cfg.beam,"tries":args.tries,"extra":args.cfg.extra,"before":p.score(),"score":score,"parent":parent,"sha":sha,"seconds":elapsed,"receipt":receipt,"data":data})
    );
    Ok(())
}

#[cfg(test)]
mod tests;
