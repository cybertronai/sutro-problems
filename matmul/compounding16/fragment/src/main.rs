mod cli;
use cli::{Args, Parent, LANE};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sutro16::{sha256, Program};
use sutro_fragment::{apply, solve, Patch, Stats, Trace};

fn main() -> Result<(), String> {
    let Some(opt) = Args::read(false)? else {
        return Ok(());
    };
    let args = &opt.0;
    let has = |key: &str| opt.has(key);
    let get = |key: &str, default: &str| opt.get(key, default);
    let uint = |key: &str, d: usize| opt.uint(key, d);
    let signed = |key: &str, d: i32| opt.signed(key, d);
    let submit = has("--submit");
    let Parent {
        digest,
        p,
        score,
        mut store,
    } = opt.load()?;
    if has("--brief") {
        return store.as_mut().unwrap().brief(
            LANE,
            &get("--status", "active"),
            &get("--brief", ""),
            Some(&digest),
        );
    }
    let t0 = Instant::now();
    let delay = uint("--delay", 0)?.min(3) as u8;
    let trace = Trace::new(&p)?
        .with_delay(delay)
        .with_forks(has("--fork"))
        .with_late_exports(has("--late"))
        .with_alias_slots(uint("--alias-slots", 0)?);
    let cfg = opt.config(false)?;
    let jobs = uint("--jobs", 1)?.clamp(1, 4);
    let kind = get("--kind", "turn");
    if !matches!(
        kind.as_str(),
        "run"
            | "turn"
            | "column"
            | "pair"
            | "cross"
            | "transfer"
            | "disjoint"
            | "ports"
            | "release"
            | "routes"
            | "carriers"
            | "unlock"
            | "exchange"
            | "partition"
            | "displace"
            | "reroute"
            | "parity"
            | "saddle"
            | "reprice"
            | "marginal"
            | "frontier"
            | "forks"
            | "forks3"
            | "slots"
            | "slot-frontier"
            | "order"
            | "order3"
            | "loan-order"
            | "shared-order"
            | "slot-order"
            | "triple"
            | "dots"
    ) {
        return Err("unknown fragment kind".into());
    }
    let width = uint("--width", 2)?.clamp(1, 32);
    let stride = uint("--stride", 4)?.max(1);
    let limit = uint("--limit", usize::MAX)?;
    let skip = uint("--skip", 0)?;
    let detail = has("--detail");
    if has("--leaders") {
        use sutro_fragment::catalog::{probe, Probe, Shard};
        let db = store.as_mut().unwrap();
        let data = db.leaders(uint("--leaders", 1)?)?;
        let best = data.first().ok_or("no leaders")?.1;
        let mut shards = (0..jobs).map(|_| Shard::default()).collect::<Vec<_>>();
        let c = Probe {
            width,
            stride,
            cfg,
            repeat_a: has("--repeat-a"),
        };
        let mut n = 0;
        for (sha, bill) in data
            .into_iter()
            .skip(skip)
            .step_by(uint("--every", 1)?.max(1))
            .take(limit)
        {
            if bill > best {
                break;
            }
            let q = Program::parse(&db.fetch(&sha)?)?;
            let tr = Trace::new(&q)?
                .with_delay(delay)
                .with_forks(has("--fork"))
                .with_late_exports(has("--late"))
                .with_alias_slots(uint("--alias-slots", 0)?);
            n += 1;
            if let Some((after, edits)) = probe(&tr, c, &mut shards)? {
                let ir = after.emit()?;
                let seconds = t0.elapsed().as_secs_f64();
                let mut receipt = json!(null);
                if submit {
                    let note=format!("Replan {} fresh fragments on equal branches. Width {width}, beam {}, seed {}. Cost {bill} to {}",edits.len(),cfg.width,cfg.seed,after.score());
                    let r = db.submit(&ir, &sha, LANE, &note, seconds)?;
                    receipt = json!({"status":r.status,"seq":r.seq,"previous":r.previous,"verify_s":r.verify_s});
                }
                if has("--out") {
                    std::fs::write(get("--out", ""), &ir).map_err(|e| e.to_string())?
                }
                println!(
                    "{}",
                    json!({"args":args,"parent":sha,"before":bill,"child":sha256(&ir),"edits":edits,
                    "score":after.score(),"seconds":seconds,"receipt":receipt})
                );
                break;
            }
            if detail && n % 10 == 0 {
                eprintln!(
                    "{} branches in {:.3}s / {} searches",
                    n,
                    t0.elapsed().as_secs_f64(),
                    shards.iter().map(|q| q.tried).sum::<usize>()
                )
            }
        }
        let mut counts = Stats::default();
        for z in &shards {
            counts.add(z.stats)
        }
        println!(
            "{}",
            json!({"args":args,"before":best,"parents":n,
            "tried":shards.iter().map(|q|q.tried).sum::<usize>(),"skipped":shards.iter().map(|q|q.skipped).sum::<usize>(),
            "expanded":counts.expanded,"generated":counts.generated,"limited_layers":counts.limited,"seconds":t0.elapsed().as_secs_f64()})
        );
        return Ok(());
    }
    if matches!(
        kind.as_str(),
        "reroute"
            | "parity"
            | "saddle"
            | "triple"
            | "reprice"
            | "dots"
            | "marginal"
            | "frontier"
            | "forks"
            | "forks3"
            | "slots"
            | "slot-frontier"
            | "order"
            | "order3"
            | "loan-order"
            | "shared-order"
            | "slot-order"
    ) {
        use sutro_fragment::{parity, reroute};
        let filter = if has("--at") {
            Some(uint("--at", 0)?)
        } else {
            None
        };
        let cfg = sutro_fragment::Config {
            extra: if has("--ties") { 0 } else { -1 },
            ..cfg
        };
        let (hit, tried, counts, note) = if matches!(
            kind.as_str(),
            "order" | "order3" | "slot-order" | "loan-order" | "shared-order"
        ) {
            use parity::marginal::frontier::forks::{
                order,
                triple::{self, loans, slots},
            };
            let c = order::Options {
                lead: uint("--lead", 2)?,
                lag: uint("--lag", 2)?,
                lo: uint("--from", 0)?,
                hi: uint("--until", usize::MAX)?,
                seed: uint("--seed", 0)? as u64,
            };
            let flex = order::Flexibility {
                terms: has("--terms"),
                local_terms: has("--local-terms"),
                term_swaps: uint("--term-swaps", 0)?,
                raw_swaps: uint("--raw-swaps", 0)?,
                handoff_gap: uint("--handoff-gap", 0)?,
                share_gap: uint("--share-gap", 0)?,
                cover: order::Cover {
                    gap: uint("--cover-gap", 0)?,
                    width: uint("--cover-width", 2)?,
                    mask: uint("--cover-mask", 7)?,
                },
                alias_reads: has("--alias-reads"),
                bridges: has("--bridges"),
                bypass: has("--bypass"),
                hold_gap: uint("--hold-gap", 0)?,
                raw_hold_gap: uint("--raw-hold-gap", 0)?,
                fold_reloads: has("--fold-reloads"),
                max_tier: uint("--max-tier", 0)?,
                pivot_gap: uint("--pivot-gap", 0)?,
                redirect_gap: uint("--redirect-gap", 0)?,
                redirect_size: uint("--redirect-size", 0)?,
                tie_mask: uint("--tie-mask", 0)?,
                order_slack: uint("--order-slack", 0)?,
                exterior: order::Exterior::parse(
                    &get("--exterior", ""),
                    uint("--exterior-width", 2)?,
                    uint("--exterior-mask", 1)?,
                    uint("--exterior-sample", 1)?,
                )?,
                group_gap: uint("--group-gap", 0)?,
                group_limit: uint("--group-limit", 0)?,
                sum_groups: order::SumGroups {
                    min_gap: uint("--sum-min", 1)?,
                    max_gap: uint("--sum-gap", 0)?,
                    size: uint("--sum-size", 2)?,
                    width: uint("--sum-width", 2)?,
                },
            };
            if has("--sites")
                && (!matches!(kind.as_str(), "loan-order" | "shared-order") || has("--bands"))
            {
                return Err(
                    "site selection requires loan-order or shared-order without explicit bands"
                        .into(),
                );
            }
            let mut bands = vec![[c.lo, c.hi]];
            if has("--copy-radius") {
                if kind != "order" || has("--bands") {
                    return Err("copy neighborhoods require order without explicit bands".into());
                }
                bands = flex.exterior.copy_bands(
                    &trace,
                    [uint("--first", 1)?, uint("--last", 2)?],
                    c,
                    order::CopyBands {
                        radius: uint("--copy-radius", 4)?,
                        mask: uint("--copy-sites", 1)?,
                        trail: uint("--copy-trail", 0)?,
                        limit: uint("--limit", 0)?,
                    },
                )?;
            }
            if has("--bands") {
                bands.clear();
                for spec in get("--bands", "").split(',') {
                    let (a, b) = spec.split_once('-').ok_or("expected start-end bands")?;
                    bands.push([
                        a.parse().map_err(|_| "invalid band start")?,
                        b.parse().map_err(|_| "invalid band end")?,
                    ]);
                }
            }
            let mut extra = vec![];
            if has("--links") {
                for spec in get("--links", "").split(',') {
                    let (i, j) = spec.split_once('-').ok_or("expected new-old pairs")?;
                    extra.push([
                        i.parse().map_err(|_| "invalid link destination")?,
                        j.parse().map_err(|_| "invalid link source")?,
                    ]);
                }
            }
            let links = order::jumps::Links {
                extra: &extra,
                policy: order::jumps::Policy {
                    mask: uint("--jump-mask", 0)?,
                    min_gap: uint("--jump-min", 16)?,
                    max_gap: uint("--jump-max", 160)?,
                    width: uint("--jump-width", 2)?,
                    pad: uint("--jump-pad", 0)?,
                    limit: uint("--jump-limit", 80)?,
                },
            };
            let result = if kind == "order3" {
                triple::reorder_linked(&trace, uint("--last", 3)?, c, flex, &bands, links)?
            } else if kind == "shared-order" {
                use triple::shared::{self, Shared};
                let tiers = get("--tiers", "3,4")
                    .split(',')
                    .map(|s| s.parse::<usize>().map_err(|_| "invalid exterior tier"))
                    .collect::<Result<Vec<_>, _>>()?;
                let choice = Shared {
                    tiers: &tiers,
                    first: uint("--first", 0)?,
                    age: uint("--age", 4)?,
                    mask: uint("--mask", 1)?,
                    seed: c.seed,
                };
                if has("--sites") {
                    bands = choice.bands(
                        &trace,
                        loans::Sweep {
                            sites: uint("--sites", 3)?,
                            pad: uint("--pad", 1)?,
                            width: uint("--width", 31)?,
                            limit: uint("--limit", 4)?,
                            gap: uint("--pivot-gap", 16)?,
                            seed: c.seed,
                        },
                    )?;
                }
                shared::reorder_linked(&trace, choice, c, flex, &bands, links)?
            } else if kind == "loan-order" {
                let loan = loans::Loans {
                    first: uint("--first", 3)?,
                    last: uint("--last", 0)?,
                    width: uint("--lanes", 1)?,
                    age: uint("--age", 4)?,
                    mask: uint("--mask", 1)?,
                    seed: c.seed,
                };
                if has("--sites") {
                    bands = loan.bands(
                        &trace,
                        loans::Sweep {
                            sites: uint("--sites", 3)?,
                            pad: uint("--pad", 1)?,
                            width: uint("--width", 31)?,
                            limit: uint("--limit", 4)?,
                            gap: uint("--pivot-gap", 16)?,
                            seed: c.seed,
                        },
                    )?;
                }
                loans::reorder_linked(&trace, loan, c, flex, &bands, links)?
            } else if kind == "slot-order" {
                let slots = slots::Slots {
                    tiers: [uint("--first", 3)?, uint("--last", 4)?],
                    start: [uint("--left-slot", 0)?, uint("--right-slot", 0)?],
                    width: uint("--lanes", 1)?,
                };
                slots::reorder_linked(&trace, slots, c, flex, &bands, links)?
            } else {
                order::reorder_linked(
                    &trace,
                    [uint("--first", 1)?, uint("--last", 2)?],
                    c,
                    flex,
                    &bands,
                    links,
                )?
            };
            let mut counts = result.counts.json();
            if has("--sites") || has("--bands") || has("--copy-radius") {
                counts["bands"] = json!(bands);
            }
            let tried = result.counts.transitions;
            let info = result.assignment.json();
            let q = result.assignment.program;
            let take = q != p
                && (q.score() < score
                    || has("--ties")
                        && q.score()
                            <= score.saturating_add(if submit { 0 } else { flex.order_slack }));
            (
                take.then(|| (q, json!({"changes":result.changes,"copies":info}))),
                tried,
                counts,
                "Exact bounded operation displacement with paid carrier changes",
            )
        } else if kind == "slots" {
            use parity::marginal::frontier::forks::triple::slots::{assign, Slots};
            let spec = Slots {
                tiers: [uint("--first", 3)?, uint("--last", 4)?],
                start: [uint("--left-slot", 0)?, uint("--right-slot", 0)?],
                width: uint("--lanes", 1)?,
            };
            let forks = uint("--mask", 1)? & 1 != 0;
            let result = assign(&trace, spec, forks)?;
            let counts = result.json();
            let q = result.program;
            let take = q != p && q.score() + usize::from(!has("--ties")) <= score;
            (
                take.then(||(q,json!({"extra":spec.tiers,"start":spec.start,"width":spec.width,"forks":forks}))),
                result.ticks,counts,
                "Rebuild copies across two complete tiers and two selected sets of physical slots",
            )
        } else if kind == "forks3" {
            let last = uint("--last", 3)?;
            let forks = uint("--mask", 1)? & 1 != 0;
            let result = parity::marginal::frontier::forks::triple::assign(&trace, last, forks)?;
            let counts = result.json();
            let q = result.program;
            let take = q != p && q.score() + usize::from(!has("--ties")) <= score;
            (
                take.then(|| (q, json!({"tiers":[1,2,last],"forks":forks}))),
                result.ticks,
                counts,
                "Rebuild all internal copies across three tiers",
            )
        } else if kind == "forks" {
            let pair = [uint("--first", 1)?, uint("--last", 2)?];
            let forks = uint("--mask", 1)? & 1 != 0;
            let result = parity::marginal::frontier::forks::assign(&trace, pair, forks)?;
            let counts = result.json();
            let q = result.program;
            let take = q != p && q.score() + usize::from(!has("--ties")) <= score;
            (
                take.then(|| (q, json!({"pair":pair,"forks":forks}))),
                result.ticks,
                counts,
                "Rebuild all internal paired copies from their consumer schedule",
            )
        } else if kind == "dots" {
            use sutro_fragment::{
                pooled::{Merged, Pair},
                Config,
            };
            let low = uint("--first", 1)?;
            let high = uint("--last", 2)?;
            let policy = uint("--mask", 0)?;
            let tie = policy & 3;
            let expensive = policy & 4 != 0;
            let mut work = Stats::default();
            let mut q = if let Some(at) = filter {
                let merged = Merged::new(
                    &p,
                    &[Pair {
                        low,
                        high,
                        expensive,
                    }],
                )?;
                let t = merged
                    .trace()?
                    .with_delay(delay)
                    .with_forks(has("--fork"))
                    .with_late_exports(has("--late"))
                    .with_alias_slots(uint("--alias-slots", 0)?);
                let window = t
                    .extract_with(at, at.checked_add(width).ok_or("invalid start")?, cfg.mode)
                    .ok_or("invalid pooled window")?;
                let (patch, stats) = solve(&window, Config { extra: 0, ..cfg })?;
                work = stats;
                let patch = patch.ok_or("no admissible pooled schedule")?;
                merged.recover(vec![&patch], cfg.seed, tie)?
            } else {
                let mut q = p.clone();
                sutro16::flow::pooled::assign(&mut q, low, high, cfg.seed, tie)?;
                q
            };
            let fixed = q.verify()?;
            let original = sha256(&q.emit()?);
            let assign = if policy & 8 != 0 {
                parity::aliases::assign
            } else {
                parity::dots::assign
            };
            let changes = assign(&mut q, low, high, cfg.seed, tie)?;
            let flexible = q.verify()?;
            let info = json!({"pair":[low,high],"changes":changes,"fixed":fixed,"fixed_sha256":original,
              "flexible":flexible,"flexible_sha256":sha256(&q.emit()?),"expanded":work.expanded,"limited_layers":work.limited});
            let accept = flexible as i32 <= score as i32 + cfg.extra && q != p;
            (
                accept.then(|| (q, info.clone())),
                1,
                info,
                "Reassign reduction inputs and prices jointly",
            )
        } else if kind == "triple" {
            use sutro_fragment::triple;
            let c = triple::Options {
                budget: uint("--budget", 96)?,
                cap: uint("--cap", 128)?,
                slack: signed("--slack", 0)?,
                seed: cfg.seed,
            };
            let groups = triple::triples(
                uint("--first", 1)?,
                uint("--last", 16)?,
                uint("--delta", 2)?,
                uint("--mask", 7)?,
            )
            .into_iter()
            .enumerate()
            .filter_map(|(i, g)| filter.is_none_or(|a| i == a).then_some(g))
            .skip(skip)
            .take(limit)
            .collect::<Vec<_>>();
            let (h, n) = triple::sweep(&trace, c, &groups)?;
            (
                h.map(|v| (v.program, v.details)),
                n.triples,
                n.json(),
                "Test two consecutive residual cycles across three tiers",
            )
        } else if kind == "marginal" || kind == "frontier" || kind == "slot-frontier" {
            use parity::marginal::{Options, Prices};
            let make = if has("--circulation") {
                Prices::smooth_circulation
            } else if has("--smooth-min") {
                Prices::smooth_min
            } else if has("--smooth") {
                Prices::smooth_span
            } else {
                Prices::new
            };
            let prices = if kind == "slot-frontier" {
                make(&p, 1, 2)?
            } else {
                make(&p, uint("--first", 1)?, uint("--last", 2)?)?
            };
            let c = Options {
                width,
                slack: signed("--slack", 1)?
                    .try_into()
                    .map_err(|_| "invalid marginal slack")?,
                scale: signed("--weight", 100)?,
                completions: uint("--cap", 1)?,
                radius: uint("--far", 0)?,
                mask: uint("--mask", 8)?,
                cfg: sutro_fragment::Config {
                    extra: signed("--extra", 2)?,
                    ..cfg
                },
            };
            let starts = (0..=4096 - width)
                .step_by(if filter.is_some() { 1 } else { stride })
                .filter(|&v| filter.is_none_or(|x| x == v))
                .skip(skip)
                .take(limit)
                .collect::<Vec<_>>();
            if kind == "slot-frontier" {
                use parity::marginal::frontier::forks::triple::slots::Slots;
                let spec = Slots {
                    tiers: [uint("--first", 3)?, uint("--last", 4)?],
                    start: [uint("--left-slot", 0)?, uint("--right-slot", 0)?],
                    width: uint("--lanes", 1)?,
                };
                let (h, n) = prices.frontier_slots(
                    &trace,
                    c,
                    &starts,
                    has("--ties"),
                    uint("--bases", 1)?,
                    spec,
                )?;
                (
                    h.map(|v| (v.program, v.details)),
                    n.anchors,
                    n.json(),
                    "Select schedules with copy paths on two tiers and two exterior slots",
                )
            } else if kind == "frontier" {
                let (h, n) =
                    prices.frontier_with(&trace, c, &starts, has("--ties"), uint("--bases", 1)?)?;
                (
                    h.map(|v| (v.program, v.details)),
                    n.anchors,
                    n.json(),
                    "Optimize overlapping schedules and two tiers jointly",
                )
            } else {
                let (h, n) = if has("--batch") {
                    prices.batch(&trace, c, &starts, uint("--gap", 0)?, has("--ties"))?
                } else {
                    prices.sweep(&trace, c, &starts, has("--ties"))?
                };
                let mut stats = n.json();
                stats["dual_gap"] = json!(prices.gap);
                (
                    h.map(|v| (v.program, v.details)),
                    n.anchors,
                    stats,
                    "Guide schedules by old cut prices and recover physical assignments",
                )
            }
        } else if kind == "reprice" {
            use sutro_fragment::{saddle::reprice, triple};
            let groups = triple::triples(
                uint("--first", 1)?,
                uint("--last", 10)?,
                uint("--far", 2)?,
                uint("--mask", 0)?,
            );
            let c = reprice::Options {
                width,
                debt: signed("--slack", 1)?,
                distance: uint("--delta", 2)?,
                cfg,
                groups: &groups,
                triple: triple::Options {
                    seed: uint("--cycle-seed", cfg.seed as usize)? as u64,
                    budget: uint("--budget", 96)?,
                    cap: uint("--cap", 128)?,
                    slack: 0,
                },
                first: false,
            };
            let starts = (0..=4096 - width)
                .step_by(if filter.is_some() { 1 } else { stride })
                .filter(|&v| filter.is_none_or(|x| x == v))
                .skip(skip)
                .take(limit)
                .collect::<Vec<_>>();
            let (h, n) = if has("--batch") {
                reprice::batch(&trace, c, &starts, uint("--gap", 0)?)?
            } else {
                reprice::sweep(&trace, c, &starts)?
            };
            (
                h.map(|v| (v.program, v.details)),
                n.anchors,
                n.json(),
                "Repay a scheduled increase by global tier reassignment",
            )
        } else if kind == "saddle" {
            use sutro_fragment::saddle;
            let c = saddle::Options {
                width,
                right: uint("--right", width + 2)?.min(32),
                steps: uint("--steps", 4)?,
                gap: uint("--gap", 5)?,
                debt: signed("--slack", 1)?,
                cfg,
            };
            let starts = (0..=4096 - width)
                .step_by(if filter.is_some() { 1 } else { stride })
                .filter(|&v| filter.is_none_or(|x| x == v))
                .skip(skip)
                .take(limit)
                .collect::<Vec<_>>();
            let (h, n) = saddle::pack(&trace, c, &starts, uint("--mask", 0)?)?;
            (
                h.map(|v| (v.program, v.details)),
                n.anchors,
                n.json(),
                "Repair exact temporary increases with shifted overlapping windows",
            )
        } else if kind == "parity" {
            let c = parity::Options {
                width,
                mask: uint("--mask", 31)?,
                cap: uint("--cap", 8)?,
                length: uint("--far", 32)?,
                steps: uint("--steps", 2)?,
                slack: signed("--slack", 1)?,
                budget: uint("--budget", 16)?,
                bases: uint("--bases", 0)?,
                reassign: uint("--reassign", 0)?,
                delta: uint("--delta", 1)?,
                cfg,
            };
            let (h, n) = parity::sweep(&trace, c, filter, skip, limit)?;
            (
                h.map(|v| (v.program, v.details)),
                n.tried,
                n.json(),
                "Match raw and partial switches by product parity",
            )
        } else {
            let c = reroute::Options {
                width,
                mask: uint("--mask", 15)?,
                first: uint("--first", 1)?,
                last: uint("--last", 4)?,
                gap: uint("--gap", 3)?,
                length: uint("--far", 32)?,
                cap: uint("--cap", 6)?,
                slack: signed("--slack", 0)?,
                steps: uint("--steps", 1)?,
                reassign: uint("--reassign", 0)?,
                delta: uint("--delta", 2)?,
                cfg,
            };
            let (h, n) = reroute::sweep(&trace, c, filter, skip, limit, jobs)?;
            (
                h.map(|v| (v.program, v.details)),
                n.tried,
                n.json(),
                "Rebind raw reads, then reschedule overdrawn regions",
            )
        };
        let after = hit.as_ref().map_or(score, |r| r.0.score());
        let ir = hit.as_ref().map(|v| v.0.emit()).transpose()?;
        let seconds = t0.elapsed().as_secs_f64();
        let mut receipt = json!(null);
        if let Some(ir) = &ir {
            if submit {
                let note = format!(
                    "{note}. Width {width}, beam {}, seed {}. Cost {score} to {after}",
                    cfg.width, cfg.seed
                );
                let r = store
                    .as_mut()
                    .unwrap()
                    .submit(ir, &digest, LANE, &note, seconds)?;
                receipt = json!({"status":r.status,"seq":r.seq,"previous":r.previous,"verify_s":r.verify_s});
            }
            if has("--out") {
                std::fs::write(get("--out", ""), ir).map_err(|e| e.to_string())?
            }
        }
        let edits = hit.map_or_else(Vec::new, |v| vec![v.1]);
        if detail {
            for v in &edits {
                println!("{v}")
            }
        }
        println!(
            "{}",
            json!({"args":args,"parent":digest,"before":score,"requested":tried,"counts":counts,"edits":edits,"score":after,"child":ir.as_ref().map(|v|sha256(v)),"seconds":seconds,"receipt":receipt})
        );
        return Ok(());
    }
    if matches!(
        kind.as_str(),
        "transfer"
            | "ports"
            | "release"
            | "routes"
            | "carriers"
            | "unlock"
            | "exchange"
            | "partition"
            | "displace"
    ) {
        use sutro_fragment::transfer::{self, MODES};
        let mut cfg = cfg;
        if kind == "transfer" && cfg.mode & transfer::ALL == 0 {
            cfg.mode |= MODES;
        }
        cfg.extra = if has("--ties") { 0 } else { -1 };
        let opts = transfer::Options {
            cfg,
            width,
            gap: uint("--gap", 1)?,
            max_gap: uint("--far", usize::MAX)?,
            alternatives: uint("--steps", 2)?.max(1),
        };
        let starts = if has("--at") {
            vec![uint("--at", 0)?]
        } else {
            trace
                .regions("run", width, stride)
                .into_iter()
                .skip(skip)
                .take(limit)
                .map(|s| s.0)
                .collect::<Vec<_>>()
        };
        let mut requested = starts.len();
        let (hits, counts) = if kind == "partition" {
            use sutro_fragment::partition;
            let c = partition::Options {
                width,
                mask: uint("--mask", 15)?,
                cap: uint("--cap", 6)?,
                gap: uint("--gap", 0)?,
                far: uint("--far", usize::MAX)?,
                alternatives: uint("--steps", 3)?,
                cfg,
            };
            let (h, n) = partition::sweep(&trace, c, &starts, jobs)?;
            (h, n.json())
        } else if kind == "exchange" {
            use sutro_fragment::exchange;
            let gap = uint("--gap", 1)?;
            let c = exchange::Options {
                width,
                right: uint("--right", width)?.clamp(1, 32),
                gap,
                far: uint("--far", gap)?,
                mask: uint("--mask", 31)?,
                steps: uint("--steps", 1)?,
                cap: uint("--cap", 6)?,
                scratch: uint("--delta", 3)?,
                slack: signed("--slack", 3)?,
                cfg,
            };
            let (h, n) = exchange::sweep(&trace, c, &starts, jobs)?;
            (h, n.json())
        } else if kind == "unlock" || kind == "displace" {
            use sutro_fragment::routes::unlock;
            let displace = kind == "displace";
            let c = unlock::Options {
                width,
                first: uint("--first", 1)?,
                last: uint("--last", 16)?,
                delta: uint("--delta", if displace { 2 } else { 1 })?,
                budget: uint("--budget", 128)?,
                min_flips: uint("--min-flips", 1)?,
                length: uint("--far", 32)?,
                hops: uint("--right", if displace { 2 } else { 1 })?,
                separation: uint("--gap", 1)?,
                mask: uint("--mask", if displace { 15 } else { 3 })?,
                steps: uint("--steps", 1)?,
                cfg,
            };
            let filter = if has("--at") {
                Some(uint("--at", 0)?)
            } else {
                None
            };
            if displace {
                use sutro_fragment::routes::displace;
                let c = displace::Options {
                    anchor: c,
                    cap: uint("--cap", 6)?,
                    depth: uint("--reassign", 1)?,
                    slack: signed("--slack", 0)?,
                };
                let (h, n) = displace::sweep(&trace, c, filter, skip, limit, jobs)?;
                requested = n.seeds;
                (h, n.json())
            } else {
                let (h, n) = unlock::sweep(&trace, c, filter, skip, limit, jobs)?;
                requested = n.tested;
                (h, n.json())
            }
        } else if kind == "routes" || kind == "carriers" {
            use sutro_fragment::routes;
            let c = routes::Options {
                width,
                first: uint("--first", 1)?,
                last: uint("--last", 16)?,
                delta: uint("--delta", 1)?,
                slack: signed("--slack", 0)?,
                budget: uint("--budget", 80)?,
                min_flips: uint("--min-flips", 1)?,
                singles: uint("--cap", 8)?,
                doubles: uint("--steps", 0)?,
                policy: uint("--mask", 0)?,
                cfg,
            };
            let run = if kind == "carriers" {
                routes::carriers
            } else {
                routes::sweep
            };
            let (h, n) = run(&trace, c, &starts, jobs)?;
            (h, n.json())
        } else if kind != "transfer" {
            let c = sutro_fragment::ports::Options {
                width,
                incoming: sutro_fragment::ports::Incoming {
                    choices: uint("--reassign", 0)?,
                    radius: uint("--delta", 2)?,
                    changes: uint("--cap", 4)?,
                    slack: signed("--slack", 2)?,
                    ..Default::default()
                },
                gap: uint("--gap", 0)?,
                right: uint("--right", width)?.clamp(1, 32),
                mask: uint("--mask", 3)?,
                discounted: has("--discounted"),
                alternatives: uint("--steps", 2)?,
                cfg,
            };
            if kind == "release" {
                let filter = if has("--at") {
                    Some(uint("--at", 0)?)
                } else {
                    None
                };
                let (h, n, count) = sutro_fragment::ports::releases::sweep(
                    &trace,
                    c,
                    uint("--far", 64)?,
                    skip,
                    limit,
                    filter,
                    jobs,
                )?;
                requested = count;
                (h, n.json())
            } else {
                let (h, n) = sutro_fragment::ports::sweep(&trace, c, &starts, jobs)?;
                (h, n.json())
            }
        } else {
            let (h, n) = transfer::sweep(&trace, opts, &starts, jobs)?;
            (h, n.json())
        };
        let strict = hits.iter().filter(|h| h.gain > 0).count();
        if detail {
            for hit in &hits {
                println!("{}", hit.details)
            }
        }
        let result = transfer::pack(&p, hits)?;
        let after = result.as_ref().map_or(score, |r| r.0.score());
        let ir = result.as_ref().map(|r| r.0.emit()).transpose()?;
        let edits = result.map_or_else(|| json!([]), |r| r.1);
        let seconds = t0.elapsed().as_secs_f64();
        let mut receipt = json!(null);
        if let Some(ir) = &ir {
            if submit {
                let note=format!("Resynthesize product windows with {kind}. Width {width}, beam {}, seed {}. Cost {score} to {after}",cfg.width,cfg.seed);
                let r = store
                    .as_mut()
                    .unwrap()
                    .submit(ir, &digest, LANE, &note, seconds)?;
                receipt = json!({"status":r.status,"seq":r.seq,"previous":r.previous,"verify_s":r.verify_s});
            }
            if has("--out") {
                std::fs::write(get("--out", ""), ir).map_err(|e| e.to_string())?
            }
        }
        println!(
            "{}",
            json!({"args":args,"parent":digest,"before":score,
            "requested":requested,"counts":counts,"strict":strict,"edits":edits,"score":after,
            "child":ir.as_ref().map(|v|sha256(v)),"seconds":seconds,"receipt":receipt})
        );
        return Ok(());
    }
    if kind == "pair" {
        use sutro_fragment::pair::{self, Counts, Options, Win};
        let opts = Options {
            width,
            right: uint("--right", width)?.clamp(1, 32),
            gap: uint("--gap", 2)?,
            far: uint("--far", 700)?,
            cap: uint("--cap", 8)?.clamp(1, 31),
            mask: uint("--mask", 15)?,
            slack: signed("--slack", 2)?,
            steps: uint("--steps", 1)?.max(1),
            delta: uint("--delta", 2)?,
        };
        let starts = trace
            .regions("run", width, stride)
            .into_iter()
            .skip(skip)
            .take(limit)
            .collect::<Vec<_>>();
        let next = AtomicUsize::new(0);
        let mut counts = Counts::default();
        let mut hits = vec![];
        std::thread::scope(|s| {
            let run = || -> Result<_, String> {
                let mut counts = Counts::default();
                let mut result = vec![];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= starts.len() {
                        break;
                    }
                    let wins = pair::search_one(&trace, starts[i].0, opts, cfg, &mut counts)?;
                    result.extend(wins);
                }
                Ok((counts, result))
            };
            let pool = (0..jobs).map(|_| s.spawn(run)).collect::<Vec<_>>();
            for h in pool {
                let (c, r) = h.join().unwrap()?;
                counts.add(c);
                hits.extend(r)
            }
            Ok::<_, String>(())
        })?;
        // Tie-break on the edit itself. Adding diagnostics about beam
        // work or product labels must not change the selected schedule.
        hits.sort_by_cached_key(|x| {
            let mut action = x.details.clone();
            if let Some(fields) = action.as_object_mut() {
                fields.retain(|key, _| {
                    matches!(
                        key.as_str(),
                        "earlier"
                            | "gain"
                            | "gains"
                            | "linked"
                            | "prices"
                            | "products"
                            | "transfer"
                            | "windows"
                    )
                });
            }
            (
                std::cmp::Reverse(x.gain()),
                x.l.lo,
                x.r.lo,
                action.to_string(),
            )
        });
        let mut keep: Vec<&Win> = vec![];
        let mut edits = vec![];
        for z in &hits {
            if detail {
                println!("{}", z.details)
            }
            if z.gain() <= 0 && !has("--ties") {
                continue;
            }
            if keep.iter().all(|q| q.l.lo >= z.r.hi || q.r.hi <= z.l.lo) {
                keep.push(z);
                edits.push(&z.details);
            }
        }
        let child = if keep.is_empty() {
            None
        } else {
            Some(apply(
                &p,
                keep.into_iter().flat_map(|x| [&x.l, &x.r]).collect(),
            )?)
        };
        let final_score = child.as_ref().map(Program::score).unwrap_or(score);
        let ir = child.map(|p| p.emit()).transpose()?;
        let elapsed = t0.elapsed().as_secs_f64();
        let mut receipt = json!(null);
        if let Some(ref ir) = ir {
            if submit {
                let note=format!("Replan {} pairs of disjoint fragments, including the prices of shared values and earlier or later additions. Widths {width} and {}, beam {}, seed {}. Cost {} to {}",edits.len(),opts.right,cfg.width,cfg.seed,score,final_score);
                let r = store
                    .as_mut()
                    .unwrap()
                    .submit(ir, &digest, LANE, &note, elapsed)?;
                receipt = json!({"status":r.status,"seq":r.seq,"previous":r.previous,"verify_s":r.verify_s});
            }
            if has("--out") {
                std::fs::write(get("--out", ""), ir).map_err(|e| e.to_string())?
            }
        }
        println!(
            "{}",
            json!({"args":args,"parent":digest,"before":score,"requested":starts.len(),"counts":counts.json(),
            "strict":hits.iter().filter(|x|x.gain()>0).count(),"edits":edits,"score":final_score,
            "child":ir.as_ref().map(|v|sha256(v)),"seconds":elapsed,"receipt":receipt})
        );
        return Ok(());
    }
    let split = kind == "disjoint";
    let gap = uint("--gap", 4)?;
    let right = uint("--right", width)?.clamp(1, 32);
    let cuts = uint("--mask", 3)?;
    let span = if split {
        if width + right > 32 || !(1..=4096).contains(&gap) {
            return Err("disjoint widths must add to at most 32 with a gap in 1..4096".into());
        }
        width + gap + right
    } else {
        width
    };
    let mut regions = trace.regions(if split { "run" } else { &kind }, span, stride);
    if has("--at") {
        let a = uint("--at", 0)?;
        regions = vec![(a, a.saturating_add(span))]
    }
    let regions = regions
        .into_iter()
        .skip(skip)
        .take(limit)
        .collect::<Vec<_>>();
    let next = AtomicUsize::new(0);
    let mut result = std::thread::scope(|s| {
        let run = || -> Result<_, String> {
            let mut rows = vec![];
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= regions.len() {
                    break;
                }
                let (a, b) = regions[i];
                let f = if split {
                    trace.disjoint(a, width, gap, right, cuts, cfg.mode)
                } else {
                    trace.extract_with(a, b, cfg.mode)
                };
                let Some(f) = f else {
                    continue;
                };
                let (patch, stats) = solve(&f, cfg)?;
                let mut row = if detail {
                    json!({"index":i+skip,"products":[a,b],"region":[f.lo,f.hi],"base":f.base,"bill":f.bill,
                    "delta":f.bill-f.base,"bounds":(cfg.mode & sutro_fragment::reserve::RESERVE != 0).then(||sutro_fragment::reserve::bounds(&f)),
                    "joint":(cfg.mode & sutro_fragment::reserve::JOINT_BOUND != 0).then(||sutro_fragment::reserve::joint(&f)),
                    "gain":patch.as_ref().map(|p|p.gain),"expanded":stats.expanded,"generated":stats.generated,
                    "limited":stats.limited,"completed":stats.completed})
                } else {
                    json!(null)
                };
                if detail && split {
                    row["fixed"] = json!(f.fixed_region());
                    row["order"] = json!(patch.as_ref().map(|p| &p.order));
                    row["recolored"] = json!(patch.as_ref().map(|p| &p.recolored));
                }
                rows.push((i, patch, stats, row));
            }
            Ok(rows)
        };
        let pool = (0..jobs).map(|_| s.spawn(run)).collect::<Vec<_>>();
        let mut rows = vec![];
        for h in pool {
            rows.extend(h.join().unwrap()?)
        }
        Ok::<_, String>(rows)
    })?;
    result.sort_by_key(|r| r.0);
    let mut counts = Stats::default();
    let mut hits = vec![];
    for (i, p, s, row) in &result {
        counts.add(*s);
        if detail {
            println!("{row}")
        }
        if let Some(p) = p {
            hits.push((*i, p))
        }
    }
    let strict = hits.iter().filter(|(_, r)| r.gain > 0).count();
    hits.sort_by_key(|(i, p)| (std::cmp::Reverse(p.gain), *i));
    let mut keep: Vec<&Patch> = vec![];
    let mut edits = vec![];
    for &(i, p) in &hits {
        if p.gain <= 0 && !has("--ties") {
            continue;
        }
        if keep.iter().all(|q| q.lo >= p.hi || q.hi <= p.lo) {
            keep.push(p);
            edits.push((i + skip, p.lo, p.hi, p.gain));
        }
    }
    let child = if keep.is_empty() {
        None
    } else {
        Some(apply(&p, keep)?)
    };
    let final_score = child.as_ref().map(Program::score).unwrap_or(score);
    let ir = child.map(|p| p.emit()).transpose()?;
    let elapsed = t0.elapsed().as_secs_f64();
    let mut receipt = json!(null);
    if let Some(ref ir) = ir {
        if submit {
            let note=format!("Replan {} {kind} fragments with one product per move. Beam {}, span {}, seed {}. Cost {} to {}",edits.len(),cfg.width,cfg.span,cfg.seed,score,final_score);
            let r = store
                .as_mut()
                .unwrap()
                .submit(ir, &digest, LANE, &note, elapsed)?;
            receipt =
                json!({"status":r.status,"seq":r.seq,"previous":r.previous,"verify_s":r.verify_s});
        }
        if has("--out") {
            std::fs::write(get("--out", ""), ir).map_err(|e| e.to_string())?
        }
    }
    println!(
        "{}",
        json!({"args":args,"parent":digest,"before":score,"requested":regions.len(),"searched":result.len(),
        "expanded":counts.expanded,"generated":counts.generated,"limited_layers":counts.limited,"complete_paths":counts.completed,
        "hits":hits.len(),"strict":strict,"edits":edits,"score":final_score,
        "child":ir.as_ref().map(|v|sha256(v)),"seconds":elapsed,"receipt":receipt})
    );
    Ok(())
}
