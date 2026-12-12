//! Combine neutral transfers with interval exchanges and strict repairs.
//! Persist a scan plan so a different arm can try exactly the same cuts.
use crate::carrier::Cache;
use crate::emit::{apply, Edit};
use crate::model::{Mode, Order, Pattern};
use crate::solve::{Engine, Settings};
use crate::sweep::{select, sweep_cached, Args, ResultSet, Rng};
use crate::trace::Trace;
use crate::{sym, twins, N};
use serde_json::{json, Value};
use std::cmp::Reverse;
use sutro16::{
    attribution::{analyze, UNIT},
    flow, sha256, Program,
};

#[derive(Clone, Debug)]
pub struct Walk {
    pub steps: usize,
    pub follow: usize,
    pub funded: usize,
    pub fresh: usize,
    pub affinity: i32,
    pub remix: usize,
    pub trim: bool,
    pub every: usize,
    pub debt: i32,
    pub size: usize,
    pub beam: usize,
    pub budget: usize,
    pub focus: usize,
    pub span: usize,
    pub control: String,
    pub record: bool,
    pub trace: bool,
    pub windows: Vec<Option<usize>>,
    pub shifts: Vec<Vec<[usize; 2]>>,
    pub last: Option<usize>,
    pub fragment: bool,
    pub forks: bool,
    pub delay: u8,
    pub low: usize,
    pub high: usize,
    pub full: usize,
    pub symmetry: sym::Options,
    pub twin: twins::Config,
    pub rotate: usize,
    pub swap: usize,
    pub blend: bool,
}
fn starts(
    old: &Program,
    tr: &Trace<'_>,
    w: usize,
    opts: &Walk,
    r: &mut Rng,
) -> Result<Vec<usize>, String> {
    let limit = tr.slots.len() + 1 - w;
    if opts.control == "uniform" {
        let mut list = (0..limit).collect::<Vec<_>>();
        r.shuffle(&mut list);
        list.truncate(opts.follow);
        list.sort_unstable();
        return Ok(list);
    }
    let a = analyze(old)?;
    let b = analyze(tr.p)?;
    let mut key = vec![];
    for (i, &op) in tr.slots.iter().enumerate() {
        let tag = tr.tags[op + N];
        let j = ((tag >> 16) * 16 + tag.trailing_zeros()) as usize;
        let before = a.terms[j];
        let after = b.terms[j];
        if before == after && a.ticks[j] == b.ticks[j] {
            continue;
        }
        let sum = |x: &[u64]| x.iter().sum::<u64>() as i64;
        let total = sum(&after) - sum(&before);
        let bump = match opts.focus {
            1 => sum(&after[..4]) - sum(&before[..4]),
            2 => sum(&after[4..]) - sum(&before[4..]),
            3 => after
                .iter()
                .zip(before)
                .map(|(&x, y)| x.saturating_sub(y))
                .sum::<u64>() as i64,
            4 => total.abs(),
            5 => sum(&after[..2]) - sum(&before[..2]),
            _ => total,
        }
        .max(0);
        key.push((
            Reverse((1 + bump * 100 / UNIT as i64) * (1 + r.draw(4) as i64)),
            r.next(),
            i,
        ));
    }
    key.sort_unstable();
    let mut out = vec![];
    let mut used = vec![false; limit];
    for pass in 0..3 {
        for &(_, _, i) in &key {
            if out.len() >= opts.follow {
                break;
            }
            let pos = i.saturating_sub(r.draw(w)).min(limit - 1);
            if used[pos]
                || pass == 0
                    && used[pos.saturating_sub(w / 3)..(pos + w / 3 + 1).min(limit)]
                        .iter()
                        .any(|&v| v)
            {
                continue;
            }
            used[pos] = true;
            out.push(pos);
        }
    }
    out.sort_unstable();
    Ok(out)
}

fn rotate(q: &mut Program, budget: usize, r: &mut Rng) -> Result<usize, String> {
    let mut pairs = vec![];
    if budget == 0 {
        return Ok(0);
    }
    for _ in 0..=r.draw(budget) {
        let z = r.pick(&[1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        pairs.push((z, z + 1 + r.draw(2)))
    }
    let flips = flow::walk(q, &pairs, 1 + r.draw(20), |n| r.draw(n))?;
    Ok(flips.iter().map(|x| x.2).sum())
}

fn repair(
    tr: &Trace<'_>,
    cache: &mut Cache,
    engine: &mut Engine,
    positions: &[usize],
    w: usize,
    span: usize,
    cfg: Settings,
) -> Result<Vec<Edit>, String> {
    let mut candidates = vec![];
    for &j in positions {
        let Some(t) = tr.extract(j, w, cache) else {
            continue;
        };
        let pat = Pattern::from(&t);
        let mut order = Order::new(&t, &pat, j, Mode::Any);
        if span > 0 && span < w {
            for (i, (_, bits)) in order.steps.iter_mut().enumerate() {
                let left = i.saturating_sub(span);
                let right = (i + span + 1).min(w);
                *bits = ((1u32 << right) - 1) ^ ((1u32 << left) - 1)
            }
        }
        if let Some(plan) = engine.search(
            &t,
            &order,
            Settings {
                seed: cfg.seed ^ j as u64,
                ..cfg
            },
        ) {
            candidates.push((Edit::new(&t, &plan)?, 0));
        }
    }
    Ok(select(candidates))
}

fn fragments(
    p: &Program,
    opts: &Walk,
    stats: &mut crate::solve::Stats,
    positions: &[usize],
    size: usize,
    cfg: Settings,
) -> Result<(Program, Vec<Value>), String> {
    let tr = sutro_fragment::Trace::new(p)?
        .with_late_exports(true)
        .with_forks(opts.forks)
        .with_delay(opts.delay);
    let mut patches = vec![];
    let mut desc = vec![];
    let mut last = 0;
    for &pos in positions {
        let Some(f) = tr.extract(pos, pos + size) else {
            continue;
        };
        if f.lo < last {
            continue;
        }
        let settings = sutro_fragment::Config {
            width: cfg.beam,
            span: opts.span,
            choices: cfg.choices,
            jitter: cfg.jitter,
            seed: cfg.seed ^ pos as u64,
            extra: -1,
            pressure: cfg.pressure,
            ..Default::default()
        };
        let (patch, work) = sutro_fragment::solve(&f, settings)?;
        stats.queries += 1;
        stats.generated += work.generated;
        stats.expanded += work.expanded;
        stats.cuts += work.limited;
        if let Some(x) = patch {
            stats.finishes += 1;
            stats.records += 1;
            last = x.hi;
            desc.push(json!({"at":pos,"lo":x.lo,"hi":x.hi,"products":x.order,"saving":x.gain}));
            patches.push(x)
        }
    }
    let q = if patches.is_empty() {
        p.clone()
    } else {
        sutro_fragment::apply(p, patches.iter().collect())?
    };
    Ok((q, desc))
}
pub struct ResultWalk {
    pub q: Program,
    pub data: Value,
    pub log: Vec<Value>,
}
pub fn walk(p: &Program, args: &Args, opts: &Walk, scan: &[Value]) -> Result<ResultWalk, String> {
    let mut cache = Cache::default();
    let mut engine = Engine::default();
    let mut q = p.clone();
    let mut steps = 0;
    let mut moved = 0;
    let mut flips = 0;
    let mut fresh = 0;
    let mut memory = crate::fresh::History::default();
    let mut recombined = 0;
    let mut prepaid = 0;
    let mut history = std::collections::VecDeque::new();
    let mut rotations = 0;
    let mut paired = 0;
    let mut probed = 0;
    let mut log = vec![];
    let mut wins = vec![];
    let mut rnd = Rng(args.cfg.seed);
    for i in 0..opts.steps {
        steps += 1;
        let mut r = Rng(rnd.next());
        let mut a = args.clone();
        a.cfg.extra = 0;
        a.cfg.seed = r.next();
        a.cfg.jitter = r.pick(&[24, 78, 129, 220]);
        a.cfg.pressure = r.pick(&[18, 30, 45, 63, 90]);
        a.width = a.width.saturating_sub(r.draw(3)).max(4);
        let mut skip_window = false;
        if let Some(window) = opts.windows.get(i) {
            if let Some(j) = window {
                a.from = *j;
                a.to = j + 1
            } else {
                skip_window = true
            }
        }
        let mut prng = Rng(r.next());
        let mut trng = Rng(r.next());
        let size = if opts.size > 0 {
            opts.size
        } else {
            opts.low + r.draw(1 + opts.high - opts.low)
        };
        let cfg = Settings {
            beam: opts.beam,
            choices: args.cfg.choices,
            extra: -1,
            jitter: 22,
            pressure: r.pick(&[20, 40, 60, 90]),
            seed: r.next(),
        };
        if opts.fresh > 0 {
            memory.remember(&q)?;
        }
        let novelty = opts.fresh > 0 && i % opts.fresh == 0;
        let pair_step = opts.rotate > 0 && i % opts.rotate == 0;
        let turn = opts.swap > 0 && i % opts.swap == 0;
        let transplant = opts.remix > 0 && !history.is_empty() && (i + 1) % opts.remix == 0;
        let result = if matches!(opts.control.as_str(), "base" | "flow" | "nodonor")
            || transplant && opts.control == "noremix"
            || novelty && opts.control == "nofresh" && !transplant
            || skip_window
            || (turn || pair_step) && !opts.blend
        {
            ResultSet {
                q: q.clone(),
                edits: vec![],
                data: Value::Null,
            }
        } else if transplant {
            // Harvest a past trajectory only on the chosen run's branch.
            // Recombination needs no growing external list of ancestors.
            let mut rng = Rng(a.cfg.seed);
            let d = rng.draw(history.len());
            let mut g = a.clone();
            let span = g.to.saturating_sub(g.from);
            if g.count < span {
                g.from += rng.draw(span - g.count + 1);
                g.to = g.from + g.count;
            }
            let source: &Program = &history[d];
            let foreign = (sha256(&source.emit()?), source.clone());
            let config = crate::graft::Options {
                min_width: 3,
                trim: opts.trim,
                only_direct: false,
                same_keys: false,
            };
            let x = crate::graft::search(&q, &[foreign], &g, config)?;
            recombined += x.edits.len();
            x
        } else if novelty {
            let x = memory.choose(&q, &a, opts)?;
            fresh += x.data["fresh"].as_u64().unwrap() as usize;
            x
        } else if opts.funded > 0 && i % opts.every == 0 {
            crate::vault::funded(&q, &a, &mut cache, opts)?
        } else {
            sweep_cached(&q, &a, &mut cache)?
        };
        prepaid += result.data["probes"].as_u64().unwrap_or(0);
        let mut next = result.q;
        moved += result.edits.len();
        let mut twins = Value::Null;
        if pair_step && !matches!(opts.control.as_str(), "base" | "flow" | "notwins") {
            let c = twins::Config {
                seed: a.cfg.seed,
                strict: false,
                ..opts.twin
            };
            let x = twins::search(&next, c)?;
            paired += x.changes.len();
            twins = x.data;
            if opts.trace {
                twins["accepted"] = json!(x.changes);
            }
            next = x.q;
        }
        let mut swap = Value::Null;
        if turn && !matches!(opts.control.as_str(), "base" | "flow" | "noswap") {
            let x = sym::search(&next, opts.symmetry, &mut r, false)?;
            rotations += x.changes.len();
            swap = x.data;
            next = x.q;
        }
        let prices = opts.trace.then(|| next.tiers.clone());
        let changed = if let Some(edits) = opts.shifts.get(i) {
            let tags = next.tags()?;
            let old = next.score();
            let mut deltas = 0;
            for &[tag, z] in edits {
                let mut ids = tags.iter().enumerate().filter(|(_, x)| **x as usize == tag);
                let id = ids
                    .next()
                    .ok_or_else(|| format!("missing tag {tag} in step {steps}"))?
                    .0;
                if ids.next().is_some() || !(1..crate::K).contains(&z) {
                    return Err("ambiguous tag or invalid tier".into());
                }
                deltas += usize::from(next.tiers[id] != z);
                next.tiers[id] = z
            }
            if next.score() != old {
                return Err(format!("tier changes at step {steps} must balance"));
            }
            deltas
        } else if matches!(opts.control.as_str(), "base" | "noflow") {
            0
        } else {
            rotate(&mut next, opts.budget, &mut prng)?
        };
        flips += changed;
        if opts.full > 0 && !matches!(opts.control.as_str(), "base" | "noflow") {
            flow::improve(&mut next, 1, 16, opts.full)?;
        }
        let trace = Trace::new(&next)?;
        let extra = if let Some(z) = prices {
            let live = next.lives();
            let flips = z
                .iter()
                .enumerate()
                .filter(|(i, x)| next.tiers[*i] != **x)
                .map(|(i, &x)| {
                    [
                        i,
                        x,
                        next.tiers[i],
                        live[i].0,
                        live[i].1,
                        trace.tags[i] as usize,
                        trace.slots.partition_point(|&j| j < live[i].0),
                    ]
                })
                .collect::<Vec<_>>();
            json!({"seed":a.cfg.seed,"pressure":a.cfg.pressure,"jitter":a.cfg.jitter,"repair_pressure":cfg.pressure,"repair_seed":cfg.seed,"transfers":result.edits.iter().map(|e|&e.details).collect::<Vec<_>>(),"flips":flips})
        } else {
            Value::Null
        };
        let positions = if let Some(j) = opts.last {
            if steps == opts.steps {
                vec![j]
            } else {
                vec![]
            }
        } else if scan.is_empty() || opts.control == "uniform" {
            starts(&q, &trace, size, opts, &mut trng)?
        } else {
            serde_json::from_value(scan.get(i).ok_or("short control file")?["starts"].clone())
                .map_err(|e| e.to_string())?
        };
        let before = engine.stats.queries;
        let score = next.score();
        let (child, changes) = if opts.fragment {
            fragments(&next, opts, &mut engine.stats, &positions, size, cfg)?
        } else {
            let edits = repair(
                &trace,
                &mut cache,
                &mut engine,
                &positions,
                size,
                opts.span,
                cfg,
            )?;
            let child = if edits.is_empty() {
                next
            } else {
                apply(&next, &edits)?
            };
            (
                child,
                edits.into_iter().map(|e| e.details).collect::<Vec<_>>(),
            )
        };
        let after = engine.stats.queries;
        probed += after - before;
        if opts.record {
            log.push(json!({"step":steps,"trace":extra,"width":a.width,"parent":sha256(&q.emit()?),"score":score,"postscore":child.score(),"moved":result.edits.len(),"sweep":result.data,"swap":swap,"twins":twins,"changed":changed,"attempts":after-before,"starts":positions,"repair_width":size,"edits":changes,"child":sha256(&child.emit()?)}));
        }
        if q.score() < child.score() {
            return Err("unexpected uphill step".into());
        }
        if opts.remix > 0 {
            if history.len() == 16 {
                history.pop_front();
            }
            history.push_back(q);
        }
        q = child;
        if q.score() < p.score() {
            wins.push(json!({"step":steps,"sweep":result.data["strict"],"swap":swap,"twins":twins,"after_flow":score,"after_repair":q.score(),"repairs":changes}));
            break;
        }
    }
    let data = json!({"steps":steps,"moved":moved,"transplants":recombined,"fresh":fresh,"prepaid_probes":prepaid,"rotations":rotations,"paired":paired,"flips":flips,"follow":probed,"wins":wins,"repair_stats":engine.stats.json()});
    Ok(ResultWalk { q, data, log })
}
