//! Run sparse edits with equal-price alternatives. Larger continuous
//! follow-ups concentrate on changed product charges or on the last two
//! uses of inputs where a cheap staging copy could now be possible.
use super::*;
use std::cmp::Reverse;
use sutro16::{
    attribution::{analyze, UNIT},
    flow, sha256,
};

pub struct Params {
    pub mix: mix::Batch,
    pub steps: usize,
    pub follow: usize,
    pub physical: bool,
    pub full: usize,
    pub polish: usize,
    pub finish: String,
    pub low: usize,
    pub high: usize,
    pub beam: usize,
    pub span: usize,
    pub forks: bool,
    pub delay: u8,
    pub mode: usize,
    pub flow: usize,
    pub vary: bool,
    pub control: String,
    pub band: (usize, usize),
    pub record: bool,
    pub trace: bool,
}
fn shift(q: &mut Program, budget: usize, r: &mut Rng) -> Result<usize, String> {
    if budget == 0 {
        return Ok(0);
    }
    let mut pairs = vec![];
    for _ in 0..=r.draw(budget) {
        let z = r.pick(&[1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10]);
        pairs.push((z, z + 1 + r.draw(2)))
    }
    let flips = flow::walk(q, &pairs, 1 + r.draw(15), |n| r.draw(n))?;
    Ok(flips.iter().map(|x| x.2).sum())
}
type Probe = (usize, usize, u64, i32);
fn plan(
    old: &Program,
    new: &Program,
    opts: &Options,
    params: &Params,
    r: &mut Rng,
) -> Result<Vec<Probe>, String> {
    let mut requests = vec![];
    if params.follow == 0 {
        return Ok(requests);
    }
    let mut anchors = vec![];
    let min = params.low;
    let max = params.high;
    let (begin, end) = params.band;
    if params.control != "uniform" {
        let tr = Trace::staged(new)?;
        let ix = Index::new(&tr);
        let mut affected = vec![0; 4097];
        if params.physical && params.control != "charge" {
            for (i, w) in impact::scores(old, new).into_iter().enumerate() {
                affected[i + 1] = affected[i] + usize::from(w != 0);
                if w > 0 {
                    anchors.push((i, i + 1, w))
                }
            }
        } else {
            let old_charge = analyze(old)?;
            let charge = analyze(new)?;
            let mut moved = vec![0; 4096];
            for (i, &j) in tr.slots.iter().enumerate() {
                let tag = tr.tags[N + j];
                let h = ((tag >> 16) * 16 + tag.trailing_zeros()) as usize;
                let a = old_charge.terms[h];
                let b = charge.terms[h];
                affected[i + 1] = affected[i] + usize::from(a != b);
                if a == b {
                    continue;
                }
                let raw =
                    (b[..4].iter().sum::<u64>() as i64 - a[..4].iter().sum::<u64>() as i64).max(0);
                let sum =
                    (b[4..].iter().sum::<u64>() as i64 - a[4..].iter().sum::<u64>() as i64).max(0);
                moved[i] = (raw * 5 + sum * 4) / UNIT as i64 + 1;
                anchors.push((i, i + 1, moved[i] as usize));
            }
        }
        let a = Args {
            width: 0,
            count: usize::MAX,
            from: 0,
            to: 4096,
            tries: 1,
            arm: String::new(),
            route: String::new(),
            distance: 0,
            cfg: crate::solve::Settings {
                beam: 1,
                extra: -1,
                choices: 1,
                jitter: 0,
                pressure: 0,
                seed: 0,
            },
            contracts: 0,
            allowance: 0,
            reroute: 0,
        };
        let filter = Options {
            kind: "all".into(),
            depth: 2,
            gap: max,
            min_tier: 3,
            shuffle: false,
            ..opts.clone()
        };
        for t in targets::Target::all(&tr, &ix, &a, &filter) {
            let changed = affected[(t.last + 4).min(4096)] - affected[t.first.saturating_sub(4)];
            if changed == 0 {
                continue;
            }
            let weight =
                t.benefit.max(1) as usize * 8 + changed.min(6) + usize::from(t.kind != "mm") * 3;
            anchors.push((t.first, t.last, weight));
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut schedule = vec![];
    for _ in 0..3 {
        for &(start, stop, w) in &anchors {
            let width = (min + r.draw(max + 1 - min)).max(stop - start);
            let slack = width - (stop - start);
            if start < begin || stop > end {
                continue;
            }
            let i = start
                .saturating_sub(r.draw(slack + 1))
                .clamp(begin, end - width);
            if !super::targets::intersects(i, i + width, opts) && seen.insert((i, width)) {
                schedule.push((Reverse(w * (1 + r.draw(20))), r.next(), i, width));
            }
        }
        if schedule.len() >= params.follow * 2 {
            break;
        }
    }
    // A matched blind control uses the recorded list. The independently
    // shuffled control uses fresh unconditioned starts of the same count.
    if schedule.len() < params.follow {
        for _ in 0..4 * params.follow {
            let width = min + r.draw(max + 1 - min);
            let i = begin + r.draw(end + 1 - begin - width);
            if !super::targets::intersects(i, i + width, opts) && seen.insert((i, width)) {
                schedule.push((Reverse(0), r.next(), i, width));
                if schedule.len() == params.follow {
                    break;
                }
            }
        }
    }
    schedule.sort_unstable();
    for (_, _, i, width) in schedule.into_iter().take(params.follow) {
        requests.push((i, width, r.next(), r.pick(&[15, 30, 45, 63, 90])))
    }
    Ok(requests)
}

pub fn search(
    p: &Program,
    args: &Args,
    c: &Options,
    opts: &Params,
    scan: &[Value],
) -> Result<(ResultSet, Option<Program>), String> {
    if opts.low == 0
        || opts.band.1 > 4096
        || opts.band.1.saturating_sub(opts.band.0) < opts.high
        || opts.high > 24
        || opts.low > opts.high
        || opts.beam == 0
        || ![
            "normal",
            "base",
            "flow",
            "noflow",
            "uniform",
            "static",
            "fixed",
            "tiers",
            "nomobile",
            "nodonor",
            "randomize",
            "noalias",
            "nodefer",
            "nofreeze",
            "noroutes",
            "identity",
            "locked",
            "direct-sums",
            "nopool",
            "nosplit",
            "charge",
            "nopolish",
            "fixed-k",
            "nodebt",
            "plain",
            "nofull",
        ]
        .contains(&opts.control.as_str())
    {
        return Err("invalid sparse walk parameters".into());
    }
    let mut q = p.clone();
    let mut root = Rng(args.cfg.seed);
    let mut log = vec![];
    let mut queries = 0;
    let mut done = 0;
    let mut accepted = 0;
    let mut follow = 0;
    let mut loans = 0;
    let mut paid = 0;
    let mut exchanges = 0;
    let mut bridge = None;
    let mut result = json!({});
    for i in 0..opts.steps {
        done += 1;
        let mut r = Rng(root.next());
        let mut a = args.clone();
        let mut local = c.clone();
        a.cfg.seed = r.next();
        if opts.control == "plain" {
            local.gates.plain = true
        }
        if opts.control == "nodebt" {
            local.debt = 0
        }
        a.cfg.extra = local.debt as i32;
        if opts.vary {
            a.cfg.jitter = r.pick(&[18, 46, 74, 129, 195]);
            a.cfg.pressure = r.pick(&[0, 16, 30, 45, 72]);
            local.active = c.active.saturating_sub(r.draw(3)).max(2);
            local.radius = c.radius.saturating_sub(r.draw(4));
            local.guide = r.pick(&[45, 74, 92, 115]);
        }
        if opts.control == "nodonor" {
            local.slab.weight = 0;
        }
        if opts.control == "randomize" {
            local.shuffle = true;
        }
        if opts.control == "noalias" {
            local.profile.aliases = 0;
        }
        if opts.control == "nodefer" {
            local.defer = 0;
        }
        if opts.control == "nofreeze" {
            local.freeze = 0;
        }
        if opts.control == "noroutes" {
            local.bridges = 0;
        }
        if opts.control == "identity" {
            local.switches.identity = true;
        }
        if opts.control == "locked" {
            local.switches.locked = true;
        }
        if opts.control == "direct-sums" {
            local.relays = 0;
            local.exact_relays = true;
            local.internal = false;
        }
        if opts.control == "nopool" {
            local.pool.count = 0;
        }
        if opts.control == "fixed-k" {
            local.inner.fixed = true;
            local.inner.min = 0;
        }
        if opts.control == "nosplit" {
            local.switches.relay = 0;
            local.switches.force = false;
        }
        if opts.control == "static" {
            local.detach = 0
        }
        if opts.control == "tiers" {
            local.profile = profile::Params::default();
        }
        if opts.control == "nomobile" {
            local.mobile = 0;
        }
        if opts.control == "fixed" {
            local.lock = true
        }
        let mut sr = Rng(r.next());
        let mut fr = Rng(r.next());
        let (sweep, precursor) = if matches!(opts.control.as_str(), "base" | "flow") {
            (
                ResultSet {
                    q: q.clone(),
                    data: Value::Null,
                    details: Value::Null,
                    changed: false,
                },
                None,
            )
        } else {
            opts.mix.run(&q, &a, &local, i)?
        };
        queries += sweep.data["search"]["calls"].as_u64().unwrap_or(0);
        accepted += sweep.data["accepted"].as_u64().unwrap_or(0);
        let mut stage = sweep.q;
        let before_flow = stage.score();
        if before_flow < q.score() {
            let prior = precursor.as_ref().unwrap_or(&q);
            if prior != p {
                result["intermediate"] = json!(sha256(&prior.emit()?));
                bridge = Some(prior.clone());
            }
        }
        if opts.full > 0 && opts.control != "nofull" && before_flow >= q.score() {
            let original = stage.clone();
            let stats = flow::improve(&mut stage, 1, 24, opts.full)?;
            if stage.score() < q.score() && original != *p {
                result["cycles"] = json!(stats.savings);
                result["intermediate"] = json!(sha256(&original.emit()?));
                bridge = Some(original);
            }
        }
        let changes =
            if stage.score() == q.score() && !matches!(opts.control.as_str(), "base" | "noflow") {
                shift(&mut stage, opts.flow, &mut sr)?
            } else {
                0
            };
        exchanges += changes;
        let stage_score = stage.score();
        let allowance = stage_score.saturating_sub(q.score());
        if allowance > local.debt {
            return Err("sparse step exceeded temporary cost limit".into());
        }
        loans += usize::from(allowance > 0);
        let requests: Vec<Probe> = if !scan.is_empty() && opts.control != "uniform" {
            serde_json::from_value(scan.get(i).ok_or("short sparse scan")?["plan"].clone())
                .map_err(|e| e.to_string())?
        } else if stage_score < q.score() {
            vec![]
        } else {
            plan(&q, &stage, &local, opts, &mut fr)?
        };
        let mut new = None;
        let mut hit = Value::Null;
        let mut checked = 0;
        if stage_score >= q.score() && opts.polish > 0 && opts.control != "nopolish" {
            let mut profile = local.clone();
            profile.kind = opts.finish.clone();
            profile.focus = impact::scores(&q, &stage);
            profile.first = allowance == 0;
            profile.debt = 0;
            profile.manual.clear();
            let mut arm = a.clone();
            arm.cfg.extra = -1;
            arm.cfg.seed = r.next();
            arm.count = opts.polish;
            let polish = super::search(&stage, &arm, &profile)?;
            queries += polish.data["search"]["calls"].as_u64().unwrap_or(0);
            if polish.q.score() < stage_score && polish.q.score() <= q.score() && polish.q != q {
                hit = json!({"kind":profile.kind,"seed":arm.cfg.seed,"patch":polish.details});
                new = Some(polish.q);
            }
        }
        if stage_score >= q.score()
            && !requests.is_empty()
            && new.as_ref().is_none_or(|x| x.score() >= q.score())
        {
            let tr = sutro_fragment::Trace::new(&stage)?
                .with_late_exports(true)
                .with_forks(opts.forks)
                .with_delay(opts.delay);
            let mut candidates = vec![];
            for &(j, w, seed, pressure) in &requests {
                if j >= 4096
                    || w > 24
                    || j + w > 4096
                    || super::targets::intersects(j, j + w, &local)
                {
                    return Err("unavailable sparse probe".into());
                }
                let Some(f) = tr.extract_with(j, j + w, opts.mode) else {
                    continue;
                };
                let cfg = sutro_fragment::Config {
                    seed,
                    pressure,
                    width: opts.beam,
                    span: opts.span,
                    mode: opts.mode,
                    extra: -1,
                    choices: a.cfg.choices,
                    ..Default::default()
                };
                checked += 1;
                let Some(x) = sutro_fragment::solve(&f, cfg)?.0 else {
                    continue;
                };
                let receipt = json!({"at":j,"width":w,"seed":seed,"pressure":pressure,"gain":x.gain,"order":x.order});
                if x.gain > allowance as i32 {
                    hit = receipt;
                    new = Some(sutro_fragment::apply(&stage, vec![&x])?);
                    break;
                }
                if new.is_none() && x.gain == allowance as i32 {
                    let child = sutro_fragment::apply(&stage, vec![&x])?;
                    if child != q {
                        hit = receipt.clone();
                        new = Some(child)
                    }
                }
                let mut both = false;
                for (prev, details) in &candidates {
                    let before: &sutro_fragment::Patch = prev;
                    if before.lo < x.hi && x.lo < before.hi
                        || before.gain + x.gain <= allowance as i32
                    {
                        continue;
                    }
                    if let Ok(child) = sutro_fragment::apply(&stage, vec![before, &x]) {
                        hit = json!({"both":[details,receipt]});
                        new = Some(child);
                        both = true;
                        break;
                    }
                }
                if both {
                    break;
                }
                candidates.push((x, receipt));
            }
        }
        follow += checked;
        if opts.record {
            log.push(json!({"step":done,"seed":a.cfg.seed,"detachment":local.detach,"radius":local.radius,"active":local.active,
              "parent":sha256(&q.emit()?),"sweep":sweep.data,"regions":opts.trace.then_some(&sweep.details),"changed":changes,
              "stage":sha256(&stage.emit()?),"score":stage_score,"plan":requests,"tested":checked,"hit":hit}));
        }
        if let Some(child) = new {
            if child.score() >= stage_score {
                return Err("sparse follow-up did not save".into());
            }
            if child.score() == q.score() {
                paid += 1;
                q = child;
                continue;
            }
            if child.score() > q.score() {
                return Err("repair overspent temporary budget".into());
            }
            if stage.emit()? != p.emit()? {
                result["intermediate"] = json!(sha256(&stage.emit()?));
                bridge = Some(stage);
            }
            q = child;
            result["repair"] = hit;
            break;
        } else if allowance == 0 {
            q = stage;
            if q.score() < p.score() {
                result["direct"] =
                    json!({"before_flow":before_flow,"score":stage_score,"edits":sweep.details});
                break;
            }
        }
    }
    result["steps"] = json!(done);
    if c.debt > 0 {
        result["borrowed"] = json!(loans);
        result["repaid"] = json!(paid)
    }
    result["follow"] = json!(follow);
    result["accepted"] = json!(accepted);
    result["queries"] = json!(queries);
    result["changes"] = json!(exchanges);
    Ok((
        ResultSet {
            q,
            data: result,
            details: Value::Array(log),
            changed: true,
        },
        bridge,
    ))
}
