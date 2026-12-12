//! Price a local operation change with storage substitutions elsewhere
//! in the program. Only complete, independently checked programs leave
//! the solver. All operation indices are zero based.
mod bindings;
mod carriers;
mod elastic;
mod jump;
mod model;
mod mutate;
mod order;
mod paths;
mod prices;
mod replay;
mod roles;
mod screen;
mod supplies;
#[cfg(test)]
mod tests;
mod walk;

use prices::Prices;
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{sha256, Archive, Program};

const N: usize = 512;
const Z: usize = 32;
type Life = (usize, usize, usize);
type Bounds = (usize, usize);

#[derive(Debug)]
struct Config {
    parent: String,
    prices: Option<String>,
    probes: Vec<String>,
    stages: usize,
    jumps: usize,
    revives: usize,
    exchange: bool,
    pressure: f64,
    walk: usize,
    tandem: usize,
    follow: usize,
    width: usize,
    rounds: usize,
    flow: usize,
    after: usize,
    sites: Vec<usize>,
    minimum: usize,
    reach: usize,
    jump_kind: usize,
    per_site: usize,
    delay: usize,
    skip: usize,
    drops: bool,
    pad: usize,
    near: bool,
    span: usize,
    ordered: bool,
    paths: bool,
    screen: bool,
    rebind: bool,
    elastic: usize,
    reward: f64,
    prune: bool,
    transfers: bool,
    carriers: usize,
    carrier_credit: f64,
    trim: f64,
    rotate: bool,
    rotate_credit: f64,
    extra: usize,
    offer: Vec<usize>,
    regroup: bool,
    margin: usize,
    gain: Option<i32>,
    long: usize,
    slack: f64,
    outside: f64,
    radius: usize,
    limit: usize,
    tie: f64,
    native: bool,
    integer: bool,
    seed: i32,
    solver_seed: Option<i32>,
    nodes: i32,
    iterations: i32,
    phase: f64,
    submit: bool,
    keep: bool,
    detail: bool,
    expect: Option<String>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            parent: String::new(),
            prices: None,
            probes: vec![],
            stages: 0,
            jumps: 0,
            revives: 0,
            exchange: false,
            pressure: 0.,
            walk: 0,
            tandem: 0,
            follow: 0,
            width: 8,
            rounds: 1,
            flow: 0,
            after: 0,
            sites: vec![],
            minimum: 12,
            reach: 160,
            jump_kind: 0,
            per_site: 1,
            delay: 6,
            skip: 0,
            drops: false,
            pad: 120,
            near: false,
            span: 32,
            ordered: false,
            paths: false,
            screen: false,
            rebind: false,
            elastic: 0,
            reward: 0.,
            prune: false,
            transfers: false,
            carriers: 0,
            carrier_credit: 0.,
            trim: 0.,
            rotate: false,
            rotate_credit: 0.,
            extra: 0,
            offer: vec![],
            regroup: false,
            margin: 0,
            gain: None,
            long: 850,
            slack: 3.,
            outside: 0.,
            radius: 31,
            limit: 31,
            tie: 1e-5,
            native: false,
            integer: false,
            seed: 123,
            solver_seed: None,
            nodes: 300,
            iterations: 20000,
            phase: 0.5,
            submit: false,
            keep: false,
            detail: false,
            expect: None,
        }
    }
}
fn parse(mut args: impl Iterator<Item = String>) -> Result<Config, String> {
    let mut c = Config::default();

    while let Some(k) = args.next() {
        let mut next = || {
            args.next()
                .ok_or_else(|| format!("missing argument to {k}"))
        };
        macro_rules! read {
            () => {
                next()?.parse().map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--parent" => c.parent = next()?,
            "--prices" => c.prices = Some(next()?),
            "--pressure" => c.pressure = read!(),
            "--follow" => c.follow = read!(),
            "--tandem" => c.tandem = read!(),
            "--walk" => c.walk = read!(),
            "--width" => c.width = read!(),
            "--rounds" => c.rounds = read!(),
            "--after" => c.after = read!(),
            "--flow" => c.flow = read!(),
            "--sites" => {
                c.sites = next()?
                    .split(',')
                    .map(|x| x.parse::<usize>().map_err(|_| "invalid site"))
                    .collect::<Result<_, _>>()?;
            }
            "--exchange" => c.exchange = true,
            "--revives" => c.revives = read!(),
            "--jumps" => c.jumps = read!(),
            "--minimum" => c.minimum = read!(),
            "--reach" => c.reach = read!(),
            "--jump-kind" => c.jump_kind = read!(),
            "--per-site" => c.per_site = read!(),
            "--stages" => c.stages = read!(),
            "--delay" => c.delay = read!(),
            "--skip" => c.skip = read!(),
            "--drops" => c.drops = true,
            "--probe" => c.probes.push(next()?),
            "--batch" => c.probes.extend(
                std::fs::read_to_string(next()?)
                    .map_err(|e| e.to_string())?
                    .lines()
                    .filter(|x| !x.is_empty())
                    .map(str::to_string),
            ),
            "--span" => c.span = read!(),
            "--rotate" => c.rotate = true,
            "--rotate-credit" => c.rotate_credit = read!(),
            "--transfers" => c.transfers = true,
            "--carriers" => c.carriers = read!(),
            "--carrier-credit" => c.carrier_credit = read!(),
            "--prune" => c.prune = true,
            "--trim" => c.trim = read!(),
            "--extra" => c.extra = read!(),
            "--offer" => {
                c.offer = next()?
                    .split(',')
                    .map(|x| x.parse::<usize>().map_err(|_| "invalid raw input"))
                    .collect::<Result<_, _>>()?
            }
            "--reward" => c.reward = read!(),
            "--elastic" => c.elastic = read!(),
            "--ordered" => c.ordered = true,
            "--paths" | "--rebind" | "--regroup" | "--screen" => {
                c.screen |= k == "--screen";
                c.rebind |= k == "--rebind";
                c.regroup |= k == "--regroup";
                c.ordered = true;
                c.native = true;
                c.paths = true;
            }
            "--margin" => c.margin = read!(),
            "--gain" => c.gain = Some(read!()),
            "--pad" => c.pad = read!(),
            "--near" => c.near = true,
            "--long" => c.long = read!(),
            "--slack" => c.slack = read!(),
            "--outside" => c.outside = read!(),
            "--radius" => c.radius = read!(),
            "--limit" => c.limit = read!(),
            "--tie" => c.tie = read!(),
            "--phase" => c.phase = read!(),
            "--solver-seed" => c.solver_seed = Some(read!()),
            "--seed" => c.seed = read!(),
            "--nodes" => c.nodes = read!(),
            "--iterations" => c.iterations = read!(),
            "--native" => c.native = true,
            "--integer" => c.integer = true,
            "--submit" => c.submit = true,
            "--keep" => c.keep = true,
            "--detail" => c.detail = true,
            "--expect" => c.expect = Some(next()?),
            "--help" => {
                println!("sutro-migration-rent --replay\nsutro-migration-rent --parent SHA [--prices certificate.json] --probe stage,3385,3387 [--probe shift,9060,2,-10] [--probe drop,151] [--probe free,146,8] [--probe rank,877,14] [--probe sync,8,69,877] [--probe seq,146,01257346] [--ordered|--paths] [--rebind --regroup --screen | --elastic R --reward D --prune --trim D --extra N --offer V,V --transfers --carriers N --carrier-credit D --rotate --rotate-credit D] [--margin N --span N --gain N] [--batch FILE] [--stages N --delay K --skip S] [--drops] [--revives N] [--probe revive,SRC,DST,FIRST,LAST] [--jumps N --exchange --minimum D --reach D --jump-kind M --per-site N] [--walk N --width N --follow PCT --tandem PCT --rounds N --seed N --solver-seed N --sites R,R --pressure D --flow N --after N] [--integer --nodes N] [--near --pad N --long N --slack D --outside D --limit N --radius N --phase D --tie D --native] [--detail --submit --keep --expect SHA]");
                std::process::exit(0);
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    c.transfers |= c.carriers > 0 || c.carrier_credit != 0.;
    c.prune |= c.transfers || c.extra > 0 || !c.offer.is_empty() || c.trim != 0.;
    c.rotate |= c.rotate_credit != 0.;
    if (c.prune || c.rotate) && c.elastic == 0 {
        c.elastic = 64;
    }
    if c.elastic != 0 {
        c.paths = true;
        c.native = true;
        c.ordered = true;
        c.rebind = true;
    }
    if c.walk > 0 {
        c.paths = true;
        c.native = true;
        c.integer = true;
        c.ordered = true;
        c.gain = Some(0);
    }
    if c.screen {
        c.native = false;
    }
    if c.parent.is_empty()
        || !(0.0..=1.0).contains(&c.reward)
        || c.reward > 0. && c.elastic == 0
        || !(0.0..=1.).contains(&c.rotate_credit)
        || c.elastic > 20000
        || c.carriers > 12
        || !(-1.0..=1.0).contains(&c.carrier_credit)
        || c.extra > 8
        || c.offer.len() > 16
        || c.offer.iter().any(|&v| v >= N)
        || !(-1.0..=1.0).contains(&c.trim)
        || c.follow > 100
        || c.tandem > 100
        || c.walk == 0 && (c.tandem != 0 || c.follow != 0)
        || c.elastic != 0 && c.screen
        || (c.probes.is_empty()
            && c.stages == 0
            && c.jumps == 0
            && c.revives == 0
            && c.walk == 0
            && !c.drops)
        || c.walk > 0
            && (c.screen
                || !c.probes.is_empty()
                || c.stages != 0
                || c.jumps != 0
                || c.revives != 0
                || c.drops
                || (c.flow > 0 || c.after > 0) && c.submit && !c.keep)
        || c.rounds == 0
        || c.rounds > 100000
        || c.walk == 0 && (c.rounds != 1 || !c.sites.is_empty() || c.flow > 0 || c.after > 0)
        || !(3..=32).contains(&c.width)
        || c.flow > 30
        || !(0.0..=2.0).contains(&c.pressure)
        || c.sites.iter().any(|rank| !(1..=4096).contains(rank))
        || (c.jumps > 0 || c.revives > 0) && (!c.paths || c.screen)
        || c.minimum == 0
        || c.minimum > c.reach
        || c.reach > 20000
        || c.jump_kind > 2
        || c.per_site == 0
        || c.margin > 32
        || !(1..=30).contains(&c.delay)
        || c.expect.is_some() && (c.stages != 0 || c.jumps != 0 || c.revives != 0 || c.drops)
        || c.expect.is_some() && (c.walk == 0 && c.probes.len() != 1 || c.rounds != 1)
        || c.span > 32
        || c.gain.is_some_and(|x| !(-1000..=1000).contains(&x))
        || c.seed < 0
        || c.solver_seed.is_some_and(|x| x < 0)
        || c.nodes <= 0
        || c.iterations <= 0
        || c.limit == 0
        || c.radius == 0
        || !(0.0..=1.0).contains(&c.phase)
        || !(0.0..=32.0).contains(&c.slack)
        || !(0.0..=32.0).contains(&c.outside)
        || !(-0.1..=0.1).contains(&c.tie)
    {
        return Err("invalid or missing arguments".into());
    }
    Ok(c)
}
fn run(
    c: &Config,
    db: &mut Archive,
    parent: &Program,
    r: &Prices,
    probe: &str,
) -> Result<Value, String> {
    let start = Instant::now();
    if c.screen && !probe.starts_with("free,") && !probe.starts_with("rank,") {
        return Err("screen requires one unchanged free or rank probe".into());
    }
    let parse = |s: &str| s.parse::<usize>().map_err(|e| e.to_string());
    let split;
    let rank_bounds = |rank: &str, width: &str| -> Result<Bounds, String> {
        let rank = parse(rank)?.checked_sub(1).ok_or("invalid product rank")?;
        let width = parse(width)?;
        if !(2..=32).contains(&width) {
            return Err("invalid length".into());
        }
        let i = parent
            .ops
            .iter()
            .enumerate()
            .filter(|(_, op)| op.code == sutro16::Code::Mul)
            .nth(rank)
            .ok_or("invalid product rank")?
            .0;
        let lo = i
            .saturating_sub((width - 1) / 2)
            .min(parent.ops.len() - width);
        Ok((lo, lo + width))
    };
    let mut windows = vec![];
    let (trial, focus, prices) = match probe.split(',').collect::<Vec<_>>().as_slice() {
        ["stage", i, k] => {
            let cut = parse(k)?;
            let (q, w) = mutate::stage(parent, parse(i)?, cut)?;
            split = r.split(cut, c.phase);
            (q, w, &split)
        }
        ["drop", i] => {
            let index = parse(i)?;
            let (q, w) = mutate::drop_copy(parent, index)?;
            split = r.merge(index);
            (q, w, &split)
        }
        ["shift", i, width, by] => {
            let (q, w) = mutate::shift(
                parent,
                parse(i)?,
                parse(width)?,
                by.parse().map_err(|_| "invalid displacement")?,
            )?;
            (q, w, r)
        }
        ["revive", src, dst, i, j] if c.paths => {
            let (q, regions) = jump::Index::new(parent)?.revive(
                parent,
                parse(src)?,
                parse(dst)?,
                (parse(i)?, parse(j)?),
                c,
            )?;
            windows = regions;
            (q, windows.pop().unwrap(), r)
        }
        ["swap", i, width, j] if c.paths => {
            let (q, regions) = jump::Index::new(parent)?.exchange(
                parent,
                parse(i)?,
                parse(width)?,
                parse(j)?,
                c,
            )?;
            windows = regions;
            (q, windows.pop().unwrap(), r)
        }
        ["jump", i, width, gap] if c.paths => {
            let (q, regions, prices) = jump::Index::new(parent)?.apply(
                parent,
                r,
                parse(i)?,
                parse(width)?,
                parse(gap)?,
                c,
            )?;
            split = prices;
            windows = regions;
            (q, windows.pop().unwrap(), &split)
        }
        ["seq", pairs @ ..] if !pairs.is_empty() && pairs.len().is_multiple_of(2) && c.paths => {
            let mut q = parent.clone();
            for pair in pairs.chunks_exact(2) {
                let lo = parse(pair[0])?;
                let width = pair[1].len();
                if !(2..=32).contains(&width) || lo.saturating_add(width) > q.ops.len() {
                    return Err("invalid permutation".into());
                }
                let mut ids = vec![];
                for ch in pair[1].chars() {
                    let offset = ch.to_digit(32).ok_or("invalid permutation")? as usize;
                    if offset >= width || ids.contains(&(lo + offset)) {
                        return Err("invalid permutation".into());
                    }
                    ids.push(lo + offset);
                }
                let region = (lo, lo + width);
                if ids.len() != width {
                    return Err("invalid permutation".into());
                }
                order::Order::apply(region, &mut q, &ids);
                windows.push(region);
            }
            q.tags().map_err(|_| "dependent operations")?;
            (q, windows.pop().unwrap(), r)
        }
        ["rank", i, n] => (parent.clone(), rank_bounds(i, n)?, r),
        ["sync", width, first, ranks @ ..] if !ranks.is_empty() && ranks.len() < 8 && c.paths => {
            for rank in ranks {
                windows.push(rank_bounds(rank, width)?);
            }
            (parent.clone(), rank_bounds(first, width)?, r)
        }
        ["free", i, n] => {
            let at = parse(i)?;
            (
                parent.clone(),
                (at, at.checked_add(parse(n)?).ok_or("invalid length")?),
                r,
            )
        }
        ["base", i] => {
            let at = parse(i)?;
            (parent.clone(), (at, at.saturating_add(1)), r)
        }
        _ => return Err(format!("invalid probe {probe}")),
    };
    if focus.0 >= focus.1 || focus.1 > trial.ops.len() {
        return Err("invalid region".into());
    }
    windows.push(focus);
    windows.sort_unstable();
    for (lo, hi) in &mut windows {
        *lo = lo.saturating_sub(c.margin);
        *hi = hi.saturating_add(c.margin).min(trial.ops.len());
    }
    if windows.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err("overlapping regions".into());
    }
    let supply = if c.carriers > 0 || c.extra > 0 || !c.offer.is_empty() {
        Some(supplies::prepare(&trial, prices, &mut windows, c)?)
    } else {
        None
    };
    let (trial, prices) = supply
        .as_ref()
        .map_or((&trial, prices), |x| (&x.p, &x.prices));
    let focus = windows[0];
    let model = model::Model::new(
        trial,
        prices,
        &windows,
        c,
        c.ordered || probe.starts_with("free,") || probe.starts_with("rank,"),
        parent.score(),
    )?;
    let (child, stats) = model.solve(trial, c)?;
    let mut out = json!({"parent":c.parent,"initial":parent.score(),"probe":probe,"focus":focus,"before":trial.score(),"stats":stats});
    if let Some(s) = supply {
        out["offers"] = json!(s.requests);
    }
    if windows.len() > 1 {
        out["windows"] = json!(windows);
    }
    if let Some(q) = child {
        let score = q.verify()?;
        let ir = q.emit()?;
        let key = sha256(&ir);
        if db.official(&ir)?["score"] != score || Program::parse(&ir)?.verify()? != score {
            return Err("independent score mismatch".into());
        }
        out["score"] = json!(score);
        out["sha"] = json!(key);
        if c.submit
            && (score < parent.score() || c.keep && score == parent.score() && key != c.parent)
        {
            let note = format!(
                "Reallocate storage globally after {probe}, with {} tier changes.",
                stats["flips"]
            );
            let receipt = db.submit(
                &ir,
                &c.parent,
                "rust_migration",
                &note,
                start.elapsed().as_secs_f64(),
            )?;
            if receipt.sha != key || receipt.score != score {
                return Err("receipt mismatch".into());
            }
            out["receipt"] = json!({"seq":receipt.seq,"status":receipt.status});
        }
    }
    out["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(out)
}
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args == ["--replay"] {
        return replay::replay(&mut Archive::open()?);
    }
    let mut c = parse(args.into_iter())?;
    let mut db = Archive::open()?;
    c.parent = db.identify(&c.parent)?;
    let p = Program::parse(&db.fetch(&c.parent)?)?;
    let r = replay::load(&p, &c.parent, c.prices.as_deref())?;
    if c.walk > 0 {
        for k in 0..c.rounds {
            let seed = c.seed.checked_add(23 * k as i32).ok_or("seed overflow")?;
            let row = walk::run(&c, &mut db, &p, &r, seed)?;
            println!("{row}");
            if let Some(expected) = &c.expect {
                if !row["sha"].as_str().is_some_and(|s| s.starts_with(expected)) {
                    return Err("unexpected digest".into());
                }
            }
        }
        return Ok(());
    }
    if c.stages > 0 {
        c.probes.extend(
            r.stages(&p, c.delay, c.phase)
                .into_iter()
                .skip(c.skip)
                .take(c.stages),
        );
    }
    if c.revives > 0 {
        c.probes.extend(
            jump::Index::new(&p)?
                .revives(&r, &c)
                .into_iter()
                .skip(c.skip)
                .take(c.revives),
        );
    }
    if c.jumps > 0 {
        let index = jump::Index::new(&p)?;
        c.probes.extend(
            index
                .candidates(&p, &r, &c)
                .into_iter()
                .skip(c.skip)
                .take(c.jumps),
        );
    }
    if c.drops {
        for (i, op) in p.ops.iter().enumerate() {
            if op.code == sutro16::Code::Copy {
                c.probes.push(format!("drop,{i}"));
            }
        }
    }
    if c.probes.is_empty() {
        return Err("no probes generated".into());
    }
    for probe in &c.probes {
        let row = match run(&c, &mut db, &p, &r, probe) {
            Ok(row) => row,
            Err(e)
                if c.probes.len() > 1
                    && matches!(
                        e.as_str(),
                        "dependent operations"
                            | "unrepairable exterior overload"
                            | "invalid displacement"
                            | "overlapping regions"
                            | "invalid copy"
                            | "invalid insertion"
                    ) =>
            {
                json!({"parent":c.parent,"initial":p.score(),"probe":probe,"stats":{"status":e}})
            }
            Err(e) => return Err(e),
        };
        println!("{row}");
        if let Some(expect) = &c.expect {
            if !row["sha"].as_str().is_some_and(|s| s.starts_with(expect)) {
                return Err("unexpected digest".into());
            }
        }
    }
    Ok(())
}
