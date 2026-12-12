//! Schedule raw input copies without a list of allowed copy sites.
//! Each cut has its own small shortest-path problem. A reverse copy
//! removes a required output alias, then demands a source of the same
//! raw name at the preceding cut. Arithmetic can be reordered in packets.
#[path = "prefetch/conflict.rs"]
mod conflict;
#[path = "prefetch/model.rs"]
mod model;
#[path = "prefetch/rates.rs"]
mod rates;
#[path = "prefetch/search.rs"]
mod search;
#[path = "prefetch/solve.rs"]
mod solve;

use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Op, Program};

const N: usize = 512;
const Z: usize = 32;
const MAX_NAMES: usize = 12;
const NA: u8 = u8::MAX;
const LANE: &str = "rust_migration";

#[derive(Clone, Debug)]
struct Config {
    parent: String,
    relaxed: String,
    resolve: usize,
    handoff: usize,
    loan: bool,
    permit: String,
    inverse: String,
    bank: Vec<usize>,
    pulse: Option<[usize; 2]>,
    join: usize,
    sensitive: bool,
    regroup: usize,
    carriers: usize,
    roster: Vec<usize>,
    fanout: usize,
    calendar: String,
    panels: usize,
    redirect: usize,
    rebalance: usize,
    millis: usize,
    anchors: Vec<usize>,
    reverse: bool,
    shifted: usize,
    inventory: bool,
    swap: Option<[usize; 2]>,
    partner: Option<[usize; 2]>,
    bundle: usize,
    gaps: usize,
    extend: usize,
    surround: usize,
    spread: usize,
    slope: usize,
    spill: usize,
    charge: Vec<usize>,
    pad: usize,
    horizon: usize,
    provisional: String,
    candidate: usize,
    loans: usize,
    pin: Option<[usize; 2]>,
    zone: Option<[usize; 2]>,
    gain: usize,
    alternatives: bool,
    ceiling: usize,
    slack: usize,
    nodes: usize,
    tour: usize,
    mix: bool,
    outer: usize,
    neutral: bool,
    profiles: usize,
    floor: usize,
    broad: usize,
    project: usize,
    cycles: usize,
    fixed: bool,
    wired: bool,
    ir: String,
    output: String,
    expected: String,
    seed: u64,
    lo: usize,
    hi: usize,
    symbols: Vec<usize>,
    outputs: Vec<usize>,
    sites: String,
    plant: Option<[usize; 3]>,
    radius: usize,
    reach: usize,
    seam: Option<[usize; 2]>,
    apart: usize,
    branch: usize,
    cross: bool,
    floating: bool,
    launch: usize,
    dock: usize,
    roots: bool,
    chain: bool,
    evict: usize,
    link: usize,
    share: usize,
    tiers: usize,
    local: usize,
    dots: usize,
    relay: usize,
    movers: usize,
    drift: usize,
    length: usize,
    span: usize,
    width: usize,
    paths: usize,
    limit: usize,
    debt: usize,
    risk: usize,
    age: usize,
    escape: usize,
    repair: usize,
    settle: usize,
    beam: usize,
    shadow: bool,
    mode: usize,
    start: usize,
    stop: usize,
    stride: usize,
    trials: usize,
    rounds: usize,
    submit: bool,
    keep: bool,
    brief: bool,
    detail: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            parent: String::new(),
            relaxed: String::new(),
            resolve: 0,
            handoff: 0,
            loan: false,
            permit: String::new(),
            inverse: String::new(),
            bank: vec![],
            pulse: None,
            join: 0,
            sensitive: false,
            regroup: 0,
            carriers: 0,
            roster: vec![],
            fanout: 2,
            calendar: String::new(),
            panels: 0,
            redirect: 0,
            rebalance: 0,
            millis: 0,
            anchors: vec![],
            reverse: false,
            shifted: 0,
            inventory: false,
            swap: None,
            partner: None,
            bundle: 0,
            gaps: 0,
            extend: 0,
            surround: 0,
            spread: 1200,
            slope: 0,
            spill: 0,
            charge: vec![],
            pad: 0,
            horizon: 0,
            provisional: String::new(),
            candidate: 0,
            loans: 1,
            pin: None,
            zone: None,
            gain: 1,
            alternatives: false,
            ceiling: 31,
            slack: 0,
            nodes: 50,
            tour: 0,
            mix: false,
            outer: 0,
            neutral: false,
            profiles: 8,
            floor: 9,
            broad: 0,
            project: 0,
            cycles: 1,
            fixed: false,
            wired: false,
            ir: String::new(),
            output: String::new(),
            expected: String::new(),
            seed: 20261212,
            lo: 0,
            hi: 0,
            symbols: vec![],
            outputs: vec![],
            sites: String::new(),
            plant: None,
            radius: 0,
            reach: 0,
            seam: None,
            apart: 0,
            branch: 0,
            cross: false,
            floating: false,
            launch: 0,
            dock: 0,
            roots: false,
            chain: false,
            evict: 0,
            link: 0,
            share: 0,
            tiers: 3,
            local: 2,
            dots: 0,
            relay: 0,
            movers: 3,
            drift: 0,
            length: 6,
            span: 12,
            width: 96,
            paths: 24,
            limit: 500000,
            debt: 0,
            risk: 0,
            age: 0,
            escape: 0,
            repair: 0,
            settle: 0,
            beam: 165,
            shadow: false,
            mode: 0,
            start: 0,
            stop: 4096,
            stride: 6,
            trials: 0,
            rounds: 1,
            submit: false,
            keep: false,
            brief: false,
            detail: false,
        }
    }
}
fn parse(mut args: impl Iterator<Item = String>) -> Result<Config, String> {
    let mut c = Config::default();
    while let Some(k) = args.next() {
        let mut read = || args.next().ok_or_else(|| format!("missing value for {k}"));
        let mut num = || {
            read()?
                .parse::<usize>()
                .map_err(|_| format!("expected number after {k}"))
        };
        match k.as_str() {
            "--relaxed" => c.relaxed = read()?,
            "--resolve" => c.resolve = num()?,
            "--handoff" => c.handoff = num()?,
            "--loan" => {
                c.loan = true;
                c.handoff = num()?;
                c.floor = num()?;
                c.project = num()?;
            }
            "--outer" => c.outer = num()?,
            "--neutral" => c.neutral = true,
            "--profiles" => c.profiles = num()?,
            "--tour" => c.tour = num()?,
            "--mix" => c.mix = true,
            "--permit" => {
                c.handoff = num()?;
                c.permit = read()?;
            }
            "--inverse" => c.inverse = read()?,
            "--carriers" => c.carriers = num()?,
            "--fanout" => c.fanout = num()?,
            "--inventory" => c.inventory = true,
            "--millis" => c.millis = num()?,
            "--rebalance" => c.rebalance = num()?,
            "--redirect" => c.redirect = num()?,
            "--panels" => c.panels = num()?,
            "--shifted" => c.shifted = num()?,
            "--reverse" => c.reverse = true,
            "--anchors" => {
                c.anchors = read()?
                    .split(',')
                    .map(|x| x.parse().map_err(|_| "invalid anchor".to_string()))
                    .collect::<Result<Vec<_>, _>>()?
            }
            "--calendar" => c.calendar = read()?,
            "--swap" => c.swap = Some([num()?, num()?]),
            "--partner" => c.partner = Some([num()?, num()?]),
            "--bundle" => c.bundle = num()?,
            "--gaps" => c.gaps = num()?,
            "--extend" => c.extend = num()?,
            "--roster" => {
                c.roster = read()?
                    .split(',')
                    .map(|x| x.parse().map_err(|_| "invalid route input"))
                    .collect::<Result<_, _>>()?
            }
            "--regroup" => c.regroup = num()?,
            "--surround" => c.surround = num()?,
            "--sensitive" => c.sensitive = true,
            "--join" => c.join = num()?,
            "--spread" => c.spread = num()?,
            "--slope" => c.slope = num()?,
            "--spill" => c.spill = num()?,
            "--pulse" => c.pulse = Some([num()?, num()?]),
            "--charge" => {
                c.charge = read()?
                    .split(',')
                    .map(|x| x.parse().map_err(|_| "invalid charged tier"))
                    .collect::<Result<_, _>>()?
            }
            "--bank" => {
                c.bank = read()?
                    .split(',')
                    .map(|x| x.parse().map_err(|_| "invalid borrowed tier"))
                    .collect::<Result<_, _>>()?
            }
            "--pad" => c.pad = num()?,
            "--horizon" => c.horizon = num()?,
            "--provisional" => c.provisional = read()?,
            "--candidate" => c.candidate = num()?,
            "--loans" => c.loans = num()?,
            "--pin" => c.pin = Some([num()?, num()?]),
            "--zone" => c.zone = Some([num()?, num()?]),
            "--gain" => c.gain = num()?,
            "--alternatives" => c.alternatives = true,
            "--ceiling" => c.ceiling = num()?,
            "--slack" => c.slack = num()?,
            "--nodes" => c.nodes = num()?,
            "--floor" => c.floor = num()?,
            "--broad" => c.broad = num()?,
            "--project" => c.project = num()?,
            "--cycles" => c.cycles = num()?,
            "--fixed" => c.fixed = true,
            "--wired" => c.wired = true,
            "--parent" => c.parent = read()?,
            "--ir" => c.ir = read()?,
            "--output" => c.output = read()?,
            "--expect" => c.expected = read()?,
            "--seed" => c.seed = num()? as u64,
            "--cuts" => {
                c.lo = num()?;
                c.hi = num()?;
            }
            "--symbols" => {
                c.symbols = read()?
                    .split(',')
                    .map(|x| x.parse().map_err(|_| "invalid raw name"))
                    .collect::<Result<_, _>>()?
            }
            "--outputs" => {
                c.outputs = read()?
                    .split(',')
                    .map(|x| x.parse().map_err(|_| "invalid output"))
                    .collect::<Result<_, _>>()?
            }
            "--sites" => c.sites = read()?,
            "--plant" => c.plant = Some([num()?, num()?, num()?]),
            "--roots" => c.roots = true,
            "--chain" => c.chain = true,
            "--launch" => c.launch = num()?,
            "--dock" => c.dock = num()?,
            "--branch" => c.branch = num()?,
            "--apart" => c.apart = num()?,
            "--seam" => c.seam = Some([num()?, num()?]),
            "--cross" => c.cross = true,
            "--floating" => c.floating = true,
            "--reach" => c.reach = num()?,
            "--radius" => c.radius = num()?,
            "--evict" => c.evict = num()?,
            "--link" => c.link = num()?,
            "--share" => c.share = num()?,
            "--tiers" => c.tiers = num()?,
            "--relay" => c.relay = num()?,
            "--dots" => c.dots = num()?,
            "--local" => c.local = num()?,
            "--movers" => c.movers = num()?,
            "--drift" => c.drift = num()?,
            "--length" => c.length = num()?,
            "--span" => c.span = num()?,
            "--width" => c.width = num()?,
            "--paths" => c.paths = num()?,
            "--limit" => c.limit = num()?,
            "--risk" => c.risk = num()?,
            "--age" => c.age = num()?,
            "--escape" => c.escape = num()?,
            "--repair" => c.repair = num()?,
            "--settle" => c.settle = num()?,
            "--beam" => c.beam = num()?,
            "--shadow" => c.shadow = true,
            "--debt" => c.debt = num()?,
            "--mode" => c.mode = num()?,
            "--start" => c.start = num()?,
            "--stop" => c.stop = num()?,
            "--stride" => c.stride = num()?,
            "--trials" => c.trials = num()?,
            "--rounds" => c.rounds = num()?,
            "--submit" => c.submit = true,
            "--keep" => c.keep = true,
            "--brief" => c.brief = true,
            "--detail" => c.detail = true,
            "--help" => {
                println!("prefetch --replay FILE [CASE_PREFIX]\nprefetch (--parent SHA|--ir FILE) [--inverse CERT --bank 1,2 --pulse L R --slope N --spill N --join K --spread D --sensitive --regroup K --surround N --carriers K --roster 4,105 --fanout B --gaps G --extend L --calendar FILE --swap A B --partner C D --bundle D --inventory --panels K --redirect R --rebalance B --millis N --anchors OP,OP --reverse --shifted N --charge 3,4 --pad D --horizon H | --relaxed JSON | --loan R Z W --outer L --neutral --tour N --mix | --permit R CERT --ceiling Z --slack D --nodes N --loans K --pin CUT Z --zone START STOP --gain N --alternatives --provisional FILE --candidate I | --handoff R --floor Z --broad K --project Z --cycles N] [--resolve N --profiles M --fixed --wired --cuts LO HI --symbols 0,1,257] [--tiers Z --local Z --dots N --relay N --outputs 1,2 --sites FILE --plant AT NAME TIER --radius R --reach D --seam LEFT RIGHT --apart D --branch D --cross --floating --launch Z --dock Z --roots --chain --evict D --link D --share Z --movers N --drift N --length N --span N --width N --paths N --limit N --debt K --escape N --risk K --age R --repair N --beam B --settle W --shadow --mode K --start R --stop R --stride D --trials N --seed S --rounds N --submit --brief --keep --detail --output FILE --expect SHA]");
                std::process::exit(0)
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    c.roster.sort_unstable();
    c.roster.dedup();
    c.symbols.sort_unstable();
    c.symbols.dedup();
    c.outputs.sort_unstable();
    c.outputs.dedup();
    if !c.outputs.is_empty() {
        c.dots = c.outputs.len()
    }
    if c.roots && c.reach == 0 {
        c.reach = 16384;
    }
    if c.parent.is_empty() == c.ir.is_empty()
        || c.carriers > 8
        || c.roster.len() > 8
        || c.roster.iter().any(|&v| v >= N)
        || (c.carriers > 0 || !c.roster.is_empty()) && c.inverse.is_empty()
        || c.carriers > 0 && !c.roster.is_empty()
        || (!c.calendar.is_empty() || c.swap.is_some())
            && (c.inverse.is_empty()
                || c.join > 0
                || !c.relaxed.is_empty()
                || c.fixed && c.panels == 0
                || c.hi > 0
                || !c.bank.is_empty()
                || !c.charge.is_empty())
        || c.partner.is_some_and(|[a, b]| {
            a == 0
                || a >= b
                || b > 7936
                || c.panels > 0
                || (c.swap.is_none() && c.calendar.is_empty())
        })
        || !c.calendar.is_empty() && c.swap.is_some()
        || c.swap.is_some_and(|[a, b]| a == 0 || b <= a || b > 7936)
        || c.millis > 0 && c.panels == 0
        || c.rebalance > 32
        || c.rebalance > 0 && (c.panels == 0 || c.wired)
        || c.redirect > 48
        || c.redirect > 0 && c.panels == 0
        || c.panels > 6
        || c.shifted > c.panels
        || !c.anchors.is_empty() && c.anchors.len() >= c.panels
        || c.panels == 0 && c.reverse
        || c.panels > 0
            && (c.swap.is_none() && c.calendar.is_empty()
                || c.regroup > 0
                || c.carriers > 0
                || !c.roster.is_empty()
                || c.bundle > 0
                || c.inventory
                || c.span < 2
                || c.span > 32
                || c.pad > 0)
        || c.inventory && c.swap.is_none() && c.calendar.is_empty()
        || c.bundle > 12
        || c.bundle > 0 && c.swap.is_none() && c.calendar.is_empty()
        || c.gaps > 0 && c.carriers == 0 && c.roster.is_empty()
        || c.gaps > 4096
        || c.extend > 512
        || c.extend > 0 && c.gaps == 0
        || !(1..=4).contains(&c.fanout)
        || c.regroup > 12
        || c.surround > 24
        || c.regroup > 0 && c.inverse.is_empty()
        || c.surround > 0 && c.regroup == 0
        || c.sensitive && c.join == 0
        || c.join > 100000
        || c.spread > 32768
        || c.slack > 128
        || c.join > 0
            && (c.inverse.is_empty()
                || !c.relaxed.is_empty()
                || c.launch > 0
                || c.dock > 0
                || c.reach > 256
                || c.apart > 256
                || c.branch > 256)
        || c.slope > 128
        || c.spill > 256
        || (c.slope > 0 || c.spill > 0) && (c.inverse.is_empty() || !c.relaxed.is_empty())
        || c.horizon > 0 && c.inverse.is_empty() && c.zone.is_none()
        || c.inverse.is_empty()
            && (!c.bank.is_empty() || !c.charge.is_empty() || c.pulse.is_some() || c.pad > 0)
        || !c.inverse.is_empty()
            && (c.handoff > 0
                || c.escape > 0
                || c.chain
                || c.rounds > 1
                || c.bank.iter().any(|&z| z == 0 || z >= Z)
                || c.pulse.is_some_and(|[a, b]| {
                    a >= b || b > 4097 || c.bank.is_empty() && c.charge.is_empty()
                })
                || c.charge.iter().any(|&z| z == 0 || z >= Z)
                || c.charge.len() > 8
                || !c.relaxed.is_empty()
                    && (!c.bank.is_empty() || !c.charge.is_empty() || c.resolve > 0)
                || c.bank.len() > 8
                || c.pad > 240
                || c.nodes > 100000
                || c.ceiling == 0
                || c.ceiling >= Z)
        || c.tour > 0 && (!c.loan || c.escape == 0 || c.trials == 0 || c.fixed && c.repair > 0)
        || c.mix && c.tour == 0
        || (c.outer > 0 || c.neutral) && !c.loan && c.permit.is_empty()
        || c.permit.is_empty()
            && (!c.provisional.is_empty()
                || c.loans != 1
                || c.pin.is_some()
                || c.zone.is_some()
                || c.gain != 1
                || c.alternatives)
        || c.candidate > 0 && c.provisional.is_empty()
        || !c.provisional.is_empty()
            && (!c.provisional.ends_with(".json")
                || c.provisional == c.output
                || c.provisional == c.permit)
        || !c.permit.is_empty()
            && (c.handoff == 0
                || c.loan
                || c.tour > 0
                || c.floor >= c.ceiling
                || c.ceiling >= Z
                || c.loans == 0
                || c.loans > 8.min(c.ceiling + 1 - c.floor)
                || c.pin.is_some_and(|[at, z]| {
                    !(c.floor..=c.ceiling).contains(&z)
                        || c.zone.is_some_and(|[s, e]| at < s || at >= e)
                })
                || c.zone.is_some_and(|[s, e]| s >= e)
                || !(1..=128).contains(&c.gain)
                || c.neutral && c.gain > 1
                || c.nodes > 100000
                || c.slack > 128)
        || !(1..=8).contains(&c.profiles)
        || c.profiles != 8 && c.resolve == 0
        || c.loan && (c.handoff == 0 || c.floor >= c.project)
        || c.handoff > 240
        || c.floor == 0
        || c.floor >= Z
        || c.project >= Z
        || c.broad >= 64
        || !(1..=16).contains(&c.cycles)
        || c.handoff > 0
            && (!c.relaxed.is_empty()
                || c.resolve == 0
                || c.roots
                || c.escape > 0 && c.tour == 0
                || c.apart > 0
                || c.branch > 0
                || !c.sites.is_empty())
        || c.resolve > 4096
        || c.resolve > 0
            && (c.relaxed.is_empty() && c.handoff == 0
                || c.hi > 0
                || c.plant.is_some()
                || c.reach > 0
                || c.rounds > 1
                || c.link > 0
                || c.evict > 0
                || !c.outputs.is_empty())
        || c.fixed && c.resolve == 0 && c.panels == 0
        || c.wired && !c.fixed
        || c.chain && !c.roots
        || c.roots
            && (c.hi > 0
                || !c.sites.is_empty()
                || c.plant.is_some()
                || c.escape > 0
                || c.start >= N
                || c.symbols.len() >= MAX_NAMES)
        || !c.ir.is_empty() && (c.submit || c.brief)
        || c.hi > 0 && c.lo >= c.hi
        || c.hi == 0 && c.lo > 0
        || c.symbols.iter().any(|&v| v >= N)
        || c.symbols.len() > MAX_NAMES
        || !(1..=8).contains(&c.tiers)
        || c.local > 8
        || c.outputs.iter().any(|&v| v >= 256)
        || c.dots > 16
        || c.relay > c.dots
        || c.plant.is_some_and(|[_, v, z]| v >= N || z >= Z)
        || !c.sites.is_empty() && (c.plant.is_some() || c.hi > 0 || c.rounds > 1)
        || c.launch >= Z
        || c.dock >= Z
        || c.dock > 0 && c.dots == 0
        || c.branch > 4096
        || c.branch > 0 && (c.apart > 0 || c.hi > 0 || !c.relaxed.is_empty())
        || c.apart > 4096
        || c.apart > 0 && c.hi > 0
        || c.seam
            .is_some_and(|[a, b]| a <= c.lo || a >= b || b >= c.hi)
        || (c.apart > 0 || c.branch > 0 || c.seam.is_some())
            && (!c.sites.is_empty() || c.plant.is_some() || c.roots)
        || c.apart == 0 && c.branch == 0 && c.seam.is_none() && (c.cross || c.floating)
        || !c.relaxed.is_empty() && (c.roots || c.escape > 0 || c.apart > 0 || !c.sites.is_empty())
        || c.reach > 16384
        || c.radius > 240
        || c.evict > 240
        || c.link > 240
        || c.share > c.tiers
        || c.share > 0 && c.link == 0
        || c.dots > 0 && c.local == 0
        || !(1..=MAX_NAMES).contains(&c.movers)
        || c.drift > 63
        || !(1..=16).contains(&c.length)
        || !(1..=64).contains(&c.span)
        || c.width == 0
        || c.paths == 0
        || !(1..=4000000).contains(&c.limit)
        || c.debt > 128
        || c.risk > c.debt
        || c.escape > 1024
        || c.repair > 256
        || c.beam == 0
        || c.beam > 10000
        || c.settle > 30
        || c.escape == 0
            && (c.risk > 0
                || c.age > 0
                || c.panels == 0 && (c.repair > 0 || c.settle > 0 || c.shadow))
        || c.panels > 0 && c.shadow && c.repair == 0
        || c.rounds == 0
        || c.start >= c.stop
        || c.stop > 4096
        || c.stride == 0
    {
        return Err("invalid experiment options".into());
    }
    Ok(c)
}
fn scramble(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn execute(c: Config, db: &mut Archive) -> Result<Value, String> {
    let text = if c.ir.is_empty() {
        let key = db.identify(&c.parent)?;
        db.fetch(&key)?
    } else {
        std::fs::read_to_string(&c.ir).map_err(|e| e.to_string())?
    };
    let parent = sha256(&text);
    let p = Program::parse(&text)?;
    let score = p.verify()?;
    p.addresses()?;
    if db.official(&text)?["score"] != score {
        return Err("parent score mismatch".into());
    }
    let start = Instant::now();
    if c.brief {
        db.brief(LANE,"active",&format!("Move whole product packets and choose new raw copy times over {} Rust walks from {}.",c.rounds,score),Some(&parent))?;
    }
    let result = if c.tour > 0 {
        conflict::handoff::tour::run(&p, &parent, &c, db, start)
    } else if (c.relaxed.is_empty() && c.handoff == 0) || !c.inverse.is_empty() {
        search::run(&p, &parent, &c, db, start)
    } else {
        conflict::run(&p, &parent, &c, db, start)
    };
    if c.brief {
        let (status, note) = match &result {
            Ok(row) => (
                "complete",
                format!(
                    "Rebuilt {} raw neighborhoods with {} reverse states. Best score {} from {}.",
                    row["windows"], row["states"], row["score"], score
                ),
            ),
            Err(_) => (
                "paused",
                "The raw packet experiment stopped during verification.".to_string(),
            ),
        };
        db.brief(LANE, status, &note, Some(&parent))?;
    }
    result
}
fn replay(file: &str, only: &str) -> Result<(), String> {
    let bytes = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    let rows: Vec<Value> = serde_json::from_str(&bytes).map_err(|e| e.to_string())?;
    let mut db = Archive::open()?;
    let mut count = 0;
    for row in rows {
        let name = row["case"].as_str().ok_or("missing replay case")?;
        if !name.starts_with(only) {
            continue;
        }
        let parent = row["parent"].as_str().ok_or("missing replay parent")?;
        let args = row["args"].as_str().ok_or("missing replay options")?;
        let opts = format!("--parent {parent} {args}");
        let c = parse(opts.split_ascii_whitespace().map(str::to_owned))?;
        if c.submit
            || c.brief
            || !c.ir.is_empty()
            || !c.output.is_empty()
            || !c.provisional.is_empty()
            || c.parent != parent
            || parent.len() != 64
        {
            return Err(format!("invalid replay options at {name}"));
        }
        let result = execute(c, &mut db).map_err(|e| format!("{name}: {e}"))?;
        for key in [
            "parent", "initial", "score", "copies", "solved", "sha", "states", "windows",
            "complete",
        ] {
            if result[key] != row[key] {
                return Err(format!(
                    "replay mismatch at {name} for {key}, expected {} got {}",
                    row[key], result[key]
                ));
            }
        }
        let stats = &result["stats"];
        if row["limits"] != json!([stats["skipped"], stats["clipped"], stats["limited"]]) {
            return Err(format!("state truncation changed at {name}"));
        }
        println!(
            "{}",
            json!({"case":name,"score":result["score"],"sha":result["sha"]})
        );
        count += 1;
    }
    if count == 0 {
        return Err("no matching replay case".into());
    }
    println!("{}", json!({"prefetch_replays":count}));
    Ok(())
}
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.first().is_some_and(|s| s == "--replay") {
        return match args.len() {
            2 => replay(&args[1], ""),
            3 => replay(&args[1], &args[2]),
            _ => Err("expected --replay FILE [CASE_PREFIX]".into()),
        };
    }
    let c = parse(args.into_iter())?;
    println!("{}", execute(c, &mut Archive::open()?)?);
    Ok(())
}

#[cfg(test)]
#[path = "prefetch/tests.rs"]
mod tests;
