//! Permute complete updates across several rows at a time. Every pass can
//! choose new permutations for successive inner-index groups of a column.
mod adaptive;
mod bridge;
mod cohort;
mod contract;
mod lean;
mod leap;
mod permutations;
mod plan;
mod replay;
mod retier;
mod stitch;
mod swing;
mod trace;
mod walk;
use plan::{Mode, Stats};
use serde_json::{json, Value};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_copy_search::Mt;
const LANE: &str = "rust_migration";
#[derive(Clone, Debug)]
struct Config {
    mode: Mode,
    leaps: leap::Settings,
    cohort: cohort::Settings,
    stitch: stitch::Settings,
    swing: swing::Settings,
    parent: String,
    expect: Option<String>,
    seed: u32,
    stride: u32,
    rounds: usize,
    jobs: usize,
    pool: usize,
    steps: usize,
    rows: usize,
    lines: usize,
    axes: usize,
    extend: usize,
    retier: usize,
    spend: i32,
    noise: i32,
    thin: usize,
    rotate: usize,
    deep: bool,
    width: usize,
    beam: usize,
    targets: usize,
    focus: usize,
    halo: usize,
    cluster: usize,
    sites: Vec<usize>,
    mix: usize,
    trim: bool,
    lean: bool,
    pulse: usize,
    carry: usize,
    joint: bool,
    edges: bool,
    timing: usize,
    partials: usize,
    sum_relays: usize,
    raw_relays: usize,
    pool_outputs: bool,
    compress: usize,
    contract: usize,
    feedback: usize,
    probe: usize,
    band: (usize, usize),
    boost: usize,
    window: Option<usize>,
    draw: Option<u32>,
    pressure: Option<i32>,
    delay: u8,
    span: usize,
    neutral: bool,
    detail: bool,
    submit: bool,
    brief: bool,
    keep: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            mode: Mode::Dynamic,
            leaps: Default::default(),
            cohort: Default::default(),
            stitch: Default::default(),
            swing: Default::default(),
            parent: "best".into(),
            expect: None,
            seed: 65123,
            stride: 23,
            rounds: 1,
            jobs: 1,
            pool: 0,
            steps: 1,
            rows: 6,
            lines: 32,
            axes: 1,
            extend: 4,
            retier: 0,
            spend: 0,
            noise: 0,
            thin: 0,
            rotate: 0,
            deep: false,
            width: 0,
            beam: 155,
            targets: 0,
            focus: 0,
            halo: 0,
            cluster: 0,
            sites: vec![],
            mix: 0,
            trim: false,
            lean: false,
            pulse: 1,
            carry: 0,
            joint: false,
            edges: false,
            timing: 0,
            partials: 0,
            sum_relays: 0,
            raw_relays: 0,
            pool_outputs: false,
            compress: 0,
            contract: 0,
            feedback: 0,
            probe: 0,
            band: (0, 0),
            boost: 16,
            window: None,
            draw: None,
            pressure: None,
            delay: 1,
            span: 6,
            neutral: false,
            detail: false,
            submit: false,
            brief: false,
            keep: false,
        }
    }
}
fn parse_from(mut args: impl Iterator<Item = String>) -> Result<Config, String> {
    let mut c = Config::default();

    while let Some(k) = args.next() {
        let mut next = || args.next().ok_or_else(|| format!("missing value for {k}"));
        macro_rules! read {
            () => {
                next()?.parse().map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--reroute" => c.stitch.reroute = read!(),
            "--window" => c.window = Some(read!()),
            "--draw" => c.draw = Some(read!()),
            "--pressure" => c.pressure = Some(read!()),
            "--owner" => c.stitch.owner = Some(read!()),
            "--groups" => c.cohort.groups = read!(),
            "--minrows" => c.cohort.min = read!(),
            "--maxrows" => c.cohort.max = read!(),
            "--reserve" => c.cohort.reserve = true,
            "--tree" => c.cohort.tree = true,
            "--internal" => c.cohort.internal = true,
            "--ports" => c.cohort.ports = true,
            "--debt" => c.cohort.debt = read!(),
            "--halo" => c.halo = read!(),
            "--cluster" => c.cluster = read!(),
            "--sites" => {
                c.sites = next()?
                    .split(',')
                    .map(|x| x.parse::<usize>().map_err(|_| "invalid product site"))
                    .collect::<Result<Vec<_>, _>>()?
            }
            "--tiles" => c.cohort.tiles = read!(),
            "--bypass" => c.cohort.bypass = read!(),
            "--paths" => c.cohort.paths = read!(),
            "--slide" => c.cohort.slide = read!(),
            "--capture" => c.cohort.capture = read!(),
            "--duo" => c.cohort.duo = read!(),
            "--defer" => c.cohort.defer = true,
            "--chain" => c.cohort.chain = true,
            "--fork" => c.cohort.fork = read!(),
            "--shift" => c.cohort.shift = read!(),
            "--relay" => c.cohort.relay = read!(),
            "--cross" => c.cohort.cross = read!(),
            "--pin-paths" => c.swing.paths = read!(),
            "--pin-tail" => c.swing.tail = read!(),
            "--pin-feed" => c.swing.feed = read!(),
            "--pin-flex" => c.swing.flex = read!(),
            "--pin" => c.swing.pin = read!(),
            "--pin-margin" => c.swing.margin = read!(),
            "--pin-exact" => c.swing.exact = true,
            "--swing-pack" => c.swing.pack = true,
            "--swing" => c.swing.count = read!(),
            "--swing-pad" => c.swing.pad = read!(),
            "--swing-depth" => c.swing.depth = read!(),
            "--swing-span" => c.swing.span = read!(),
            "--swing-mode" => c.swing.mode = read!(),
            "--pivot" => c.cohort.pivot = read!(),
            "--bias" => c.cohort.bias = read!(),
            "--short" => c.cohort.short = true,
            "--mix" => c.mix = read!(),
            "--trim" => c.trim = true,
            "--lean" => c.lean = true,
            "--pulse" => c.pulse = read!(),
            "--carry" => c.carry = read!(),
            "--joint" => c.joint = true,
            "--edges" => c.edges = true,
            "--timing" => c.timing = read!(),
            "--partials" => c.partials = read!(),
            "--sum-relays" => c.sum_relays = read!(),
            "--raw-relays" => c.raw_relays = read!(),
            "--pool-outputs" => c.pool_outputs = true,
            "--compress" => c.compress = read!(),
            "--contract" => c.contract = read!(),
            "--feedback" => c.feedback = read!(),
            "--probe" => c.probe = read!(),
            "--pack" => c.cohort.pack = true,
            "--across" => c.cohort.across = true,
            "--left" => c.cohort.left = read!(),
            "--flex" => c.cohort.flex = read!(),
            "--obstacles" => c.cohort.obstacles = read!(),
            "--pause" => c.cohort.pause = read!(),
            "--pending" => c.cohort.pending = read!(),
            "--hot" => c.cohort.hot = read!(),
            "--group-limit" => c.cohort.keep = read!(),
            "--group-spend" => c.cohort.spend = read!(),
            "--gaps" => c.stitch.radius = read!(),
            "--update" => c.stitch.size = read!(),
            "--min-gap" => c.stitch.distance = read!(),
            "--gap-limit" => c.stitch.limit = read!(),
            "--gap-spend" => c.stitch.spend = read!(),
            "--fixed" => c.stitch.retier = false,
            "--leaps" => c.leaps.count = read!(),
            "--packet" => c.leaps.size = read!(),
            "--reach" => c.leaps.reach = read!(),
            "--distance" => c.leaps.distance = read!(),
            "--scheme" => c.leaps.scheme = read!(),
            "--routes" => c.leaps.routes = read!(),
            "--tree-span" => c.leaps.span = read!(),
            "--tree-beam" => c.leaps.beam = read!(),
            "--nodes" => c.leaps.nodes = read!(),
            "--leap-ties" => c.leaps.ties = read!(),
            "--leap-spend" => c.leaps.spend = read!(),
            "--mode" => {
                c.mode = match next()?.as_str() {
                    "dynamic" => Mode::Dynamic,
                    "equal" => Mode::Equal,
                    "static" => Mode::Static,
                    "identity" => Mode::Identity,
                    _ => return Err("unknown mode".into()),
                }
            }
            "--parent" => c.parent = next()?,
            "--expect" => c.expect = Some(next()?),
            "--seed" => c.seed = read!(),
            "--stride" => c.stride = read!(),
            "--rounds" => c.rounds = read!(),
            "--jobs" => c.jobs = read!(),
            "--pool" => c.pool = read!(),
            "--steps" => c.steps = read!(),
            "--rows" => c.rows = read!(),
            "--lines" => c.lines = read!(),
            "--axes" => c.axes = read!(),
            "--extend" => c.extend = read!(),
            "--retier" => c.retier = read!(),
            "--spend" => c.spend = read!(),
            "--noise" => c.noise = read!(),
            "--thin" => c.thin = read!(),
            "--rotate" => c.rotate = read!(),
            "--width" => c.width = read!(),
            "--beam" => c.beam = read!(),
            "--targets" => c.targets = read!(),
            "--band" => {
                let v = next()?;
                let (l, r) = v.split_once('-').ok_or("expected start-end rank")?;
                c.band = (
                    l.parse().map_err(|_| "invalid start")?,
                    r.parse().map_err(|_| "invalid end")?,
                );
            }
            "--boost" => c.boost = read!(),
            "--focus" => c.focus = read!(),
            "--delay" => c.delay = read!(),
            "--span" => c.span = read!(),
            "--deep" => c.deep = true,
            "--detail" => c.detail = true,
            "--neutral" => c.neutral = true,
            "--submit" => c.submit = true,
            "--brief" => c.brief = true,
            "--keep" => c.keep = true,
            "--help" => {
                println!("sutro-migration --replay wins|controls|fresh|onset|cohorts|copies|compression|transit|fork|handoff|lineage|all|SCORE [SCORE ...]\nsutro-migration [--parent best|HASH] [--pool N] [--seed N --stride N --jobs N --rounds N]
    [--mode dynamic|equal|static|identity --axes 1|2|3 --rows 2..6 --lines N --extend N --thin N --retier 0..2]
    [--steps N --rotate N --deep --targets N --width 0..24 --beam N --span N --delay N --focus 0..16 --band LO-HI --boost N --cluster N --sites RANK[,RANK...] --neutral --joint --edges --timing N --partials N --sum-relays 0..7 --raw-relays 0..15 --pool-outputs --pulse N --compress 0..2 --contract 0..6 --feedback N --probe N]
    [--swing N --swing-pack --swing-mode 0..14 --swing-pad N --swing-span N --swing-depth 0..4 --pin N --pin-flex 0..8 --pin-feed N --pin-tail N --pin-paths N --pin-margin N --pin-exact]
    [--groups N --minrows N --maxrows N --hot 1..6 --pause N --pending 1..3 --obstacles N --left N --tiles N --capture N --duo N --shift N --cross N --relay N --pivot -32..32 --fork N --chain --defer --slide N --paths N --bypass N --flex N --ports --debt N --carry N --halo N --across --tree --internal --pack --mix N --trim --lean --short --bias -1..12 --reserve --group-limit N --group-spend N]
    [--gaps N --update 1..3 --min-gap N --gap-limit N --gap-spend N --fixed --reroute N]
    [--leaps N --packet 1..3 --reach N --distance N --scheme 0..5 --routes 0..4]
    [--tree-span N --tree-beam N --nodes N --leap-ties N --leap-spend N]
    [--owner N --window N --draw N --pressure N]
    [--noise N --spend N] [--submit --brief --keep] [--detail] [--expect HASH]");
                std::process::exit(0)
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if c.cohort.min < 2
        || c.cohort.max > 6
        || c.cohort.max < c.cohort.min
        || !(1..=6).contains(&c.cohort.hot)
        || c.cohort.spend > 40
        || !(-1..=12).contains(&c.cohort.bias)
        || c.cohort.debt > 8
        || c.swing.paths > 64
        || c.swing.tail > 64
        || c.swing.feed > 32
        || c.swing.flex > 8
        || c.swing.pin > 4096
        || c.swing.margin > 24
        || c.swing.pad > 512
        || c.swing.span == 0
        || c.swing.span > 96
        || c.swing.depth > 4
        || c.swing.mode > 14
        || c.halo > 4096
        || c.cluster > 4096
        || c.sites.iter().any(|&x| x >= 4096)
        || c.cohort.debt > 0 && c.cohort.spend > 0
        || c.cohort.pack && (c.cohort.spend > 0 || c.cohort.debt > 0)
        || c.cohort.pause > 8
        || !(1..=3).contains(&c.cohort.pending)
        || c.cohort.obstacles > 112
        || c.cohort.left > 128
        || c.cohort.bypass > 128
        || c.cohort.duo > 96
        || c.cohort.fork > 96
        || c.cohort.shift > 96
        || c.cohort.cross > 192
        || c.cohort.relay > 192
        || !(-32..=32).contains(&c.cohort.pivot)
        || c.cohort.tiles > 8
        || c.mix > 8
        || c.cohort.flex > 128
        || c.cohort.keep == 0
        || !(1..=3).contains(&c.stitch.size)
        || c.stitch.radius > 512
        || c.stitch.spend > 40
        || c.stitch.limit == 0
        || !c.leaps.valid()
        || c.pulse == 0
        || c.timing > 15
        || c.partials > 15
        || c.sum_relays > 7
        || c.raw_relays > 15
        || c.compress > 2
        || c.contract > 6
        || c.feedback > 4096
        || c.probe > 32
        || c.steps == 0
        || c.rounds == 0
        || !(1..=5).contains(&c.jobs)
        || !(2..=6).contains(&c.rows)
        || !(1..=3).contains(&c.axes)
        || c.width > 24
        || c.retier > 2
        || c.beam == 0
        || c.delay > 8
        || c.thin > 100
        || c.noise < 0
        || c.spend < 0
        || c.focus > 16
        || c.band.0 > c.band.1
        || c.band.1 > 4096
        || c.boost > 1000
        || c.stitch.owner.is_some_and(|g| g >= 256)
        || c.window.is_some_and(|i| i >= 4096)
        || c.pool > 5000
        || (c.expect.is_some() && c.rounds != 1)
    {
        return Err("invalid parameter bounds".into());
    }
    Ok(c)
}
fn source(db: &mut Archive, c: &Config, seed: u32) -> Result<String, String> {
    if c.pool > 0 {
        let mut top = db.leaders(c.pool)?;
        let score = top[0].1;
        top.retain(|p| p.1 == score);
        let mut rng = Mt::native(seed ^ 0x056729ac);
        if rng.below(4) != 0 {
            return Ok(top[rng.below(top.len())].0.clone());
        }
    }
    if c.parent == "best" {
        db.best()
    } else {
        db.identify(&c.parent)
    }
}
fn record(
    db: &mut Archive,
    p: &Program,
    parent: &str,
    note: &str,
    s: f64,
) -> Result<Value, String> {
    trace::ordered(p)?;
    let ir = p.emit()?;
    let r = db.submit(&ir, parent, LANE, note, s)?;
    if r.score != p.score() || r.sha != sha256(&ir) {
        return Err("invalid receipt".into());
    }
    Ok(json!({"seq":r.seq,"status":r.status,"parent":parent,"sha":r.sha,"score":r.score}))
}
fn trial(db: &mut Archive, c: &Config, i: usize) -> Result<Value, String> {
    trial_with(db, c, i, |_, _, _| Ok(()))
}
/// Exact solver settings of the 61,611 branch. The seed and step count
/// are supplied separately and never read from the archive by this API.
pub const DEFAULT_OPTIONS:&str="--lines 0 --gaps 64 --update 2 --gap-limit 46 --groups 2550 --pause 2 --pending 2 --maxrows 3 --obstacles 9 --left 8 --pack --tree --internal --group-limit 25 --targets 135 --rotate 20 --neutral --width 10 --band 2650-3250 --boost 18 --beam 171 --delay 1";

/// Complete option string for `migrate_with`. Reproduces the 61,609 and
/// 61,608 walks while preserving the original default for existing callers.
pub const MIXED_OPTIONS:&str="--bare --lines 0 --gaps 64 --update 2 --gap-limit 46 --groups 480 --pause 2 --pending 2 --maxrows 3 --obstacles 46 --capture 6 --left 8 --pack --tree --internal --mix 2 --short --bias -1 --group-limit 96 --targets 130 --rotate 20 --neutral --beam 185 --focus 11 --delay 1 --trim --band 2650-4096 --boost 3";

/// Complete option string for the 61,601 branch. Uses adaptive
/// placement regions and interval packing of local repairs.
pub const ADAPTIVE_OPTIONS:&str="--bare --lines 0 --gaps 64 --update 2 --gap-limit 46 --groups 480 --pause 2 --pending 2 --maxrows 3 --obstacles 46 --capture 6 --duo 6 --left 8 --pack --tree --internal --mix 2 --short --bias -1 --group-limit 96 --targets 120 --rotate 20 --neutral --beam 201 --focus 11 --delay 1 --lean --chain --sites 1122,1284,1363,1554 --boost 125 --compress 2 --feedback 112 --probe 2 --bypass 4 --flex 2 --ports --pulse 2 --joint --edges --timing 1 --partials 1";

/// Deterministic work counters, measured before physical re-emission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Completed passes, stopping when the parent is beaten.
    pub steps: usize,
    /// Single-packet sequences priced.
    pub scans: usize,
    /// Accepted single-packet assignments.
    pub stitched: usize,
    /// Rows or columns covered by group assignments.
    pub bundled: usize,
    /// Expanded group dynamic program states.
    pub tables: usize,
    /// Tier shifts reported by the allocator.
    pub rotations: usize,
    /// Local fragment solves.
    pub windows: usize,
}
struct Run {
    child: Program,
    steps: Vec<Value>,
    stats: Stats,
    leap_probes: usize,
    leap_accept: u64,
    counters: Counters,
}

/// Deterministic, single-threaded walk. Returns the best accepted endpoint,
/// which may be an equal-score schedule. No database or checker subprocess.
pub fn migrate(parent: &Program, seed: u32, steps: usize) -> Result<(Program, Counters), String> {
    migrate_with(parent, seed, steps, "")
}

/// Appends solver overrides to DEFAULT_OPTIONS. Use "--bare" as the first
/// token for a complete replacement with regular CLI defaults instead.
/// For example, "--targets 0 --rotate 0" requests placement alone.
pub fn migrate_with(
    parent: &Program,
    seed: u32,
    steps: usize,
    options: &str,
) -> Result<(Program, Counters), String> {
    let mut args = options.split_whitespace().peekable();
    let bare = args.next_if_eq(&"--bare").is_some();
    let mut opts = Vec::<String>::new();
    if !bare {
        opts.extend(DEFAULT_OPTIONS.split_whitespace().map(str::to_owned));
    }
    for arg in args {
        if matches!(
            arg,
            "--help"
                | "--submit"
                | "--brief"
                | "--keep"
                | "--expect"
                | "--parent"
                | "--pool"
                | "--jobs"
                | "--rounds"
                | "--steps"
                | "--seed"
                | "--stride"
                | "--replay"
        ) {
            return Err(format!("invalid library option {arg}"));
        }
        opts.push(arg.to_owned());
    }
    opts.push("--steps".into());
    opts.push(steps.to_string());
    let mut c = parse_from(opts.into_iter())?;
    c.seed = seed;
    let run = run_steps(parent, &c, seed, |_, _, _| Ok(()), |_, _| Ok(false))?;
    trace::ordered(&run.child)?;
    run.child.addresses()?;
    Ok((run.child, run.counters))
}
fn run_steps(
    root: &Program,
    c: &Config,
    seed: u32,
    mut inspect: impl FnMut(&Program, usize, &'static str) -> Result<(), String>,
    mut submit: impl FnMut(&Program, &str) -> Result<bool, String>,
) -> Result<Run, String> {
    let mut local;
    let c = if c.cluster > 0 {
        local = c.clone();
        let (a, b) = if c.band.0 == c.band.1 {
            (0, 4096)
        } else {
            c.band
        };
        let width = (b - a).min(c.cluster);
        let mut rng = Mt::native(seed ^ 0x2470e1fc);
        let x = if c.sites.is_empty() {
            a + rng.below(1 + b - a - width)
        } else {
            let site = c.sites[rng.below(c.sites.len())];
            let before = width / 4 + rng.below(width / 2 + 1);
            site.saturating_sub(before).clamp(a, b - width)
        };
        local.band = (x, x + width);
        local.cohort.band = Some(local.band);
        local.stitch.band = Some(local.band);
        &local
    } else {
        c
    };
    let mut p = root.clone();
    let begin = p.verify()?;
    let mut proposed = false;
    let mut steps = vec![];
    let mut stats = Stats::default();
    let mut total_windows = 0;
    let mut bundled = 0u64;
    let mut tables = 0u64;
    let mut scans = 0u64;
    let mut stitched = 0u64;
    let mut leap_probes = 0;
    let mut leap_accept = 0;
    let mut total_rotated = 0;
    inspect(&p, 0, "start")?;
    let mut pause = c.clone();
    pause.stitch.radius = 0;
    pause.swing.count = 0;
    pause.cohort.groups = 0;
    pause.leaps.count = 0;
    pause.lines = 0;
    // A speculative packet change that costs reads may require several
    // rotations or local edits before it pays back. Keep the last accepted
    // schedule and the changed region until that decision is resolved.
    struct Checkpoint {
        prior: Program,
        deadline: usize,
        areas: Vec<(usize, usize)>,
    }
    let mut checkpoint = None::<Checkpoint>;
    let mut history = adaptive::History::new();
    for step in 0..c.steps {
        let turn = step / c.pulse;
        let draw = seed.wrapping_add(65537u32.wrapping_mul(step as u32));
        let targeted;
        let c = if checkpoint.is_some() || step % c.pulse != 0 {
            &pause
        } else if let Some(region) = history.region(c, draw) {
            let mut next = c.clone();
            next.stitch.band = Some(region);
            next.cohort.band = Some(region);
            targeted = next;
            &targeted
        } else {
            c
        };
        let before = p.score();
        let k = stats.products;
        let h = stats.switches;
        let (mut q, desc) = walk::assign(&p, c, draw, &mut stats)?;
        let mut leaped = 0;
        let mut actions = Value::Null;
        if c.leaps.count > 0 {
            (q, actions) = leap::apply(&q, &c.leaps, draw, c.detail)?;
            leaped = actions["accepted"].as_u64().unwrap_or(0);
            leap_probes += actions["probes"].as_u64().unwrap_or(0);
            leap_accept += leaped;
        }
        let mut graft = Value::Null;
        let mut moved = 0;
        if c.stitch.radius > 0 {
            (q, graft) = stitch::sweep(&q, &c.stitch, draw, c.detail)?;
            moved = graft["accepted"].as_u64().unwrap();
            scans += graft["sequences"].as_u64().unwrap();
            stitched += moved;
        }
        let mut mode = c.cohort.clone();
        if mode.shift > 0 || mode.cross > 0 || mode.pivot != 0 {
            mode.sites.clone_from(&c.sites)
        }
        if c.mix > 0 {
            mode.tiles = if turn % 3 == 1 { c.mix } else { 0 };
            mode.across = c.cohort.across ^ (turn % 3 == 2);
        }
        let mut group = Value::Null;
        let mut areas = checkpoint
            .as_ref()
            .map(|x| x.areas.clone())
            .unwrap_or_default();
        let mut combined = 0;
        if c.cohort.groups > 0 {
            let localize = c.halo > 0 || c.carry > 0 && c.cohort.debt > 0;
            (q, group) = cohort::sweep(&q, &mode, draw, c.detail || localize)?;
            if localize {
                let updates = group["cases"].as_array_mut().unwrap();
                for e in updates.iter() {
                    let r = &e["rank"];
                    let lo = r[0].as_u64().unwrap() as usize;
                    let hi = r[1].as_u64().unwrap() as usize;
                    areas.push((lo.saturating_sub(c.halo), hi + c.halo));
                }
                if !c.detail {
                    updates.retain(|e| e["cost"] != 0);
                }
            }
            if c.mix > 0 {
                group["orientation"] = json!(if mode.tiles > 0 {
                    "tiles"
                } else if mode.across {
                    "columns"
                } else {
                    "rows"
                });
            }
            combined = group["rows"].as_u64().unwrap();
            bundled += combined;
            tables += group["states"].as_u64().unwrap();
        }
        let mut swung = Value::Null;
        if c.swing.count > 0 {
            (q, swung) = swing::sweep(&q, c, draw)?;
            if let Some(ranks) = swung["choice"]["ranks"].as_array() {
                if c.halo > 0 || c.carry > 0 {
                    for r in ranks {
                        let at = r.as_u64().unwrap() as usize;
                        areas.push((at.saturating_sub(c.halo), at + c.halo + 1));
                    }
                }
            } else if let Some(r) = swung["choice"]["rank"].as_u64() {
                let at = r as usize;
                if c.halo > 0 || c.carry > 0 {
                    areas.push((at.saturating_sub(c.halo), at + c.halo + 1));
                }
            }
        }
        let mut contracted = Value::Null;
        if c.contract > 0 {
            (q, contracted) = contract::sweep(&q, c.contract, draw, c.detail)?;
        }
        inspect(&q, step + 1, "placement")?;
        let assigned = q.score();
        let products = stats.products - k;
        let switches = stats.switches - h;
        let mut log = json!({"seed":draw,"before":before,"assigned":assigned,"products":products,"switches":switches});
        if c.cluster > 0 || c.feedback > 0 {
            log["band"] = json!(c.stitch.band);
        }
        if c.leaps.count > 0 {
            log["leaps"] = actions
        }
        if c.stitch.radius > 0 {
            log["stitch"] = graft
        }
        if c.cohort.groups > 0 {
            log["cohort"] = group
        }
        if c.swing.count > 0 {
            log["swing"] = swung;
        }
        if c.contract > 0 {
            log["contract"] = contracted;
        }
        if c.detail || before != assigned {
            log["edits"] = desc;
        }
        if c.detail && (step == 0 || assigned < begin) {
            log["proposal"] = json!(sha256(&q.emit()?))
        }
        if c.submit && (!proposed || assigned < begin) && q != p {
            let mut note = vec![];
            if c.lines > 0 {
                note.push(format!(
                    "Reassign {products} products and {switches} partials"
                ))
            }
            if c.leaps.count > 0 {
                note.push(format!("Rebuild {leaped} update schedules"))
            }
            if c.stitch.radius > 0 {
                note.push(format!(
                    "Place {moved} whole {}-product updates into new gaps",
                    c.stitch.size
                ))
            }
            if mode.tiles > 0 && c.cohort.groups > 0 {
                note.push(format!(
                    "Move {combined} packets and reschedule their input copies"
                ));
            } else if c.cohort.groups > 0 {
                note.push(format!(
                    "Combine {combined} update packets with common {} relays",
                    if mode.across { "A" } else { "B" }
                ))
            }
            if let Some(count) = log["swing"]["choice"]["count"].as_u64() {
                if (13..=14).contains(&c.swing.mode) {
                    note.push(format!(
                        "Insert {count} local input copies and redirect their users"
                    ));
                } else if c.swing.mode == 12 {
                    note.push(format!("Insert {count} staged arithmetic results"));
                } else if c.swing.mode == 11 {
                    note.push(format!("Reassociate additions in {count} disjoint regions"));
                } else if c.swing.mode == 10 {
                    note.push(format!("Reschedule {count} regions with flexible storage"));
                } else if c.swing.mode >= 8 {
                    note.push(format!(
                        "Reschedule {count} input relays and choose their consumers"
                    ));
                } else if (5..=7).contains(&c.swing.mode) {
                    note.push(format!(
                        "Eliminate {count} copies with disjoint local rescheduling"
                    ));
                } else {
                    note.push(format!(
                        "Reschedule {count} disjoint regions with forced shifts"
                    ));
                }
            } else if (13..=14).contains(&c.swing.mode) && !log["swing"]["choice"].is_null() {
                note.push(format!(
                    "Insert a new input capture near product rank {}",
                    log["swing"]["choice"]["rank"]
                ));
            } else if c.swing.mode == 12 && !log["swing"]["choice"].is_null() {
                note.push(format!(
                    "Insert a staged arithmetic result near product rank {}",
                    log["swing"]["choice"]["rank"]
                ));
            } else if c.swing.mode == 11 && !log["swing"]["choice"].is_null() {
                note.push(format!(
                    "Reassociate an addition near product rank {}",
                    log["swing"]["choice"]["rank"]
                ));
            } else if c.swing.mode == 10 && !log["swing"]["choice"].is_null() {
                note.push(format!(
                    "Reschedule a region around product rank {}",
                    log["swing"]["choice"]["rank"]
                ));
            } else if !log["swing"]["choice"]["route"].is_null() {
                note.push(format!(
                    "Reassign users while moving a capture near product rank {}",
                    log["swing"]["choice"]["rank"]
                ));
            } else if !log["swing"]["choice"]["excise"].is_null() {
                note.push(format!(
                    "Eliminate a copy and reschedule its users near product rank {}",
                    log["swing"]["choice"]["rank"]
                ));
            } else if c.swing.count > 0 && !log["swing"]["choice"].is_null() {
                note.push(format!("Move {} arithmetic or input instructions and recompute the tier allocation at product rank {}",log["swing"]["choice"]["width"],log["swing"]["choice"]["rank"]));
            }
            if c.contract > 0 {
                note.push(format!(
                    "Collapse {} copy edges",
                    log["contract"]["removed"]
                ));
            }
            let note = format!("{}. Seed {seed}, pass {}.", note.join(". "), step + 1);
            proposed = submit(&q, &note)?;
        }
        let pre = (c.focus >= 10).then(|| q.tiers.clone());
        let count = walk::rotate(&mut q, c, draw)?;
        inspect(&q, step + 1, "rotation")?;
        let exchanged = q.score();
        total_rotated += count;
        let (next, repair) =
            walk::repair_after(&p, &q, pre.as_deref(), c, draw, &areas, &mut history)?;
        if c.compress >= 2 || c.feedback > 0 {
            history.update(&p, &next);
        }
        total_windows += repair["windows"].as_u64().unwrap_or_default() as usize;
        log["exchanged"] = json!(exchanged);
        log["rotated"] = json!(count);
        log["score"] = json!(next.score());
        log["repair"] = repair;
        if c.detail {
            log["sha"] = json!(sha256(&next.emit()?))
        }
        let ceiling = begin + c.spend as usize;
        let price = next.score();
        if price <= ceiling {
            if checkpoint.take().is_some() {
                log["carry"] = json!("repaid");
            }
            p = next;
        } else if let Some(saved) = checkpoint.as_ref() {
            if step >= saved.deadline {
                p = checkpoint.take().unwrap().prior;
                log["carry"] = json!("reverted");
            } else {
                p = next;
                log["carry"] = json!("outstanding");
            }
        } else if c.carry > 0 && price <= ceiling + c.cohort.debt && step + 1 < c.steps {
            let deadline = step.saturating_add(c.carry).min(c.steps - 1);
            checkpoint = Some(Checkpoint {
                prior: p,
                deadline,
                areas,
            });
            p = next;
            log["carry"] = json!("started");
            log["deadline"] = json!(deadline + 1);
        }
        steps.push(log);
        inspect(&p, step + 1, "repair")?;
        if p.score() < begin {
            break;
        }
    }
    let counters = Counters {
        steps: steps.len(),
        scans: scans as usize,
        stitched: stitched as usize,
        bundled: bundled as usize,
        tables: tables as usize,
        rotations: total_rotated,
        windows: total_windows,
    };
    Ok(Run {
        child: p,
        steps,
        stats,
        leap_probes: leap_probes as usize,
        leap_accept,
        counters,
    })
}
fn trial_with(
    db: &mut Archive,
    c: &Config,
    i: usize,
    inspect: impl FnMut(&Program, usize, &'static str) -> Result<(), String>,
) -> Result<Value, String> {
    let seed = c.seed.wrapping_add((i as u32).wrapping_mul(c.stride));
    let parent = source(db, c, seed)?;
    let root = Program::parse(&db.fetch(&parent)?)?;
    let begin = root.score();
    let start = Instant::now();
    let mut last = start;
    let mut ancestor = parent.clone();
    let mut receipts = vec![];
    let Run {
        child: p,
        steps,
        stats,
        leap_probes,
        leap_accept,
        counters,
    } = run_steps(&root, c, seed, inspect, |q, note| {
        let row = record(db, q, &ancestor, note, last.elapsed().as_secs_f64())?;
        last = Instant::now();
        ancestor = row["sha"].as_str().unwrap().to_string();
        receipts.push(row);
        Ok(ancestor != parent)
    })?;
    let Counters {
        scans,
        stitched,
        bundled,
        tables,
        rotations: total_rotated,
        windows: total_windows,
        ..
    } = counters;
    let score = trace::ordered(&p)?;
    let ir = p.emit()?;
    let key = sha256(&ir);
    if c.submit && (score < begin || c.keep) && key != ancestor {
        let row=record(db,&p,&ancestor,&format!("Continue packet assignment through {} passes. Test {total_windows} local repairs with {total_rotated} tier shifts. Seed {seed}.",steps.len()),last.elapsed().as_secs_f64())?;
        receipts.push(row)
    } else if !c.submit && db.official(&ir)?["score"] != score {
        return Err("official cost disagrees".into());
    }
    if let Some(prefix) = &c.expect {
        if prefix.len() < 8 || !key.starts_with(prefix) {
            return Err(format!("unexpected digest {key}"));
        }
    }
    Ok(
        json!({"seed":seed,"parent":parent,"initial":begin,"score":score,"sha":key,
        "start_copies":root.ops.len()-7936,"copies":p.ops.len()-7936,
        "round":i,"seconds":start.elapsed().as_secs_f64(),"stats":stats.report(),"windows":total_windows,
        "bundled":bundled,"tables":tables,"scans":scans,"stitched":stitched,"leaps":leap_probes,"landed":leap_accept,"rotations":total_rotated,"steps":steps,"receipts":receipts}),
    )
}
fn execute(c: &Config) -> Result<(), String> {
    let next = AtomicUsize::new(0);
    let wins = AtomicUsize::new(0);
    let proposals = AtomicUsize::new(0);
    let clock = Instant::now();
    if c.submit && c.brief {
        Archive::open()?.brief(LANE,"active",&format!("Assign whole multiplication and addition groups through partial sums. {} branches of up to {} passes.",c.rounds,c.steps),None)?;
    }
    std::thread::scope(|s| {
        let workers = (0..c.jobs.min(c.rounds))
            .map(|_| {
                s.spawn(|| -> Result<(), String> {
                    let mut db = Archive::open()?;
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= c.rounds {
                            break;
                        }
                        let report = trial(&mut db, c, i)?;
                        if report["score"].as_u64() < report["initial"].as_u64() {
                            wins.fetch_add(1, Ordering::Relaxed);
                        }
                        proposals.fetch_add(
                            (report["stats"]["contexts"].as_u64().unwrap()
                                + report["landed"].as_u64().unwrap()
                                + report["stitched"].as_u64().unwrap()
                                + report["bundled"].as_u64().unwrap()
                                + report["steps"]
                                    .as_array()
                                    .into_iter()
                                    .flatten()
                                    .filter(|pass| !pass["swing"]["choice"].is_null())
                                    .count() as u64) as usize,
                            Ordering::Relaxed,
                        );
                        let mut out = std::io::stdout().lock();
                        writeln!(out, "{report}")
                            .and_then(|_| out.flush())
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for t in workers {
            t.join().map_err(|_| "worker panic")??
        }
        Ok::<(), String>(())
    })?;
    if c.submit && c.brief {
        Archive::open()?.brief(LANE,"complete",&format!("Tested {} branches and accepted {} packet assignments. {} improved the starting program in {:.1} seconds.",c.rounds,proposals.into_inner(),wins.into_inner(),clock.elapsed().as_secs_f64()),None)?;
    }
    Ok(())
}
pub fn run_cli() -> Result<(), String> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|s| s == "--replay") {
        args.next();
        let mode = args.next().unwrap_or_else(|| "wins".into());
        let keys = args
            .map(|v| v.parse::<u64>().map_err(|_| format!("unknown score {v}")))
            .collect::<Result<Vec<_>, _>>()?;
        return replay::run(&mode, &keys);
    }
    let c = parse_from(args)?;
    let result = execute(&c);
    if result.is_err() && c.submit && c.brief {
        Archive::open()?.brief(
            LANE,
            "paused",
            "A candidate failed a check. Earlier verified proposals remain in the archive.",
            None,
        )?;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arithmetic_relays_remain_packet_boundaries() {
        use sutro16::{Code, Op};
        let mut p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        for index in [3120, 1630, 152, 0] {
            let at = index
                + p.ops[index..]
                    .iter()
                    .position(|op| op.code == Code::Add)
                    .unwrap();
            let id = at + 512;
            let rename = |v: usize| v + usize::from(v >= id);
            for op in &mut p.ops[at + 1..] {
                op.a = rename(op.a);
                op.b = rename(op.b);
            }
            for output in &mut p.outputs {
                *output = rename(*output)
            }
            p.ops.insert(
                at + 1,
                Op {
                    code: Code::Copy,
                    a: id,
                    b: id,
                },
            );
            p.tiers.insert(id + 1, p.tiers[id]);
        }
        let t = trace::Trace::new(&p).unwrap();
        assert!(t.relayed.contains(&true));
        let (q,c)=migrate_with(&p,15900509,6,"--bare --lines 2 --gaps 128 --groups 240 --pause 2 --pending 2 --maxrows 2 --obstacles 46 --tree --internal --mix 3 --fork 4 --shift 4 --cross 8 --duo 6 --capture 6 --defer --pack --chain --rotate 12").unwrap();
        assert!(q.verify().unwrap() <= p.score());
        assert!(c.scans > 0 && c.tables > 0);
        q.addresses().unwrap();
        let (r, _) = contract::sweep(&p, 6, 15900509, false).unwrap();
        r.addresses().unwrap();
        assert!(r.verify().unwrap() <= p.score());
    }
    #[test]
    fn native_walk_and_cli_options_agree() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let (q, c) = migrate(&p, 9133677, 1).unwrap();
        let (same, stats) =
            migrate_with(&p, 9133677, 1, &format!("--bare {DEFAULT_OPTIONS}")).unwrap();
        assert_eq!(q, same);
        assert_eq!(c, stats);
        assert_eq!(c.steps, 1);
        assert!(c.scans > 0 && c.tables > 0 && c.stitched > 0 && c.bundled > 0 && c.windows > 0);
        let parsed = Program::parse(&q.emit().unwrap()).unwrap();
        assert!(parsed.verify().unwrap() <= 62036);
        assert!(migrate_with(&p, 0, 1, "--submit").is_err());
        assert!(migrate(&p, 0, 0).is_err());
    }
    fn seed() -> Program {
        Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap()
    }
    fn checked(p: &Program) {
        let q = Program::parse(&p.emit().unwrap()).unwrap();
        assert_eq!(q.verify().unwrap(), p.score());
        q.addresses().unwrap();
    }
    #[test]
    fn mixed_preset_matches_recorded_lineage() {
        let path: Vec<Value> = serde_json::from_str(include_str!("../lineage.json")).unwrap();
        for row in &path[2..5] {
            assert_eq!(MIXED_OPTIONS.strip_prefix("--bare ").unwrap(), row["args"]);
        }
        let p = seed();
        let (q, c) = migrate_with(&p, 11433930, 2, MIXED_OPTIONS).unwrap();
        assert!(c.bundled > 0 && c.windows > 0);
        assert!(q.score() <= p.score());
        checked(&q);
    }
    #[test]
    fn adaptive_preset_matches_recorded_branch() {
        let records: Vec<Value> = serde_json::from_str(include_str!("../records.json")).unwrap();
        let row = records.iter().find(|r| r["score"] == 61601).unwrap();
        assert_eq!(
            ADAPTIVE_OPTIONS.strip_prefix("--bare ").unwrap(),
            row["args"]
        );
        let p = seed();
        let (q, k) = migrate_with(&p, 13334505, 2, ADAPTIVE_OPTIONS).unwrap();
        assert!(k.bundled > 0 && k.windows > 0);
        checked(&q);
    }
    #[test]
    fn intermittent_joint_walk_matches_full_first_pass() {
        let p = seed();
        let options = format!("{MIXED_OPTIONS} --joint --edges --timing 3 --duo 6");
        let (q, c) = migrate_with(&p, 12231722, 1, &options).unwrap();
        let (r, d) = migrate_with(&p, 12231722, 1, &format!("{options} --pulse 3")).unwrap();
        assert_eq!(q, r);
        assert_eq!(c, d);
        checked(&q);
        assert!(migrate_with(&p, 623, 1, "--pulse 0").is_err());
        assert!(migrate_with(&p, 623, 1, "--timing 16").is_err());
        assert!(migrate_with(&p, 623, 1, "--sum-relays 8").is_err());
        assert!(migrate_with(&p, 623, 1, "--raw-relays 16").is_err());
        let (r, _) = migrate_with(
            &p,
            623,
            1,
            &format!("{options} --sum-relays 2 --raw-relays 1 --pool-outputs"),
        )
        .unwrap();
        assert!(r.verify().unwrap() <= p.score());
    }
    #[test]
    fn temporary_cost_is_rolled_back_at_branch_end() {
        let p = seed();
        let c=parse_from("--lines 0 --steps 4 --groups 410 --pause 2 --maxrows 3 --obstacles 46 --tiles 2 --debt 1 --carry 20".split_whitespace().map(str::to_owned)).unwrap();
        let run = run_steps(&p, &c, 11223, |_, _, _| Ok(()), |_, _| Ok(false)).unwrap();
        assert_eq!(run.steps[0]["carry"], "started");
        assert_eq!(run.steps[1]["carry"], "outstanding");
        assert_eq!(run.steps[3]["carry"], "reverted");
        assert_eq!(run.child, p);
    }
    #[test]
    fn targeted_cluster_contains_a_requested_cut() {
        let p = seed();
        let c = parse_from(
            "--lines 0 --cluster 60 --sites 1122,1284,1363,1554"
                .split_whitespace()
                .map(str::to_owned),
        )
        .unwrap();
        for draw in 0..8 {
            let r = run_steps(&p, &c, draw, |_, _, _| Ok(()), |_, _| Ok(false)).unwrap();
            let b = &r.steps[0]["band"];
            let (lo, hi) = (
                b[0].as_u64().unwrap() as usize,
                b[1].as_u64().unwrap() as usize,
            );
            assert_eq!(hi - lo, 60);
            assert!(c.sites.iter().any(|i| (lo..hi).contains(i)));
        }
        assert!(migrate_with(&p, 11, 1, "--sites 4096").is_err());
    }
    #[test]
    fn tile_copy_edits_preserve_primary_objective() {
        let mut p = seed();
        for draw in 0..3 {
            let (q,c)=migrate_with(&p,12771+draw,2,
               "--bare --lines 0 --groups 240 --maxrows 3 --pause 2 --pending 2 --tiles 2 --obstacles 46 --capture 6 --slide 3 --paths 60 --pack --bias -1"
            ).unwrap();
            assert!(c.bundled > 0);
            assert!(q.ops.len() <= p.ops.len());
            assert!(q.score() <= p.score());
            checked(&q);
            p = q;
        }
    }
    #[test]
    fn shorter_repair_preserves_positive_gains() {
        let mut p = seed();
        for draw in 0..5 {
            let c = Config {
                neutral: true,
                targets: 115,
                trim: true,
                ..Default::default()
            };
            let (q, _) = walk::repair(&p, &p, &c, 18917 + draw).unwrap();
            let (lean, _) = walk::repair(
                &p,
                &p,
                &Config {
                    lean: true,
                    ..c.clone()
                },
                18917 + draw,
            )
            .unwrap();
            assert!((lean.score(), lean.ops.len()) <= (q.score(), q.ops.len()));
            checked(&lean);
            let (all, _) =
                walk::repair(&p, &p, &Config { trim: false, ..c }, 18917 + draw).unwrap();
            assert_eq!(q.score(), all.score());
            assert!(q.ops.len() <= all.ops.len());
            checked(&q);
            p = q;
        }
    }
    #[test]
    fn checked_insertion_sweeps() {
        let mut p = seed();
        for (i, (size, reroute, spend)) in [(2, 0, 0), (2, 2, 1), (1, 1, 1), (3, 2, 2), (2, 4, 0)]
            .into_iter()
            .enumerate()
        {
            let cfg = stitch::Settings {
                radius: 35,
                size,
                reroute,
                spend,
                ..Default::default()
            };
            let (q, s) = stitch::sweep(&p, &cfg, 1107 + i as u32, true).unwrap();
            assert!(q.score() <= p.score() + spend);
            assert_eq!(s["lift"], p.score() as i32 - q.score() as i32);
            if i == 0 {
                assert_eq!(s["accepted"], cfg.limit);
                assert_ne!(q, p)
            }
            checked(&q);
            p = q;
        }
    }
    #[test]
    fn packet_trajectories_are_deterministic() {
        let p = seed();
        for mode in [Mode::Dynamic, Mode::Static, Mode::Equal, Mode::Identity] {
            let c = Config {
                lines: 12,
                mode,
                extend: 18,
                retier: 2,
                ..Default::default()
            };
            let mut s = Stats::default();
            let (q, _) = walk::assign(&p, &c, 19741, &mut s).unwrap();
            let (r, _) = walk::assign(&p, &c, 19741, &mut Stats::default()).unwrap();
            assert_eq!(q, r);
            assert_eq!(p.score() as i32 - q.score() as i32, s.gain);
            if mode == Mode::Dynamic {
                assert!(s.switches > 0 && s.products > 0)
            }
            if mode == Mode::Identity {
                assert_eq!(s.products, 0)
            }
            checked(&q);
        }
    }
    #[test]
    fn peers_and_reduction_rebuild() {
        let p = seed();
        let s = leap::Settings {
            count: 24,
            reach: 19,
            ties: 100,
            nodes: 8,
            ..Default::default()
        };
        let (q, stats) = leap::apply(&p, &s, 1301, true).unwrap();
        assert_eq!(stats["probes"], 24);
        assert!(q.score() <= p.score());
        checked(&q);
    }
    #[test]
    fn local_search_handles_every_margin() {
        let p = seed();
        let mut q = p.clone();
        for (i, width) in [5, 6, 7, 8, 9, 10, 12].into_iter().enumerate() {
            let c = Config {
                width,
                focus: if i < 2 { 6 } else { 4 },
                targets: 9,
                neutral: true,
                ..Default::default()
            };
            let (next, meta) = walk::repair(&p, &q, &c, 920163 + i as u32).unwrap();
            assert_eq!(meta["windows"], c.targets);
            assert!(next.score() <= q.score());
            checked(&next);
            q = next;
        }
    }
}
