use serde_json::json;
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use sutro16::{sha256, work, Archive, Program};
use sutro_schedule16::{
    assemble::{assemble, select},
    cluster,
    kernel::{invoke, Job},
};

#[cfg(feature = "repair")]
mod follow;

const LANE: &str = "rust_schedule";
const USAGE:&str="sutro-schedule16 TAG PARENT [options]
PARENT is an archive hash, a local IR file or best.
--engine deadlines|bridges|pressure|hybrid|cluster     --archive     --brief TEXT
--repeat N --first-step N --chain --refresh N --seed N --seed-step N --widths W1,W2,...
--width N --stride N --offset N --budget N --sample N --mode N --band N
--radius N --arity N --family N --pressure N --route N --drift N --span N
--extra N --minimum N --neutral N --maxloss N --top N --eager N --scratch N
--mutable N --native-budget N --native-band N --native-weight N --native-fixed N
--axes N --pair-gap N --inner-parity N --shift-min N --crossing N --chase N --orders N --routes N --branches N --trial-seconds S   Cluster options.
--relay N --twins N --rectangle N --spend N --min-gap N --visits N --distance N --motion N --loan N --joint N --timing N --choices N --coupled N --conflict N
--walk N --history N --stage W1,W2,... --stage-limit N --stage-keep N --stage-spend N --stage-jitter N --stage-budget N --stage-policy CSV
--repair W1,W2,... --repair-budget N --repair-limit N --repair-policy CSV --repair-focus N --flow N
--benchmark N   Measure N warm driver passes on one captured kernel result.
--capture       Save the exact request, kernel output and counters for replay.
--replay PREFIX [seed|core|all|CASE,CASE,...]   Recompute the published controls.";

struct Settings {
    tag: String,
    parent: String,
    job: Job,
    cluster: cluster::Config,
    exe: Option<PathBuf>,
    archive: bool,
    chain: bool,
    repeat: usize,
    first_step: usize,
    refresh: usize,
    seed_step: u32,
    seconds: f64,
    widths: Vec<usize>,
    capture: bool,
    benchmark: usize,
    brief: Option<String>,
    repair: Vec<usize>,
    flow: usize,
    walk: usize,
    history: usize,
    stage: Vec<usize>,
    stage_limit: usize,
    stage_keep: usize,
    stage_spend: usize,
    stage_jitter: usize,
    stage_budget: usize,
    stage_policy: String,
    repair_focus: usize,
    repair_budget: usize,
    repair_limit: usize,
    repair_policy: String,
}
fn parse(args: &[String]) -> Result<Settings, String> {
    if args.len() < 2 {
        return Err(USAGE.into());
    }
    let mut cfg = Settings {
        tag: args[0].clone(),
        parent: args[1].clone(),
        job: Job::default(),
        cluster: cluster::Config::default(),
        exe: None,
        archive: false,
        chain: false,
        repeat: 1,
        first_step: 0,
        refresh: 0,
        seed_step: 119,
        seconds: 0.,
        widths: vec![],
        capture: false,
        benchmark: 0,
        brief: None,
        repair: vec![],
        flow: 0,
        walk: 0,
        history: 1,
        stage: vec![],
        stage_limit: 360,
        stage_keep: 128,
        stage_spend: 0,
        stage_jitter: 0,
        stage_budget: 8000,
        stage_policy: "0,1,55,1,SPAN,0,0,0,0,0,0,0,0,9,6,9,1,2,2".into(),
        repair_focus: 0,
        repair_budget: 30_000,
        repair_limit: 96,
        repair_policy: "0,1,55,1,SPAN,0,0,0,0,0,0,0,0,7,6,6,1,2,2".into(),
    };
    if cfg.tag.is_empty()
        || !cfg
            .tag
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
    {
        return Err("use a short alphanumeric experiment tag".into());
    }
    let explicit_extra = args[2..].iter().any(|s| s == "--extra");
    let mut args = args[2..].iter();
    while let Some(k) = args.next() {
        match k.as_str() {
            "--archive" => {
                cfg.archive = true;
                continue;
            }
            "--capture" => {
                cfg.capture = true;
                continue;
            }
            "--chain" => {
                cfg.chain = true;
                continue;
            }
            _ => {}
        }
        let v = args
            .next()
            .ok_or_else(|| format!("missing value for {k}"))?;
        macro_rules! num {
            () => {
                v.parse()
                    .map_err(|_| format!("bad numeric option {k} {v}"))?
            };
        }
        let job = &mut cfg.job;
        match k.as_str() {
            "--engine" => job.engine = v.to_string(),
            "--orders" => cfg.cluster.orders = num!(),
            "--branches" => cfg.cluster.branches = num!(),
            "--ban" => cfg.cluster.ban = num!(),
            "--guard" => cfg.cluster.guard = num!(),
            "--joint" => cfg.cluster.joint = num!(),
            "--coupled" => cfg.cluster.coupled = num!(),
            "--conflict" => cfg.cluster.conflict = num!(),
            "--timing" => cfg.cluster.timing = num!(),
            "--choices" => cfg.cluster.choices = num!(),
            "--relay" => cfg.cluster.relay = num!(),
            "--motion" => cfg.cluster.motion = num!(),
            "--twins" => cfg.cluster.twins = num!(),
            "--rectangle" => cfg.cluster.rectangle = num!(),
            "--spend" => cfg.cluster.spend = num!(),
            "--min-gap" => cfg.cluster.min_gap = num!(),
            "--visits" => cfg.cluster.visits = num!(),
            "--distance" => cfg.cluster.distance = num!(),
            "--loan" => cfg.cluster.loan = num!(),
            "--pref" => cfg.cluster.pref = num!(),
            "--live" => cfg.cluster.live = num!(),
            "--add" => cfg.cluster.add = num!(),
            "--routes" => cfg.cluster.routes = num!(),
            "--axes" => cfg.cluster.axes = num!(),
            "--pair-gap" => cfg.cluster.pair_gap = num!(),
            "--inner-parity" => cfg.cluster.inner_parity = num!(),
            "--shift-min" => cfg.cluster.shift_min = num!(),
            "--crossing" => cfg.cluster.crossing = num!(),
            "--chase" => cfg.cluster.chase = num!(),
            "--trial-seconds" => cfg.cluster.seconds = num!(),
            "--exe" => cfg.exe = Some(PathBuf::from(v)),
            "--brief" => cfg.brief = Some(v.clone()),
            "--repeat" => cfg.repeat = num!(),
            "--first-step" => cfg.first_step = num!(),
            "--seconds" => cfg.seconds = num!(),
            "--refresh" => cfg.refresh = num!(),
            "--seed-step" => cfg.seed_step = num!(),
            "--benchmark" => cfg.benchmark = num!(),
            "--repair-focus" => cfg.repair_focus = num!(),
            "--flow" => cfg.flow = num!(),
            "--walk" => cfg.walk = num!(),
            "--history" => cfg.history = num!(),
            "--stage-limit" => cfg.stage_limit = num!(),
            "--stage-keep" => cfg.stage_keep = num!(),
            "--stage-spend" => cfg.stage_spend = num!(),
            "--stage-jitter" => cfg.stage_jitter = num!(),
            "--stage-budget" => cfg.stage_budget = num!(),
            "--stage-policy" => cfg.stage_policy = v.clone(),
            "--stage" => {
                cfg.stage = v
                    .split(',')
                    .map(|x| {
                        x.parse::<usize>()
                            .map_err(|_| "invalid stage widths".to_string())
                    })
                    .collect::<Result<_, _>>()?
            }
            "--repair-budget" => cfg.repair_budget = num!(),
            "--repair-limit" => cfg.repair_limit = num!(),
            "--repair-policy" => cfg.repair_policy = v.clone(),
            "--repair" => {
                cfg.repair = v
                    .split(',')
                    .map(|x| {
                        x.parse::<usize>()
                            .map_err(|_| "invalid repair widths".to_string())
                    })
                    .collect::<Result<_, _>>()?
            }
            "--widths" => {
                cfg.widths = v
                    .split(',')
                    .map(|x| x.parse::<usize>().map_err(|_| "invalid widths".to_string()))
                    .collect::<Result<_, _>>()?
            }
            "--width" => job.width = num!(),
            "--seed" => job.seed = num!(),
            "--budget" => job.budget = num!(),
            "--mode" => job.mode = num!(),
            "--band" => job.band = num!(),
            "--stride" => job.stride = num!(),
            "--offset" => job.offset = num!(),
            "--sample" => job.sample = num!(),
            "--extra" => job.extra = num!(),
            "--minimum" => job.minimum = num!(),
            "--neutral" => job.neutral = num!(),
            "--top" => job.top = num!(),
            "--scratch" => job.scratch = num!(),
            "--eager" => job.eager = num!(),
            "--family" => job.family = num!(),
            "--radius" => job.radius = num!(),
            "--maxloss" => job.maxloss = num!(),
            "--jitter" => job.jitter = num!(),
            "--arity" => job.arity = num!(),
            "--span" => job.span = num!(),
            "--pressure" => job.pressure = num!(),
            "--drift" => job.drift = num!(),
            "--reach" => job.reach = num!(),
            "--route" => job.route = num!(),
            "--mutable" => job.mutable = num!(),
            "--native-budget" => job.native_budget = num!(),
            "--native-band" => job.native_band = num!(),
            "--native-weight" => job.native_weight = num!(),
            "--native-speed" => job.native_speed = num!(),
            "--native-stage" => job.native_stage = num!(),
            "--native-fixed" => job.native_fixed = num!(),
            "--native-forest" => job.native_forest = num!(),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if cfg.job.engine == "deadlines" && !explicit_extra {
        cfg.job.extra = -1;
    }
    if cfg.job.engine == "pressure" && cfg.job.pressure == 0 {
        cfg.job.pressure = 2;
    }
    if cfg.job.engine == "cluster" {
        if cfg.job.span < 0
            || cfg.job.reach <= 0
            || cfg.job.arity < 2
            || cfg.benchmark != 0
            || cfg.capture
        {
            return Err("unsupported cluster options".into());
        }
    } else {
        cfg.job.validate()?;
    }
    if cfg.repeat == 0 || cfg.first_step.checked_add(cfg.repeat).is_none() {
        return Err("invalid sweep range".into());
    }
    if cfg.flow > 30 {
        return Err("invalid flow distance".into());
    }
    if !cfg.repair.is_empty() || !cfg.stage.is_empty() {
        if cfg.stage_spend > 100 || cfg.stage_jitter > 10000 {
            return Err("invalid stage cost or queue jitter".into());
        }
        if cfg.stage_limit == 0 || cfg.stage_budget == 0 || cfg.history == 0 {
            return Err("invalid stage limits or repair history".into());
        }
        if !cfg!(feature = "repair") {
            return Err("build with --features repair to enable follow-up windows".into());
        }
        if cfg.repair_focus > 7
            || (cfg.job.engine != "cluster" && cfg.repair_focus == 0)
            || cfg.repair_limit == 0
            || cfg.repair_budget == 0
        {
            return Err("invalid cluster repair settings".into());
        }
    }
    Ok(cfg)
}
fn note(job: &Job, regions: usize, changes: usize) -> String {
    let action = if job.route > 0 {
        "Transfer consecutive reads between pairs of input copies"
    } else if job.pressure > 0 {
        "Move values into cheaper tiers and repair overloaded intervals"
    } else if job.engine == "deadlines" {
        "Reorder arithmetic and reassign exterior slots"
    } else {
        "Choose storage tiers and reschedule both ends of the changed lifetimes"
    };
    let method = if job.engine == "hybrid" {
        " Choose independently between fixed and flexible copy trees."
    } else {
        ""
    };
    format!("{action}. Reschedule {regions} regions of width {} with {changes} exterior assignments.{method} Seed {}.",job.width,job.seed)
}
struct CandidateRun {
    ir: Option<String>,
    report: serde_json::Value,
    method: String,
    score: usize,
}
fn finish(
    p: &Program,
    job: &Job,
    req: &mut sutro_schedule16::kernel::Request,
    raw: &str,
    log: &str,
) -> Result<CandidateRun, String> {
    let options = job.parse(p, raw)?;
    let mut report = job.stats(req, log, options.len())?;
    let chosen = select(&options, &mut req.rng, job.neutral);
    let before = p.score();
    let projected = before as i64 - chosen.iter().map(|&i| options[i].gain as i64).sum::<i64>();
    let changes = chosen
        .iter()
        .map(|&i| options[i].changes.len())
        .sum::<usize>();
    let regions = chosen
        .iter()
        .map(|&i| options[i].patches.len())
        .sum::<usize>();
    let winners = options.iter().filter(|x| x.gain > 0).count();
    let method = note(job, regions, changes);
    let mut score = before;
    let ir = if chosen.is_empty() {
        None
    } else {
        let q = assemble(p, &options, &chosen)?;
        let text = q.emit()?;
        let physical = Program::parse(&text)?;
        score = physical.verify()?;
        if physical != q || score as i64 > projected {
            return Err(format!(
                "replay mismatch, projected {projected}, replayed {score}"
            ));
        }
        Some(text)
    };
    report["score"] = json!(score);
    report["before"] = json!(before);
    report["projected"] = json!(projected);
    report["selected"] = json!(chosen.len());
    report["winners"] = json!(winners);
    report["regions"] = json!(regions);
    report["changes"] = json!(changes);
    report["choices"] = json!(chosen
        .iter()
        .map(|&i| {
            let q = &options[i];
            (q.lo, q.hi, q.gain, &q.changes, q.route)
        })
        .collect::<Vec<_>>());
    Ok(CandidateRun {
        ir,
        report,
        method,
        score,
    })
}

fn run_cluster(p: Program, job: &Job, settings: &cluster::Config) -> Result<CandidateRun, String> {
    let cfg = cluster::Config {
        seed: job.seed,
        top: job.reach as usize,
        sample: job.sample,
        span: job.span as usize,
        radius: job.width,
        arity: job.arity as usize,
        neutral: job.neutral,
        maxloss: job.maxloss,
        extra: job.extra,
        ..settings.clone()
    };
    let before = p.score();
    let (q, stats) = cluster::sweep(p, &cfg)?;
    let score = q.score();
    let mut report = stats.json();
    report["score"] = json!(score);
    report["before"] = json!(before);
    report["proposals"] = json!(stats.considered);
    report["regions"] = json!(stats.accepted * cfg.arity);
    let ir = if stats.accepted == 0 {
        None
    } else {
        let text = q.emit()?;
        let physical = Program::parse(&text)?;
        if physical != q
            || physical.verify()? != score
            || before as i32 - score as i32 != stats.gain
        {
            return Err("cluster replay mismatch".into());
        }
        Some(text)
    };
    let action = if cfg.relay > 0 {
        "Retiming and copy-tree repair for"
    } else {
        "Exchange"
    };
    let family = if cfg.rectangle > 0 {
        "products of a two-row, two-column block at one inner index"
    } else if cfg.twins > 0 {
        "products at each of two inner indices"
    } else {
        "products sharing an input"
    };
    let unique = stats
        .events
        .iter()
        .flat_map(|e| e["dots"].as_array().into_iter().flatten())
        .filter_map(serde_json::Value::as_u64)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    report["distinct_outputs"] = json!(unique);
    let method=format!("{action} {} {family}. Rebuild all additions of {unique} distinct outputs. Accepted {} of {} groups. Seed {}.",
                       cfg.arity,stats.accepted,stats.considered,cfg.seed);
    Ok(CandidateRun {
        ir,
        report,
        method,
        score,
    })
}
fn store(path: impl AsRef<Path>, s: &str) -> Result<(), String> {
    fs::write(path, s).map_err(|e| e.to_string())
}
fn run(args: &[String]) -> Result<(), String> {
    let cfg = parse(args)?;
    let start = Instant::now();
    let base = work().join("schedule");
    let bin = cfg
        .exe
        .clone()
        .unwrap_or_else(|| base.join(&cfg.job.engine));
    let parent_dir = base.join("rust");
    fs::create_dir_all(&parent_dir).map_err(|e| e.to_string())?;
    let dir = parent_dir.join(&cfg.tag);
    fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    store(dir.join("command.json"), &json!(args).to_string())?;
    let mut log_file = File::create(dir.join("runs.jsonl")).map_err(|e| e.to_string())?;
    let source = Path::new(&cfg.parent);
    let mut archive = if !source.is_file() || cfg.archive || cfg.refresh > 0 || cfg.brief.is_some()
    {
        Some(Archive::open()?)
    } else {
        None
    };
    let mut body = if source.is_file() {
        fs::read_to_string(source).map_err(|e| e.to_string())?
    } else {
        let a = archive.as_mut().unwrap();
        let key = if cfg.parent == "best" {
            a.best()?
        } else {
            cfg.parent.clone()
        };
        a.fetch(&key)?
    };
    if let Some(msg) = &cfg.brief {
        archive
            .as_mut()
            .unwrap()
            .brief(LANE, "active", msg, Some(&sha256(&body)))?;
    }
    #[cfg(feature = "repair")]
    let mut baseline = body.clone();
    for step in cfg.first_step..cfg.first_step + cfg.repeat {
        if cfg.seconds > 0. && step > cfg.first_step && start.elapsed().as_secs_f64() >= cfg.seconds
        {
            break;
        }
        let tick = Instant::now();
        if step > cfg.first_step && cfg.refresh > 0 && step % cfg.refresh == 0 {
            let a = archive.as_mut().unwrap();
            let best = a.best()?;
            body = a.fetch(&best)?;
        }
        let mut job = cfg.job.clone();
        if !cfg.widths.is_empty() {
            job.width = cfg.widths[step % cfg.widths.len()];
        }
        job.seed = job
            .seed
            .wrapping_add(cfg.seed_step.wrapping_mul(step as u32))
            & 0x7fffffff;
        let parent = sha256(&body);
        let p = Program::parse(&body)?;
        p.verify()?;
        let stem = dir.join(format!("step-{step:04}"));
        let (mut candidate, seconds, elapsed) = if job.engine == "cluster" {
            let kernel = Instant::now();
            let result = run_cluster(p, &job, &cfg.cluster)?;
            (
                result,
                kernel.elapsed().as_secs_f64(),
                tick.elapsed().as_secs_f64(),
            )
        } else {
            let mut req = job.request(&p)?;
            let kernel = Instant::now();
            let (raw, log) = invoke(&bin, &req.data)?;
            let seconds = kernel.elapsed().as_secs_f64();
            let mut result = finish(&p, &job, &mut req, &raw, &log)?;
            let elapsed = tick.elapsed().as_secs_f64();
            if cfg.capture {
                store(stem.with_extension("input"), &req.data)?;
                store(stem.with_extension("raw"), &raw)?;
                store(stem.with_extension("counters"), &log)?;
            }
            if cfg.benchmark > 0 {
                let mut timings = Vec::new();
                for _ in 0..cfg.benchmark {
                    let t = Instant::now();
                    let p = Program::parse(&body)?;
                    p.verify()?;
                    let mut request = job.request(&p)?;
                    let replay = finish(&p, &job, &mut request, &raw, &log)?;
                    timings.push(t.elapsed().as_secs_f64());
                    if replay.ir != result.ir || request.data != req.data {
                        return Err("nondeterministic replay".into());
                    }
                }
                timings.sort_by(f64::total_cmp);
                let value = json!({"driver_repeats":cfg.benchmark,"median_seconds":timings[timings.len()/2],"seconds":timings});
                println!("driver median {:.6}s", timings[timings.len() / 2]);
                result.report["benchmark"] = value;
            }
            (result, seconds, elapsed)
        };
        let report = &mut candidate.report;
        report["step"] = json!(step);
        report["seed"] = json!(job.seed);
        report["width"] = json!(job.width);
        report["kernel_seconds"] = json!(seconds);
        report["elapsed"] = json!(elapsed);
        report["parent"] = json!(parent);
        if let Some(text) = &candidate.ir {
            let sha = sha256(text);
            store(stem.with_extension("ir"), text)?;
            report["child"] = json!(sha);
            if cfg.archive {
                let r = archive.as_mut().unwrap().submit(
                    text,
                    &parent,
                    LANE,
                    &candidate.method,
                    elapsed,
                )?;
                if r.sha != sha || r.score != candidate.score {
                    return Err("archive mismatch".into());
                }
                report["receipt"] =
                    json!({"seq":r.seq,"status":r.status,"score":r.score,"sha":r.sha});
                println!(
                    "{} {step} {} {} {}",
                    cfg.tag,
                    r.status,
                    r.score,
                    &r.sha[..16]
                );
            }
        }
        if cfg.walk > 0 {
            let arc = if cfg.archive { archive.as_mut() } else { None };
            rotate(&cfg, &stem, &mut candidate, job.seed, arc)?;
        }
        #[cfg(feature = "repair")]
        if !cfg.repair.is_empty() || !cfg.stage.is_empty() {
            let arc = if cfg.archive { archive.as_mut() } else { None };
            if step % cfg.history == 0 || cfg.refresh > 0 && step % cfg.refresh == 0 {
                baseline.clone_from(&body);
            }
            candidate.report["baseline"] = json!(sha256(&baseline));
            follow::polish(&cfg, &stem, &baseline, &mut candidate, job.seed, arc)?;
        }
        if cfg.flow > 0 {
            let arc = if cfg.archive { archive.as_mut() } else { None };
            improve_tiers(&cfg, &stem, &mut candidate, arc)?;
        }
        let report = &mut candidate.report;
        report["total_elapsed"] = json!(tick.elapsed().as_secs_f64());
        let score = report.get("final_score").unwrap_or(&report["score"]);
        println!(
            "{} {step} {} -> {} from {} proposals, {} regions, {:.3}s",
            cfg.tag,
            report["before"],
            score,
            report["proposals"],
            report["regions"],
            tick.elapsed().as_secs_f64()
        );
        writeln!(&mut log_file, "{report}").map_err(|e| e.to_string())?;
        if cfg.chain {
            if let Some(text) = candidate.ir {
                body = text;
            }
        }
    }
    Ok(())
}
fn improve_tiers(
    cfg: &Settings,
    stem: &Path,
    candidate: &mut CandidateRun,
    archive: Option<&mut Archive>,
) -> Result<(), String> {
    let Some(text) = &mut candidate.ir else {
        return Ok(());
    };
    let now = Instant::now();
    let mut p = Program::parse(text)?;
    let parent = sha256(text);
    let stats = sutro16::flow::improve(&mut p, 1, 24, cfg.flow)?;
    let mut report = json!({"pairs":stats.pairs,"savings":stats.savings,"cycles":stats.cycles,"edits":stats.edits,"parent":parent});
    if stats.savings > 0 {
        let body = p.emit()?;
        let physical = Program::parse(&body)?;
        let score = physical.verify()?;
        let sha = sha256(&body);
        if p != physical {
            return Err("tier repair replay mismatch".into());
        }
        store(stem.with_extension("flow.ir"), &body)?;
        if let Some(arc) = archive {
            let note=format!("Reallocate {} interval sets across {} tier pairs after rescheduling nearby product groups.",stats.cycles,stats.pairs);
            let r = arc.submit(&body, &parent, LANE, &note, now.elapsed().as_secs_f64())?;
            if r.sha != sha || r.score != score {
                return Err("tier repair receipt mismatch".into());
            }
            report["receipt"] = json!({"seq":r.seq,"status":r.status,"score":score,"sha":sha});
            println!("{} flow {} {} {}", cfg.tag, r.status, r.score, &r.sha[..16]);
        }
        *text = body;
        candidate.report["final_child"] = json!(sha);
        candidate.report["final_score"] = json!(score);
    }
    report["elapsed"] = json!(now.elapsed().as_secs_f64());
    candidate.report["flow"] = report;
    Ok(())
}
fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" {
        println!("{USAGE}");
        return;
    }
    let result = if args[0] == "--replay" {
        replay(&args[1..])
    } else {
        run(&args)
    };
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// Replay the fixed controls using the active native binaries. The harness
/// compares the input, emitted IR and, for timing controls, both protocol
/// streams byte for byte. It never writes to the archive.
fn replay(args: &[String]) -> Result<(), String> {
    let prefix = args.first().ok_or("supply a unique replay prefix")?;
    let selection = args.get(1).map_or("seed", String::as_str);
    let controls: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../../controls.json")).map_err(|e| e.to_string())?;
    let mut matched = 0;
    for test in controls {
        let name = test["tag"].as_str().ok_or("no control name")?;
        let seed = test["before"] == 62036;
        if !(selection == "all"
            || selection == "core" && test.get("sequence").is_none()
            || selection == "seed" && seed
            || selection.split(',').any(|q| q == name))
        {
            continue;
        }
        let tag = format!("{prefix}-{name}");
        let parent = if seed {
            sutro16::home()
                .join("seeds/best_62036.ir")
                .display()
                .to_string()
        } else {
            test["parent"]
                .as_str()
                .ok_or("no control parent")?
                .to_owned()
        };
        let mut command = vec![tag.clone(), parent];
        for word in test["args"].as_array().ok_or("no control arguments")? {
            command.push(word.as_str().ok_or("invalid control flag")?.to_owned());
        }
        if command.iter().any(|w| w == "--archive" || w == "--brief") {
            return Err("invalid control command".into());
        }
        run(&command)?;
        let dir = work().join("schedule/rust").join(&tag);
        let read = |path: &str| fs::read_to_string(dir.join(path)).map_err(|e| e.to_string());
        let log = read("runs.jsonl")?;
        let cases = test["sequence"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(std::slice::from_ref(&test));
        if log.lines().count() != cases.len() {
            return Err(format!("{name}: unexpected number of sweeps"));
        }
        let mut parent = &test["parent"];
        for (line, case) in log.lines().zip(cases) {
            let row: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let step = row["step"].as_u64().ok_or("missing replay step")?;
            if &row["parent"] != parent {
                return Err(format!("{name} step {step}: wrong parent"));
            }
            for key in [
                "step",
                "child",
                "before",
                "score",
                "proposals",
                "selected",
                "accepted",
                "strict",
                "distinct_outputs",
                "final_score",
                "final_child",
            ] {
                if let Some(expected) = case.get(key) {
                    if row[key] != *expected {
                        return Err(format!(
                            "{name} step {step}: expected {key} {expected}, observed {}",
                            row[key]
                        ));
                    }
                }
            }
            for (field, ext) in [
                ("child", "ir"),
                ("request_sha", "input"),
                ("stream_sha", "raw"),
                ("walk_sha", "walk.ir"),
                ("stage_sha", "repair-00.ir"),
            ] {
                if let Some(expected) = case.get(field) {
                    let digest = sha256(&read(&format!("step-{step:04}.{ext}"))?);
                    if digest != *expected {
                        return Err(format!(
                            "{name} step {step}: {field} mismatch, got {digest}"
                        ));
                    }
                }
            }
            parent = case.get("final_child").unwrap_or(&case["child"]);
        }
        matched += 1;
    }
    if matched == 0 {
        return Err("no controls selected".into());
    }
    println!("{matched} control(s) reproduced");
    Ok(())
}

fn rotate(
    cfg: &Settings,
    stem: &Path,
    candidate: &mut CandidateRun,
    seed: u32,
    archive: Option<&mut Archive>,
) -> Result<(), String> {
    let Some(text) = &mut candidate.ir else {
        return Ok(());
    };
    let now = Instant::now();
    let mut rng = sutro_schedule16::ties::Ties::new(seed);
    let mut p = Program::parse(text)?;
    let parent = sha256(text);
    let before = p.score();
    let top = (6 + rng.below(8)).min(*p.tiers.iter().max().unwrap());
    let width = 1 + rng.below(3);
    let mut pairs = Vec::new();
    for lo in 1..top {
        for hi in lo + 1..=(lo + width).min(top) {
            pairs.push((lo, hi));
        }
    }
    rng.shuffle(&mut pairs);
    pairs.truncate(1 + rng.below(pairs.len()));
    let changes = sutro16::flow::walk(&mut p, &pairs, cfg.walk, |n| rng.below(n))?;
    let mut report = json!({"before":before,"parent":parent,"pairs":pairs,"changes":changes});
    if !changes.is_empty() {
        let body = p.emit()?;
        let physical = Program::parse(&body)?;
        let score = physical.verify()?;
        let sha = sha256(&body);
        if p != physical || score > before {
            return Err("tier rotation mismatch".into());
        }
        if parent != sha {
            store(stem.with_extension("walk.ir"), &body)?;
            if let Some(arc) = archive {
                let note=format!("Reallocate overlapping lifetimes across {} tier pairs after changing groups of products. Seed {seed}.",changes.len());
                let r = arc.submit(&body, &parent, LANE, &note, now.elapsed().as_secs_f64())?;
                if r.sha != sha || r.score != score {
                    return Err("tier rotation receipt mismatch".into());
                }
                report["receipt"] = json!({"seq":r.seq,"status":r.status,"score":score,"sha":sha});
                println!("{} walk {} {} {}", cfg.tag, r.status, r.score, &r.sha[..16]);
            }
            *text = body;
            candidate.report["final_child"] = json!(sha);
            candidate.report["final_score"] = json!(score);
        }
    }
    report["elapsed"] = json!(now.elapsed().as_secs_f64());
    candidate.report["walk"] = report;
    Ok(())
}
