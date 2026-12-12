//! Optimize input lifetimes and partial-sum consumers together. Every row
//! and recovered schedule is verified independently of the optimizer.
mod choices;
mod graph;
mod solve;
use graph::{Task, N};
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{home, sha256, work, Archive, Code, Op, Program};
use sutro_copy_search::Mt;

#[derive(Clone, Debug)]
struct Config {
    first: usize,
    count: usize,
    dot: usize,
    dots: usize,
    seed: u64,
    rounds: usize,
    stride: usize,
    extra: usize,
    slack: usize,
    outside: usize,
    span: usize,
    radius: usize,
    band: usize,
    seconds: f64,
    rounding: usize,
    pin: bool,
    neutral: bool,
    shuffle: bool,
    integer: bool,
    dry: bool,
    submit: bool,
    verbose: bool,
    chain: bool,
    lane: String,
    prices: Option<String>,
    overlap: bool,
    focus: usize,
    separated: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            first: 0,
            count: 8,
            dot: 0,
            dots: 32,
            seed: 14293,
            rounds: 1,
            stride: 8,
            extra: 0,
            slack: 0,
            outside: 0,
            span: 36,
            radius: usize::MAX,
            band: usize::MAX,
            seconds: 12.,
            rounding: 20,
            pin: false,
            neutral: false,
            shuffle: false,
            integer: false,
            dry: false,
            submit: false,
            verbose: false,
            chain: false,
            lane: "rust_inventory".into(),
            prices: None,
            overlap: false,
            focus: 0,
            separated: false,
        }
    }
}
fn parse() -> Result<(Config, String), String> {
    let mut c = Config::default();
    let mut parent = None;
    let mut args = std::env::args().skip(1);
    while let Some(k) = args.next() {
        let mut next = || args.next().ok_or_else(|| format!("missing value for {k}"));
        macro_rules! read {
            () => {
                next()?.parse().map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--parent" => parent = Some(next()?),
            "--prices" => c.prices = Some(next()?),
            "--first" => c.first = read!(),
            "--count" => c.count = read!(),
            "--dot" => c.dot = read!(),
            "--dots" => c.dots = read!(),
            "--seed" => c.seed = read!(),
            "--rounds" => c.rounds = read!(),
            "--stride" => c.stride = read!(),
            "--extra" => c.extra = read!(),
            "--slack" => c.slack = read!(),
            "--outside" => c.outside = read!(),
            "--span" => c.span = read!(),
            "--radius" => c.radius = read!(),
            "--band" => c.band = read!(),
            "--focus" => c.focus = read!(),
            "--seconds" => c.seconds = read!(),
            "--rounding" => c.rounding = read!(),
            "--pin" => c.pin = true,
            "--neutral" => c.neutral = true,
            "--shuffle" => c.shuffle = true,
            "--integer" => c.integer = true,
            "--dry" => c.dry = true,
            "--submit" => c.submit = true,
            "--verbose" => c.verbose = true,
            "--separate" => c.separated = true,
            "--chain" => c.chain = true,
            "--overlap" => c.overlap = true,
            "--lane" => c.lane = next()?,
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if c.first >= N
        || c.dot >= 256
        || c.count > N
        || c.dots > 256
        || c.extra > 16
        || !(0.01..=7200.).contains(&c.seconds)
        || c.rounds == 0
        || c.rounds > 100000
        || c.dry && c.submit
        || !c.lane.starts_with("rust_")
    {
        return Err("invalid inventory experiment bounds".into());
    }
    Ok((c, parent.ok_or("need --parent HASH")?))
}
fn run(c: &Config, parent: String) -> Result<(), String> {
    let mut db = Archive::open()?;
    let mut key = db.identify(&parent)?;
    let mut p = Program::parse(&db.fetch(&key)?)?;
    let anchor = db.identify(c.prices.as_deref().unwrap_or(&parent))?;
    let base = Program::parse(&db.fetch(&anchor)?)?;
    let hints = choices::Prices::from(&base, &anchor)?;
    if c.submit {
        db.brief(&c.lane,"active",&format!("Reassign copy lifetimes for {} inputs and reduction edges for {} outputs over {} rounds.",c.count,c.dots,c.rounds),Some(&key))?;
    }
    let mut wins = 0;
    for i in 0..c.rounds {
        let mut opt = c.clone();
        opt.first = (c.first + i * c.stride) % 512;
        opt.dot = (c.dot + i * c.stride) % 256;
        opt.seed = c.seed.wrapping_add(i as u64 * 410083);
        let begin = Instant::now();
        let prices = hints.project(&base, &p)?;
        let mut task = Task::new(&p, &prices, &opt)?;
        let mut info = json!({"round":i,"parent":key,"before":p.score(),"prices":anchor,
            "first":opt.first,"count":opt.count,"dot":opt.dot,"dots":opt.dots,"seed":opt.seed,"extra":opt.extra,
            "options":format!("{c:?}"),"setup_s":begin.elapsed().as_secs_f64(),"columns":task.vars.len(),
            "rows":task.rows.len(),"hints":prices.k});
        task.check_parent()?;
        if c.verbose {
            eprintln!("{info}")
        }
        if c.dry {
            println!("{info}");
            continue;
        }
        let sel = solve::run(&mut task, &opt, &mut info)?;
        let q = task.build(&sel, &mut info)?;
        let score = q.verify()?;
        let elapsed = begin.elapsed().as_secs_f64();
        if score > p.score() {
            return Err(format!("objective worse than feasible reference ({score})"));
        }
        if score < p.score() {
            wins += 1
        }
        let ir = q.emit()?;
        let digest = sha256(&ir);
        info["score"] = json!(score);
        info["seconds"] = json!(elapsed);
        info["sha"] = json!(digest);
        if c.submit {
            let note=format!("Reallocate {} input trees and {} reductions. Changed {} input reads and {} sum operands. Seed {}.",c.count,c.dots,info["raw_read_changes"],info["sum_changes"],opt.seed);
            let rec = db.submit(&ir, &key, &c.lane, &note, elapsed)?;
            if rec.sha != digest || rec.score != score {
                return Err("archive result differs".into());
            }
            info["seq"] = json!(rec.seq);
            info["status"] = json!(rec.status);
        } else if db.official(&ir)?["score"] != score {
            return Err("official result differs".into());
        }
        println!("{info}");
        if c.chain {
            p = q;
            key = digest
        }
    }
    if c.submit {
        db.brief(
            &c.lane,
            "complete",
            &format!(
                "Finished {} allocation trials. {wins} improved the selected parent.",
                c.rounds
            ),
            Some(&key),
        )?;
    }
    Ok(())
}
fn main() -> Result<(), String> {
    let (c, parent) = parse()?;
    let result = run(&c, parent);
    if c.submit && result.is_err() {
        Archive::open()?.brief(
            &c.lane,
            "paused",
            "A joint inventory trial stopped early. Earlier verified programs remain available.",
            None,
        )?;
    }
    result
}
