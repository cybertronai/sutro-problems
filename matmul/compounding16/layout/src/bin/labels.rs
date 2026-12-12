//! Run joint three-axis relabeling using one Z3 process per partition.
use serde_json::json;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_layout::labels::{self, prices::Screen, Limits, Partition};

const HELP: &str = r#"labels --parent SHA|seed (--sets R,C,K | --pairs RCK | --draw RCK,...)
  --sets R,C,K  One hexadecimal mask per axis (0 leaves the axis fixed)
  --pairs RCK   Decimal counts of disjoint row, column and k pairs
  --draw LIST   Sample pair counts from this comma-separated list
  --seed N      Pairing seed (default 1)
  --trials N    Draw N partitions with --draw (default 1)
  --neutral     Allow a tie and preserve copy slots during SAT search
  --fixed       Keep the input and product labels as a control
  --debt D      Permit up to D extra charges covered by savings (default 0)
  --rents FILE  Rank ties at fixed input and sum transfer prices (JSON or .gz)
  --seconds S   Per-solve Z3 timeout (default 60)
  --expect SHA  Require one solution with this digest prefix
  --submit      Send strict gains for independent checking and storage
  --ties N      Also send up to N ties with --submit
"#;

fn read_prices(file: &str) -> Result<serde_json::Value, String> {
    let data = if file.ends_with(".gz") {
        let out = std::process::Command::new("gzip")
            .args(["-dc", "--", file])
            .output()
            .map_err(|e| format!("Cannot run gzip ({e})"))?;
        if !out.status.success() {
            return Err(format!("Cannot decompress {file}"));
        }
        out.stdout
    } else {
        std::fs::read(file).map_err(|e| e.to_string())?
    };
    serde_json::from_slice(&data).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut parent = None;
    let mut prices = None;
    let mut sets = None;
    let mut pairs = None;
    let mut shapes = Vec::<usize>::new();
    let mut opt = Limits::default();
    let mut seed = 1u64;
    let mut trials = 1usize;
    let mut expect = None;
    let mut seconds = 60u32;
    let mut submit = false;
    let mut ties = 0usize;
    while let Some(k) = args.next() {
        macro_rules! text {
            () => {
                args.next()
                    .ok_or_else(|| format!("Missing value for {k}"))?
            };
        }
        macro_rules! read {
            () => {
                text!()
                    .parse()
                    .map_err(|_| format!("Invalid value for {k}"))?
            };
        }
        match k.as_str() {
            "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            "--rents" => prices = Some(text!()),
            "--parent" => parent = Some(text!()),
            "--sets" => {
                let masks = text!()
                    .split(',')
                    .map(|s| u16::from_str_radix(s, 16).map_err(|_| "Invalid hexadecimal set"))
                    .collect::<Result<Vec<_>, _>>()?;
                sets = Some(
                    <[u16; 3]>::try_from(masks).map_err(|_| "Expected three hexadecimal sets")?,
                )
            }
            "--pairs" => pairs = Some(read!()),
            "--draw" => {
                shapes = text!()
                    .split(',')
                    .map(|s| s.parse().map_err(|_| "Invalid pair count"))
                    .collect::<Result<Vec<_>, _>>()?
            }
            "--seed" => seed = read!(),
            "--trials" => trials = read!(),
            "--seconds" => seconds = read!(),
            "--expect" => expect = Some(text!()),
            "--neutral" => opt.neutral = true,
            "--fixed" => opt.fixed = true,
            "--debt" => opt.debt = read!(),
            "--submit" => submit = true,
            "--ties" => ties = read!(),
            _ => return Err(format!("Unknown option {k}")),
        }
    }
    let parent = parent.ok_or(HELP)?;
    if [sets.is_some(), pairs.is_some(), !shapes.is_empty()]
        .into_iter()
        .filter(|v| *v)
        .count()
        != 1
    {
        return Err(HELP.into());
    }
    if trials == 0 || trials > 1 && (shapes.is_empty() || expect.is_some()) || ties > 0 && !submit {
        return Err("Invalid trials, expected digest or ties".into());
    }
    for &shape in &shapes {
        Partition::pairs(shape, seed)?;
    }
    let mut db = Archive::open()?;
    let key = db.identify(if parent == "seed" {
        "f975e0d3ef376c5a"
    } else {
        &parent
    })?;
    let p = Program::parse(&db.fetch(&key)?)?;
    let before = p.verify()?;
    if prices.is_some() && !opt.neutral {
        return Err("--rents requires --neutral to preserve copy slots".into());
    }
    let mut screen = prices
        .map(|path| Screen::new(&p, &key, &read_prices(&path)?))
        .transpose()?;
    for trial in 0..trials {
        let now = Instant::now();
        let mut row = json!({"parent":key,"before":before,"trial":trial,"neutral":opt.neutral,"fixed":opt.fixed,"debt":opt.debt});
        let (mask, origin) = if let Some(masks) = sets {
            row["sets"] = json!(masks);
            (Partition::sets(masks)?, format!("sets {masks:?}"))
        } else {
            let shape = pairs.unwrap_or_else(|| shapes[labels::draw(&mut seed, shapes.len())]);
            row["shape"] = json!(shape);
            row["seed"] = json!(seed);
            (
                Partition::pairs(shape, seed)?,
                format!("shape {shape}, seed {seed}"),
            )
        };
        let outcome = labels::solve(&p, mask, opt, seconds)?;
        let digest = outcome.report["child"]["sha"].as_str().unwrap_or_default();
        if expect
            .as_ref()
            .is_some_and(|s: &String| s.is_empty() || !digest.starts_with(s))
        {
            return Err(format!("Unexpected child {digest:?}"));
        }
        if let Some(q) = outcome.child {
            let score = q.score();
            let ir = q.emit()?;
            if let Some(ref mut rank) = screen {
                if p.ops.len() == q.ops.len() {
                    row["price"] = rank.compare(&q)?;
                }
            }
            if submit && digest != key && (score < before || ties > 0) {
                let note=format!("Reassign products and raw copies using {origin}, debt {}, neutral {}, fixed {}.",opt.debt,opt.neutral,opt.fixed);
                let r = db.submit(&ir, &key, "rust_layout", &note, now.elapsed().as_secs_f64())?;
                if r.sha != digest || r.score != score {
                    return Err("Bad archive receipt".into());
                }
                row["receipt"] = json!(r.seq);
                ties -= usize::from(score == before);
            } else if score < before && db.official(&ir)?["score"] != score {
                return Err("Independent score disagrees".into());
            }
            if sha256(&ir) != digest {
                return Err("Inconsistent witness".into());
            }
        }
        row["result"] = outcome.report;
        row["seconds"] = json!(now.elapsed().as_secs_f64());
        println!("{row}");
    }
    Ok(())
}
