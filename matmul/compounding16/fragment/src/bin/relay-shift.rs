//! High-tier population and joint low-tier order search.
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_fragment::{parity::charge::high, Trace};

fn list(s: &str) -> Result<Vec<usize>, String> {
    s.split(',')
        .map(|x| x.parse().map_err(|_| format!("invalid list {s}")))
        .collect()
}
fn pair(s: &str) -> Result<[usize; 2], String> {
    list(s)?
        .try_into()
        .map_err(|_| format!("expected two values for {s}"))
}
fn official(db: &mut Archive, p: &Program) -> Result<Value, String> {
    let ir = p.emit()?;
    let result = db.official(&ir)?;
    let digest = sha256(&ir);
    if result["score"] != p.score() || result["sha256"] != digest {
        return Err("independent relay check failed".into());
    }
    Ok(json!({"sha":digest,"score":p.score()}))
}
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut c = high::Settings::default();
    let mut x = high::Exchange::default();
    let mut key = "best".to_owned();
    let mut file = None;
    let mut out = None;
    let mut check = false;
    let mut explain = false;
    let mut submit = false;
    let mut sweep = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .map(|x| x.as_str())
                .ok_or_else(|| format!("missing value for {a}"))
        };
        let int = |v: &str| {
            v.parse::<usize>()
                .map_err(|_| format!("invalid number for {a}"))
        };
        match a.as_str() {
            "--help" | "-h" => {
                println!("relay-shift --parent best|seed|HASH [--file FILE] [--check] [--explain] [--submit] [--out FILE]");
                println!(
                    "  --floor 14 --peak 0 --radius 14 --pool 1,2 --flex 1 --shift 6 --seed 0"
                );
                println!("  [--match LO,HI] [--move OP,AFTER] [--price OP,TIER]");
                println!(
                    "  [--relay LOW,AFTER,TIER]  (redirect later reads of nearest live ancestor)"
                );
                println!("  [--loan TIER,WIDTH,SECOND] [--release OP,...]");
                println!("  [--rows A,B,LO,HI] [--columns A,B,LO,HI] [--reprice A,B]");
                println!("  [--remove OP,OP,...] [--trim] [--split LOW,AFTER] [--band LO,HI]");
                println!(
                    "  [--lead N --lag N] [--sweep FIRST,LAST]  (inclusive displacement range)"
                );
                println!(
                    "Input operations are zero-based. Repeat --split and --band for more regions."
                );
                return Ok(());
            }
            "--parent" => key = val()?.to_owned(),
            "--file" => file = Some(val()?.to_owned()),
            "--out" => out = Some(val()?.to_owned()),
            "--check" => check = true,
            "--explain" => explain = true,
            "--submit" => submit = true,
            "--seed" => c.order.seed = int(val()?)? as u64,
            "--shift" => {
                let n = int(val()?)?;
                c.order.lead = n;
                c.order.lag = n;
            }
            "--sweep" => sweep = Some(pair(val()?)?),
            "--lead" => c.order.lead = int(val()?)?,
            "--lag" => c.order.lag = int(val()?)?,
            "--radius" => c.radius = int(val()?)?,
            "--floor" => c.floor = int(val()?)?,
            "--peak" => c.peak = int(val()?)?,
            "--pool" => c.tiers = pair(val()?)?,
            "--flex" => c.flex = int(val()?)?,
            "--remove" => x.remove.extend(list(val()?)?),
            "--rows" | "--columns" => {
                let v: [usize; 4] = list(val()?)?.try_into().map_err(|_| "expected A,B,LO,HI")?;
                let [z, b, l, r] = v;
                x.roles.push((a == "--columns", [z, b], [l, r]));
            }
            "--reprice" => x.reprice.push(pair(val()?)?),
            "--loan" => {
                x.loan = Some(
                    list(val()?)?
                        .try_into()
                        .map_err(|_| "expected TIER,WIDTH,SECOND")?,
                )
            }
            "--release" => x.release.extend(list(val()?)?),
            "--match" => x.matching = Some(pair(val()?)?),
            "--move" => x.relocations.push(pair(val()?)?),
            "--price" => x.prices.push(pair(val()?)?),
            "--relay" => x.relays.push(
                list(val()?)?
                    .try_into()
                    .map_err(|_| "expected LOW,AFTER,TIER")?,
            ),
            "--trim" => x.trim = true,
            "--split" => {
                let [v, j] = pair(val()?)?;
                x.split.push((v, j))
            }
            "--band" => x.bands.push(pair(val()?)?),
            _ => return Err(format!("unknown option {a}")),
        }
    }
    if submit && file.is_some() {
        return Err("select an archived parent when submitting".into());
    }
    let mut db = Archive::open()?;
    let raw = if let Some(file) = file {
        std::fs::read_to_string(file).map_err(|e| e.to_string())?
    } else if key == "seed" {
        include_str!("../../../seeds/best_62036.ir").to_owned()
    } else {
        let id = if key == "best" {
            db.best()?
        } else {
            db.identify(&key)?
        };
        db.fetch(&id)?
    };
    let parent = sha256(&raw);
    let p = Program::parse(&raw)?;
    let before = p.verify()?;
    let t = Trace::new(&p)?;
    let mut tmp = p.clone();
    let cover = high::repack(&mut tmp, c.floor)?;
    let digest = sha256(&tmp.emit()?);
    if check {
        official(&mut db, &tmp)?;
    }
    let [first, last] = sweep.unwrap_or([0, 0]);
    if first > last || last > 31 {
        return Err("invalid sweep".into());
    }
    for d in first..=last {
        if sweep.is_some() {
            c.order.lead = d;
            c.order.lag = d;
        }
        let now = Instant::now();
        let mut counts = high::Counts::default();
        let mut order = Value::Null;
        let decision = high::inspect(&t, c, x.clone(), &mut counts, explain.then_some(&mut order))?;
        let mut report = json!({"args":args,"parent":parent,"before":before,"lead":c.order.lead,"lag":c.order.lag,"seed":c.order.seed,
            "original":{"peak":cover.peak,"loads":cover.weights,"high_price":cover.cost,"repacked":digest,"score":tmp.score()},
            "counts":counts.json(),"seconds":now.elapsed().as_secs_f64(),"feasible":decision.is_some()});
        if explain {
            report["search"] = order;
        }
        if let Some(hit) = decision {
            let q = hit.program;
            let score = q.verify()?;
            let ir = q.emit()?;
            report["child"] = json!(sha256(&ir));
            report["score"] = json!(score);
            report["details"] = hit.details;
            if check {
                official(&mut db, &q)?;
                report["verified"] = json!(true);
            }
            if submit && score < before {
                let note=format!("Repack high-tier paths and reorder low-tier operations at displacement {d}, settings {}",args.join(" "));
                let result = db.submit(
                    &ir,
                    &parent,
                    "rust_fragment",
                    &note,
                    now.elapsed().as_secs_f64(),
                )?;
                report["receipt"] = json!({"seq":result.seq,"status":result.status,"sha":result.sha,"score":result.score});
            }
            if let Some(pattern) = &out {
                std::fs::write(pattern.replace("%d", &d.to_string()), ir)
                    .map_err(|e| e.to_string())?;
            }
        }
        println!("{report}");
    }
    Ok(())
}
