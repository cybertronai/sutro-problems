//! Test whether the unrounded lower bound is attainable. Integer
//! arithmetic on the price denominator, followed by a SAT feasibility
//! check. Any emitted program still goes through both external checkers.
mod data;
mod domains;
mod encode;
mod lrat;
mod proof;
use data::Data;
use encode::Encoder;
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};

fn main() -> Result<(), String> {
    let clock = Instant::now();
    let mut args = std::env::args().skip(1);
    let mut db = Archive::open()?;
    let key = db.identify(&args.next().ok_or("missing program")?)?;
    let file = PathBuf::from(args.next().ok_or("missing tree prices")?);
    let mut limit = 0;
    let mut slack = 0i64;
    let mut trace = None;
    let mut proof_file = None;
    let mut trim = None;
    let mut witness = None;
    let mut pin = 100;
    let mut seed = 15237;
    let mut incremental = true;
    let mut rounds = 80;
    let mut submit = false;
    while let Some(k) = args.next() {
        match k.as_str() {
            "--trace" => trace = Some(PathBuf::from(args.next().ok_or("missing trace file")?)),
            "--check" => proof_file = Some(PathBuf::from(args.next().ok_or("missing proof")?)),
            "--trim" => trim = Some(PathBuf::from(args.next().ok_or("missing original proof")?)),
            "--dense" => incremental = false,
            "--submit" => submit = true,
            "--witness" => witness = Some(db.identify(&args.next().ok_or("missing witness")?)?),
            "--pin" => {
                pin = args
                    .next()
                    .ok_or("missing pin percentage")?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
            }
            "--seed" => {
                seed = args
                    .next()
                    .ok_or("missing seed")?
                    .parse::<u32>()
                    .map_err(|e| e.to_string())?
            }

            "--slack" => {
                slack = args
                    .next()
                    .ok_or("missing slack in price ticks")?
                    .parse::<i64>()
                    .map_err(|e| e.to_string())?;
            }
            "--rounds" => {
                rounds = args
                    .next()
                    .ok_or("missing rounds")?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
            }
            "--conflicts" => {
                limit = args
                    .next()
                    .ok_or("missing conflicts")?
                    .parse::<i32>()
                    .map_err(|e| e.to_string())?
            }
            _ => return Err(format!("invalid option {k}")),
        }
    }
    let p = Program::parse(&db.fetch(&key)?)?;
    let cost = p.verify()?;
    let mut data = Data::from(&p, &key, &file)?;
    if !(0..=10000).contains(&slack) || data.price.len() + (slack / data.unit) as usize > 64 {
        return Err("unavailable price range for slack".into());
    }
    // A lifetime with z above the first unpriced tier can move down
    // to that tier in the relaxation. This saves at least one whole
    // read per tier. Include all affordable unpriced tiers explicitly.
    let width = data.price[0].len();
    for _ in 0..slack / data.unit {
        data.price.push(vec![0; width]);
    }
    data.slack = slack;
    let mut e = Encoder::new(&data);
    if trace.is_some() || proof_file.is_some() {
        e.f.capture();
    }
    e.inputs(&data)?;
    let trees = clock.elapsed().as_secs_f64();
    e.sums(&data)?;
    let audit = e.prepare(&data, rounds, incremental)?;
    eprintln!(
        "Pruning removed {} in {} rounds. {:?}",
        audit.removed, audit.rounds, audit.failure
    );
    eprintln!(
        "{} states, {} arcs, {} intervals, bound {}/{}",
        e.states, e.transitions, e.slots, e.bound, data.unit
    );
    if e.bound > cost as i128 * data.unit as i128 {
        return Err("invalid bound".into());
    }
    if let Some(hint) = &witness {
        if pin > 100 {
            return Err("invalid pin".into());
        }
        let q = Program::parse(&db.fetch(hint)?)?;
        if !(e.bound..=e.bound + slack as i128).contains(&(q.verify()? as i128 * data.unit as i128))
        {
            return Err("expected a cost-optimal witness".into());
        }
        let w = data::Witness::from(&data, &q)?;
        e.witness(&w, &data, pin, seed)?;
    }
    if audit.failure.is_none() {
        e.resources(&data);
    }
    let prep = clock.elapsed().as_secs_f64();
    eprintln!(
        "{} clauses, {} vars. Built in {:.3}s",
        e.f.clauses, e.f.vars, prep
    );
    let mut certified = None;
    if trim.is_some() && proof_file.is_none() {
        return Err("--trim also requires --check".into());
    }
    let answer = if let Some(file) = &proof_file {
        if witness.is_some() || trace.is_some() || audit.failure.is_some() {
            return Err("incompatible check".into());
        }
        if let Some(raw) = &trim {
            lrat::trim(raw, file, e.f.clauses + 1)?;
        }
        let v = lrat::check(e.f.cnf().unwrap(), e.f.vars, file)?;
        certified = Some(
            json!({"added":v.clauses,"sources":v.original,"core":e.core(&data,&v.used),"steps":v.steps}),
        );
        Some(false)
    } else if let Some(file) = &trace {
        if witness.is_some() || audit.failure.is_some() {
            return Err("cannot trace a restricted search".into());
        }
        proof::trace(e.f.cnf().unwrap(), file)?;
        Some(false)
    } else {
        e.f.solve(limit)?
    };
    let elapsed = clock.elapsed().as_secs_f64();
    let mut result = json!({"sha":key,"score":cost,"cost":e.bound,"unit":data.unit,"sites":data.sites,"states":e.states,"transitions":e.transitions,"expanded":e.stats.expanded,"terms":e.terms,
        "reservations":e.slots,"tight":e.sparse,"variables":e.f.vars,"clauses":e.f.clauses,"conflicts":limit,"feasible":answer,
        "trees_s":trees,"encode_s":prep,"seconds":elapsed});
    result["slack"] = json!(slack);
    result["penalties"] = json!(e.penalty_count);
    result["propagation"] = json!({"removed":audit.removed,"rounds":audit.rounds,"failure":audit.failure,"limit":rounds});
    if let Some(proof) = certified {
        result["checked"] = proof;
    }
    result["incremental"] = json!(incremental);
    if let Some(ref hint) = witness {
        result["pin"] = json!({"sha":hint,"percent":pin,"seed":seed});
        if answer == Some(false) {
            return Err("positive control rejected".into());
        }
    }
    if answer == Some(true) {
        let q = e.decode(&data)?;
        let score = q.score();
        let ir = q.emit()?;
        let sha = sha256(&ir);
        result["winner"] = json!({"score":score,"sha":sha});
        if submit {
            let note=format!("Choose among all minimum-price input paths and addition assignments with {} extra copy slots. {} input choices and {} sum options.",data.sites,e.states,e.terms);
            let r = db.submit(&ir, &key, "rust_tight", &note, elapsed)?;
            if r.score != score || r.sha != sha {
                return Err("archive differs".into());
            }
            result["status"] = json!(r.status);
            result["seq"] = json!(r.seq);
        } else if db.official(&ir)?["score"] != score {
            return Err("independent score differs".into());
        }
    }
    println!("{result}");
    Ok(())
}
