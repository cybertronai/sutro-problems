//! Joint tier assignment and local topological repair.
use serde_json::json;
use std::time::Instant;
use sutro16::{
    flow::retime::{search, Options},
    sha256, work, Archive, Program,
};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut cfg = Options::default();
    let (mut n, mut repeat, mut chain) = (0usize, 1usize, 1usize);
    let (mut submit, mut brief, mut hits) = (false, false, false);
    let mut ids = vec![];
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--first" => cfg.first = read!(),
            "--last" => cfg.last = read!(),
            "--width" => cfg.width = read!(),
            "--gap" => cfg.gap = read!(),
            "--pad" => cfg.pad = read!(),
            "--budget" => cfg.budget = read!(),
            "--max" => cfg.max_proposals = read!(),
            "--seed" => cfg.seed = read!(),
            "--leaders" => n = read!(),
            "--chain" => chain = read!(),
            "--repeat" => repeat = read!(),
            "--submit" => submit = true,
            "--brief" => brief = true,
            "--hits" => hits = true,
            _ if k.starts_with('-') => return Err(format!("invalid option {k}")),
            _ => ids.push(k),
        }
    }
    let lane = "rust_retime";
    let mut db = Archive::open()?;
    if n > 0 {
        ids.extend(db.leaders(n)?.into_iter().map(|(key, _)| key))
    }
    if ids.is_empty() {
        ids.push(db.best()?)
    }
    let seed = cfg.seed;
    let (mut better, mut records, mut total, mut tests) = (0usize, 0usize, 0usize, 0usize);
    let wall = Instant::now();
    for (i, key) in ids.iter().cycle().take(ids.len() * repeat).enumerate() {
        let mut key = db.identify(key)?;
        let mut ir = db.fetch(&key)?;
        if submit && brief && i % 10 == 0 {
            db.brief(lane,"active",&format!("Reorder instructions to fit less expensive storage. Tested {tests} placements on {i} of {} parents.",ids.len()*repeat),Some(&key))?;
        }
        for step in 0..chain {
            let now = Instant::now();
            let p = Program::parse(&ir)?;
            cfg.seed = seed.wrapping_add((i * chain + step) as u64 * 9517);
            let start = Instant::now();
            let (q, s) = search(&p, &cfg)?;
            let seconds = start.elapsed().as_secs_f64();
            let score = q.score();
            let before = p.score();
            let out = if p == q { ir } else { q.emit()? };
            let elapsed = now.elapsed().as_secs_f64();
            let sha = sha256(&out);
            tests += s.proposals;
            let mut row = json!({"parent":key,"sha":sha,"before":before,"score":score,"search":seconds,"seconds":elapsed,
                "arcs":s.arcs,"pairs":s.pairs,"popped":s.popped,"proposals":s.proposals,"limited":s.limited,"states":s.seen,
                "tiers":s.tiers,"region":s.region,"order":s.order,"flips":s.flips,
                "seed":cfg.seed,"gap":cfg.gap,"pad":cfg.pad,"first":cfg.first,"last":cfg.last,"width":cfg.width,"budget":cfg.budget,"max":cfg.max_proposals});
            if submit {
                let note = if s.order.is_empty() {
                    format!(
                        "Test {} tier changes with up to {} extra storage cuts. Seed {}.",
                        s.proposals, cfg.gap, cfg.seed
                    )
                } else {
                    format!("Reorder {} instructions near cut {} to exchange {} values between tiers {} and {}. Seed {}.",s.order.len(),s.region.0,s.flips.len(),s.tiers.0,s.tiers.1,cfg.seed)
                };
                let rec = db.submit(&out, &key, lane, &note, elapsed)?;
                if rec.sha != sha || score != rec.score {
                    return Err("bad receipt".into());
                }
                row["status"] = json!(rec.status);
                row["seq"] = json!(rec.seq);
                records += usize::from(rec.status == "record");
                if s.gain > 0 {
                    let folder = work().join("retime");
                    std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
                    std::fs::write(folder.join(format!("{}.json", rec.seq)), row.to_string())
                        .map_err(|e| e.to_string())?;
                }
            } else if s.gain > 0 && db.official(&out)?["score"] != score {
                return Err("unmatched external check".into());
            }
            total += 1;
            if s.gain > 0 || !hits {
                println!("{row}")
            }
            if s.gain == 0 {
                break;
            }
            better += 1;
            key = sha;
            ir = out;
        }
    }
    let report=format!("Tested {tests} placements on {total} programs in {:.2} seconds. Improved {better} parents and set {records} records.",wall.elapsed().as_secs_f64());
    if submit && brief {
        db.brief(lane, "complete", &report, None)?
    }
    eprintln!("{report}");
    Ok(())
}
