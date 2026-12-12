use serde_json::json;
use std::time::Instant;
use sutro16::{flow, sha256, work, Archive, Program};
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut width, mut first, mut last, mut pool) = (1usize, 1usize, 30usize, 0usize);
    let (mut publish, mut brief, mut hits, mut reverse) = (false, false, false, false);
    let mut repeat = 1usize;
    let mut keys = vec![];
    while let Some(k) = args.next() {
        let mut read = || {
            args.next()
                .ok_or("missing value")?
                .parse::<usize>()
                .map_err(|_| "invalid value")
        };
        match k.as_str() {
            "--width" => width = read()?,
            "--first" => first = read()?,
            "--last" => last = read()?,
            "--leaders" => pool = read()?,
            "--repeat" => repeat = read()?,
            "--reverse" => reverse = true,
            "--submit" => publish = true,
            "--brief" => brief = true,
            "--hits" => hits = true,
            _ if k.starts_with('-') => return Err(format!("invalid option {k}")),
            _ => keys.push(k),
        }
    }
    let lane = "rust_flow";
    let mut db = Archive::open()?;
    if pool > 0 {
        keys.extend(db.leaders(pool)?.into_iter().map(|(id, _)| id))
    }
    if keys.is_empty() {
        keys.push(db.best()?)
    }
    if reverse {
        keys.reverse()
    }
    let start = Instant::now();
    let mut improved = 0;
    let mut records = 0;
    for (i, key) in keys.iter().cycle().take(keys.len() * repeat).enumerate() {
        let key = db.identify(key)?;
        if publish && brief && i % 50 == 0 {
            db.brief(
                lane,
                "active",
                &format!(
                    "Reassign whole chains between pairs of tiers. Checked {i} of {} programs.",
                    keys.len() * repeat
                ),
                Some(&key),
            )?;
        }
        let now = Instant::now();
        let body = db.fetch(&key)?;
        let mut p = Program::parse(&body)?;
        let before = p.score();
        let t = Instant::now();
        let stats = flow::improve(&mut p, first, last, width)?;
        let solve = t.elapsed().as_secs_f64();
        let score = p.score();
        if score < before {
            improved += 1
        }
        let ir = if score == before { body } else { p.emit()? };
        let elapsed = now.elapsed().as_secs_f64();
        let sha = sha256(&ir);
        let mut row = json!({"parent":key,"before":before,"score":score,"sha":sha,"solve":solve,"elapsed":elapsed,
           "pairs":stats.pairs,"scanned":stats.scanned,"relaxed":stats.relaxed,"changes":stats.edits,
           "first":first,"last":last,"width":width});
        if publish {
            let note=format!("Rebalance {} tier pairs by cancelling {} negative cycles. Tier distance up to {width}.",stats.pairs,stats.cycles);
            let rec = db.submit(&ir, &key, lane, &note, elapsed)?;
            records += usize::from(rec.status == "record");
            row["seq"] = json!(rec.seq);
            row["status"] = json!(rec.status);
            row["verify"] = json!(rec.verify_s);
            if stats.savings > 0 {
                let folder = work().join("flow");
                std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
                std::fs::write(folder.join(format!("{}.json", rec.seq)), row.to_string())
                    .map_err(|e| e.to_string())?;
            }
        } else if stats.savings > 0 && db.official(&ir)?["score"] != score {
            return Err("full score mismatch".into());
        }
        if stats.savings > 0 || !hits {
            println!("{row}")
        }
    }
    let report=format!("Checked {} programs in {:.2} seconds. Improved {improved} parents and set {records} records.",keys.len()*repeat,start.elapsed().as_secs_f64());
    eprintln!("{report}");
    if publish && brief {
        db.brief(lane, "complete", &report, None)?
    }
    Ok(())
}
