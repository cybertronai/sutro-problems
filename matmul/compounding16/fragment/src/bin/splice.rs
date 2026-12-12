//! Search one donor pair or cross an anchor with several archive donors.
use serde_json::json;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_fragment::splice::{self, Counts, Frame, Options};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let has = |k: &str| args.iter().any(|a| a == k);
    if has("--help") || has("-h") {
        println!("splice [--parent best|HASH] [--donor HASH | --leaders N | --pool FILE]\n  --file LEFT.ir --donor-file RIGHT.ir\n  --changes 12 --nodes 2400 --skip 0 --stride 1 --limit N\n  --aliases 0..2 --repair N --pad P --width W --slack S\n  --endpoints N --flow F --beam N --span N --delay N --seed N\n  --exports N --partials N --relay N\n  --ties --forward --detail --check --submit --out FILE");
        return Ok(());
    }
    let mut at = 0;
    while at < args.len() {
        let v = &args[at];
        let n = match v.as_str() {
            "--parent" | "--donor" | "--leaders" | "--pool" | "--file" | "--donor-file"
            | "--changes" | "--nodes" | "--skip" | "--stride" | "--limit" | "--out"
            | "--repair" | "--pad" | "--width" | "--seed" | "--beam" | "--span" | "--slack"
            | "--delay" | "--exports" | "--partials" | "--relay" | "--aliases" | "--endpoints"
            | "--flow" => 2,
            "--ties" | "--forward" | "--detail" | "--check" | "--submit" => 1,
            _ => return Err(format!("unknown option {v}")),
        };
        at += n;
        if at > args.len() || n == 2 && args[at - 1].starts_with("--") {
            return Err(format!("missing value for {v}"));
        }
    }
    let get = |k: &str| args.windows(2).find(|v| v[0] == k).map(|p| p[1].as_str());
    let num = |k: &str, default: usize| -> Result<usize, String> {
        get(k)
            .map(|v| v.parse().map_err(|e| format!("{k}: {e}")))
            .unwrap_or(Ok(default))
    };
    let read = |path: &str| std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    let online = !has("--file") || !has("--donor-file") || has("--check") || has("--submit");
    let mut db = if online { Some(Archive::open()?) } else { None };
    let text = if let Some(path) = get("--file") {
        read(path)?
    } else {
        let db = db.as_mut().unwrap();
        let key = match get("--parent") {
            Some("best") | None => db.best()?,
            Some(v) => v.to_string(),
        };
        db.fetch(&key)?
    };
    let anchor = sha256(&text);
    let frame = Frame::new(Program::parse(&text)?)?;
    let extra = if has("--repair") || has("--endpoints") {
        let mut r = splice::Repair::default();
        r.attempts = num("--repair", r.attempts)?;
        r.pad = num("--pad", r.pad)?;
        r.width = num("--width", r.width)?;
        r.endpoints = num("--endpoints", 0)?;
        r.flow = num("--flow", 0)?;
        r.slack = num("--slack", 0)?.try_into().map_err(|_| "invalid slack")?;
        r.delay = num("--delay", r.delay as usize)?.min(3) as u8;
        r.cfg.width = num("--beam", r.cfg.width)?;
        r.cfg.span = num("--span", r.cfg.span)?;
        r.cfg.seed = num("--seed", r.cfg.seed as usize)? as u64;
        r.cfg.mode |= sutro_fragment::timing::exports(num("--exports", 0)?)
            | sutro_fragment::timing::relays(num("--relay", 0)?)
            | sutro_fragment::timing::partials(num("--partials", 0)?);
        Some(r)
    } else {
        None
    };
    let c = Options {
        changes: num("--changes", 12)?,
        nodes: num("--nodes", 2400)?,
        both: !has("--forward"),
        ties: has("--ties"),
        aliases: num("--aliases", 0)?
            .try_into()
            .map_err(|_| "invalid alias mode")?,
    };
    let pool = if let Some(path) = get("--pool") {
        read(path)?
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    } else if has("--donor-file") {
        vec![String::new()]
    } else if let Some(key) = get("--donor") {
        vec![key.to_string()]
    } else {
        db.as_ref()
            .unwrap()
            .leaders(num("--leaders", 20)?)?
            .into_iter()
            .map(|(sha, _)| sha)
            .collect()
    };
    let t0 = Instant::now();
    let mut counts = Counts::default();
    let mut checked = 0;
    let mut best = frame.score() + i32::from(c.ties);
    let mut result = json!(null);
    for id in pool
        .into_iter()
        .skip(num("--skip", 0)?)
        .step_by(num("--stride", 1)?.max(1))
        .take(num("--limit", usize::MAX)?)
    {
        if id == anchor {
            continue;
        }
        let text = if let Some(path) = get("--donor-file") {
            read(path)?
        } else {
            db.as_mut().unwrap().fetch(&id)?
        };
        let sha = sha256(&text);
        let other = Frame::new(Program::parse(&text)?)?;
        let (win, stats) = splice::search_with_repairs(&frame, &other, c, extra)?;
        counts.add(&stats);
        checked += 1;
        if has("--detail") {
            println!(
                "{}",
                json!({"pair":checked,"donor":sha,"stats":stats.json(),"score":win.as_ref().map(|q|q.0.score())})
            );
        }
        let Some((q, mut report)) = win else { continue };
        if q.score() as i32 >= best {
            continue;
        }
        let ir = q.emit()?;
        let child = sha256(&ir);
        if child == anchor || child == sha {
            continue;
        }
        report["child"] = json!(child);
        report["donor"] = json!(sha);
        report["before"] = json!([frame.score(), other.score()]);
        best = q.score() as i32;
        if has("--check") {
            let verify = db.as_mut().unwrap().official(&ir)?;
            if verify["score"] != best || verify["sha256"] != child {
                return Err("independent crossover verification failed".into());
            }
            report["verified"] = verify;
        }
        if has("--submit") {
            let note = format!(
                "Recombine {} and {} at {:?}, reverse {}. Assign crossing tiers. Cost {}",
                anchor, sha, report["cuts"], report["reverse"], best
            );
            let record = db.as_mut().unwrap().submit(
                &ir,
                &anchor,
                "rust_fragment",
                &note,
                t0.elapsed().as_secs_f64(),
            )?;
            report["receipt"] =
                json!({"seq":record.seq,"previous":record.previous,"status":record.status});
        }
        if let Some(path) = get("--out") {
            std::fs::write(path, ir).map_err(|e| e.to_string())?;
        }
        result = report;
    }
    println!(
        "{}",
        json!({"args":args,"parent":anchor,"score":frame.score(),"donors":checked,
        "stats":counts.json(),"result":result,"seconds":t0.elapsed().as_secs_f64()})
    );
    Ok(())
}
