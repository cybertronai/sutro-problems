//! Run and record one deterministic sequence per seed.
use serde_json::json;
use std::collections::BTreeMap;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_layout::strip::{
    drift::{run, Settings},
    outside, Limits,
};

const HELP: &str = r#"drift --parent SHA|seed --seed 1 --stages 12 --post 17
  --count N       Consecutive seeds starting at --seed (default 1)
  --band LO,HI    Half-open product interval (default 3328,4096)
  --stages N      Retiming attempts before a fragment walk (default 12)
  --span N        Maximum interval width (default 34)
  --tries N       Alternatives per stage (default 5)
  --lag N         Maximum distance past first unissued task (default 8)
  --reshape       Rotate a local addition where possible
  --bulk          Assemble a disjoint set of intervals at each stage
  --full          Use all product positions in bulk stages before band repair
  --readers N     In bulk stages, change assignments of up to N reads
  --outer Z       Require a change of boundary tiers in 1 through Z
  --couple        Require two disjoint boundary tier changes
  --post N        Number of fragment walk steps (default 17)
  --method MASK   Fragment walk mutation mask (default 839151624)
  --detail        Include individual reorderings
  --expect SHA    Require the single resulting digest
  --submit        Submit strict improvements
  --ties N        With submission, permit up to N changed ties
"#;
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut flags = BTreeMap::new();
    let mut iter = args.iter();
    while let Some(k) = iter.next() {
        let value = match k.as_str() {
            "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            "--reshape" | "--couple" | "--detail" | "--submit" | "--bulk" | "--full" => "",
            "--parent" | "--seed" | "--count" | "--band" | "--stages" | "--span" | "--tries"
            | "--lag" | "--outer" | "--post" | "--method" | "--expect" | "--ties" | "--readers" => {
                iter.next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| format!("missing {k}"))?
                    .as_str()
            }
            _ => return Err(format!("unknown option {k}")),
        };
        if flags.insert(k.as_str(), value).is_some() {
            return Err(format!("duplicate option {k}"));
        }
    }
    let has = |k: &str| flags.contains_key(k);
    let val = |k: &str, d: usize| {
        flags.get(k).map_or(Ok(d), |v| {
            v.parse::<usize>().map_err(|_| format!("invalid {k}"))
        })
    };
    let d = Settings::default();
    let band = if let Some(b) = flags.get("--band") {
        let parse = |v: &str| v.parse::<usize>().map_err(|_| "invalid band");
        let (a, b) = b.split_once(',').ok_or("select two product ranks")?;
        [parse(a)?, parse(b)?]
    } else {
        d.band
    };
    if has("--couple") && !has("--outer") {
        return Err("select exterior tiers with --outer".into());
    }
    let outer = val("--outer", 0)?;
    let c = Settings {
        band,
        stages: val("--stages", d.stages)?,
        span: val("--span", d.span)?,
        tries: val("--tries", d.tries)?,
        post: val("--post", d.post)?,
        method: val("--method", d.method)?,
        reshape: has("--reshape"),
        bulk: has("--bulk"),
        full: has("--full"),
        readers: val("--readers", 0)?,
        limits: Limits {
            lag: val("--lag", d.limits.lag)?,
            ..d.limits
        },
        outside: has("--outer").then_some(outside::Options {
            highest: outer,
            gap: 3,
            margin: 0,
            visits: 256,
            couple: has("--couple"),
            limit: 0,
        }),
    };
    let mut db = Archive::open()?;
    let parent = db.identify(match flags.get("--parent").copied().unwrap_or("seed") {
        "seed" => "f975e0d3ef376c5a",
        x => x,
    })?;
    let p = Program::parse(&db.fetch(&parent)?)?;
    let before = p.score();
    let mut best = before;
    let first = val("--seed", 1)? as u64;
    let count = val("--count", 1)?;
    let expected = flags.get("--expect").copied().unwrap_or("");
    if count == 0 || has("--expect") && (count != 1 || expected.len() < 8) {
        return Err("select a run and use --expect only for one seed".into());
    }
    let mut ties = val("--ties", 0)?;
    if ties > 0 && !has("--submit") {
        return Err("use --submit with --ties".into());
    }
    let began = Instant::now();
    let mut wins = 0;
    let mut receipts = 0;
    for i in 0..count {
        let now = Instant::now();
        let seed = first.wrapping_add(i as u64);
        let (q, mut report) = run(&p, c, seed)?;
        if !has("--detail") {
            report.as_object_mut().unwrap().remove("frames");
        }
        let ir = q.emit()?;
        let sha = sha256(&ir);
        if !sha.starts_with(expected) {
            return Err(format!("digest mismatch {sha}"));
        }
        report["sha"] = json!(sha);
        let cost = q.score();
        wins += usize::from(cost < before);
        best = best.min(cost);
        if has("--submit") && (cost < before || q != p && cost == before && ties > 0) {
            let note=format!("Reordered {} intervals with {} changed product positions, followed by up to {} fragment steps. Seed {}.",report["accepted"],report["moved"],c.post,seed);
            let r = db.submit(
                &ir,
                &parent,
                "rust_layout",
                &note,
                now.elapsed().as_secs_f64(),
            )?;
            report["receipt"] = json!([r.status, r.seq]);
            receipts += 1;
            if cost == before {
                ties -= 1
            }
        }
        report["elapsed"] = json!(now.elapsed().as_secs_f64());
        println!("{report}");
    }
    println!(
        "{}",
        json!({"args":args,"parent":parent,"before":before,"best":best,"patterns":count,
        "wins":wins,"receipts":receipts,"elapsed":began.elapsed().as_secs_f64()})
    );
    Ok(())
}
