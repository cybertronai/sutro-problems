//! At a fixed table of rents compare the existing input graph to
//! unrestricted one- and two-carrier timing. Recheck every transfer
//! against its own event list. These diagnostic prices ignore interactions
//! with other inputs, and are not executable program savings.
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{Archive, Code};
use sutro_pack::{pairpath, relay};
fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b > 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut db = Archive::open()?;
    let key = db.identify(&args.next().ok_or("need program digest")?)?;
    let file = args.next().ok_or("need path certificate")?;
    let jobs = args
        .next()
        .unwrap_or_else(|| "1".into())
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    if !(1..=16).contains(&jobs) {
        return Err("use 1 to 16 jobs".into());
    }
    let wide = if let Some(mode) = args.next() {
        if mode != "--many" {
            return Err("Use digest prices jobs [--many all|INPUTS [LIMIT]]".into());
        }
        let ids = match args.next().as_deref() {
            Some("all") => (0..512).collect::<Vec<_>>(),
            Some(v) => v
                .split(',')
                .map(|s| s.parse::<usize>().map_err(|_| "invalid input".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            None => return Err("select inputs".into()),
        };
        let limit = args
            .next()
            .unwrap_or_else(|| "100000".into())
            .parse::<usize>()
            .map_err(|e| e.to_string())?;
        if ids.is_empty() || ids.iter().any(|&r| r >= 512) || limit == 0 || args.next().is_some() {
            return Err("invalid inputs or limit".into());
        }
        Some((ids, limit))
    } else {
        None
    };
    let data: Value = serde_json::from_slice(&std::fs::read(&file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let p = sutro16::Program::parse(&db.fetch(&key)?)?;
    let k = data["modeled_tiers"].as_u64().ok_or("no priced tiers")? as usize;
    if !(1..=30).contains(&k) || data["ir_sha256"] != key {
        return Err("incompatible price table".into());
    }
    let rows: Vec<(usize, usize, i64, i64)> =
        serde_json::from_value(data["relay_paths"]["expanded_prices"].clone())
            .map_err(|e| e.to_string())?;
    if data["relay_paths"]["sites"]
        .as_array()
        .is_some_and(|s| !s.is_empty())
        || !data["relay_paths"]["motion"].is_null()
    {
        return Err("Need base times without additional event slots".into());
    }
    let tags = p.tags()?;
    let lives = p.lives();
    let mut lift = vec![0];
    let mut t = 0;
    let mut requests = vec![vec![]; 512];
    let mut members = (0..512).map(|v| vec![v]).collect::<Vec<_>>();
    for (i, op) in p.ops.iter().enumerate() {
        if op.code != Code::Copy || tags[i + 512] >> 31 == 1 {
            t += 2;
        }
        lift.push(t);
        if op.code == Code::Mul {
            for u in [op.a, op.b] {
                requests[tags[u] as usize & 511].push(t);
            }
        }
        if op.code == Code::Copy && tags[i + 512] >> 31 == 1 {
            members[tags[i + 512] as usize & 511].push(i + 512);
        }
    }
    let mut prices = vec![vec![0i64; t + 2]; k + 2];
    let mut unit = 1i64;
    let mut exact = true;
    for &(z, g, n, d) in &rows {
        if z == 0 || z > k || g > t || !(1..=1_000_000_000).contains(&d) || n < 0 {
            return Err("invalid rent".into());
        }
        if exact {
            let u = unit / gcd(unit, d) * d;
            if u > 1_000_000_000 {
                unit = 1_000_000_000;
                exact = false;
            } else {
                unit = u
            }
        }
    }
    for (z, g, n, d) in rows {
        prices[z][g + 1] += (n as i128 * unit as i128 / d as i128) as i64;
    }
    for r in &mut prices {
        for j in 1..r.len() {
            r[j] += r[j - 1];
        }
    }
    let start = Instant::now();
    let solo = relay::Rents::new(&prices, unit);
    let pair = pairpath::Rents::new(&prices, unit);
    if let Some((ids, limit)) = wide {
        let any = sutro_pack::unlimited::Rents::new(&prices, unit);
        let count = std::sync::atomic::AtomicUsize::new(0);
        let rows = std::thread::scope(|s| {
            let workers=(0..jobs).map(|_|s.spawn(|| {
                let mut out=vec![];
                while let Some(&r)=ids.get(count.fetch_add(1,std::sync::atomic::Ordering::Relaxed)) {
                    let tick=Instant::now();
                    let fee=pair.fee(&requests[r]);
                    let result=any.solve(&requests[r],fee,limit);
                    let taken=tick.elapsed().as_secs_f64();
                    if ids.len()<=16||r%16==0||result.clipped||result.cost!=fee {
                        eprintln!("Input {r} pair {fee} unrestricted {} peak {} width {} capped {} in {:.3}s at {:.3}s",result.cost,result.peak,result.width,result.clipped,taken,start.elapsed().as_secs_f64());
                    }
                    out.push((r,fee,result.cost,result.states,result.peak,result.width,result.clipped));
                }
                out
            })).collect::<Vec<_>>();
            let mut rows = workers
                .into_iter()
                .flat_map(|w| w.join().unwrap())
                .collect::<Vec<_>>();
            rows.sort_unstable();
            rows
        });
        let excluded = rows.iter().filter(|v| v.6).count();
        let delta = rows.iter().filter(|v| !v.6).map(|v| v.1 - v.2).sum::<i64>();
        let states = rows.iter().map(|v| v.3).sum::<u64>();
        let improved = rows.iter().filter(|v| !v.6 && v.1 > v.2).count();
        println!(
            "{}",
            json!({"key":key,"score":p.score(),"unit":unit,"exact":exact,"seconds":start.elapsed().as_secs_f64(),"jobs":jobs,
        "rows":rows,"states":states,"peak":rows.iter().map(|v|v.4).max(),"width":rows.iter().map(|v|v.5).max(),
        "better":improved,"clipped":excluded,"limit":limit,"delta":delta})
        );
        return Ok(());
    }
    let scan = |offset| {
        let mut out = vec![];
        for r in (offset..512).step_by(jobs) {
            let mut original = 0;
            let mut fixed = 0;
            for &v in &members[r] {
                let (a, b, w) = lives[v];
                let price = |z: usize| {
                    let row = &prices[z];
                    (z * w) as i64 * unit + row[lift[b]] - row[lift[a]]
                };
                original += price(p.tiers[v]);
                fixed += (1..=k + 1).map(price).min().unwrap();
            }
            let reads = &requests[r];
            let one = solo.private(0, reads);
            let fee = pair.fee(reads);
            assert!(fee <= one.fee);
            let mut trace = vec![];
            let mut branches = 0;
            if fee < fixed {
                let plan = pair.price(reads);
                assert_eq!(plan.fee, fee);
                for a in plan.actions {
                    if a.dest != 0 {
                        trace.push((a.time / 2, a.source, a.dest, a.last));
                        branches += usize::from(!a.last);
                    }
                }
            }
            out.push((r, original, fixed, one.fee, fee, branches, trace));
        }
        out
    };
    let mut results = std::thread::scope(|s| {
        let chunks = (0..jobs)
            .map(|i| s.spawn(move || scan(i)))
            .collect::<Vec<_>>();
        chunks
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let seconds = start.elapsed().as_secs_f64();
    let mut sums = [0i64; 6];
    for &(_, old, fixed, one, two, _, _) in &results {
        for (sum, v) in sums
            .iter_mut()
            .zip([old, fixed, one, two, fixed.min(one), fixed.min(two)])
        {
            *sum += v;
        }
    }
    results.sort_by_key(|r| (r.4 - r.2, r.0));
    let better = results.iter().filter(|r| r.4 < r.2).count();
    let extra = results.iter().filter(|r| r.4 < r.2.min(r.3)).count();
    println!(
        "{}",
        json!({"key":key,"score":p.score(),"unit":unit,"exact":exact,"seconds":seconds,"jobs":jobs,
        "pair_better":better,"beyond_path":extra,"totals":sums,
        "marginal":[sums[1]-sums[4],sums[1]-sums[5]],"rows":results})
    );
    Ok(())
}
