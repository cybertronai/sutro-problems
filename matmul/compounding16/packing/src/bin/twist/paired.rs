//! Forward check of the two-use certificate. Derive a signed cost
//! quotation for each use from independently calculated single-tree
//! costs and the saved potential. Compute the cheapest violating tree
//! directly on expanded event times, without reading any pair tables.
use super::{Problem, Row, Stats};
use serde_json::{json, Value};
use std::time::Instant;

pub(super) fn check(
    p: &Problem,
    proof: &Value,
    rows: &[Row],
    jobs: usize,
) -> Result<Value, String> {
    let scale = proof["scale"]
        .as_i64()
        .filter(|n| (1..=1_000_000_000).contains(n))
        .ok_or("invalid price scale")? as i128;
    let alpha: Vec<i64> =
        serde_json::from_value(proof["alpha"].clone()).map_err(|e| e.to_string())?;
    let h: Vec<i64> =
        serde_json::from_value(proof["potential"].clone()).map_err(|e| e.to_string())?;
    if proof["trees"] != 512
        || proof["axis"] != 3
        || alpha.len() != 65536
        || h.len() != 4096
        || proof["unit"] != p.price.unit
    {
        return Err("invalid charge certificate".into());
    }
    let mut charges = vec![[[0i128; 16]; 16]; 512];
    let mut tight = [0usize; 2];
    for c in 0..256 {
        let i = c / 16;
        let j = c % 16;
        for k in 0..16 {
            let a = 16 * i + k;
            let b = 256 + 16 * k + j;
            for d in 0..16 {
                let t = 16 * c + k;
                let x = rows[a].change[j][d] as i128 * scale - alpha[16 * t + d] as i128;
                let y = h[16 * c + d] as i128 - h[t] as i128 - x;
                if x > rows[a].change[j][d] as i128 * scale
                    || y > rows[b].change[i][d] as i128 * scale
                    || (k == d && (x != 0 || y != 0))
                {
                    return Err("invalid unary quotation".into());
                }
                if k != d {
                    tight[0] += usize::from(x == rows[a].change[j][d] as i128 * scale);
                    tight[1] += usize::from(y == rows[b].change[i][d] as i128 * scale);
                }
                charges[a][j][d] = x;
                charges[b][i][d] = y;
            }
        }
    }
    let started = Instant::now();
    let progress =
        sutro_pack::progress::Report::new(proof["sha"].as_str().ok_or("missing hash")?, "forward");
    let queue = std::sync::atomic::AtomicUsize::new(0);
    let worker = || -> Result<_, String> {
        let mut stats = Stats::default();
        let mut count = 0u64;
        loop {
            let r = queue.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if r >= 512 {
                break;
            }
            if r % 16 == 0 {
                eprintln!("Pairs {r}/512 in {:.2}s", started.elapsed().as_secs_f64());
            }
            let src = &p.trees[r];
            let k = if r < 256 { r % 16 } else { r / 16 - 16 };
            let tensor = |i: usize| {
                if r < 256 {
                    (r / 16) * 16 + i
                } else {
                    i * 16 + r % 16
                }
            };
            let mut slots = [0usize; 16];
            for i in 0..16 {
                let at = p.times[tensor(i)][k];
                slots[i] = src
                    .events
                    .iter()
                    .position(|e| e.time == at && !e.copy)
                    .ok_or("input read absent")?;
            }
            let mut g = src.clone();
            for a in 1..16 {
                for b in 0..a {
                    for d in (0..16).filter(|&j| j != k) {
                        for f in (0..16).filter(|&j| j != k) {
                            let fee = charges[r][a][d] + charges[r][b][f];
                            let threshold = rows[r].value as i128 - (-fee).div_euclid(scale);
                            count += 1;
                            if threshold <= 0 {
                                continue;
                            }
                            if threshold > 16 * (p.price.k + 1) as i128 * p.price.unit as i128 {
                                return Err("unavailable price".into());
                            }
                            g.events.clone_from(&src.events);
                            g.events[slots[a]].time = p.times[tensor(a)][d];
                            g.events[slots[b]].time = p.times[tensor(b)][f];
                            g.events.sort_unstable_by_key(|e| e.time);
                            while g.events.last().unwrap().copy {
                                g.events.pop();
                            }
                            if let Some(plan) =
                                g.price(&p.price.prefix, p.price.unit, threshold as i64, &mut stats)
                            {
                                return Err(format!("underpriced raw tree {r}: {a}->{d}, {b}->{f}, {} < {threshold}",plan.fee));
                            }
                        }
                    }
                }
            }
            progress.finish_input();
        }
        Ok((count, stats.expanded))
    };
    let (screened, expanded) = std::thread::scope(|s| -> Result<_, String> {
        let jobs = (0..jobs).map(|_| s.spawn(worker)).collect::<Vec<_>>();
        let mut tally = (0u64, 0usize);
        for h in jobs {
            let (n, m) = h.join().map_err(|_| "worker failed")??;
            tally.0 += n;
            tally.1 += m;
        }
        Ok(tally)
    })?;
    if screened != 13824000 {
        return Err("missing double choices".into());
    }
    Ok(
        json!({"checked":screened,"states":expanded,"single_equal":tight,"seconds":started.elapsed().as_secs_f64(),"scale":proof["scale"],"prices":proof["prices"]}),
    )
}
