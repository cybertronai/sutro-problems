//! Check complete permutations using only integer prices. For a batch of
//! price tables, compute a lower and upper table by taking the smallest
//! and largest charge at each (tier,time). The fee of a fixed schedule is
//! monotone in each charge, as is the minimum over feasible schedules.
//! Where both extrema agree, EVERY table has that same minimum. Only
//! compare fees for identical requests, before the capacity deduction.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

type Charge = (usize, usize, i64);
type Bounds = Vec<(Vec<usize>, i64)>;

fn brackets(reg: &Region, rows: &[Vec<Charge>]) -> Result<(Vec<i64>, Vec<i64>), String> {
    let mut lo = vec![0; reg.len()];
    let mut hi = lo.clone();
    for row in rows {
        for &(z, t, d) in row {
            let j = reg.index(z, t).ok_or("bad capacity price")?;
            lo[j] = lo[j].min(d);
            hi[j] = hi[j].max(d);
        }
    }
    Ok((lo, hi))
}

fn common_prices(
    book: &Book,
    patterns: &[Vec<i16>],
    group: &[&Value],
) -> Result<Vec<Option<i64>>, String> {
    let rows = group
        .iter()
        .map(|w| serde_json::from_value(w["delta"].clone()).map_err(|e| e.to_string()))
        .collect::<Result<Vec<Vec<Charge>>, String>>()?;
    let mut dates = BTreeSet::from([0]);
    let mut tiers = 1;
    for &(z, t, _) in rows.iter().flatten() {
        if z == 0 || z > book.price.k {
            return Err("invalid tier".into());
        }
        dates.insert(t);
        tiers = tiers.max(z);
    }
    let reg = Region::new(book.zero.len() - 1, dates, tiers)?;
    let (lo, hi) = brackets(&reg, &rows)?;
    let lower = reg.update(book, &lo)?;
    let upper = reg.update(book, &hi)?;
    patterns
        .iter()
        .map(|p| {
            let a = lower.lookup(p)?;
            let b = upper.lookup(p)?;
            if a > b {
                return Err("nonmonotone minimum".into());
            }
            Ok((a == b).then_some(a))
        })
        .collect()
}

fn check_group(
    book: &Book,
    order: &[u16],
    patterns: &[Vec<i16>],
    group: &[&Value],
    counter: &AtomicUsize,
    total: usize,
    progress: &sutro_pack::progress::Report,
) -> Result<Bounds, String> {
    let same = common_prices(book, patterns, group)?;
    let mut out = vec![];
    for item in group {
        let case = &item["case"];
        let (ranks, _, _, alt) = apply_move(order, case)?;
        let changed = schedules(&alt)?;
        if changed[512..].iter().any(|p| !scan::valid(p)) {
            return Err("impossible addition date".into());
        }
        let r = active_prices(book, order, &ranks, &changed, case)?;
        let d = parse_delta(&item["delta"], &r)?;
        let current = r.update(book, &d)?;
        let mut sum = -current.price.deduction;
        for (i, p) in changed.iter().enumerate() {
            if let Some(v) = same[i].filter(|_| p == &patterns[i]) {
                sum += v;
            } else {
                sum += current.lookup(p)?;
            }
        }
        if item["best"] != sum {
            return Err(format!("price mismatch at {ranks:?}"));
        }
        out.push((ranks, sum));
        let n = counter.fetch_add(1, Relaxed) + 1;
        if n.is_multiple_of(100) || n == total {
            eprintln!("{n}/{total} window prices verified");
        }
        progress.finish_input();
    }
    Ok(out)
}

fn grouped(
    book: &Book,
    order: &[u16],
    key: &str,
    items: &[Value],
    jobs: usize,
) -> Result<Bounds, String> {
    if items.is_empty() {
        return Ok(vec![]);
    }
    let mut groups = BTreeMap::<usize, Vec<&Value>>::new();
    for w in items {
        if w["case"].get("embedding").is_some() {
            return Err("unexpected embedding".into());
        }
        let (_, i, _, _) = apply_move(order, &w["case"])?;
        groups.entry(book.times[i] / 120).or_default().push(w);
    }
    let groups = groups.into_values().collect::<Vec<_>>();
    let groups = groups
        .iter()
        .flat_map(|g| g.chunks(256))
        .collect::<Vec<_>>();
    let patterns = schedules(order)?;
    let next = AtomicUsize::new(0);
    let count = AtomicUsize::new(0);
    let progress = sutro_pack::progress::Report::series(key, "windows", items.len());
    std::thread::scope(|s| {
        let workers = (0..jobs)
            .map(|_| {
                s.spawn(|| -> Result<Bounds, String> {
                    let mut out = vec![];
                    while let Some(group) = groups.get(next.fetch_add(1, Relaxed)) {
                        out.append(&mut check_group(
                            book,
                            order,
                            &patterns,
                            group,
                            &count,
                            items.len(),
                            &progress,
                        )?);
                    }
                    Ok(out)
                })
            })
            .collect::<Vec<_>>();
        let mut out = vec![];
        for h in workers {
            out.append(&mut h.join().map_err(|_| "window audit worker")??);
        }
        Ok(out)
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn audit(
    book: &Book,
    order: &[u16],
    key: &str,
    score: usize,
    doc: Value,
    hash: String,
    jobs: usize,
    shared: bool,
) -> Result<Value, String> {
    let unit = book.price.unit;
    let target = (score as i64 - 1) * unit;
    let width = doc["width"].as_u64().ok_or("window width")? as usize;
    if doc["sha"] != key || doc["prices"] != hash || doc["unit"] != unit || doc["score"] != score {
        return Err("wrong order or prices".into());
    }
    let mut res = windows::scan_window(book, key, order, score, width, jobs)?;
    let lo = res["base"].as_i64().ok_or("base cost")?;
    if lo <= target || lo > score as i64 * unit {
        return Err("need a tight parent proof".into());
    }
    let mut bounds = BTreeMap::<Vec<usize>, [i64; 2]>::new();
    let mut need = BTreeSet::new();
    let start: Bounds =
        serde_json::from_value(res["negative"].take()).map_err(|e| e.to_string())?;
    for (r, price) in start {
        if price <= target {
            need.insert(r.clone());
        }
        if bounds.insert(r, [price, price]).is_some() {
            return Err("duplicate move".into());
        }
    }
    if res["eligible"] != need.len() {
        return Err("different number of eligible moves".into());
    }
    let mut single = vec![];
    let mut regular = vec![];
    let items = doc["witnesses"].as_array().ok_or("missing witnesses")?;
    for w in items {
        let r: Vec<usize> =
            serde_json::from_value(w["case"]["sources"].clone()).map_err(|e| e.to_string())?;
        if !need.remove(&r) || w["case"].get("ranks").is_some() {
            return Err("duplicate or unnecessary price".into());
        }
        if w["best"].as_i64().ok_or("window price")? <= target {
            return Err("weak window bound".into());
        }
        if shared
            && ["embedding", "extra", "scope"]
                .iter()
                .all(|&k| w["case"].get(k).is_none())
        {
            regular.push(w.clone());
        } else {
            single.push(w.clone());
        }
    }
    let open = need.into_iter().collect::<Vec<_>>();
    if doc["open"] != json!(open) {
        return Err("unreported unresolved moves".into());
    }
    let mut checked = verify_changes(book, order, score, &hash, jobs, &single)?;
    checked.append(&mut grouped(book, order, key, &regular, jobs)?);
    for (r, v) in checked {
        bounds.get_mut(&r).ok_or("missing sequence")?[1] = v;
    }
    let remain = bounds
        .iter()
        .filter(|(_, r)| r[1] <= target)
        .map(|(r, _)| r)
        .collect::<Vec<_>>();
    if remain != open.iter().collect::<Vec<_>>() {
        return Err("missing bounds".into());
    }
    let floor = bounds
        .values()
        .map(|r| r[1])
        .filter(|&v| v > target)
        .fold(lo, i64::min);
    res.as_object_mut().unwrap().remove("negative");
    res["prices"] = json!(hash);
    res["floor"] = json!(floor);
    res["bounds"] = json!(bounds.into_iter().collect::<Vec<_>>());
    res["closed"] = json!(res["legal"].as_u64().unwrap() as usize - open.len());
    res["revised"] = json!(items.len());
    res["open"] = json!(open);
    Ok(res)
}

/// Collect the smallest available updates, keeping unresolved orders
/// explicit. This step only selects candidates. The audit regenerates
/// both the requested set and all the reported costs from scratch.
pub(crate) fn collect(
    spec: &Value,
    key: &str,
    hash: &str,
    score: usize,
    unit: i64,
) -> Result<Value, String> {
    use std::io::{BufRead, BufReader};
    let scan =
        std::fs::read(spec["scan"].as_str().ok_or("scan file")?).map_err(|e| e.to_string())?;
    let data: Value = serde_json::from_slice(&scan).map_err(|e| e.to_string())?;
    if data["sha"] != key
        || data["score"] != score
        || data["prices"] != hash
        || data["unit"] != unit
    {
        return Err("wrong scan or prices".into());
    }
    let inputs: Vec<String> =
        serde_json::from_value(spec["logs"].clone()).map_err(|e| e.to_string())?;
    let width = data["width"].as_u64().ok_or("window length")? as usize;
    let target = (score as i64 - 1) * unit;
    let mut cases = BTreeMap::new();
    for row in data["negative"].as_array().ok_or("missing estimates")? {
        if row[1].as_i64().ok_or("price")? <= target {
            let sources: Vec<usize> =
                serde_json::from_value(row[0].clone()).map_err(|e| e.to_string())?;
            if sources.len() != width
                || cases.insert(sources, None::<(usize, i64, Value)>).is_some()
            {
                return Err("invalid order list".into());
            }
        }
    }
    if data["eligible"] != cases.len() {
        return Err("wrong order count".into());
    }
    for path in inputs {
        let lines = BufReader::new(std::fs::File::open(&path).map_err(|e| format!("{path} {e}"))?);
        for line in lines.lines() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            let mut r: Value = serde_json::from_str(&line).map_err(|e| format!("{path} {e}"))?;
            if r["prices"] != hash || r["unit"] != unit {
                return Err(format!("wrong prices in {path}"));
            }
            let sources: Vec<usize> =
                serde_json::from_value(r["case"]["sources"].clone()).map_err(|e| e.to_string())?;
            let entry = cases.get_mut(&sources).ok_or("unexpected window")?;
            let best = r["best"].as_i64().ok_or("bound")?;
            if best <= target {
                continue;
            }
            let size = r["delta"].as_array().ok_or("changes")?.len();
            if entry
                .as_ref()
                .is_none_or(|(len, b, _)| size < *len || size == *len && best > *b)
            {
                let item = json!({"best":best,"case":r["case"].take(),"delta":r["delta"].take()});
                *entry = Some((size, best, item));
            }
        }
    }
    let mut witnesses = vec![];
    let mut open = vec![];
    for (r, price) in cases {
        if let Some((_, _, item)) = price {
            witnesses.push(item);
        } else {
            open.push(r);
        }
    }
    Ok(
        json!({"sha":key,"unit":unit,"score":score,"prices":hash,"width":width,
        "witnesses":witnesses,"open":open}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn charges_use_extrema_per_coordinate_and_include_unchanged_prices() {
        let r = Region::new(8, BTreeSet::from([1, 4, 7]), 2).unwrap();
        let data = vec![
            vec![(1, 1, -1), (2, 4, 3)],
            vec![(1, 1, 1), (2, 4, 1)],
            vec![(1, 7, -4)],
        ];
        let (lo, hi) = brackets(&r, &data).unwrap();
        assert_eq!(lo, [-1, 0, -4, 0, 0, 0]);
        assert_eq!(hi, [1, 0, 0, 0, 3, 0]);
        assert!(brackets(&r, &[vec![(2, 5, 4)]]).is_err());
    }
}
