//! An exact lower bound allowing changes to the complete reduction tree
//! of every output. Prices are arbitrary nonnegative rationals. Coerce
//! them to a common denominator and perform all pricing with integers.
//! Fix product/add output identities, their slots and all input routing.
//! A program must match every partial to a later addition input or exit.
use serde_json::{json, Value};
use std::path::PathBuf;
use sutro16::{home, work, Archive, Code, Program};
use sutro_pack::matching::INF;
use sutro_pack::{
    expanded::{self, Timeline},
    forest,
};
const RAW: u32 = 1 << 31;
fn hungarian(cost: &[Vec<i128>]) -> Result<i128, String> {
    sutro_pack::matching::optimal(cost).map(|p| p.cost)
}
fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b > 0 {
        (a, b) = (b, a % b)
    }
    a
}
fn report(
    p: &Program,
    key: &str,
    file: &PathBuf,
    trees: bool,
    relays: bool,
) -> Result<Value, String> {
    let score = p.verify()?;

    let data: Value = serde_json::from_slice(&std::fs::read(file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if data["ir_sha256"] != key {
        return Err("price digest mismatch".into());
    }
    let k = data["modeled_tiers"].as_u64().ok_or("missing tiers")? as usize;
    if !(1..=64).contains(&k) {
        return Err("unexpected tier count".into());
    }
    let sites: Vec<(usize, usize)> = if trees && data["input_trees"].get("sites").is_some() {
        serde_json::from_value(data["input_trees"]["sites"].clone()).map_err(|e| e.to_string())?
    } else {
        vec![]
    };
    let Timeline {
        program,
        lives: live,
        project,
        ..
    } = Timeline::new(p, &sites)?;
    let p = &program;
    let tags = p.tags()?;
    let n = p.ops.len() + 1;
    let mut rent = vec![vec![0i128; n + 1]; k + 1];
    let source = if sites.is_empty() {
        &data["capacity_prices"]
    } else {
        &data["input_trees"]["expanded_prices"]
    };
    let rows: Vec<[usize; 4]> =
        serde_json::from_value(source.clone()).map_err(|e| e.to_string())?;
    let mut scale = 1i128;
    let mut exact = true;
    for &[z, t, a, b] in &rows {
        if !(1..=k).contains(&z) || t >= n || a > 1000000000 || b == 0 || b > 1000000000 {
            return Err("invalid price".into());
        }
        if exact {
            scale = scale * b as i128 / gcd(scale, b as i128);
            if scale > 1000000000000 {
                scale = 1000000000000;
                exact = false
            }
        }
    }
    if !sites.is_empty() {
        let full = rows
            .iter()
            .map(|&[z, t, a, b]| (z, t, a as i64, b as i64))
            .collect::<Vec<_>>();
        let collapsed = expanded::project_prices(&full, &project)?;
        if data["capacity_prices"] != json!(collapsed) {
            return Err("price projection differs from original gaps".into());
        }
    }
    let mut deduct = 0;
    for &[z, t, a, b] in &rows {
        let units = (a as i128 * scale) / b as i128;
        rent[z][t + 1] += units;
        deduct += units * (2 * z - 1) as i128;
    }
    for row in &mut rent {
        for i in 0..n {
            row[i + 1] += row[i]
        }
    }
    let price = |a: usize, b: usize, w: usize| {
        let mut best = (w * (k + 1)) as i128 * scale;
        for (z, r) in rent.iter().enumerate().skip(1) {
            best = best.min((w * z) as i128 * scale + r[b] - r[a]);
        }
        best
    };
    let mut groups = vec![vec![]; 256];
    let mut fixed = -deduct;
    let mut bound = -deduct;
    for (v, &(a, b, w)) in live.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let best = price(a, b, w);
        fixed += best;
        if tags[v] & RAW != 0 {
            bound += best
        } else {
            if w != 1 || p.ops[v - 512].code == Code::Copy {
                return Err("requires single-use classical sums".into());
            }
            groups[(tags[v] >> 16) as usize].push((a, b, best))
        }
    }
    let mut loose = vec![];
    for (g, group) in groups.iter().enumerate() {
        if group.len() != 31 {
            return Err("unexpected reduction length".into());
        }
        let trace = group.iter().map(|r| r.2).sum::<i128>();
        let mat = group
            .iter()
            .map(|&(a, _, _)| {
                group
                    .iter()
                    .map(|&(_, b, _)| if a < b { price(a, b, 1) } else { INF })
                    .collect()
            })
            .collect::<Vec<Vec<_>>>();
        let best = hungarian(&mat)?;
        if best > trace {
            return Err("infeasible original assignment".into());
        }
        if best < trace {
            loose.push((g, trace - best))
        }
        bound += best;
    }
    if fixed > score as i128 * scale || bound > fixed {
        return Err("invalid bound".into());
    }
    let mut input_loss = vec![];
    let mut stats = forest::Stats::default();
    let mut usec = 0;
    let sums = bound;
    let mut copies = vec![];
    if trees {
        let timer = std::time::Instant::now();
        if k >= 63 || scale > 1_000_000_000 {
            return Err("tree integer precision exceeded".into());
        }
        let mut prefix = vec![vec![0i64; n + 1]; k + 2];
        for (z, row) in rent.iter().enumerate() {
            if row[n] > 100000000000000 {
                return Err("prices out of range".into());
            }
            for (dest, &src) in prefix[z].iter_mut().zip(row) {
                *dest = src as i64
            }
        }
        let groups = forest::groups(p)?;
        let first = data["input_trees"]["first"].as_u64().unwrap_or(0) as usize;
        let count = data["input_trees"]["count"].as_u64().unwrap_or(512) as usize;
        if first >= 512 || !(1..=512).contains(&count) {
            return Err("bad input set".into());
        }
        for g in groups {
            if (g.root + 512 - first) % 512 >= count {
                continue;
            }
            copies.push(g.members.len() - 1);
            let incumbent = g
                .members
                .iter()
                .map(|&v| {
                    let (a, b, w) = live[v];
                    price(a, b, w)
                })
                .sum::<i128>();
            let limit = i64::try_from(incumbent).map_err(|_| "tree too expensive")?;
            if let Some(plan) = g.price(&prefix, scale as i64, limit, &mut stats) {
                input_loss.push((g.root, limit - plan.fee));
                bound -= incumbent - plan.fee as i128;
            }
        }
        usec = timer.elapsed().as_micros();
    }
    let routing = if relays {
        if k >= 63 || scale > 1_000_000_000 {
            return Err("relay precision exceeded".into());
        }
        let mut prefix = vec![vec![0i64; n + 1]; k + 2];
        for (z, row) in rent.iter().enumerate() {
            if row[n] > 100000000000000 {
                return Err("price out of range".into());
            }
            for (dst, &src) in prefix[z].iter_mut().zip(row) {
                *dst = src as i64;
            }
        }
        paths(p, &live, &groups, &prefix, scale as i64, fixed, sums, bound)?
    } else {
        Value::Null
    };
    let ceil = -((-bound).div_euclid(scale));
    Ok(
        json!({"sha":key,"score":score,"unit":scale,"exact_prices":exact,"fixed":fixed,"bound":bound,
        "sites":sites.len(),"trees":trees,"relays":routing,"sums_bound":sums,"input_loss":input_loss,"price_us":usec,
        "max_copies":copies.iter().max(),"min_copies":copies.iter().min(),"expanded":stats.expanded,"generated":stats.generated,"pruned":stats.pruned,"max_states":stats.largest,
        "ceil":ceil,"gap":score as i128-ceil,"loose":loose,"prices":rows.len()}),
    )
}
fn main() -> Result<(), String> {
    let mut db = Archive::open()?;
    let mut trees = false;
    let mut relays = false;
    let mut extra = work().join("certs");
    let mut args = std::env::args().skip(1);
    while let Some(k) = args.next() {
        if k == "--relays" {
            relays = true;
            continue;
        }
        if k == "--trees" {
            trees = true;
            continue;
        }
        if k == "--certs" {
            extra = PathBuf::from(args.next().ok_or("folder required")?);
            continue;
        }
        let key = db.identify(&k)?;
        let p = Program::parse(&db.fetch(&key)?)?;
        let name = format!("{}.certificate.json", &key[..16]);
        let file = [
            extra.join(&name),
            home().join("packing/proofs").join(&name),
            home().join("seeds/best_62036.certificate.json"),
        ]
        .into_iter()
        .find(|f| f.is_file())
        .ok_or("missing prices")?;
        println!("{}", report(&p, &key, &file, trees, relays)?);
    }
    Ok(())
}
/// Compute separate relaxations. The raw path extension keeps each
/// original supplier and its readers. Input-tree replacement and path
/// moves are independent scopes, so never add their savings together.
#[allow(clippy::too_many_arguments)]
fn paths(
    p: &Program,
    live: &[(usize, usize, usize)],
    groups: &[Vec<(usize, usize, i128)>],
    prefix: &[Vec<i64>],
    unit: i64,
    fixed: i128,
    sums: i128,
    bound: i128,
) -> Result<Value, String> {
    use sutro_pack::relay::Rents;
    let now = std::time::Instant::now();
    let costs = Rents::new(prefix, unit);
    let mut raw = vec![];
    let mut changes = vec![];
    let mut shifted = vec![];
    let mut raw_loss = 0i128;
    let mut direct_loss = 0i128;
    let mut dot_loss = 0i128;
    let mut arcs = 0usize;
    for g in groups {
        let mut any = vec![];
        let mut depth = 0;
        for &(start, _, _) in g {
            depth += if p.ops[start - 1].code == Code::Add {
                -1
            } else {
                1
            };
            if depth == 1 && p.ops[start - 1].code == Code::Add {
                any.push(start);
            }
        }
        any.push(p.ops.len() + 1);
        let mut table = vec![];
        for &(a, b, c) in g {
            let last = *any.iter().find(|&&x| a < x).ok_or("no flush")?;
            let mut memo = std::collections::BTreeMap::new();
            for &(_, t, _) in g {
                if a < t && t <= last {
                    memo.entry(t).or_insert_with(|| {
                        arcs += 1;
                        costs.price(a, &[t])
                    });
                }
            }
            let original = memo.get(&b).ok_or("original endpoint missing")?;
            let saving = c - original.fee as i128;
            if saving < 0 {
                return Err("direct path cannot be more expensive".into());
            }
            if saving > 0 {
                direct_loss += saving;
                changes.push((
                    a,
                    b,
                    saving,
                    original
                        .legs
                        .iter()
                        .map(|leg| (leg.tier, leg.through))
                        .collect::<Vec<_>>(),
                ));
            }
            table.push(
                g.iter()
                    .map(|&(_, t, _)| memo.get(&t).map_or(INF, |q| q.fee as i128))
                    .collect::<Vec<_>>(),
            );
        }
        let value = hungarian(&table)?;
        let delta = g.iter().map(|r| r.2).sum::<i128>() - value;
        if delta > 0 {
            shifted.push((g[0].0, delta));
        }
        dot_loss += delta;
    }
    let mut reads = vec![vec![]; live.len()];
    for (i, op) in p.ops.iter().enumerate() {
        if live[i + 512].2 == 0 || op.code == Code::Add {
            continue;
        }
        reads[op.a].push(i + 1);
        if op.code == Code::Mul {
            reads[op.b].push(i + 1);
        }
    }
    for (v, times) in reads.iter().enumerate() {
        if times.is_empty() {
            continue;
        }
        let (a, b, w) = live[v];
        if times.len() != w || times.last() != Some(&b) {
            return Err("raw uses differ".into());
        }
        let direct = prefix
            .iter()
            .enumerate()
            .skip(1)
            .map(|(z, r)| (w * z) as i64 * unit + r[b] - r[a])
            .min()
            .unwrap();
        let best = costs.price(a, times);
        if best.fee > direct {
            return Err("raw path more expensive".into());
        }
        if best.fee < direct {
            raw_loss += (direct - best.fee) as i128;
            raw.push((
                v,
                a,
                b,
                w,
                direct - best.fee,
                best.legs
                    .iter()
                    .map(|leg| (leg.tier, leg.through))
                    .collect::<Vec<_>>(),
            ));
        }
    }
    let extra = dot_loss - (fixed - sums);
    if extra < 0 || dot_loss < direct_loss {
        return Err("invalid rerouting loss".into());
    }
    Ok(
        json!({"raw":raw,"raw_loss":raw_loss,"shifts":changes,"partial_loss":direct_loss,"groups":shifted,
        "regrouped_loss":extra,"trees_and_sums":bound-extra,"paths_and_sums":fixed-raw_loss-dot_loss,
        "seconds":now.elapsed().as_secs_f64(),"routes":arcs}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn brute(c: &[Vec<i128>], used: usize) -> i128 {
        let i = used.count_ones() as usize;
        if i == c.len() {
            return 0;
        }
        (0..c.len())
            .filter(|&j| used & (1 << j) == 0)
            .map(|j| c[i][j] + brute(c, used | (1 << j)))
            .min()
            .unwrap()
    }
    #[test]
    fn shortest_paths_match_permutations() {
        let mut state = 0x488123u64;
        for n in 1..=7 {
            for _ in 0..100 {
                let c = (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| {
                                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                                if i != j && state % 5 == 1 {
                                    INF
                                } else {
                                    ((state >> 16) % 28) as i128 - 7
                                }
                            })
                            .collect()
                    })
                    .collect::<Vec<Vec<_>>>();
                assert_eq!(hungarian(&c).unwrap(), brute(&c, 0));
            }
        }
        assert!(hungarian(&[vec![INF]]).is_err());
    }
}
