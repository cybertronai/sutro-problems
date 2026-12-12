//! Exact lower bound for minimizing copies second, holding arithmetic
//! and partial transfer times fixed. We retain all original clock slots
//! and may erase any subset of input copies. Each input tree and each
//! remaining lifetime minimizes energy plus nonnegative capacity rents.
//! Subtract the total rent of every address. An actual schedule cannot
//! consume more than those capacities, so this is a valid lower bound.
use crate::forest::{groups_skipping, Stats};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use sutro16::{Code, Program};

pub const SCALE: i64 = 8000;
pub const COPY: i64 = 1_000_000;
pub const READ: i64 = SCALE * COPY;

pub fn evaluate(p: &Program, proof: &Value) -> Result<Value, String> {
    let score = p.verify()? as i64;
    let tags = p.tags()?;
    let lives = p.lives();
    let k = proof["modeled_tiers"]
        .as_u64()
        .ok_or("Missing tier count")? as usize;
    let copies = p.ops.iter().filter(|x| x.code == Code::Copy).count() as i64;
    if !(1..=62).contains(&k)
        || proof["energy_weight"] != SCALE
        || proof["ticks_per_copy"] != COPY
        || copies >= SCALE
        || lives.iter().any(|r| r.2 == 0)
        || score > 10_000_000
    {
        return Err("Invalid score, copy schedule, tier count or scaling".into());
    }
    let time = p.ops.len() + 1;
    let mut rent = vec![vec![0i64; time + 1]; k + 2];
    let mut seen = BTreeSet::new();
    let mut allowance = 0i64;
    for line in proof["ticks"].as_array().ok_or("Missing prices")? {
        let [z, t, w]: [usize; 3] =
            serde_json::from_value(line.clone()).map_err(|e| e.to_string())?;
        if z == 0 || z > k || t >= time || w == 0 || w > 1_000_000_000_000 || !seen.insert((z, t)) {
            return Err("Invalid or repeated rent".into());
        }
        let count = (2 * z - 1) as i64;
        rent[z][t + 1] = w as i64;
        allowance += count * w as i64;
        if allowance > 1_000_000_000_000_000 {
            return Err("Prices out of range".into());
        }
    }
    for row in &mut rent {
        for t in 1..=time {
            row[t] += row[t - 1];
        }
    }
    // The highest tested tier always has zero rent. Higher tiers cannot
    // lower the fee of a single interval, even if they have more slots.
    let one = |v: usize| {
        let (a, b, w) = lives[v];
        (1..=k + 1)
            .map(|z| (w * z) as i64 * READ + rent[z][b] - rent[z][a])
            .min()
            .unwrap()
    };
    let mut partials = 0;
    let mut skip = vec![false; p.ops.len()];
    let mut fixed = 0i64;
    for (i, op) in p.ops.iter().enumerate() {
        if tags[i + 512] >> 31 == 0 {
            fixed += one(i + 512);
            if op.code == Code::Copy {
                skip[i] = true;
                partials += 1;
            }
        }
    }
    fixed += partials * COPY;
    let mut input = 0;
    let mut stats = Stats::default();
    for g in groups_skipping(p, &skip)? {
        let original =
            g.members.iter().map(|&v| one(v)).sum::<i64>() + (g.members.len() as i64 - 1) * COPY;
        input += g
            .price_with_copy_fee(&rent, READ, original, &mut stats, COPY)
            .map_or(original, |x| x.fee);
    }
    let lower = input + fixed - allowance;
    let ceiling = (lower + COPY - 1).div_euclid(COPY);
    let at_score = (ceiling - score * SCALE).max(0);
    if at_score > copies {
        return Err("Bound exceeds the witness".into());
    }
    Ok(
        json!({"score":score,"copies":copies,"fixed_copies":partials,
        "input_ticks":input,"fixed_ticks":fixed,"capacity_ticks":allowance,
        "lower_ticks":lower,"ceiling":ceiling,"minimum_copies_at_score":at_score,
        "energy_bound":(ceiling-copies+SCALE-1).div_euclid(SCALE).max(0)}),
    )
}

pub fn check(body: &str, proof: &Value) -> Result<Value, String> {
    if proof["ir_sha256"] != sutro16::sha256(body) {
        return Err("Wrong schedule".into());
    }
    let report = evaluate(&Program::parse(body)?, proof)?;
    if proof["result"] != report {
        return Err("Different integer bound".into());
    }
    Ok(report)
}
