//! Independent check for a raw input with arbitrary transfers. Work
//! backwards one actual copy at a time until no price can decrease. This
//! version never assumes a bound on the number of copies in a gap and
//! does not use a formula for replacing several tiers in one step.
//! JSON input supplies the rents and the 16 dates independently recovered
//! from the original IR by the verification script.
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, Read};

#[derive(Default)]
struct Hash(u64);
impl Hasher for Hash {
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u32(&mut self, x: u32) {
        let v = u64::from(x).wrapping_mul(0x517cc1b727220a95);
        self.0 = v ^ (v >> 29);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
type Costs = HashMap<u32, i64, BuildHasherDefault<Hash>>;

fn redundant(cost: &Costs, available: u32, fee: i64) -> bool {
    let mut m = (available - 1) & available;
    while m != 0 {
        if cost.get(&m).is_some_and(|&c| c <= fee) {
            return true;
        }
        m = (m - 1) & available;
    }
    false
}

#[derive(Default)]
struct Gap {
    cost: Costs,
    queue: VecDeque<(u32, i64)>,
}
impl Gap {
    fn push(&mut self, m: u32, f: i64) {
        if let Some(&known) = self.cost.get(&m) {
            if known <= f {
                return;
            }
        }
        self.cost.insert(m, f);
        self.queue.push_back((m, f));
    }
    fn finish(&mut self, unit: i64, n: usize) {
        while let Some((m, f)) = self.queue.pop_front() {
            if self.cost[&m] != f || redundant(&self.cost, m, f) {
                continue;
            }
            let mut active = m;
            while active != 0 {
                let v = active.trailing_zeros() as usize;
                active &= active - 1;
                // This copy created v. It was produced by one other tier,
                // which can survive the copy or retire on that use.
                let old = m ^ (1 << v);
                let high = if old == 0 {
                    n - 1
                } else {
                    old.trailing_zeros() as usize
                };
                // A supplier costlier than the cheapest tier still
                // required can be replaced by that tier directly.
                for sender in 0..=high {
                    if sender != v {
                        self.push(old | (1 << sender), f + unit * (sender as i64 + 1));
                    }
                }
            }
        }
    }
}

fn solve(reads: &[usize], rent: &[Vec<(usize, i64)>], n: usize, unit: i64) -> (i64, u64, usize) {
    let mut frontier = vec![(0u32, 0i64)];
    let mut gap = Gap::default();
    let mut pending = reads.len();
    let mut states = 0;
    let mut peak = 0;
    for t in (1..=*reads.last().unwrap()).rev() {
        let before = &rent[2 * t - 1];
        let after = &rent[2 * t];
        let request = pending != 0 && reads[pending - 1] == t;
        if !request && before.is_empty() && after.is_empty() {
            continue;
        }
        pending -= usize::from(request);
        let mut left = [0; 31];
        for &(z, c) in before {
            left[z] += c;
        }
        let mut total = left;
        for &(z, c) in after {
            total[z] += c;
        }
        gap.cost.clear();
        for &(mask, mut f) in &frontier {
            let mut owed = mask;
            while owed != 0 {
                f += total[owed.trailing_zeros() as usize];
                owed &= owed - 1;
            }
            if request {
                for (i, &rent) in left.iter().take(n).enumerate() {
                    let tier = 1 << i;
                    gap.push(
                        mask | tier,
                        f + unit * (i as i64 + 1) + if mask & tier == 0 { rent } else { 0 },
                    );
                }
            } else {
                gap.push(mask, f);
            }
        }
        gap.finish(unit, n);
        frontier.clear();
        frontier.extend(
            gap.cost
                .iter()
                .filter_map(|(&m, &f)| (!redundant(&gap.cost, m, f)).then_some((m, f))),
        );
        peak = peak.max(frontier.len());
        states += frontier.len() as u64;
    }
    assert_eq!(pending, 0);
    let mut initial = [0; 31];
    for &(z, c) in &rent[0] {
        initial[z] += c;
    }
    let fee = frontier
        .iter()
        .filter(|x| x.0.is_power_of_two())
        .map(|&(s, f)| f + initial[s.trailing_zeros() as usize])
        .min()
        .unwrap();
    (fee, states, peak)
}

fn main() -> Result<(), String> {
    let mut data = String::new();
    io::stdin()
        .read_to_string(&mut data)
        .map_err(|e| e.to_string())?;
    let payload: Value = serde_json::from_str(&data).map_err(|e| e.to_string())?;
    let k = payload["k"].as_u64().ok_or("tiers")? as usize;
    let n = payload["n"].as_u64().ok_or("horizon")? as usize;
    let unit = payload["unit"].as_i64().ok_or("unit")?;
    let rows: Vec<(usize, usize, i64, i64)> =
        serde_json::from_value(payload["prices"].clone()).map_err(|e| e.to_string())?;
    let tasks: Vec<(usize, Vec<usize>)> =
        serde_json::from_value(payload["inputs"].clone()).map_err(|e| e.to_string())?;
    if !(1..=30).contains(&k)
        || !(16..=1000000).contains(&n)
        || !(1..=10000000000).contains(&unit)
        || tasks.len() > 512
    {
        return Err("Bad dimensions".into());
    }
    let mut paid = 0i128;
    let mut rent = vec![vec![]; 2 * n + 1];
    for (z, t, num, den) in rows {
        if !(1..=k).contains(&z) || t > 2 * n || den <= 0 || num < 0 || unit % den != 0 {
            return Err("Bad charge".into());
        }
        let price = num as i128 * (unit / den) as i128;
        paid += price;
        if paid > i128::from(i64::MAX) / 10000 {
            return Err("Excessive charge".into());
        }
        if price > 0 {
            rent[t].push((z - 1, price as i64));
        }
    }
    let mut answers = vec![];
    for (i, events) in tasks {
        if i >= 512
            || events.len() != 16
            || !events.windows(2).all(|p| p[0] < p[1])
            || events[0] == 0
            || events[15] > n
        {
            return Err("Bad input dates".into());
        }
        let (fee, states, peak) = solve(&events, &rent, k + 1, unit);
        answers.push(json!([i, fee, states, peak]));
    }
    println!("{}", json!({"fees":answers,"unit":unit}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro_pack::unlimited::Rents;
    #[test]
    fn one_copy_closure_matches_tier_replacement() {
        let mut state = 63791628u64;
        let mut draw = |n: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as usize % n
        };
        for trial in 0..1250 {
            let k = 1 + draw(6);
            let n = 16 + draw(25);
            let unit = 1 + draw(12) as i64;
            let density = 1 + draw(9);
            let mut rows = vec![vec![]; 2 * n + 1];
            let mut prefix = vec![vec![0; 2 * n + 2]; k + 2]; // unpriced last tier
            for (t, row) in rows.iter_mut().enumerate() {
                for (z, r) in prefix.iter_mut().enumerate().take(k + 1).skip(1) {
                    r[t + 1] = r[t];
                    if trial % 11 != 0 && draw(density) == 0 {
                        let amount = draw(55) as i64;
                        let split = draw(amount as usize + 1) as i64;
                        row.push((z - 1, split));
                        row.push((z - 1, amount - split));
                        r[t + 1] += amount;
                    }
                }
            }
            let mut reads = (1..=n).collect::<Vec<usize>>();
            while reads.len() > 16 {
                reads.remove(draw(reads.len()));
            }
            let events = reads.iter().map(|t| t * 2).collect::<Vec<_>>();
            let answer = Rents::new(&prefix, unit).solve(&events, i64::MAX / 8, 10000);
            assert!(!answer.clipped);
            let independent = solve(&reads, &rows, k + 1, unit);
            assert_eq!(independent.0, answer.cost, "trial {trial}");
            if trial % 11 == 0 {
                assert_eq!(answer.cost, 16 * unit);
            }
        }
    }
}
