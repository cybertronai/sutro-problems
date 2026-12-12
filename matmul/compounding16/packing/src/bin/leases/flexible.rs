//! Joint demand pricing. Process an input's entire sequence backwards.
//! Each product request can choose one of the 16 slots of its output.
//! State remembers the requests already served, the set of pending tiers
//! and (if limited) the number of dates changed. Changes on the opposite
//! operand are priced by the same directed edge with the opposite sign.
use super::{read, Instance, EMPTY};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

#[path = "flexible/balance.rs"]
pub(super) mod balance;
#[path = "flexible/forward.rs"]
mod forward;
#[path = "flexible/prefix.rs"]
mod prefix;
const MAX: i64 = i64::MAX / 512;
const FULL: u64 = 65535;
#[derive(Default)]
struct Mix(u64);
impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write_u64(&mut self, v: u64) {
        let t = v.wrapping_mul(0x9e3779b97f4a7c15);
        self.0 = (t ^ (t >> 31)).wrapping_mul(0xa0f2ec75a1fe1575)
    }
    fn write(&mut self, b: &[u8]) {
        for &v in b {
            self.write_u64(self.0 ^ (v as u64));
        }
    }
}
type Map = HashMap<u64, (i64, u64), BuildHasherDefault<Mix>>;

#[derive(Clone, Copy)]
struct Action {
    at: usize,
    local: usize,
    dest: usize,
    delta: i64,
}
impl Action {
    fn copy(self) -> bool {
        self.local >= 16
    }
}
struct Reserve {
    potential: Vec<i64>,
    unit: i64,
    scale: i64,
    charged: Vec<i64>,
    base: Vec<i64>,
}
impl Reserve {
    fn new(data: &Instance, dir: &str, center: &Value) -> Result<Self, String> {
        let file = read(&format!("{dir}/charge.json"))?;
        let prices = read(&format!("{dir}/singles.json"))?;
        if file["prices"] != sutro16::sha256(&center.to_string())
            || file["prices"] != prices["name"]
            || file["unit"] != data.price.unit
        {
            return Err("wrong input prices".into());
        }
        let scale = file["scale"]
            .as_i64()
            .filter(|x| (1..=10_000_000).contains(x))
            .ok_or("scale")?;
        let unit = data
            .price
            .unit
            .checked_mul(scale)
            .filter(|x| *x > 0 && *x < MAX / 10000)
            .ok_or("charge overflow")?;
        let h: Vec<i64> =
            serde_json::from_value(file["potential"].clone()).map_err(|e| e.to_string())?;
        let a: Vec<i64> =
            serde_json::from_value(file["alpha"].clone()).map_err(|e| e.to_string())?;
        if a.len() != 65536
            || h.len() != 4096
            || a.iter()
                .chain(&h)
                .any(|&v| v.unsigned_abs() > MAX as u64 / 100)
        {
            return Err("invalid charge".into());
        }
        let mut charged = vec![0; 2 * 65536];
        let mut base = vec![0; 512];
        for i in 0..512 {
            base[i] = prices["inputs"][i]["base"].as_i64().ok_or("missing base")? * scale;
            if base[i]
                != data
                    .sources
                    .iter()
                    .filter(|s| s.root == i)
                    .map(|s| s.base)
                    .sum::<i64>()
                    * scale
            {
                return Err("wrong raw base price".into());
            }
        }
        for e in 0..65536 {
            let i = e / 4096;
            let j = e / 256 % 16;
            let k = e / 16 % 16;
            let d = e % 16;
            let single = |r: usize, x: usize| {
                prices["inputs"][r]["change"][x][d]
                    .as_i64()
                    .ok_or("missing single")
            };
            charged[e] = single(i * 16 + k, j)? * scale - a[e];
            charged[65536 + e] = h[e / 256 * 16 + d] - h[e / 16] - charged[e];
            if k == d && (charged[e] != 0 || charged[65536 + e] != 0) {
                return Err("nonzero identity".into());
            }
        }
        Ok(Self {
            unit,
            scale,
            charged,
            base,
            potential: h,
        })
    }
    fn requests(&self, data: &Instance, r: usize, radius: usize) -> Vec<Action> {
        let k = if r < 256 { r % 16 } else { r / 16 - 16 };
        let mut offer = vec![];
        let mut same = [i64::MIN; 16];
        for e in &data.offer[r] {
            let (d, delta) = if e.change == EMPTY {
                (k, 0)
            } else {
                (
                    e.change % 16,
                    self.charged[e.change + 65536 * usize::from(e.b)],
                )
            };
            if e.local >= 16 {
                same.fill(i64::MIN)
            } else {
                // With no new supplier between two dates an earlier
                // read is at least as cheap. Protect the original date
                // when the number of changes is bounded.
                if (d != k || radius == 16) && same[e.local] >= delta {
                    continue;
                }
                same[e.local] = same[e.local].max(delta);
            }
            offer.push(Action {
                at: e.time,
                local: e.local,
                dest: d,
                delta,
            });
        }
        offer
    }
}
#[derive(Clone, Default)]
struct Choice {
    create: u32,
    expire: u32,
    live: u32,
    copies: u32,
}
impl Choice {
    fn options(data: &Instance, e: &[Action]) -> Vec<Self> {
        let n = e.len();
        let mut out = vec![Self::default(); n + 1];
        for i in 0..n {
            out[i + 1].copies = out[i].copies + u32::from(e[i].copy());
        }
        let max = data.price.k + 1;
        for i in 0..n {
            if i > 0 && !e[i - 1].copy() {
                continue;
            }
            let start = if i > 0 { e[i - 1].at } else { 0 };
            let mut candidates = 0;
            for j in (i..n).rev() {
                let rent = |z: usize| data.rents[e[j].at][z] - data.rents[start][z];
                let mut high = max;
                let mut choices = 0u32;
                let upper = (j + 1 - i).min(16 + (out[j + 1].copies - out[i].copies) as usize);
                for count in 1..=upper {
                    let rate = count as i64 * data.price.unit;
                    let best = (1..=high)
                        .min_by_key(|&z| rent(z) + z as i64 * rate)
                        .unwrap();
                    choices |= 1 << best;
                    high = best;
                    if best == 1 {
                        break;
                    }
                }
                out[j].expire |= choices;
                candidates |= choices;
                out[j].live |= candidates;
            }
            out[i].create = candidates;
        }
        out
    }
}

#[derive(Default)]
struct Answer {
    total: u64,
    peak: usize,
    clipped: bool,
    events: usize,
    delta: i64,
    edits: Vec<[usize; 3]>,
}
fn solve(data: &Instance, fees: &Reserve, r: usize, radius: usize, limit: usize) -> Answer {
    let k = if r < 256 { r % 16 } else { r / 16 - 16 };
    let e = fees.requests(data, r, radius);
    let menu = Choice::options(data, &e);
    let prices = prefix::Prefix::build(data, fees, &e, k);
    let unit = fees.unit;
    let mut next = Map::default();
    let mut front = Map::default();
    let mut bounds = HashMap::<u64, i64, BuildHasherDefault<Mix>>::default();
    let cap = fees.base[r];
    let mut result = Answer {
        events: e.len(),
        ..Answer::default()
    };
    front.insert(0, (0, 0));
    for i in (0..e.len()).rev() {
        let event = e[i];
        let earlier = &menu[i];
        let prefix = &prices[i];
        let sums = prefix.table();
        let start = if i == 0 { 0 } else { e[i - 1].at };
        let mut rent = [0i64; 32];
        for z in 1..data.price.k + 2 {
            rent[z] = (data.rents[event.at][z] - data.rents[start][z]) * fees.scale;
        }
        next.clear();
        bounds.clear();
        let mut submit = |mask: u32, users: u64, cost: i64, path: u64| {
            if mask & !earlier.live != 0 || mask.count_ones() > earlier.copies + 1 {
                return;
            }
            let cost = {
                if (users | prefix.seen) & FULL != FULL {
                    return;
                }
                let price = if radius == 16 {
                    prefix.reads(users, radius, &sums)
                } else {
                    *bounds
                        .entry(users)
                        .or_insert_with(|| prefix.reads(users, radius, &sums))
                };
                if price == MAX || price + cost >= cap {
                    return;
                }
                let charge = prefix.extra_rent(mask, &rent);
                if cost + price + charge >= cap {
                    return;
                }
                let mut cost = cost;
                let mut j = mask;
                while j != 0 {
                    cost += rent[j.trailing_zeros() as usize];
                    j &= j - 1;
                }
                cost
            };
            let key = (users << 32) | mask as u64;
            let candidate = (cost, path);
            let v = next.entry(key).or_insert(candidate);
            if candidate < *v {
                *v = candidate;
            }
        };
        let mut pay = |waiting: u32, users: u64, bill: i64, path: u64| {
            if waiting != 0 {
                submit(
                    waiting,
                    users,
                    bill + waiting.trailing_zeros() as i64 * unit,
                    path,
                );
            }
            if waiting.count_ones() <= earlier.copies {
                let mut possible =
                    earlier.expire & (waiting & waiting.wrapping_neg()).wrapping_sub(1);
                while possible != 0 {
                    let bit = possible & possible.wrapping_neg();
                    possible ^= bit;
                    submit(
                        waiting | bit,
                        users,
                        bill + bit.trailing_zeros() as i64 * unit,
                        path,
                    );
                }
            }
        };
        for (&state, &(cost, path)) in &front {
            let m = state as u32;
            let users = state >> 32;
            if event.copy() {
                let mut births = m & menu[i + 1].create;
                while births != 0 {
                    let b = births & births.wrapping_neg();
                    pay(m ^ b, users, cost, path);
                    births ^= b;
                }
            } else {
                let bit = 1u64 << event.local;
                if users & bit == 0 {
                    let changed = usize::from(radius != 16 && event.dest != k);
                    if (users >> 16) as usize + changed <= radius {
                        let new = (users | bit) + ((changed as u64) << 16);
                        let path = path | ((event.dest as u64) << (4 * event.local));
                        pay(m, new, cost - event.delta, path);
                    }
                }
            }
        }
        for (&state, &(cost, path)) in &front {
            submit(state as u32, state >> 32, cost, path);
        }
        std::mem::swap(&mut next, &mut front);
        result.total += front.len() as u64;
        result.peak = result.peak.max(front.len());
        if front.len() > limit {
            result.clipped = true;
            return result;
        }
        if front.is_empty() {
            return result;
        }
    }
    let mut winner = (cap, 0u64);
    for (&state, &candidate) in &front {
        if state >> 32 & FULL == FULL
            && (state as u32).count_ones() == 1
            && state as u32 & menu[0].create != 0
        {
            winner = winner.min(candidate);
        }
    }
    if winner.0 < cap {
        result.delta = winner.0 - cap;
        for x in 0..16 {
            let d = ((winner.1 >> (4 * x)) & 15) as usize;
            if d != k {
                let c = if r < 256 {
                    r / 16 * 16 + x
                } else {
                    x * 16 + r % 16
                };
                result.edits.push([c, k, d]);
            }
        }
        assert!(!result.edits.is_empty() && result.edits.len() <= radius);
    }
    result
}
pub(super) fn run(
    data: &Instance,
    center: &Value,
    dir: &str,
    selection: &str,
    radius: usize,
    limit: usize,
    mode: &str,
) -> Result<Value, String> {
    if radius > 16 || limit == 0 {
        return Err("bad move or state limit".into());
    }
    let group = if selection == "all" {
        (0..512).collect::<Vec<_>>()
    } else {
        selection
            .split(',')
            .map(|s| s.parse::<usize>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?
    };
    if group.iter().any(|&v| v > 511) {
        return Err("unknown input".into());
    }
    let prices = Reserve::new(data, dir, center)?;
    let progress = (selection == "all").then(|| {
        sutro_pack::progress::Report::demand(center["ir_sha256"].as_str().unwrap(), mode, radius)
    });
    let start = Instant::now();
    let mut rows = vec![];
    let mut neg = 0;
    let mut over = 0;
    let mut peak = 0;
    let mut total = 0;
    let mut score = 0;
    for (n, &r) in group.iter().enumerate() {
        let t = Instant::now();
        let a = if mode == "demand" {
            solve(data, &prices, r, radius, limit)
        } else {
            forward::solve(data, &prices, r, radius, limit, mode == "full-dates")
        };
        if let Some(report) = &progress {
            report.finish_input();
        }
        neg += usize::from(a.delta < 0);
        over += usize::from(a.clipped);
        peak = peak.max(a.peak);
        total += a.total;
        score += a.delta;
        rows.push(
            json!({"root":r,"events":a.events,"peak":a.peak,"states":a.total,"clipped":a.clipped,
           "delta":a.delta,"edits":a.edits,"seconds":t.elapsed().as_secs_f64()}),
        );
        if n % 16 == 0 || group.len() <= 32 {
            eprintln!(
                "Tree {r} peak {}, {neg} negatives and {over} capped at {:.2}s",
                a.peak,
                start.elapsed().as_secs_f64()
            );
        }
    }
    Ok(
        json!({"rows":rows,"direction":mode,"sha":center["ir_sha256"],"prices":sutro16::sha256(&center.to_string()),"charge":sutro16::sha256(&read(&format!("{dir}/charge.json"))?.to_string()),"unit":prices.unit,"negative":neg,"clipped":over,"peak":peak,"states":total,"change":score,"limit":limit,"radius":radius,"elapsed":start.elapsed().as_secs_f64()}),
    )
}

#[cfg(test)]
#[path = "flexible/tests.rs"]
mod tests;
