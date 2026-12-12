//! Independent backward check of the permutation extension in twist.rs.
//! Resolve copy labels directly in the original instruction stream.
//! Traverse each supplier tree from the final request to the input. For
//! each output use min-plus path closure to exclude negative cycles.
//! The base bound, including arithmetic regrouping and transfers, is
//! checked separately by relay-bound and relayproof.check.
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Program};

#[path = "backcheck/cross.rs"]
mod cross;

const MAX: i64 = i64::MAX / 32;
type Event = (usize, bool);
type Cost = (u32, i64);

#[derive(Default)]
struct Workspace {
    // At most a few hundred entries for typical profiles. Keep a dense
    // table of populated slots to visit each distinct mask once.
    state: Vec<Cost>,
    index: Vec<usize>,
}
impl Workspace {
    fn clear(&mut self) {
        self.state.clear();
        if self.index.is_empty() {
            self.index.resize(512, 0)
        } else {
            self.index.fill(0)
        }
    }
    fn put(&mut self, key: u32, cost: i64) {
        if self.state.len() * 2 >= self.index.len() {
            let old = std::mem::take(&mut self.state);
            self.index.resize(self.index.len() * 2, 0);
            self.index.fill(0);
            self.state.reserve(old.len() * 2);
            for (m, v) in old {
                self.put(m, v)
            }
        }
        let mask = self.index.len() - 1;
        let mut i =
            (key.wrapping_mul(2654435769) >> (32 - self.index.len().ilog2())) as usize & mask;
        loop {
            let at = self.index[i];
            if at == 0 {
                self.state.push((key, cost));
                self.index[i] = self.state.len();
                return;
            }
            if self.state[at - 1].0 == key {
                let best = &mut self.state[at - 1].1;
                *best = (*best).min(cost);
                return;
            }
            i = (i + 1) & mask;
        }
    }
}

// Prefix lower bounds for the reverse search. At each event reserve
// the cheapest possible read, including the preceding gap's rent on
// its tier. A live tier's remaining rent cannot be smaller than the
// rent on that tier minus the part of its read charge we reserved.
// For an optional copy this charge applies only when we use the copy.
//
// Any live value can trace its ancestry to the input. Charge the
// cheapest such path and all mandatory reads. Also bound the residual
// rents of the other live tiers since the last possible creation, and
// the minimum cost of creating at least |live|-1 additional suppliers.
#[derive(Clone, Default)]
struct Prefix {
    products: i64,
    rent: [i64; 32],
    reach: [i64; 32],
    extra: [i64; 32],
}
impl Prefix {
    fn build(e: &[Event], price: &[Vec<i64>], unit: i64, out: &mut Vec<Self>) -> i64 {
        // A schedule with a single live value is always feasible. Find
        // its exact optimum as an upper bound for the full tree.
        let k = price.len() - 1;
        let mut sole = [0i64; 32];
        let mut prefix = Prefix::default();
        let mut chosen = [MAX; 32];
        for (i, &(end, copy)) in e.iter().enumerate() {
            out.push(prefix.clone());
            let start = if i == 0 { 0 } else { e[i - 1].0 };
            let mut min_read = MAX;
            let mut best_transfer = MAX;
            let mut best_path = MAX;
            let mut fee = [0i64; 32];
            for z in 1..=k {
                let rent = price[z][end] - price[z][start];
                fee[z] = rent;
                let read = unit * z as i64;
                min_read = min_read.min(rent + read);
                sole[z] += rent;
                if copy {
                    best_transfer = best_transfer.min(sole[z] + read);
                    best_path = best_path.min(prefix.reach[z] + rent + read);
                } else {
                    sole[z] += read;
                }
            }
            if copy {
                let mut carry = min_read;
                for z in 1..=k {
                    if carry < chosen[z] {
                        std::mem::swap(&mut carry, &mut chosen[z]);
                    }
                    if chosen[z] == MAX {
                        break;
                    }
                    prefix.extra[z] = prefix.extra[z - 1] + chosen[z];
                }
            } else {
                prefix.products += min_read;
            }
            for z in 1..=k {
                let residual = fee[z] - (min_read - z as i64 * unit).max(0);
                if copy {
                    sole[z] = sole[z].min(best_transfer);
                    prefix.reach[z] = (prefix.reach[z] + residual).min(best_path);
                    prefix.rent[z] = 0;
                } else {
                    prefix.reach[z] += residual;
                    prefix.rent[z] += residual;
                }
            }
        }
        *sole[1..=k].iter().min().unwrap()
    }
}

#[derive(Default)]
struct Reverse {
    future: Vec<Cost>,
    prefix: Vec<Prefix>,
    need: Workspace,
    before: Workspace,
    count: u64,
}

impl Reverse {
    fn cost(&mut self, e: &[Event], price: &[Vec<i64>], unit: i64, cap: i64) -> i64 {
        let n = e.len();
        let k = price.len() - 1;
        assert!(k < 32 && n > 0 && !e[n - 1].1);
        self.prefix.clear();
        let cap = cap.min(Prefix::build(e, price, unit, &mut self.prefix));
        // Among optimal solutions use the fewest active copies, then
        // the smallest minimizing tier for each individual lifetime.
        // Overlapping copies in one tier are dominated by their union.
        let mut creates = vec![0u32; n + 1];
        let mut expires = vec![0u32; n];
        let mut possible = vec![0u32; n];
        let mut copies = vec![0; n + 1];
        for i in 0..n {
            copies[i + 1] = copies[i] + usize::from(e[i].1);
            if i > 0 && !e[i - 1].1 {
                continue;
            }
            let start = if i == 0 { 0 } else { e[i - 1].0 };
            let mut can_live = 0u32;
            for j in (i..n).rev() {
                let mut rent = [0; 32];
                for z in 1..=k {
                    rent[z] = price[z][e[j].0] - price[z][start];
                }
                let mut choices = 0u32;
                let mut high = k;
                for w in 1..=j - i + 1 {
                    let step = unit * w as i64;
                    let mut first = 1;
                    for z in 2..=high {
                        if rent[z] + step * (z as i64) < rent[first] + step * first as i64 {
                            first = z;
                        }
                    }
                    choices |= 1 << first;
                    if first == 1 {
                        break;
                    }
                    high = first;
                }
                expires[j] |= choices;
                can_live |= choices;
                possible[j] |= can_live;
            }
            creates[i] = can_live;
        }
        self.future.clear();
        self.future.push((0, 0));
        for i in (0..n).rev() {
            if self.future.is_empty() {
                return cap;
            }
            self.count += self.future.len() as u64;
            self.need.clear();
            self.before.clear();
            // The currently pending consumers specify the tiers that
            // must still find definitions before the start of this gap.
            for &(m, v) in &self.future {
                if e[i].1 {
                    self.before.put(m, v); // erase copy
                    let mut births = m & creates[i + 1];
                    while births != 0 {
                        let bit = births & births.wrapping_neg();
                        births ^= bit;
                        self.need.put(m ^ bit, v)
                    }
                } else {
                    self.need.put(m, v)
                }
            }
            for &(m, v) in &self.need.state {
                let low = m.trailing_zeros();
                if m != 0 {
                    self.before.put(m, v + low as i64 * unit)
                }
                // If this read ends an instance, it must be cheaper
                // than all survivors. The cheapest active source can
                // always serve a read in an optimum for a single tree.
                if m.count_ones() as usize <= copies[i] {
                    let mut end = expires[i] & (m & m.wrapping_neg()).wrapping_sub(1);
                    while end != 0 {
                        let bit = end & end.wrapping_neg();
                        end ^= bit;
                        self.before
                            .put(m | bit, v + bit.trailing_zeros() as i64 * unit)
                    }
                }
            }
            let start = if i == 0 { 0 } else { e[i - 1].0 };
            let mut fee = [0i64; 32];
            for z in 1..=k {
                fee[z] = price[z][e[i].0] - price[z][start]
            }
            self.future.clear();
            for &(m, mut v) in &self.before.state {
                if m == 0 || m & !possible[i] != 0 || m.count_ones() as usize > copies[i] + 1 {
                    continue;
                }
                let lower = &self.prefix[i];
                let mut j = m;
                let mut residual = 0;
                let mut path = lower.extra[m.count_ones() as usize - 1];
                while j != 0 {
                    let z = j.trailing_zeros() as usize;
                    v += fee[z];
                    residual += lower.rent[z];
                    path = path.max(lower.reach[z] - lower.rent[z]);
                    j &= j - 1;
                }
                if v + lower.products + residual + path < cap {
                    self.future.push((m, v))
                }
            }
        }
        self.future
            .iter()
            .filter(|(m, _)| m.count_ones() == 1 && m & creates[0] != 0)
            .map(|p| p.1)
            .min()
            .unwrap_or(cap)
    }
}

#[derive(Clone, Default)]
struct Data {
    base: i64,
    change: [[i64; 16]; 16],
}

fn load(path: &str) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

/// Repricing with extra nonnegative rents can keep the earlier minimum
/// as a per-configuration lower bound. Recompute the entire table for
/// every input whose base cost changed, plus any selected inputs.
/// No inherited row is used to report an attained cost.
struct Reuse {
    dir: std::path::PathBuf,
    price: String,
    refresh: BTreeSet<usize>,
}
impl Reuse {
    fn validate(&self, current: &Value, unit: i64) -> Result<Value, String> {
        let old = load(&self.price)?;
        let top: Value = serde_json::from_slice(
            &std::fs::read(self.dir.join("singles.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if top["name"] != sha256(&old.to_string())
            || top["unit"] != unit
            || top["sha"] != current["ir_sha256"]
            || old["ir_sha256"] != current["ir_sha256"]
            || old["modeled_tiers"] != current["modeled_tiers"]
            || old["input_trees"] != current["input_trees"]
        {
            return Err("Base pricing or units changed".into());
        }
        let amounts = |p: &Value| -> Result<std::collections::BTreeMap<(u64, u64), i64>, String> {
            let mut out = std::collections::BTreeMap::new();
            let rows: Vec<(u64, u64, i64, i64)> =
                serde_json::from_value(p["relay_paths"]["expanded_prices"].clone())
                    .map_err(|e| e.to_string())?;
            for (tier, t, x, y) in rows {
                if !(1..=1000000).contains(&x)
                    || y < 1
                    || unit % y != 0
                    || out.insert((tier, t), x * (unit / y)).is_some()
                {
                    return Err("Inconsistent source prices".into());
                }
            }
            Ok(out)
        };
        let latest = amounts(current)?;
        for (k, v) in amounts(&old)? {
            if latest.get(&k).copied().unwrap_or_default() < v {
                return Err("Prices can only increase for reuse".into());
            }
        }
        Ok(top)
    }
}

// Emit prices for a second generation of search problems. Each
// row has 16*15 single alternatives and C(16,2)*15^2 two-read choices.
fn singles(prices: &Value, all: &[Data], unit: i64, inherited: Option<&Value>) -> Value {
    let keys = all
        .iter()
        .map(|d| json!({"base":d.base,"change":d.change}))
        .collect::<Vec<_>>();
    json!({"name":sha256(&prices.to_string()),"sha":prices["ir_sha256"],"unit":unit,"inputs":keys,"lower_from":inherited})
}

// One file per raw input keeps the large tables outside the dashboard.
fn second(
    dir: &std::path::Path,
    reuse: Option<&Reuse>,
    prices: &Value,
    all: &[Data],
    events: &[Vec<Event>],
    time: &[[usize; 16]],
    price: &[Vec<i64>],
    unit: i64,
    jobs: usize,
) -> Result<(), String> {
    let clock = Instant::now();
    std::fs::create_dir(dir).map_err(|e| e.to_string())?;
    let key = sha256(&prices.to_string());
    let old = reuse.map(|r| r.validate(prices, unit)).transpose()?;
    let inherited = old.as_ref().map(|j| &j["name"]);
    let top = singles(prices, all, unit, inherited);
    std::fs::write(dir.join("singles.json"), top.to_string()).map_err(|e| e.to_string())?;
    let progress = sutro_pack::progress::Report::new(
        prices["ir_sha256"].as_str().ok_or("missing hash")?,
        if reuse.is_none() {
            "reverse"
        } else {
            "refresh"
        },
    );
    let queue = std::sync::atomic::AtomicUsize::new(0);
    let count = std::sync::atomic::AtomicUsize::new(0);
    let worker = || -> Result<u64, String> {
        let mut reverse = Reverse::default();
        loop {
            let r = queue.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if r >= 512 {
                break;
            }
            if let (Some(source), Some(old)) = (reuse, &old) {
                if old["inputs"][r]["base"] == all[r].base && !source.refresh.contains(&r) {
                    let name = format!("{r}.json");
                    let mut row: Value = serde_json::from_slice(
                        &std::fs::read(source.dir.join(&name)).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?;
                    if row["name"] != old["name"]
                        || row["input"] != r
                        || !row["pairs"].as_array().is_some_and(|x| x.len() == 27000)
                    {
                        return Err("Bad source row".into());
                    }
                    row["name"] = json!(key);
                    row["lower_bound"] = json!(true);
                    let dest = dir.join(name);
                    let tmp = dest.with_extension("tmp");
                    std::fs::write(&tmp, row.to_string()).map_err(|e| e.to_string())?;
                    std::fs::rename(tmp, dest).map_err(|e| e.to_string())?;
                    progress.finish_input();
                    continue;
                }
            }
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if r % 16 == 0 {
                eprintln!("Pairs {r}/512 in {:.2}s", clock.elapsed().as_secs_f64());
            }
            let k = if r < 256 { r % 16 } else { (r - 256) / 16 };
            let cell = |x: usize| {
                if r < 256 {
                    r / 16 * 16 + x
                } else {
                    x * 16 + r % 16
                }
            };
            let e = &events[r];
            let idx = (0..16)
                .map(|x| {
                    e.iter()
                        .position(|&at| at == (time[cell(x)][k], false))
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let upper = 16 * unit * (price.len() - 1) as i64;
            let mut deltas = Vec::<i64>::with_capacity(27000);
            let mut list = e.clone();
            for x in 0..15 {
                for y in x + 1..16 {
                    for i in 0..16 {
                        if i == k {
                            continue;
                        }
                        for j in 0..16 {
                            if j == k {
                                continue;
                            }
                            list.clone_from(e);
                            list[idx[x]].0 = time[cell(x)][i];
                            list[idx[y]].0 = time[cell(y)][j];
                            list.sort_unstable();
                            while list.last().unwrap().1 {
                                list.pop();
                            }
                            let v = reverse.cost(&list, price, unit, upper);
                            deltas.push(v - all[r].base)
                        }
                    }
                }
            }
            if deltas.len() != 27000 {
                return Err("incorrect pair count".into());
            }
            let body = json!({"name":key,"input":r,"pairs":deltas});
            let path = dir.join(format!("{r}.json"));
            std::fs::write(path.with_extension("tmp"), body.to_string())
                .map_err(|e| e.to_string())?;
            std::fs::rename(path.with_extension("tmp"), path).map_err(|e| e.to_string())?;
            progress.finish_input();
        }
        Ok(reverse.count)
    };
    let states = std::thread::scope(|s| -> Result<_, String> {
        let handles = (0..jobs).map(|_| s.spawn(worker)).collect::<Vec<_>>();
        let mut total = 0;
        for h in handles {
            total += h.join().map_err(|_| "pair pricing failed")??;
        }
        Ok(total)
    })?;
    eprintln!(
        "Priced {} pairs over {states} states in {:.2}s",
        count.into_inner() * 27000,
        clock.elapsed().as_secs_f64()
    );
    Ok(())
}

fn check(
    db: &mut Archive,
    path: &str,
    jobs: usize,
    dir: Option<&std::path::Path>,
    out: Option<(&std::path::Path, bool)>,
    reuse: Option<&Reuse>,
    crossing: Option<&cross::Options>,
) -> Result<(), String> {
    let d = load(path)?;
    let start = Instant::now();
    let key = d["ir_sha256"].as_str().ok_or("missing program")?;
    let body = db.fetch(key)?;
    let p = Program::parse(&body)?;
    let score = p.verify()?;
    if key != sha256(&body)
        || d["input_trees"] != json!({"first":0,"count":512})
        || d["relay_paths"]["owners"] != json!([])
        || d["relay_paths"]["scope"] != "sums"
        || !d["relay_paths"]["motion"].is_null()
        || !d["relay_paths"]["sites"].is_null()
    {
        return Err("unrecognized base domain".into());
    }
    let mut raw = (0..512).collect::<Vec<usize>>();
    let mut events = vec![Vec::<Event>::new(); 512];
    let mut time = vec![[0; 16]; 256];
    let mut n = 0;
    for op in &p.ops {
        let a = raw[op.a];
        let mut owner = 512;
        if op.code != Code::Copy || a != 512 {
            n += 1;
        }
        if op.code == Code::Copy && a != 512 {
            owner = a;
            events[a].push((n, true));
        } else if op.code == Code::Mul {
            let b = raw[op.b];
            let (x, y) = (a.min(b), a.max(b));
            if x >= 256 || !(256..512).contains(&y) || x % 16 != (y - 256) / 16 {
                return Err("bad operand".into());
            }
            let c = x / 16 * 16 + y % 16;
            if time[c][x % 16] != 0 {
                return Err("duplicate term".into());
            }
            time[c][x % 16] = n;
            events[x].push((n, false));
            events[y].push((n, false));
        }
        raw.push(owner);
    }
    if time.iter().any(|r| r.contains(&0)) {
        return Err("absent term".into());
    }
    let k = d["modeled_tiers"].as_u64().ok_or("missing tier count")? as usize;
    if !(1..=30).contains(&k) {
        return Err("invalid size".into());
    }
    let mut unit = 1i64;
    let rows: Vec<(usize, usize, i64, i64)> =
        serde_json::from_value(d["relay_paths"]["expanded_prices"].clone())
            .map_err(|e| e.to_string())?;
    let mut seen = BTreeSet::new();
    for &(z, t, x, y) in &rows {
        if !(1..=k).contains(&z)
            || t > n * 2
            || !(1..=1000000).contains(&x)
            || !(1..=1000000).contains(&y)
            || !seen.insert((z, t))
        {
            return Err("bad price".into());
        }
        let (mut a, mut b) = (unit, y);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        unit = unit / a * y;
        if unit > 1000000 {
            return Err("large unit".into());
        }
    }
    let mut price = vec![vec![0i64; n + 2]; k + 2];
    let mut capacity = 0;
    for (z, t, x, y) in rows {
        let rent = x * (unit / y);
        price[z][t / 2 + 1] += rent;
        capacity += rent * (2 * z - 1) as i64;
        if capacity > MAX / 10000 {
            return Err("large capacity".into());
        }
    }
    for p in &mut price {
        for i in 1..p.len() {
            p[i] += p[i - 1];
        }
    }
    let worker = |job: usize| {
        let mut reverse = Reverse::default();
        let mut values = vec![];
        for r in (job..512).step_by(jobs) {
            if r % 64 == 0 {
                eprintln!("Tree {r} in {:.2}s", start.elapsed().as_secs_f64());
            }
            let mut row = Data::default();
            let k = if r < 256 { r % 16 } else { (r - 256) / 16 };
            let upper = 16 * unit * (price.len() - 1) as i64;
            row.base = reverse.cost(&events[r], &price, unit, upper);
            for s in 0..16 {
                let cell = if r < 256 {
                    r / 16 * 16 + s
                } else {
                    s * 16 + r % 16
                };
                let old = time[cell][k];
                let idx = events[r].iter().position(|&x| x == (old, false)).unwrap();
                for (j, &new) in time[cell].iter().enumerate() {
                    if j == k {
                        continue;
                    }
                    let mut next = events[r].clone();
                    next[idx].0 = new;
                    next.sort_unstable();
                    while next.last().unwrap().1 {
                        next.pop();
                    }
                    let fee = reverse.cost(&next, &price, unit, upper);
                    row.change[s][j] = fee - row.base;
                }
            }
            values.push((r, row))
        }
        (values, reverse.count)
    };
    let mut all = vec![Data::default(); 512];
    let mut count = 0;
    std::thread::scope(|s| {
        let jobs = (0..jobs)
            .map(|id| s.spawn(move || worker(id)))
            .collect::<Vec<_>>();
        for handle in jobs {
            let (list, n) = handle.join().unwrap();
            count += n;
            for (i, data) in list {
                all[i] = data
            }
        }
    });
    // A cross-output screen deals in proposal costs and checks its own
    // unmodified price sum. Negative cycles *within* an output invalidate
    // a one-read certificate but are independent of this screen.
    if let Some(opt) = crossing {
        println!(
            "{}",
            cross::scan(&p, &d, opt, &price, unit, &events, &all, jobs)?
        );
        return Ok(());
    }
    let inputs = all.iter().map(|d| d.base).sum::<i64>();
    let mut costs = vec![];
    let mut tied = 0;
    for i in 0..16 {
        for j in 0..16 {
            let mut edge = [[0i64; 16]; 16];
            for a in 0..16 {
                for b in 0..16 {
                    edge[a][b] = all[16 * i + a].change[j][b] + all[256 + 16 * a + j].change[i][b]
                }
            }
            costs.push(edge.iter().flatten().copied().collect::<Vec<_>>());
            for a in 0..16 {
                for b in a + 1..16 {
                    if edge[a][b] + edge[b][a] == 0 {
                        tied += 1
                    }
                }
            }
            for h in 0..16 {
                for a in 0..16 {
                    for b in 0..16 {
                        edge[a][b] = edge[a][b].min(edge[a][h] + edge[h][b]);
                    }
                }
            }
            if (0..16).any(|a| edge[a][a] < 0) {
                return Err(format!("negative cycle at {i},{j}"));
            }
        }
    }
    let digest = sha256(&serde_json::to_string(&costs).unwrap());
    println!(
        "{}",
        json!({"sha":key,"score":score,"unit":unit,"capacity":capacity,"inputs":inputs,"tied_pairs":tied,"arc_sha256":digest,"states":count,"seconds":start.elapsed().as_secs_f64()})
    );
    if let Some((path, raw)) = out {
        let bytes = if raw {
            singles(&d, &all, unit, None).to_string()
        } else {
            serde_json::to_string(&costs).unwrap()
        };
        std::fs::write(path, bytes).map_err(|e| e.to_string())?;
    }
    if let Some(dir) = dir {
        second(dir, reuse, &d, &all, &events, &time, &price, unit, jobs)?;
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let jobs = args
        .next()
        .ok_or("supply jobs then price files")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let mut files = args.collect::<Vec<_>>();
    let mut crossing = None;
    if files.first().is_some_and(|x| x == "--cross") {
        if files.len() != 6 {
            return Err("Use --cross WIDTH MASK LIMIT SLACK PRICES".into());
        }
        crossing = Some(cross::Options {
            width: files[1].parse().map_err(|_| "width")?,
            mask: files[2].parse().map_err(|_| "mask")?,
            limit: files[3].parse().map_err(|_| "limit")?,
            slack: files[4].parse().map_err(|_| "slack")?,
        });
        files.drain(..5);
    }
    let mut reuse = None;
    if files.first().is_some_and(|x| x == "--reuse") {
        if files.len() != 7 || files[4] != "--pair-table" {
            return Err("Use --reuse DIR PRICES r,s,... --pair-table NEW_DIR NEW_PRICES".into());
        }
        let mut refresh = BTreeSet::new();
        if files[3] != "-" {
            for s in files[3].split(',') {
                let r = s.parse::<usize>().map_err(|e| e.to_string())?;
                if r >= 512 {
                    return Err("Invalid raw input".into());
                }
                refresh.insert(r);
            }
        }
        reuse = Some(Reuse {
            dir: files[1].clone().into(),
            price: files[2].clone(),
            refresh,
        });
        files.drain(..4);
    }
    let mut dir = None;
    let mut out = None;
    if files
        .first()
        .is_some_and(|x| x == "--matrix" || x == "--singles")
    {
        if files.len() != 3 {
            return Err("Use backcheck JOBS --matrix|--singles FILE PRICES".into());
        }
        out = Some((std::path::PathBuf::from(&files[1]), files[0] == "--singles"));
        files.drain(..2);
    }
    if files.first().is_some_and(|x| x == "--pair-table") {
        if files.len() != 3 {
            return Err("Use backcheck JOBS --pair-table NEW_DIR PRICES".into());
        }
        dir = Some(std::path::PathBuf::from(&files[1]));
        files.drain(..2);
    }
    if files.is_empty() || !(1..=16).contains(&jobs) {
        return Err("invalid files or jobs".into());
    }
    let mut db = Archive::open()?;
    for p in files {
        check(
            &mut db,
            &p,
            jobs,
            dir.as_deref(),
            out.as_ref().map(|(p, a)| (p.as_path(), *a)),
            reuse.as_ref(),
            crossing.as_ref(),
        )?
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro_pack::forest::{Event as Forward, Group, Stats};

    #[test]
    fn rehash_and_clear() {
        let mut ws = Workspace::default();
        for n in [8192, 1, 200, 300, 2048, 0] {
            ws.clear();
            for i in 0..n {
                let key = i * 8192 + 1;
                ws.put(key, i as i64 + 1);
                ws.put(key, i as i64);
                ws.put(key, i as i64 + 2);
            }
            assert_eq!(ws.state.len(), n as usize);
            assert!(ws.state.iter().all(|&(key, v)| key as i64 == 8192 * v + 1));
        }
    }

    #[test]
    fn reverse_matches_forward() {
        let mut rng = 46443565u64;
        let mut draw = |n: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as usize % n
        };
        let mut reverse = Reverse::default();
        for _ in 0..3000 {
            let unit = 1 + draw(30) as i64;
            let k = 1 + draw(11);
            let n = 1 + draw(15);
            let mut t = 0;
            let e: Vec<Event> = (0..n)
                .map(|i| {
                    t += 1 + draw(4);
                    (t, i + 1 < n && draw(3) == 0)
                })
                .collect();
            let mut price = vec![vec![0; t + 1]; k + 1];
            for v in &mut price[1..k] {
                for j in 1..=t {
                    v[j] = v[j - 1] + if draw(5) == 0 { draw(70) as i64 } else { 0 }
                }
            }
            let g = Group {
                root: 0,
                members: vec![0],
                events: e
                    .iter()
                    .map(|&(time, copy)| Forward {
                        time,
                        copy,
                        port: 0,
                        input: 0,
                    })
                    .collect(),
            };
            let limit = unit * k as i64 * n as i64 + 1;
            let expected = g
                .price(&price, unit, limit, &mut Stats::default())
                .unwrap()
                .fee;
            for cap in [limit, expected, expected + 1, expected - 1, expected / 2] {
                assert_eq!(
                    reverse.cost(&e, &price, unit, cap),
                    expected.min(cap),
                    "events {e:?}, price {price:?}, unit {unit}, cap {cap}"
                );
            }
        }
    }
}
