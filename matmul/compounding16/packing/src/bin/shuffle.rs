//! Joint product-date and unlimited-copy pricing. Split the changes on
//! each product arc into two credits. Credits sum to a potential difference
//! on that output, hence cancel around every permutation cycle.
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_pack::{
    clock::exact::{strip, Prices},
    cross::Catalog,
    expanded::{interleave, Timeline},
    matching,
    unlimited::{Offer, Rents},
};

fn read(path: &str) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}
#[cfg(feature = "lp")]
#[path = "shuffle/balance.rs"]
mod balance;
type Arc = [usize; 3];

struct Problem {
    rents: Rents,
    unit: i64,
    dates: Vec<[usize; 16]>,
    base: Vec<i64>,
    change: Vec<[[i64; 16]; 16]>,
    key: String,
    prices: String,
}
fn label(r: usize) -> usize {
    if r < 256 {
        r % 16
    } else {
        (r - 256) / 16
    }
}
fn cell(r: usize, j: usize) -> usize {
    if r < 256 {
        r / 16 * 16 + j
    } else {
        j * 16 + r % 16
    }
}
fn id([c, k, d]: Arc) -> usize {
    (c * 16 + k) * 16 + d
}

#[derive(Clone)]
struct Credits {
    a: Vec<i64>,
    h: Vec<i64>,
}
impl Credits {
    fn amount(&self, r: usize, x: Arc) -> i64 {
        let [c, k, d] = x;
        let a = self.a[id(x)];
        if r < 256 {
            a
        } else {
            self.h[c * 16 + d] - self.h[c * 16 + k] - a
        }
    }
}

impl Problem {
    fn open(dir: &str) -> Result<Self, String> {
        let data = read(&format!("{dir}/prices.json"))?;
        let table = read(&format!("{dir}/singles.json"))?;
        let key = data["ir_sha256"].as_str().ok_or("missing hash")?.to_owned();
        let prices = sha256(&data.to_string());
        let parent = Archive::open()?.fetch(&key)?;
        if table["name"] != prices
            || table["sha"] != key
            || table["unlimited"] != true
            || sha256(&parent) != key
        {
            return Err("table mismatch".into());
        }
        let p = Program::parse(&parent)?;
        let (p, _) = strip(&p)?;
        let (slots, _) = interleave(p.ops.len(), &[], &[], 2)?;
        let t = Timeline::new(&p, &slots)?;
        let price = Prices::from_relay(&data, &t)?;
        let unit = price.unit;
        if table["unit"] != unit {
            return Err("price unit".into());
        }
        let rents = Rents::new(&price.prefix, unit);
        let cat = Catalog::new(&t.program, &t.lives)?;
        let mut dates = vec![[0; 16]; 256];
        for term in cat.terms {
            dates[term.output][term.k] = term.time;
        }
        let mut base = vec![];
        let mut change = vec![];
        for r in 0..512 {
            let row = &table["inputs"][r];
            let f = row["base"].as_i64().ok_or("missing raw price")?;
            let v: [[i64; 16]; 16] =
                serde_json::from_value(row["change"].clone()).map_err(|e| e.to_string())?;
            if !(0..=2000 * unit).contains(&f)
                || v.iter().any(|a| {
                    a[label(r)] != 0 || a.iter().any(|v| v.unsigned_abs() > 2000 * unit as u64)
                })
            {
                return Err("invalid single-read table".into());
            }
            base.push(f);
            change.push(v);
        }
        Ok(Self {
            rents,
            unit,
            dates,
            base,
            change,
            key,
            prices,
        })
    }

    fn credits(&self, path: &str) -> Result<Credits, String> {
        if path == "initial" {
            return self.initial();
        }
        let doc = read(path)?;
        if doc["prices"] != self.prices || doc["sha"] != self.key || doc["unit"] != self.unit {
            return Err("credit file for different prices".into());
        }
        let a: Vec<i64> = serde_json::from_value(doc["a"].clone()).map_err(|e| e.to_string())?;
        let h: Vec<i64> = serde_json::from_value(doc["h"].clone()).map_err(|e| e.to_string())?;
        if a.len() != 65536
            || h.len() != 4096
            || a.iter()
                .chain(&h)
                .any(|v| v.unsigned_abs() > 10_000 * self.unit as u64)
        {
            return Err("invalid adjustment".into());
        }
        Ok(Credits { a, h })
    }

    fn initial(&self) -> Result<Credits, String> {
        let mut a = vec![0; 65536];
        let mut h = vec![0; 4096];
        for c in 0..256 {
            let (i, j) = (c / 16, c % 16);
            let mut cells = vec![vec![0; 16]; 16];
            for k in 0..16 {
                for d in 0..16 {
                    cells[k][d] = i128::from(
                        self.change[16 * i + k][j][d] + self.change[256 + 16 * k + j][i][d],
                    );
                }
            }
            let opt = matching::optimal(&cells)?;
            for k in 0..16 {
                h[c * 16 + k] = opt.right[k] as i64;
            }
            for k in 0..16 {
                for d in 0..16 {
                    let extra = cells[k][d] as i64 - (h[c * 16 + d] - h[c * 16 + k]);
                    a[id([c, k, d])] = self.change[16 * i + k][j][d] - extra.div_euclid(2);
                }
            }
        }
        Ok(Credits { a, h })
    }

    fn inspect(
        &self,
        r: usize,
        fees: &Credits,
        radius: usize,
        limit: usize,
    ) -> Result<Value, String> {
        let clock = Instant::now();
        let k = label(r);
        let mut offers = Vec::with_capacity(256);
        for j in 0..16 {
            let c = cell(r, j);
            for d in 0..16 {
                let credit = fees.amount(r, [c, k, d]);
                if k == d && credit != 0 {
                    return Err("identity credit".into());
                }
                offers.push(Offer {
                    user: j,
                    slot: d,
                    at: self.dates[c][d],
                    credit,
                });
            }
        }
        offers.sort_unstable_by_key(|e| e.at);
        let original = offers
            .iter()
            .filter(|o| o.slot == k)
            .map(|o| o.at)
            .collect::<Vec<_>>();
        let base = self.base[r];
        let direct = self.rents.solve(&original, base + 1, 1_000_000);
        if direct.clipped || direct.cost != base {
            return Err(format!("invalid original price {r}"));
        }
        let v = self.rents.moving(&offers, k, radius, base, limit);
        let mut edits = vec![];
        let mut change = 0;
        if !v.clipped && v.cost < base {
            let mut dates = vec![];
            let mut total = 0;
            for j in 0..16 {
                let c = cell(r, j);
                let d = v.choices[j] as usize;
                dates.push(self.dates[c][d]);
                if k != d {
                    edits.push([c, k, d]);
                    total += fees.amount(r, [c, k, d]);
                }
            }
            dates.sort();
            let verified = self.rents.solve(&dates, v.cost + total + 1, 1_000_000);
            if edits.len() > radius || verified.clipped || verified.cost != v.cost + total {
                return Err(format!("failed witness for {r}"));
            }
            change = verified.cost - base;
        }
        if radius == 1 && !v.clipped {
            let single = offers
                .iter()
                .map(|o| self.change[r][o.user][o.slot] - o.credit)
                .min()
                .unwrap();
            if v.cost - base != single {
                return Err(format!(
                    "request mismatch for {r}, variable {} single {single}",
                    v.cost - base
                ));
            }
        }
        Ok(
            json!({"root":r,"states":v.states,"labels":v.labels,"peak":v.peak,"clipped":v.clipped,"edits":edits,"delta":v.cost-base,"change":change,"seconds":clock.elapsed().as_secs_f64()}),
        )
    }
}

fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    #[cfg(feature = "lp")]
    if args.get(1).is_some_and(|v| v == "fit") {
        return balance::fit(&Problem::open(&args[0])?, &args[2..]);
    }
    if !(4..=6).contains(&args.len()) {
        return Err("shuffle DIRECTORY RADIUS JOBS all|ID,ID... [LIMIT [CREDITS]]".into());
    }
    let radius = args[1].parse::<usize>().map_err(|_| "radius")?;
    let jobs = args[2].parse::<usize>().map_err(|_| "jobs")?;
    let selection: Vec<usize> = if args[3] == "all" {
        (0..512).collect()
    } else {
        args[3]
            .split(',')
            .map(|s| s.parse::<usize>().map_err(|_| "invalid index"))
            .collect::<Result<_, _>>()?
    };
    let limit = args
        .get(4)
        .map_or(Ok(250_000), |s| s.parse::<usize>())
        .map_err(|_| "limit")?;
    if !(1..=16).contains(&radius)
        || !(1..=12).contains(&jobs)
        || selection.iter().any(|&v| v >= 512)
        || limit > 10_000_000
    {
        return Err("invalid configuration".into());
    }
    let clock = Instant::now();
    let data = Problem::open(&args[0])?;
    let fees = data.credits(args.get(5).map_or("initial", String::as_str))?;
    let progress = sutro_pack::progress::Report::series(&data.key, "shuffle", selection.len());
    let progress = &progress;
    let mut rows = std::thread::scope(|s| -> Result<Vec<Value>, String> {
        let handles = (0..jobs)
            .map(|i| {
                let selection = &selection;
                let data = &data;
                let fees = &fees;
                s.spawn(move || -> Result<Vec<Value>, String> {
                    let mut out = vec![];
                    for &r in selection.iter().skip(i).step_by(jobs) {
                        let v = data.inspect(r, fees, radius, limit)?;
                        progress.finish_input();
                        if selection.len() < 32 || r % 32 == 0 || v["clipped"] == true {
                            eprintln!("{v}");
                        }
                        out.push(v);
                    }
                    Ok(out)
                })
            })
            .collect::<Vec<_>>();
        let mut rows = vec![];
        for h in handles {
            rows.extend(h.join().map_err(|_| "worker")??);
        }
        Ok(rows)
    })?;
    rows.sort_by_key(|r| r["root"].as_u64().unwrap());
    let mut arcs = BTreeSet::<Arc>::new();
    let mut joint = BTreeSet::<Vec<Arc>>::new();
    let mut negative = 0;
    let mut clipped = 0;
    let mut residual = 0;
    let mut states = 0;
    for v in &rows {
        states += v["states"].as_u64().unwrap();
        if v["clipped"] == true {
            clipped += 1;
            continue;
        }
        let delta = v["delta"].as_i64().unwrap();
        if delta < 0 {
            negative += 1;
            residual += delta;
            let edits: Vec<Arc> = serde_json::from_value(v["edits"].clone()).unwrap();
            arcs.extend(edits.iter().copied());
            if edits.len() > 1 {
                joint.insert(edits);
            }
        }
    }
    println!(
        "{}",
        json!({"sha":data.key,"prices":data.prices,"radius":radius,"unit":data.unit,"negative":negative,"clipped":clipped,"residual":residual,"arcs":arcs,"joint":joint,"states":states,"rows":rows,"seconds":clock.elapsed().as_secs_f64()})
    );
    Ok(())
}
