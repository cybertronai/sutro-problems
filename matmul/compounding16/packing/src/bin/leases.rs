//! Try to absorb every possible read change with additive prices. The
//! resources are the original input and each optional copy opportunity.
//! A supplier may serve any subset of later requests, including other
//! copies. Each output is a separate demand with sixteen possible dates.
//!
//! The number of selected dates for a raw input is unrestricted here.
//! The base transfer bound on outputs must be proved separately. No LP
//! estimate from this tool is itself a score or a proof.
use highs::{HighsModelStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_pack::{
    clock::exact::{strip, Prices},
    cross::Catalog,
    expanded::{interleave, Timeline},
    forest::groups_skipping,
};

fn read(path: &str) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}
#[path = "leases/flexible.rs"]
mod flexible;

const EMPTY: usize = usize::MAX;
const EDGES: usize = 65536;
#[derive(Clone, Copy, Debug)]
struct Bid {
    time: usize,
    // At most one option for each local customer may be chosen.
    local: usize,
    account: usize,
    change: usize,
    b: bool,
}
impl Bid {
    fn coeff(self, accounts: usize, mut emit: impl FnMut(usize, i32)) {
        emit(self.account, 1);
        if self.change == EMPTY {
            return;
        }
        let e = self.change;
        if self.b {
            let from = e / 16;
            let to = e / 256 * 16 + e % 16;
            emit(accounts + e, -1);
            emit(accounts + EDGES + to, 1);
            emit(accounts + EDGES + from, -1);
        } else {
            emit(accounts + e, 1)
        }
    }
    fn value(self, accounts: usize, x: &[f64]) -> f64 {
        let mut v = 0.;
        self.coeff(accounts, |i, c| v += x[i] * c as f64);
        v
    }
}
struct Supplier {
    root: usize,
    start: usize,
    base: i64,
    users: Vec<usize>,
    buy: Option<usize>,
}
struct Instance {
    score: usize,
    price: Prices,
    rents: Vec<Vec<i64>>,
    offer: Vec<Vec<Bid>>,
    sources: Vec<Supplier>,
    lower: Vec<i64>,
}
impl Instance {
    fn new(parent: &Program, center: &Value, fixed: bool) -> Result<Self, String> {
        let (p, _) = strip(parent)?;
        let (slots, _) = interleave(p.ops.len(), &[], &[], 2)?;
        let t = Timeline::new(&p, &slots)?;
        let price = Prices::from_relay(center, &t)?;
        if price.k > 30 {
            return Err("too many tiers".into());
        }
        let mut rents = vec![vec![0; price.k + 2]; t.program.ops.len() + 2];
        for (z, row) in price.prefix.iter().enumerate() {
            for (i, &v) in row.iter().enumerate() {
                rents[i][z] = v;
            }
        }
        let cat = Catalog::new(&t.program, &t.lives)?;
        let mut products = vec![[0usize; 16]; 256];
        for term in cat.terms {
            products[term.output][term.k] = term.time;
        }
        let skip = (0..t.program.ops.len())
            .map(|i| i % 2 == 0)
            .collect::<Vec<_>>();
        let trees = groups_skipping(&t.program, &skip)?;
        let mut sources = vec![];
        let mut lower = vec![0i64; 8192];
        let mut offer = vec![vec![]; 512];
        for tree in trees {
            let r = tree.root;
            let k = if r < 256 { r % 16 } else { (r - 256) / 16 };
            let mut used = BTreeMap::<usize, Vec<usize>>::new();
            let mut consumer = BTreeMap::<usize, usize>::new();
            let mut next = 16;
            for ev in tree.events {
                let t0 = ev.time;
                let unit = price.unit * t.program.tiers[ev.input] as i64;
                let id = if ev.copy {
                    let account = lower.len();
                    lower.push(unit);
                    consumer.insert(t0 + 511, account);
                    offer[r].push(Bid {
                        time: t0,
                        local: next,
                        account,
                        change: EMPTY,
                        b: false,
                    });
                    next += 1;
                    account
                } else {
                    let cell = |x: usize| {
                        if r < 256 {
                            r / 16 * 16 + x
                        } else {
                            x * 16 + r % 16
                        }
                    };
                    let x = (0..16)
                        .find(|&x| products[cell(x)][k] == t0)
                        .ok_or("missing request")?;
                    let c = cell(x);
                    let account = r * 16 + x;
                    lower[account] = unit;
                    for d in 0..16 {
                        if !fixed || d == k {
                            let change = if d == k { EMPTY } else { (16 * c + k) * 16 + d };
                            offer[r].push(Bid {
                                time: products[c][d],
                                local: x,
                                account,
                                change,
                                b: r >= 256,
                            });
                        }
                    }
                    account
                };
                used.entry(ev.input).or_default().push(id);
            }
            offer[r].sort_by_key(|v| v.time);
            for v in tree.members {
                let (start, end, n) = t.lives[v];
                let z = t.program.tiers[v];
                let users = used.remove(&v).ok_or("unread input")?;
                if users.len() != n || z > price.k + 1 {
                    return Err("unexpected supplier".into());
                }
                let base = rents[end][z] - rents[start][z] + (n * z) as i64 * price.unit;
                let buy = consumer.remove(&v);
                if (v != r) != buy.is_some() {
                    return Err("unknown input origin".into());
                }
                sources.push(Supplier {
                    root: r,
                    start,
                    base,
                    users,
                    buy,
                });
            }
        }
        Ok(Self {
            score: parent.verify()?,
            price,
            rents,
            offer,
            sources,
            lower,
        })
    }
}
struct Violation {
    gap: f64,
    cost: i64,
    chosen: Vec<usize>,
    delete: bool,
}
impl Instance {
    // At each possible end, choose the most valuable date for each
    // output independently. Retain the worst violated row for each tier.
    fn offers(&self, s: &Supplier, x: &[f64], allowed: f64) -> Vec<Violation> {
        let list = &self.offer[s.root];
        let old = s.base as f64 - s.users.iter().map(|&j| x[j]).sum::<f64>();
        let mut result = vec![];
        let eps = allowed + 1e-6;
        if let Some(i) = s.buy {
            let gap = old + x[i];
            if gap > eps {
                result.push(Violation {
                    gap,
                    cost: 0,
                    chosen: vec![],
                    delete: true,
                });
            }
        }
        let k = self.price.k + 1;
        let mut best = vec![(f64::NEG_INFINITY, EMPTY); list.len()];
        let mut benefit = [0f64; 32];
        let mut largest = f64::NEG_INFINITY;
        let mut worst = [(0f64, 0usize); 32];
        let cost = self.price.unit as f64;
        for (i, &e) in list.iter().enumerate() {
            if e.time <= s.start {
                continue;
            }
            let amount = e.value(self.lower.len(), x);
            let v = best[e.local].0;
            if amount <= v {
                continue;
            }
            largest = largest.max(amount);
            best[e.local] = (amount, i);
            let rent = &self.rents[e.time];
            for z in 1..=k {
                let read = cost * z as f64;
                benefit[z] += (amount - read).max(0.) - (v - read).max(0.);
                // Even if no read is profitable, an active supplier
                // serves at least one request.
                let saved = benefit[z] + (largest - read).min(0.);
                let gap = old + saved - (rent[z] - self.rents[s.start][z]) as f64;
                if gap > worst[z].0 {
                    worst[z] = (gap, i);
                }
            }
        }
        for z in 1..=k {
            let (gap, index) = worst[z];
            if gap <= eps {
                continue;
            }
            best.fill((f64::NEG_INFINITY, EMPTY));
            for (i, &e) in list[..=index].iter().enumerate() {
                if e.time <= s.start {
                    continue;
                }
                let v = e.value(self.lower.len(), x);
                if v > best[e.local].0 {
                    best[e.local] = (v, i);
                }
            }
            let mut chosen = best
                .iter()
                .filter(|v| v.0 > cost * z as f64)
                .map(|p| p.1)
                .collect::<Vec<_>>();
            if chosen.is_empty() {
                chosen.push(best.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1)
            }
            let until = chosen.iter().map(|&e| list[e].time).max().unwrap();
            let value = self.rents[until][z] - self.rents[s.start][z]
                + (chosen.len() * z) as i64 * self.price.unit;
            result.push(Violation {
                gap,
                cost: value,
                chosen,
                delete: false,
            });
        }
        result.sort_unstable_by(|a, b| b.gap.total_cmp(&a.gap));
        result
    }
}

fn run(
    data: &Instance,
    center: &Value,
    refdir: &str,
    mode: &str,
    save: &str,
    passes: usize,
    width: usize,
) -> Result<Value, String> {
    let st = Instant::now();
    let mut pb = RowProblem::new();
    let mut cols = vec![];
    let n = data.lower.len();
    let fixed = mode == "fixed";
    let moveable = mode == "all";
    if !fixed && !moveable && mode != "pinned" {
        return Err("Use fixed, pinned or all".into());
    }
    let mut base = vec![0f64; EDGES + 4096];
    let mut room = vec![(0f64, 0f64); EDGES];
    if !fixed {
        let proof = read(&format!("{refdir}/charge.json"))?;
        let prices = read(&format!("{refdir}/singles.json"))?;
        if proof["prices"] != sha256(&center.to_string())
            || proof["prices"] != prices["name"]
            || proof["unit"] != data.price.unit
        {
            return Err("wrong charge file".into());
        }
        let scale = proof["scale"].as_i64().ok_or("no common scale")? as f64;
        let h: Vec<i64> =
            serde_json::from_value(proof["potential"].clone()).map_err(|e| e.to_string())?;
        let a: Vec<i64> =
            serde_json::from_value(proof["alpha"].clone()).map_err(|e| e.to_string())?;
        if a.len() != EDGES || h.len() != 4096 {
            return Err("missing charge".into());
        }
        for j in 0..4096 {
            base[EDGES + j] = h[j] as f64 / scale;
        }
        for e in 0..EDGES {
            let i = e / 4096;
            let j = e / 256 % 16;
            let k = e / 16 % 16;
            let d = e % 16;
            let single = |r: usize, x: usize| {
                prices["inputs"][r]["change"][x][d]
                    .as_i64()
                    .ok_or("missing unary cost")
            };
            let pa = single(i * 16 + k, j)? as f64;
            let pb = single(256 + k * 16 + j, i)? as f64;
            base[e] = pa - a[e] as f64 / scale;
            room[e] = (pa, pb);
        }
    }
    let bound = data.price.unit as f64 * 5000.;
    let mut x = data.lower.iter().map(|&v| v as f64).collect::<Vec<_>>();
    x.extend(&base);
    for &v in &data.lower {
        cols.push(pb.add_column(0., v as f64..=bound));
    }
    for (i, &v) in base.iter().enumerate() {
        let (a, b) =
            if !moveable || (i < EDGES && i / 16 % 16 == i % 16) || (i >= EDGES && i % 16 == 0) {
                (v, v)
            } else if i < EDGES {
                (-bound, room[i].0)
            } else {
                (-bound, bound)
            };
        cols.push(pb.add_column(0., a..=b));
    }
    if moveable {
        for e in 0..EDGES {
            let from = e / 16;
            let to = e / 256 * 16 + e % 16;
            if from == to {
                continue;
            }
            pb.add_row(
                ..=room[e].1,
                [
                    (cols[n + EDGES + to], 1.),
                    (cols[n + EDGES + from], -1.),
                    (cols[n + e], -1.),
                ],
            );
        }
    }
    let offset = cols.len();
    x.resize(offset + data.sources.len(), 0.);
    for _ in &data.sources {
        cols.push(pb.add_column(1., 0..));
    }
    let mut lp = pb.optimise(Sense::Minimise);
    lp.make_quiet();
    lp.set_option("solver", "simplex");
    lp.set_option("threads", 1);
    let mut trace = vec![];
    let mut used = BTreeSet::new();
    let mut settled = false;
    for iter in 0..passes {
        let mut pending = 0;
        let mut extra = 0;
        let mut roots = BTreeSet::new();
        let mut largest = 0f64;
        for (i, s) in data.sources.iter().enumerate() {
            let alt = data.offers(s, &x, x[offset + i]);
            if alt.is_empty() {
                continue;
            }
            pending += 1;
            roots.insert(s.root);
            largest = largest.max(alt[0].gap - x[offset + i]);
            for v in alt.into_iter().take(width) {
                let mut weights = BTreeMap::<usize, i32>::new();
                for &j in &s.users {
                    *weights.entry(j).or_default() -= 1;
                }
                if v.delete {
                    *weights.entry(s.buy.unwrap()).or_default() += 1;
                }
                for &j in &v.chosen {
                    let bid = data.offer[s.root][j];
                    bid.coeff(n, |idx, c| *weights.entry(idx).or_default() += c);
                }
                let row = weights.into_iter().filter(|v| v.1 != 0).collect::<Vec<_>>();
                let rhs = v.cost - s.base;
                if !used.insert((i, row.clone(), rhs)) {
                    continue;
                }
                let mut q = row
                    .iter()
                    .map(|&(idx, c)| (cols[idx], c as f64))
                    .collect::<Vec<_>>();
                q.push((cols[offset + i], -1.));
                lp.add_row(..=rhs as f64, q);
                extra += 1;
            }
        }
        let gap = x[offset..].iter().sum::<f64>();
        trace.push((iter, gap, roots.len(), pending, extra, largest));
        eprintln!("{iter} cumulative deficit {gap:.6}, {} inputs, {pending} suppliers, {extra} additions, peak {largest:.4}, {:.2}s",roots.len(),st.elapsed().as_secs_f64());
        if pending == 0 {
            settled = true;
            break;
        }
        if extra == 0 {
            return Err("duplicate violated rows".into());
        }
        let sol = lp.solve();
        if sol.status() != HighsModelStatus::Optimal {
            return Err(format!("price assignment {:?}", sol.status()));
        }
        x.copy_from_slice(sol.get_solution().columns());
        lp = sol.into();
    }
    let mut miss = BTreeMap::<usize, f64>::new();
    for (s, &v) in data.sources.iter().zip(&x[offset..]) {
        if v > 1e-6 {
            *miss.entry(s.root).or_default() += v;
        }
    }
    let key = sha256(&center.to_string());
    let saved = json!({"sha":center["ir_sha256"],"prices":key,"unit":data.price.unit,
         "market":&x[..n],"shares":&x[n..n+EDGES],"h":&x[n+EDGES..offset],"slack":&x[offset..]});
    std::fs::write(save, saved.to_string()).map_err(|e| e.to_string())?;
    Ok(
        json!({"sha":center["ir_sha256"],"prices":key,"mode":mode,"unit":data.price.unit,
        "score":data.score,"trees":data.offer.len(),"suppliers":data.sources.len(),"accounts":n,"base":data.sources.iter().map(|s|s.base).sum::<i64>(),
        "closed":settled,"deficit":x[offset..].iter().sum::<f64>(),"loss":miss,"steps":trace,"constraints":used.len(),
        "elapsed":st.elapsed().as_secs_f64()}),
    )
}
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 6 {
        return Err("Use PRICE DIR fixed|pinned|all OUTPUT PASSES CUTS, balance CONFIG RADIUS JOBS or demand|forward|full-dates INPUTS RADIUS LIMIT".into());
    }
    let center = read(&args[0])?;
    let key = center["ir_sha256"].as_str().ok_or("no program")?;
    let mut db = Archive::open()?;
    let body = db.fetch(key)?;
    if sha256(&body) != key {
        return Err("mismatched parent".into());
    }
    let data = Instance::new(&Program::parse(&body)?, &center, args[2] == "fixed")?;
    let num = |idx: usize| args[idx].parse::<usize>().map_err(|e| e.to_string());
    if args[2] == "balance" {
        println!(
            "{}",
            flexible::balance::run(&data, &center, &args[1], &args[3], num(4)?, num(5)?)?
        );
        return Ok(());
    }
    if matches!(args[2].as_str(), "demand" | "forward" | "full-dates") {
        println!(
            "{}",
            flexible::run(
                &data,
                &center,
                &args[1],
                &args[3],
                num(4)?,
                num(5)?,
                &args[2]
            )?
        );
        return Ok(());
    }
    println!(
        "{}",
        run(
            &data,
            &center,
            &args[1],
            &args[2],
            &args[3],
            num(4)?,
            num(5)?
        )?
    );
    Ok(())
}
