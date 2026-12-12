//! Combine two exact tree changes along a common row or column,
//! or around four corners of a rectangle. All listed savings are
//! relaxed prices. Rebuild and verify physical storage separately.
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[path = "twins/proof.rs"]
mod proof;
#[cfg(feature = "lp")]
#[path = "twins/split.rs"]
mod split;
type Arc = [usize; 3];
struct Tables {
    price_key: String,
    exact: bool,
    key: String,
    unit: i64,
    single: Vec<[[i64; 16]; 16]>,
    double: Vec<Vec<i64>>,
}
fn raw(side: usize, n: usize, k: usize) -> usize {
    if side == 0 {
        16 * n + k
    } else {
        256 + 16 * k + n
    }
}
fn cell(side: usize, n: usize, x: usize) -> usize {
    if side == 0 {
        16 * n + x
    } else {
        16 * x + n
    }
}
fn read(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}
impl Tables {
    fn load(dir: &Path, partial: bool) -> Result<Self, String> {
        let top = read(&dir.join("singles.json"))?;
        let key = top["sha"].as_str().ok_or("missing key")?.to_owned();
        let unit = top["unit"].as_i64().ok_or("missing units")?;
        let price_key = top["name"].as_str().ok_or("missing price hash")?.to_owned();
        let mut exact = true;
        let mut single = vec![];
        let mut double = vec![];
        for r in 0..512 {
            let row = serde_json::from_value(top["inputs"][r]["change"].clone())
                .map_err(|e| e.to_string())?;
            single.push(row);
            let name = dir.join(format!("{r}.json"));
            if partial && !name.exists() {
                double.push(vec![]);
                continue;
            }
            let item = read(&name)?;
            let pairs: Vec<i64> =
                serde_json::from_value(item["pairs"].clone()).map_err(|e| e.to_string())?;
            if top["name"] != item["name"] || item["input"] != r || pairs.len() != 27000 {
                return Err("mismatched pair table".into());
            }
            if !item["lower_bound"].is_null() {
                exact = false;
            }
            double.push(pairs);
        }
        Ok(Self {
            price_key,
            exact,
            key,
            unit,
            single,
            double,
        })
    }
    fn arc(&self, c: usize, k: usize, d: usize) -> i64 {
        self.single[raw(0, c / 16, k)][c % 16][d] + self.single[raw(1, c % 16, k)][c / 16][d]
    }
    fn swap(&self, c: usize, k: usize, d: usize) -> i64 {
        self.arc(c, k, d) + self.arc(c, d, k)
    }
    fn cost(&self, r: usize, x: usize, y: usize, a: usize, b: usize) -> Option<i64> {
        if self.double[r].is_empty() {
            return None;
        }
        let k = if r < 256 { r % 16 } else { (r - 256) / 16 };
        assert!(x < y && a != k && b != k);
        let id = x * (31 - x) / 2 + y - x - 1;
        Some(self.double[r][id * 225 + (a - usize::from(a > k)) * 15 + b - usize::from(b > k)])
    }
    fn adjust(&self, r: usize, x: usize, y: usize, a: usize, b: usize) -> Option<i64> {
        Some(self.cost(r, x, y, a, b)? - self.single[r][x][a] - self.single[r][y][b])
    }
    // Both raw trees on one axis change at the same two cells.
    fn repeat(&self, side: usize, n: usize, x: usize, y: usize, k: usize, l: usize) -> Option<i64> {
        Some(self.cost(raw(side, n, k), x, y, l, l)? + self.cost(raw(side, n, l), x, y, k, k)?)
    }

    fn survey(&self, limit: usize, slack: i64) -> Value {
        let mut totals = [[0usize; 3]; 3];
        let mut minima = [i64::MAX; 3];
        let mut candidates = Vec::<(i64, usize, Vec<Arc>)>::new();
        let mut record = |kind: usize, cost: i64, edits: &[Arc]| {
            minima[kind] = minima[kind].min(cost);
            totals[kind][0] += 1;
            totals[kind][1] += usize::from(cost < 0);
            totals[kind][2] += usize::from(cost == 0);
            if cost <= slack {
                candidates.push((cost, kind, edits.to_vec()));
            }
        };
        // One changed read on each opposite-axis tree. The two
        // transpositions share at least one of the moved k labels.
        for side in 0..2 {
            for n in 0..16 {
                for k in 0..16 {
                    let r = raw(side, n, k);
                    if self.double[r].is_empty() {
                        continue;
                    }
                    for x in 0..15 {
                        for y in x + 1..16 {
                            let u = cell(side, n, x);
                            let v = cell(side, n, y);
                            for l in 0..16 {
                                if l == k {
                                    continue;
                                }
                                for m in 0..16 {
                                    if m == k || (l == m && k > l) {
                                        continue;
                                    }
                                    let mut cost = self.swap(u, k, l)
                                        + self.swap(v, k, m)
                                        + self.adjust(r, x, y, l, m).unwrap();
                                    if l == m {
                                        let Some(change) = self.adjust(raw(side, n, l), x, y, k, k)
                                        else {
                                            continue;
                                        };
                                        cost += change;
                                    }
                                    record(usize::from(l != m), cost, &[[u, k, l], [v, k, m]]);
                                }
                            }
                        }
                    }
                }
            }
        }
        for k in 0..15 {
            for l in k + 1..16 {
                for i in 0..15 {
                    for j in i + 1..16 {
                        for x in 0..15 {
                            for y in x + 1..16 {
                                let Some(a) = self.repeat(0, i, x, y, k, l) else {
                                    continue;
                                };
                                let Some(b) = self.repeat(0, j, x, y, k, l) else {
                                    continue;
                                };
                                let Some(c) = self.repeat(1, x, i, j, k, l) else {
                                    continue;
                                };
                                let Some(d) = self.repeat(1, y, i, j, k, l) else {
                                    continue;
                                };
                                record(
                                    2,
                                    a + b + c + d,
                                    &[
                                        [i * 16 + x, k, l],
                                        [i * 16 + y, k, l],
                                        [j * 16 + x, k, l],
                                        [j * 16 + y, k, l],
                                    ],
                                );
                            }
                        }
                    }
                }
            }
        }
        candidates.sort_unstable();
        candidates.truncate(limit);
        let mut arcs = BTreeSet::new();
        let mut joint = BTreeSet::new();
        for (_, _, edit) in &candidates {
            let mut rows = BTreeMap::<usize, Vec<Arc>>::new();
            for &[c, a, b] in edit {
                for (k, l) in [(a, b), (b, a)] {
                    let arc = [c, k, l];
                    arcs.insert(arc);
                    rows.entry(raw(0, c / 16, k)).or_default().push(arc);
                    rows.entry(raw(1, c % 16, k)).or_default().push(arc);
                }
            }
            for hits in rows.values() {
                if hits.len() == 2 {
                    joint.insert([hits[0], hits[1]]);
                }
            }
        }
        json!({"sha":self.key,"prices":self.price_key,"exact":self.exact,"unit":self.unit,"trees":self.double.iter().filter(|v|!v.is_empty()).count(),
            "tested":totals,"minima":minima.map(|v|if v==i64::MAX{None}else{Some(v)}),
            "limit":limit,"threshold":slack,"proposals":candidates,"arcs":arcs,"joint":joint})
    }
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("Supply the raw pair directory")?;
    let mut partial = false;
    let mut check = None;
    #[cfg(feature = "lp")]
    let mut proof = None;
    #[cfg(feature = "lp")]
    let mut paths = false;
    #[cfg(feature = "lp")]
    let mut side = 3;
    let mut limit = 120;
    let mut slack = -1;
    while let Some(k) = args.next() {
        match k.as_str() {
            "--partial" => partial = true,
            "--check" => check = Some(args.next().ok_or("need proof file")?),
            #[cfg(feature = "lp")]
            "--paths" | "--split" => {
                paths = k == "--paths";
                proof = Some(args.next().ok_or("need a file")?);
            }
            #[cfg(feature = "lp")]
            "--axis" => {
                side = args
                    .next()
                    .ok_or("need 1, 2 or 3")?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
            }
            "--limit" => {
                limit = args
                    .next()
                    .ok_or("missing limit")?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
            }
            "--slack" => {
                slack = args
                    .next()
                    .ok_or("missing slack")?
                    .parse::<i64>()
                    .map_err(|e| e.to_string())?
            }
            _ => return Err(format!("invalid option {k}")),
        }
    }
    let table = Tables::load(Path::new(&path), partial)?;
    if let Some(file) = check {
        println!("{}", proof::check(&table, Path::new(&file))?);
        return Ok(());
    }
    #[cfg(feature = "lp")]
    if let Some(file) = proof {
        if !(1..=3).contains(&side) {
            return Err("use --axis 1, 2 or 3".into());
        }
        if paths {
            println!("{}", split::paths::project(&table, Path::new(&file), side)?)
        } else {
            println!("{}", split::split(&table, Path::new(&file), side)?);
        }
    } else {
        println!("{}", table.survey(limit, slack));
    }
    #[cfg(not(feature = "lp"))]
    println!("{}", table.survey(limit, slack));
    Ok(())
}
