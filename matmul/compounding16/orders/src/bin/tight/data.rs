//! Load verified rational cut prices on the expanded copy timeline.
//! A wholly unpriced tier just above the highest modeled tier suffices.
use serde_json::Value;
use std::path::Path;
use sutro16::Program;
use sutro_pack::expanded::{self, Timeline};

pub struct Data {
    pub time: Timeline,
    pub price: Vec<Vec<i64>>,
    pub unit: i64,
    pub deduction: i128,
    pub sites: usize,
    pub slack: i64,
}
fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b > 0 {
        (a, b) = (b, a % b);
    }
    a
}
impl Data {
    pub fn from(p: &Program, key: &str, file: &Path) -> Result<Self, String> {
        let cert: Value = serde_json::from_slice(&std::fs::read(file).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if cert["ir_sha256"] != key
            || cert["input_trees"]["count"] != 512
            || cert["input_trees"]["first"] != 0
            || cert["allows_sums"] != true
            || cert.get("timing").is_some()
            || cert.get("addition_timing").is_some()
            || cert.get("input_routing").is_some()
        {
            return Err("expected full input-tree prices for the selected program".into());
        }
        let k = cert["modeled_tiers"].as_u64().ok_or("missing tier count")? as usize;
        if !(1..=62).contains(&k) {
            return Err("invalid tier count".into());
        }
        let mut sites = vec![];
        if let Some(items) = cert["input_trees"].get("sites") {
            sites = serde_json::from_value(items.clone()).map_err(|e| e.to_string())?;
        }
        let time = Timeline::new(p, &sites)?;
        let rows: Vec<(usize, usize, i64, i64)> = serde_json::from_value(if sites.is_empty() {
            cert["capacity_prices"].clone()
        } else {
            cert["input_trees"]["expanded_prices"].clone()
        })
        .map_err(|e| e.to_string())?;
        let n = time.program.ops.len() + 1;
        let mut unit = 1i64;
        for &(z, t, a, b) in &rows {
            if !(1..=k).contains(&z)
                || t >= n
                || !(0..=1_000_000_000).contains(&a)
                || !(1..=1_000_000_000).contains(&b)
            {
                return Err("bad cut price".into());
            }
            unit = unit / gcd(unit, b) * b;
            if unit > 1_000_000_000 {
                return Err("price denominator too large".into());
            }
        }
        if !sites.is_empty()
            && cert["capacity_prices"]
                != serde_json::json!(expanded::project_prices(&rows, &time.project)?)
        {
            return Err("bad price projection".into());
        }
        let mut price = vec![vec![0i64; n + 1]; k + 2];
        let mut deduction = 0i128;
        for (z, t, a, b) in rows {
            let amount = a * (unit / b);
            let cell = &mut price[z][t + 1];
            *cell = cell.checked_add(amount).ok_or("cut price overflow")?;
            deduction += amount as i128 * (2 * z - 1) as i128;
        }
        for row in &mut price {
            for i in 1..=n {
                row[i] = row[i].checked_add(row[i - 1]).ok_or("cut price overflow")?;
                if row[i] > 100_000_000_000_000 {
                    return Err("price bound exceeded".into());
                }
            }
        }
        Ok(Self {
            time,
            price,
            unit,
            deduction,
            sites: sites.len(),
            slack: 0,
        })
    }
    pub fn interval(&self, a: usize, b: usize, w: usize) -> i64 {
        self.price
            .iter()
            .enumerate()
            .skip(1)
            .map(|(z, r)| w as i64 * z as i64 * self.unit + r[b] - r[a])
            .min()
            .unwrap()
    }
}
/// Remove dormant and deleted copy instructions, preserving operand identity.
pub fn compact(p: &Program) -> Result<Program, String> {
    let mut map = vec![usize::MAX; p.tiers.len()];
    for (v, t) in map.iter_mut().take(512).enumerate() {
        *t = v;
    }
    let mut out = Program {
        tiers: p.tiers[..512].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    for (i, &op) in p.ops.iter().enumerate() {
        let v = i + 512;
        if p.tiers[v] == 0 {
            if op.code != sutro16::Code::Copy {
                return Err("deleted non-copy".into());
            }
            continue;
        }
        if map[op.a] == usize::MAX || map[op.b] == usize::MAX {
            return Err("dead source".into());
        }
        map[v] = out.tiers.len();
        out.tiers.push(p.tiers[v]);
        out.ops.push(sutro16::Op {
            code: op.code,
            a: map[op.a],
            b: map[op.b],
        });
    }
    out.outputs = p.outputs.iter().map(|&v| map[v]).collect();
    out.verify()?;
    Ok(out)
}

/// Map a known feasible candidate into the expanded slots. This is
/// independent of the selected states. Its only role is a positive
/// control, or an explicitly restricted search near that control.
pub struct Witness {
    pub tiers: Vec<usize>,
    pub end: Vec<usize>,
}
impl Witness {
    pub fn from(data: &Data, q: &Program) -> Result<Self, String> {
        let p = &data.time.program;
        let base = p.tags()?;
        let tags = q.tags()?;
        let mut map = (0..512).collect::<Vec<_>>();
        let mut j = 0;
        for (i, x) in p.ops.iter().enumerate() {
            let same = if let Some(y) = q.ops.get(j) {
                x.code == y.code
                    && match x.code {
                        sutro16::Code::Copy => base[x.a] == tags[y.a],
                        sutro16::Code::Mul => base[x.a] == tags[y.a] && base[x.b] == tags[y.b],
                        sutro16::Code::Add => (base[512 + i] >> 16) == (tags[512 + j] >> 16),
                    }
            } else {
                false
            };
            if same {
                map.push(i + 512);
                j += 1;
            } else if x.code != sutro16::Code::Copy {
                return Err(format!("cannot align arithmetic op {}", i + 1));
            }
        }
        if j != q.ops.len() {
            return Err("program has operations outside this model".into());
        }
        let mut result = Self {
            tiers: vec![0; p.tiers.len()],
            end: vec![0; p.tiers.len()],
        };
        for (v, (_, b, w)) in q.lives().into_iter().enumerate() {
            if w == 0 {
                return Err("dead witness value".into());
            }
            let id = map[v];
            result.tiers[id] = q.tiers[v];
            result.end[id] = if b > q.ops.len() {
                p.ops.len() + 1
            } else {
                map[b + 511] - 511
            };
        }
        Ok(result)
    }
}
