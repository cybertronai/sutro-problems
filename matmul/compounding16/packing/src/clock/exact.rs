//! Shared integer units and unary transfer contraction for price checks.
use sutro16::{Code, Program};
pub type Row = (usize, usize, i64, i64);

pub fn scale(rows: &[Row], links: &[Row]) -> Result<i64, String> {
    let mut unit = 1i64;
    for &(_, _, n, d) in rows.iter().chain(links) {
        if !(1..=1_000_000_000).contains(&d) || n.unsigned_abs() > 1_000_000_000 {
            return Err("unreasonable price coefficient".into());
        }
        let (mut a, mut b) = (unit, d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        unit = (unit / a)
            .checked_mul(d)
            .filter(|&x| x <= 10_000_000_000)
            .ok_or("common price denominator too large")?;
    }
    // This guard bounds the cost of summing 256 complete output fees,
    // the tree menus, and the capacity deduction in signed 64 bits.
    let all = rows
        .iter()
        .chain(links)
        .map(|&(_, _, n, d)| n.abs() as i128 * (unit / d) as i128)
        .sum::<i128>();
    if all > i64::MAX as i128 / 100_000 {
        return Err("price mass too large".into());
    }
    Ok(unit)
}

/// Strip unary transfers without losing their read cost. The returned
/// graph serves only to price alternatives. It is not a storage allocation.
pub fn strip(input: &Program) -> Result<(Program, [i64; 256]), String> {
    let tags = input.tags()?;
    let mut additional = [0; 256];
    let mut map = (0..512).collect::<Vec<_>>();
    let mut p = Program {
        tiers: input.tiers[..512].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    for (i, &op) in input.ops.iter().enumerate() {
        let v = 512 + i;
        if op.code == Code::Copy && tags[v] >> 31 == 0 {
            additional[(tags[v] >> 16) as usize] += input.tiers[v] as i64;
            map.push(map[op.a]);
            continue;
        }
        map.push(p.tiers.len());
        p.ops.push(sutro16::Op {
            code: op.code,
            a: map[op.a],
            b: map[op.b],
        });
        p.tiers.push(input.tiers[v]);
    }
    p.outputs = input.outputs.iter().map(|&v| map[v]).collect();
    p.verify()?;
    Ok((p, additional))
}

/// Nonnegative dual prices sampled on a virtual schedule. Every fee uses
/// the same unit, including projections back onto original instruction gaps.
pub struct Prices {
    pub k: usize,
    pub unit: i64,
    pub prefix: Vec<Vec<i64>>,
    pub deduction: i64,
}
impl Prices {
    pub fn from_relay(
        data: &serde_json::Value,
        timeline: &crate::expanded::Timeline,
    ) -> Result<Self, String> {
        Self::with_traffic(data, timeline, &[])
    }
    /// Include the signed prices of optional product ports in the same
    /// integer unit as all capacity rents, before extracting prefixes.
    pub fn with_traffic(
        data: &serde_json::Value,
        timeline: &crate::expanded::Timeline,
        links: &[Row],
    ) -> Result<Self, String> {
        let k = data["modeled_tiers"].as_u64().ok_or("missing tier count")? as usize;
        if !(1..=62).contains(&k) {
            return Err("unsupported tier count".into());
        }
        let mut rows: Vec<Row> =
            serde_json::from_value(data["relay_paths"]["expanded_prices"].clone())
                .map_err(|e| e.to_string())?;
        rows.sort_unstable();
        let unit = scale(&rows, links)?;
        let n = timeline.program.ops.len() + 1;
        let mut prefix = vec![vec![0i64; n + 1]; k + 2];
        let mut deduction = 0;
        for &(z, t, x, d) in &rows {
            if z == 0 || z > k || t >= n || x <= 0 || prefix[z][t + 1] != 0 {
                return Err("invalid rent".into());
            }
            let cost = x * (unit / d);
            prefix[z][t + 1] = cost;
            deduction += cost * (2 * z - 1) as i64
        }
        let mut original: Vec<Row> =
            serde_json::from_value(data["capacity_prices"].clone()).map_err(|e| e.to_string())?;
        original.sort_unstable();
        let mapped = crate::expanded::project_prices(&rows, &timeline.project)?;
        if mapped.len() != original.len()
            || !original
                .iter()
                .zip(&mapped)
                .all(|(&(z, t, x, d), &(k, i, y, b))| {
                    (z, t) == (k, i)
                        && d > 0
                        && x > 0
                        && x as i128 * b as i128 == d as i128 * y as i128
                })
        {
            return Err("price projection differs".into());
        }
        for row in &mut prefix {
            for t in 1..=n {
                row[t] += row[t - 1]
            }
        }
        Ok(Self {
            k,
            unit,
            prefix,
            deduction,
        })
    }
    pub fn fixed(&self, a: usize, b: usize, w: usize) -> (i64, usize) {
        self.prefix
            .iter()
            .enumerate()
            .skip(1)
            .map(|(z, r)| ((z * w) as i64 * self.unit + r[b] - r[a], z))
            .min()
            .unwrap()
    }
}
/// Validate the scope common to all transfer certificates. The callers
/// additionally check their supported types of motion, inputs and outputs.
pub fn transfer_scope(
    data: &serde_json::Value,
    n: usize,
    has_transfers: bool,
) -> Result<(), String> {
    let spec = &data["relay_paths"];
    let allowed = [
        "owners",
        "scope",
        "expanded_prices",
        "input_paths",
        "fork_inputs",
        "unlimited",
        "stripped_ops",
        "motion",
        "sites",
    ];
    if (spec.get("sites").is_some()
        && (spec["scope"] != "sums" || spec["owners"] != serde_json::json!([])))
        || (spec.get("unlimited").is_some()
            && (spec["unlimited"] != true || spec.get("fork_inputs").is_none()))
        || data["allows_sums"] != true
        || ["input_routing", "addition_timing", "regrouping"]
            .iter()
            .any(|k| data.get(*k).is_some())
        || spec
            .as_object()
            .ok_or("no transfer scope")?
            .keys()
            .any(|k| !allowed.contains(&k.as_str()))
        || ((has_transfers || spec.get("stripped_ops").is_some()) && spec["stripped_ops"] != n)
    {
        return Err("unsupported or inconsistent transfer scope".into());
    }
    Ok(())
}
