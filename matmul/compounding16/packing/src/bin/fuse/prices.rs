//! Project the primary program's fixed-schedule capacity prices onto the
//! union of donor slots. Prices guide generation only. Neither omission of
//! expensive options nor a floating-point solution implies a lower bound.
use super::{align::Axis, Plan, Settings, N};
use serde_json::Value;
use std::collections::BTreeMap;
use sutro_pack::clock::exact::{scale, Row};

#[derive(Clone)]
pub struct Source {
    pub key: String,
    k: usize,
    unit: i64,
    fees: Vec<Row>,
}
impl Source {
    pub fn load(path: &str) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| e.to_string())?;
        let raw: Value = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        if raw.get("relay_paths").is_some() || raw.get("expanded_prices").is_some() {
            return Err("select a fixed-schedule price certificate".into());
        }
        let key = raw["ir_sha256"].as_str().ok_or("missing hash")?.to_owned();
        let k = raw["modeled_tiers"].as_u64().ok_or("missing tiers")? as usize;
        if !(1..64).contains(&k) {
            return Err("price tier count is out of range".into());
        }
        let fees: Vec<Row> =
            serde_json::from_value(raw["capacity_prices"].clone()).map_err(|e| e.to_string())?;
        let unit = scale(&fees, &[])?;
        Ok(Self { key, k, fees, unit })
    }
}
pub struct Prices {
    m: usize,
    unit: i64,
    before: Vec<Vec<i64>>,
    selected: Vec<usize>,
}
impl Prices {
    pub fn new(source: &Source, axis: &Axis, hot: &[bool], cfg: &Settings) -> Result<Self, String> {
        let m = axis.symbols.len();
        let clock = &axis.positions[0][N..];
        let mut before = vec![vec![0; m + 1]; source.k + 2];
        // Gap g is immediately after primary operation g. Between g and
        // g+1, the same primary values stay alive even at unmatched slots.
        for &(z, g, n, d) in &source.fees {
            if z == 0 || z > source.k || g > clock.len() || n < 0 {
                return Err("invalid rent entry".into());
            }
            let start = if g > 0 { clock[g - 1] } else { N - 1 };
            let stop = clock.get(g).copied().unwrap_or(m) - 1;
            let unit_cost = n * (source.unit / d);
            let (a, b) = match cfg.phase {
                0 => (start, start),
                1 => (stop, stop),
                2 => (start, stop),
                3 => {
                    let mid = (start + stop) / 2;
                    (mid, mid)
                }
                _ => return Err("invalid price position".into()),
            };
            before[z][a + 1] += unit_cost;
            before[z][b + 1] += unit_cost;
        }
        for row in &mut before {
            for t in 0..m {
                row[t + 1] += row[t]
            }
        }
        let mut selected = vec![0; m + 1];
        for i in 0..m {
            selected[i + 1] = selected[i] + usize::from(hot[i])
        }
        Ok(Self {
            m,
            unit: source.unit * 2,
            before,
            selected,
        })
    }
    fn fee(&self, src: usize, end: usize, weight: usize, tier: usize) -> i64 {
        let rent = &self.before[tier];
        (tier * weight) as i64 * self.unit + rent[end.min(self.m)] - rent[src]
    }
    pub fn touches(&self, src: usize, p: &Plan) -> bool {
        let end = p.uses.last().unwrap().0.min(self.m);
        self.selected[end] != self.selected[src]
    }
    /// Add each tier whose adjusted bill lies within the specified
    /// integer slack of the cheapest tier for this exact set of uses.
    pub fn expand(&self, src: usize, p: &Plan, slack: usize, out: &mut BTreeMap<Plan, u64>) {
        let end = p.uses.last().unwrap().0;
        let weight = p.uses.len();
        let range = 1..self.before.len();
        let charge = |z| self.fee(src, end, weight, z);
        let limit = range.clone().map(charge).min().unwrap() + slack as i64 * self.unit;
        for tier in range {
            if charge(tier) <= limit {
                out.entry(Plan {
                    tier,
                    uses: p.uses.clone(),
                })
                .or_default();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Symbol;
    #[test]
    fn primary_lives_price_identically_at_all_embeddings() {
        let axis = Axis {
            symbols: vec![Symbol::Copy(0); N + 12],
            positions: vec![(0..N).chain([N + 2, N + 4, N + 5, N + 9]).collect()],
        };
        let fees = vec![
            (1, 0, 1, 2),
            (1, 1, 5, 3),
            (1, 2, 1, 6),
            (1, 3, 7, 3),
            (1, 4, 3, 1),
            (2, 2, 1, 1),
        ];
        let source = Source {
            key: String::new(),
            k: 2,
            unit: 6,
            fees: fees.clone(),
        };
        let mut hot = vec![false; axis.symbols.len() + 256];
        hot[N + 5] = true;
        for phase in 0..4 {
            let prices = Prices::new(
                &source,
                &axis,
                &hot,
                &Settings {
                    phase,
                    ..Default::default()
                },
            )
            .unwrap();
            let times = [51, N + 2, N + 4, N + 5, N + 9, N + 12 + 9];
            for i in 0..5 {
                for j in i + 1..6 {
                    let p = Plan {
                        tier: 1,
                        uses: vec![(times[j], 0)],
                    };
                    assert_eq!(prices.touches(times[i], &p), i <= 3 && j > 3);
                    let mut out = BTreeMap::new();
                    prices.expand(times[i], &p, 0, &mut out);
                    let mut values = vec![];
                    for z in 1..=3 {
                        let charge = (z as i64 * 12)
                            + fees
                                .iter()
                                .filter(|&&(t, g, _, _)| t == z && i <= g && g < j)
                                .map(|&(_, _, n, d)| n * (12 / d))
                                .sum::<i64>();
                        assert_eq!(prices.fee(times[i], times[j], 1, z), charge);
                        values.push(charge);
                    }
                    let best = values.iter().min().unwrap();
                    for (t, c) in values.iter().enumerate() {
                        assert_eq!(out.keys().any(|q| q.tier == t + 1), c == best);
                    }
                }
            }
        }
    }
}
