//! Dual charges for one exact schedule. Restricting the menu is a search
//! heuristic. Charges are never used as a certificate on a changed DAG.
use crate::{Bounds, Life, N, Z};
use serde_json::Value;
use sutro16::Program;

#[derive(Clone)]
pub struct Prices {
    pub prefix: Vec<[f64; Z]>,
}
impl Prices {
    pub fn parse(p: &Program, key: &str, body: &str) -> Result<Self, String> {
        let row: Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
        // Archive::fetch verifies the exact input text. Re-emitting a
        // loaded seed may change physical names within the same tier.
        if row["ir_sha256"] != key {
            return Err("wrong allocation certificate".into());
        }
        let mut slots = vec![[0.; Z]; p.ops.len() + 2];
        for v in row["capacity_prices"].as_array().ok_or("missing prices")? {
            let [z, k, a, b]: [usize; 4] =
                serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
            if !(1..Z).contains(&z) || b == 0 || k > p.ops.len() {
                return Err("invalid rent".into());
            }
            slots[k + 1][z] += a as f64 / b as f64;
        }
        for i in 1..slots.len() {
            let prev = slots[i - 1];
            for (dst, d) in slots[i].iter_mut().zip(prev) {
                *dst += d;
            }
        }
        Ok(Self { prefix: slots })
    }
    pub fn total(&self, (a, b): Bounds, z: usize) -> f64 {
        self.prefix[b][z] - self.prefix[a][z]
    }
    pub fn fee(&self, (a, b, w): Life, z: usize) -> f64 {
        self.total((a, b), z) + (w * z) as f64
    }
    pub fn cheapest(&self, life: Life) -> f64 {
        (1..Z)
            .map(|z| self.fee(life, z))
            .fold(f64::INFINITY, f64::min)
    }
    /// The inserted copy splits one original cut in two. Charge a
    /// configurable fraction to the prefix and the rest to the suffix.
    pub fn split(&self, cut: usize, phase: f64) -> Self {
        let mut prefix = self.prefix.clone();
        let mut row = prefix[cut];
        for (z, v) in row.iter_mut().enumerate() {
            *v += phase * self.total((cut, cut + 1), z);
        }
        prefix.insert(cut + 1, row);
        Self { prefix }
    }
    /// Contract the two cuts on either side of an eliminated copy.
    pub fn merge(&self, cut: usize) -> Self {
        let mut prefix = self.prefix.clone();
        prefix.remove(cut + 1);
        Self { prefix }
    }
    /// Rank relay births by their best old-dual savings. This is only
    /// a way to select windows for the integer solver.
    pub fn stages(&self, p: &Program, delay: usize, phase: f64) -> Vec<String> {
        let lives = p.lives();
        let mut choices = vec![];
        for (i, op) in p.ops.iter().enumerate() {
            let (a, b, w) = lives[N + i];
            if op.code == sutro16::Code::Copy || w != 1 || a + 1 >= b {
                continue;
            }
            let old = self.cheapest((a, b, w));
            let mut best = (f64::NEG_INFINITY, 0);
            for k in a + 1..b.min(a + delay + 1) {
                let mut first = f64::INFINITY;
                let mut second = f64::INFINITY;
                for z in 1..Z {
                    let fee = self.total((k, k + 1), z);
                    first = first.min(z as f64 + self.total((a, k), z) + phase * fee);
                    second = second.min(z as f64 + self.total((k + 1, b), z) + (1. - phase) * fee);
                }
                let delta = old - first - second;
                if delta > best.0 {
                    best = (delta, k);
                }
            }
            choices.push((best.0, i, best.1));
        }
        choices.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then((a.2 - a.1).cmp(&(b.2 - b.1)))
                .then(a.1.cmp(&b.1))
        });
        choices
            .into_iter()
            .map(|(_, i, k)| format!("stage,{i},{k}"))
            .collect()
    }

    pub fn lower(&self, p: &Program) -> f64 {
        p.lives().iter().map(|&l| self.cheapest(l)).sum::<f64>()
            - (1..Z)
                .map(|z| (2 * z - 1) as f64 * self.total((0, p.ops.len() + 1), z))
                .sum::<f64>()
    }
    pub fn check(&self, p: &Program) -> Result<(), String> {
        let lower = self.lower(p);
        if (lower - p.score() as f64).abs() > 1e-5 || p.tiers.len() != N + p.ops.len() {
            return Err(format!("base schedule and dual disagree at {lower}"));
        }
        Ok(())
    }
}
