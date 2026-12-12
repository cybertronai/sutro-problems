//! Prefix sums of occupancy prices from a verified storage certificate.
//! The price menu orders candidate tiers. Actual cost always comes from
//! the reconstructed program, without occupancy charges.
use serde_json::Value;
use std::path::Path;
use sutro16::Program;

pub const SCALE: i32 = 120;
pub type Life = (usize, usize, usize);
pub struct Prices {
    pub table: Vec<Vec<i32>>,
}
impl Prices {
    pub fn from_file(path: &Path, key: &str, p: &Program) -> Result<Self, String> {
        let file = std::fs::read(path).map_err(|e| format!("{} ({e})", path.display()))?;
        let data: Value = serde_json::from_slice(&file).map_err(|e| e.to_string())?;
        if data["ir_sha256"] != key {
            return Err("wrong price reference".into());
        }
        let k = data["modeled_tiers"].as_u64().ok_or("missing tier count")? as usize;
        if !(1..31).contains(&k) || p.tiers.iter().any(|&z| z > k) {
            return Err("invalid tier range".into());
        }
        let mut table = vec![vec![0; p.ops.len() + 2]; k + 1];
        for row in data["capacity_prices"]
            .as_array()
            .ok_or("missing price table")?
        {
            let [z, t, a, b]: [usize; 4] =
                serde_json::from_value(row.clone()).map_err(|e| e.to_string())?;
            if z == 0 || z > k || t > p.ops.len() || b == 0 {
                return Err("invalid storage price".into());
            }
            table[z][t + 1] += ((a as f64 / b as f64) * (SCALE as f64)).round() as i32;
        }
        for row in &mut table {
            for t in 1..row.len() {
                row[t] += row[t - 1]
            }
        }
        Ok(Self { table })
    }
    #[inline]
    pub fn fee(&self, (a, b, reads): Life, z: usize) -> i32 {
        (reads * z) as i32 * SCALE + self.table[z][b] - self.table[z][a]
    }
    #[inline]
    pub fn cheapest(&self, life: Life) -> i32 {
        (1..self.table.len())
            .map(|z| self.fee(life, z))
            .min()
            .unwrap()
    }
}
