//! Valid fixed-interval capacity prices for the verified parent.
use super::{model::Index, Value, Z};
use flate2::read::GzDecoder;
use std::io::Read;
pub struct Rates {
    pub fees: Vec<[f64; Z]>,
    pub digest: String,
}
impl Rates {
    pub fn load(t: &Index<'_>, key: &str, file_name: &str) -> Result<Self, String> {
        let mut bytes = String::new();
        let file = std::fs::File::open(file_name).map_err(|e| e.to_string())?;
        let mut file: Box<dyn Read> = if file_name.ends_with(".gz") {
            Box::new(GzDecoder::new(file))
        } else {
            Box::new(file)
        };
        file.read_to_string(&mut bytes).map_err(|e| e.to_string())?;
        let mut row: Value = serde_json::from_str(&bytes).map_err(|e| e.to_string())?;
        if row["ir_sha256"] != key {
            return Err("wrong allocation certificate".into());
        }
        let mut fees = vec![[0.; Z]; t.free.len()];
        let prices: Vec<[usize; 4]> =
            serde_json::from_value(row["capacity_prices"].take()).map_err(|e| e.to_string())?;
        for [z, i, a, b] in prices {
            if z == 0 || z >= Z || i >= fees.len() - 1 || b == 0 || t.free[i][z] != 0 {
                return Err("invalid positive slot price".into());
            }
            fees[i + 1][z] += a as f64 / b as f64;
        }
        for i in 1..fees.len() {
            let prev = fees[i - 1];
            for (p, q) in fees[i].iter_mut().zip(prev) {
                *p += q;
            }
        }
        let r = Self {
            fees,
            digest: sutro16::sha256(&bytes),
        };
        for (i, &(s, e, w)) in t.lives.iter().enumerate() {
            let price = |z| r.total(s, e, z) + (w * z) as f64;
            let old = price(t.p.tiers[i]);
            if (1..Z).any(|z| price(z) < old - 1e-6) {
                return Err("price data fail complementary slackness".into());
            }
        }
        Ok(r)
    }
    pub fn total(&self, s: usize, e: usize, z: usize) -> f64 {
        self.fees[e][z] - self.fees[s][z]
    }
}
