//! Candidate tier menus. Prices are used solely to select moves.
//! A projected price file is never accepted as a proof for another IR.
use super::*;
use graph::STEP;

#[derive(Clone)]
pub(super) struct Prices {
    pub k: usize,
    fee: Vec<Vec<f64>>,
}
impl Prices {
    pub fn from(p: &Program, key: &str) -> Result<Self, String> {
        let filename = format!("{}.certificate.json", &key[..16]);
        for candidate in [
            work().join("certs").join(&filename),
            home().join("packing/proofs").join(&filename),
            home().join("seeds/best_62036.certificate.json"),
            home().join("results/leader.certificate.json"),
        ] {
            let Ok(buf) = std::fs::read(&candidate) else {
                continue;
            };
            let data: Value = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
            if data["ir_sha256"] != key {
                continue;
            }
            let k = data["modeled_tiers"].as_u64().ok_or("missing tiers")? as usize;
            if !(1..=31).contains(&k) {
                return Err("price tier count outside 1..=31".into());
            }
            let n = p.ops.len() + 1;
            let mut fee = vec![vec![0.; n + 1]; k + 1];
            for item in data["capacity_prices"].as_array().ok_or("missing prices")? {
                let [z, t, num, den]: [usize; 4] =
                    serde_json::from_value(item.clone()).map_err(|e| e.to_string())?;
                if t >= n || z > k || z == 0 || num == 0 || den == 0 {
                    return Err("invalid rent entry".into());
                }
                fee[z][t + 1] += num as f64 / den as f64;
            }
            for row in &mut fee {
                for t in 0..n {
                    row[t + 1] += row[t]
                }
            }
            return Ok(Self { k, fee });
        }
        Err(format!("no matching fixed-operation prices for {key}"))
    }
    pub fn project(&self, base: &Program, p: &Program) -> Result<Self, String> {
        let k = self.k.max(*p.tiers.iter().max().ok_or("empty program")?);
        if k > 31 {
            return Err("too many levels".into());
        }
        let anchors = |program: &Program| {
            let mut v = vec![0];
            for (j, op) in program.ops.iter().enumerate() {
                if op.code == Code::Mul {
                    v.push(j + 1)
                }
            }
            v.push(program.ops.len() + 1);
            v
        };
        let a = anchors(base);
        let b = anchors(p);
        if a.len() != b.len() {
            return Err("different number of products for projection".into());
        }
        if a == b && k == self.k {
            return Ok(self.clone());
        }
        let mut map = vec![0; p.ops.len() + 2];
        for i in 1..a.len() {
            let (m, n) = (a[i] - a[i - 1], b[i] - b[i - 1]);
            for offset in 1..=n {
                map[b[i - 1] + offset] = a[i - 1] + (offset * m + n / 2) / n;
            }
        }
        let mut fee = vec![vec![0.; map.len()]; k + 1];
        for (z, row) in fee.iter_mut().enumerate().take(self.k + 1) {
            for (t, &b) in map.iter().enumerate() {
                row[t] = self.fee[z][b]
            }
        }
        Ok(Self { k, fee })
    }
    fn rent(&self, z: usize, a: usize, b: usize) -> f64 {
        self.fee[z][b.div_ceil(STEP)] - self.fee[z][a.div_ceil(STEP)]
    }
    /// Offer the lower envelope of holding cost + reads * tier for a
    /// continuum of possible read counts restricted to positive integers.
    pub fn menu(
        &self,
        a: usize,
        b: usize,
        low: usize,
        high: usize,
        slack: usize,
        original: usize,
        radius: usize,
    ) -> Vec<usize> {
        let mut offered = [false; 32];
        let mut cost = [0.; 32];
        for z in 1..=self.k {
            cost[z] = self.rent(z, a, b)
        }
        for w in low..=high {
            let value = |z: usize| cost[z] + (z * w) as f64;
            let best = (1..=self.k).map(value).fold(f64::INFINITY, f64::min);
            for z in 1..=self.k {
                if (original == 0 || original.abs_diff(z) <= radius)
                    && value(z) <= best + slack as f64 + 1e-7
                {
                    offered[z] = true
                }
            }
        }
        (1..=self.k).filter(|&z| offered[z]).collect()
    }
    pub fn paid(&self, z: usize) -> impl Iterator<Item = usize> + '_ {
        self.fee[z]
            .windows(2)
            .enumerate()
            .filter_map(|(t, p)| (p[1] > p[0] + 1e-9).then_some(t * STEP))
    }
}
