use crate::trace::{Life, Trace, STEP};
use serde_json::Value;
use sutro16::{Code, Program};

pub struct Prices {
    pub paid: Vec<Vec<f64>>,
}

fn checkpoints(p: &Program) -> Vec<usize> {
    let mut ticks = vec![0];
    for (i, op) in p.ops.iter().enumerate() {
        if op.code != Code::Copy {
            ticks.push(i + 1)
        }
    }
    ticks.push(p.ops.len() + 1);
    ticks
}

impl Prices {
    pub fn from_certificate(
        f: &Trace,
        reference: &Program,
        key: &str,
        file: &str,
        phase: usize,
    ) -> Result<Self, String> {
        let cert: Value = serde_json::from_str(file).map_err(|e| e.to_string())?;
        if cert["ir_sha256"] != key {
            return Err("certificate digest does not match the reference".into());
        }
        let mut paid = vec![vec![0.; f.exit + 1]; f.k + 1];
        let old = checkpoints(reference);
        let new = checkpoints(&f.p);
        if old.len() != new.len() {
            return Err("price transfer requires equal arithmetic counts".into());
        }
        for a in cert["capacity_prices"].as_array().ok_or("no prices")? {
            let [z, t, u, d]: [usize; 4] =
                serde_json::from_value(a.clone()).map_err(|e| e.to_string())?;
            if z == 0 || d == 0 || t >= *old.last().unwrap() {
                return Err("invalid rent".into());
            }
            if z > f.k {
                continue;
            }
            let i = old.partition_point(|&x| x <= t) - 1;
            let tick = (new[i] + t - old[i]).min(new[i + 1] - 1);
            // The original cut is split into STEP subintervals. Charging
            // either one subinterval or all equally preserves all old fees.
            for h in 0..STEP {
                if phase >= STEP || h == phase {
                    paid[z][tick * STEP + h + 1] +=
                        (u as f64) / (d as f64) / (if phase >= STEP { STEP as f64 } else { 1. });
                }
            }
        }
        for table in &mut paid {
            for i in 1..table.len() {
                table[i] += table[i - 1]
            }
        }
        Ok(Self { paid })
    }
    #[inline]
    pub fn fee(&self, q: Life, z: usize) -> f64 {
        (q.w * z) as f64 + self.paid[z][q.b] - self.paid[z][q.a]
    }
    #[inline]
    pub fn best(&self, q: Life) -> f64 {
        (1..self.paid.len())
            .map(|z| self.fee(q, z))
            .fold(f64::INFINITY, f64::min)
    }
}
