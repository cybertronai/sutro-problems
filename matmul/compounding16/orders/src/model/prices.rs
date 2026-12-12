//! Include distant placements whose alternative tier pays the same
//! adjusted price. Keep every selected exterior priced cut saturated.
//! The price charged there is a constant and can be added to the objective
//! without changing its ordering. The SAT counter mostly sees zero weights
//! even when hundreds of placements become available. Prices are hints,
//! not a lower bound for the variable-order search.
use super::*;
use serde_json::Value;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use sutro16::{home, work};

pub(super) struct Prices {
    fees: Vec<Vec<usize>>,
    // For each tier, a chronological sequence of charged cuts. Store
    // alternate placements that would change occupancy at this cut.
    cuts: Vec<Vec<usize>>,
    users: Vec<Vec<Vec<usize>>>,
    alternatives: Vec<Vec<usize>>,
}
fn locate(key: &str) -> Result<String, String> {
    let file = format!("{}.certificate.json", &key[..16]);
    for path in [
        work().join("certs").join(&file),
        home().join("packing/proofs").join(&file),
        home().join("seeds/best_62036.certificate.json"),
        home().join("results/leader.certificate.json"),
    ] {
        if let Ok(raw) = std::fs::read_to_string(path) {
            let cert: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            if cert["ir_sha256"] == key {
                return Ok(raw);
            }
        }
    }
    Err(format!("no matching fixed-trace prices for {key}"))
}
impl Prices {
    pub fn from(working: &Trace, key: &str, cfg: &Bounds) -> Result<Self, String> {
        let cert: Value = serde_json::from_str(&locate(key)?).map_err(|e| e.to_string())?;
        let n = working.room.n;
        let k = working.room.k;
        let mut fees = vec![vec![0; n + 1]; k + 1];
        let mut cuts = vec![vec![]; k + 1];
        for line in cert["capacity_prices"].as_array().ok_or("no rent list")? {
            let [z, t, num, den]: [usize; 4] =
                serde_json::from_value(line.clone()).map_err(|e| e.to_string())?;
            if z == 0 || t >= n || den == 0 || num > 1000000000 || den > 1000000000 {
                return Err("invalid rent entry".into());
            }
            if z > k {
                continue;
            }
            // Quantization changes the search bias only. Every positive
            // coefficient participates in a capacity equality.
            let fee = (num * cfg.unit + den / 2) / den;
            if fee > 0 && working.room.count(z, t) == 0 {
                fees[z][t + 1] += fee;
                cuts[z].push(t)
            }
        }
        let mut users = vec![vec![]; k + 1];
        for z in 1..=k {
            cuts[z].sort_unstable();
            cuts[z].dedup();
            users[z] = vec![vec![]; cuts[z].len()];
            for t in 0..n {
                fees[z][t + 1] += fees[z][t]
            }
        }
        let mut alternatives = vec![vec![]; working.live.len()];
        for (v, &(a, b, w)) in working.live.iter().enumerate() {
            let bill = |z: usize| w * z * cfg.unit + fees[z][b] - fees[z][a];
            let base = bill(working.p.tiers[v]);
            let options = (1..=k)
                .filter(|&z| bill(z) <= base + cfg.credit * cfg.unit)
                .collect::<Vec<_>>();
            if options.len() == 1 {
                continue;
            }
            for &z in &options {
                let left = cuts[z].partition_point(|&x| x < a);
                let right = cuts[z].partition_point(|&x| x < b);
                for list in &mut users[z][left..right] {
                    list.push(v)
                }
            }
            alternatives[v] = options;
        }
        Ok(Self {
            fees,
            cuts,
            users,
            alternatives,
        })
    }
    #[inline]
    pub fn charge(&self, z: usize, a: usize, b: usize) -> usize {
        if b <= a {
            0
        } else {
            self.fees[z][b] - self.fees[z][a]
        }
    }
    pub fn plan(
        &self,
        trace: &Trace,
        range: (usize, usize),
        cfg: &Bounds,
        local: &BTreeSet<usize>,
        other: &mut BTreeMap<usize, BTreeSet<usize>>,
    ) {
        let (l, r) = range;
        // A tight alternative can consume capacity previously used by an
        // earlier (or later) value. Expand the small charged constraints
        // first, then bridge bigger groups. Some tiers have hundreds of
        // eligible boundary values. Use a finite neighbourhood in each run.
        let mut todo = VecDeque::from_iter(local.iter().copied());
        let mut queued = BTreeSet::new();
        let mut pending = BinaryHeap::new();
        let initial = other.len();
        let mut seen = BTreeSet::new();
        while other.len() < cfg.rent + initial {
            while let Some(v) = todo.pop_front() {
                let (a, b, _) = trace.live[v];
                let base = trace.p.tiers[v];
                let span =
                    base.saturating_sub(cfg.radius).max(1)..=(base + cfg.radius).min(trace.room.k);
                let opts: Vec<usize> = if local.contains(&v) {
                    span.collect()
                } else {
                    self.alternatives[v].clone()
                };
                for z in opts {
                    let left = self.cuts[z].partition_point(|&x| x < a);
                    let right = self.cuts[z].partition_point(|&x| x < b);
                    for i in left..right {
                        let t = self.cuts[z][i];
                        if !queued.insert((z, i)) {
                            continue;
                        }
                        let size = self.users[z][i].len();
                        if size == 0 {
                            continue;
                        }
                        let dist = l.saturating_sub(t) + t.saturating_sub(r);
                        let weight = size.min(24) * 4 + (dist + 1).ilog2() as usize;
                        pending.push(Reverse((weight, dist, z, i)));
                    }
                }
            }
            let Some(Reverse((_, _, z, i))) = pending.pop() else {
                break;
            };
            let mut ids = self.users[z][i]
                .iter()
                .copied()
                .filter(|v| !local.contains(v) && !seen.contains(v))
                .collect::<Vec<_>>();
            ids.sort_unstable_by_key(|&v| {
                let (a, b, _) = trace.live[v];
                (
                    (l.abs_diff(b)).min(r.abs_diff(a)),
                    self.alternatives[v].len(),
                    v,
                )
            });
            for v in ids {
                seen.insert(v);
                other.entry(v).or_default().extend(&self.alternatives[v]);
                todo.push_back(v);
                if other.len() >= cfg.rent + initial {
                    break;
                }
            }
        }
    }
}
impl Trace {
    pub fn prices(&mut self, key: &str, cfg: &Bounds) -> Result<(), String> {
        if cfg.rent > 0 {
            self.rent = Some(Prices::from(self, key, cfg)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::sha256;
    #[test]
    fn priced_paths_preserve_external_charges() {
        let raw = include_str!("../../../seeds/best_62036.ir");
        let p = Program::parse(raw).unwrap();
        for unit in [1, 2, 4] {
            let mut trace = Trace::new(p.clone()).unwrap();
            let mut cfg = Bounds {
                width: 15,
                radius: 1,
                limit: 0,
                gap: 5,
                drop: true,
                routes: true,
                sums: true,
                rent: 80,
                unit,
                ..Default::default()
            };
            trace.prices(&sha256(raw), &cfg).unwrap();
            let mut stats = Stats::default();
            let solution = trace.expand(1786, &cfg, &mut stats).unwrap().unwrap();
            let q = solution.apply(&p).unwrap();
            assert!(q.verify().unwrap() < p.score());
            assert!(stats.extra > 0);
            cfg.cost = 0;
            cfg.width = 9;
            cfg.gap = 2;
            for l in [1, 875, 3267, 5525, 8672, p.ops.len() + 1 - cfg.width] {
                let answer = trace.expand(l, &cfg, &mut stats).unwrap().unwrap();
                assert!(answer.apply(&p).unwrap().verify().unwrap() <= p.score());
            }
        }
    }
}
