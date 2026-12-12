//! Project a fixed-trace rent vector onto another arithmetic order.
//! The projected payments are heuristic scores for choosing neighborhoods.

use crate::focus::Focus;
use sutro16::{Code, Program};

pub struct Prices {
    anchors: Vec<usize>,
    rents: Vec<(usize, usize, f64)>,
}

fn anchors(p: &Program) -> Vec<usize> {
    let mut loc = vec![0];
    loc.extend(
        p.ops
            .iter()
            .enumerate()
            .filter(|(_, o)| o.code != Code::Copy)
            .map(|(i, _)| i + 1),
    );
    loc.push(p.ops.len() + 1);
    loc
}

impl Prices {
    pub fn parse(p: &Program, contents: &str) -> Result<Self, String> {
        let mut rents = Vec::new();
        for row in contents.lines() {
            let mut fields = row.split_whitespace();
            let bad = || format!("malformed rent row {row:?}");
            let z = fields
                .next()
                .ok_or_else(bad)?
                .parse::<usize>()
                .map_err(|_| bad())?;
            let t = fields
                .next()
                .ok_or_else(bad)?
                .parse::<usize>()
                .map_err(|_| bad())?;
            let value = fields
                .next()
                .ok_or_else(bad)?
                .parse::<f64>()
                .map_err(|_| bad())?;
            if !value.is_finite()
                || value < 0.
                || z == 0
                || t > p.ops.len()
                || fields.next().is_some()
            {
                return Err(bad());
            }
            if value > 0. {
                rents.push((z, t, value))
            }
        }
        Ok(Self {
            anchors: anchors(p),
            rents,
        })
    }

    fn project(&self, q: &Program) -> Vec<Vec<f64>> {
        let now = anchors(q);
        assert_eq!(self.anchors.len(), now.len());
        let k = *q.tiers.iter().max().unwrap();
        let mut rent = vec![vec![0.; q.ops.len() + 2]; k + 1];
        for &(z, t, price) in &self.rents {
            if z > k {
                continue;
            }
            let i = self.anchors.partition_point(|&a| a <= t) - 1;
            let (left, right) = (self.anchors[i], self.anchors[i + 1]);
            let (a, b) = (now[i], now[i + 1]);
            let tick = a + (t - left) * (b - a) / (right - left);
            rent[z][tick + 1] += price;
        }
        for row in &mut rent {
            for i in 1..row.len() {
                row[i] += row[i - 1]
            }
        }
        rent
    }

    pub fn focus(&self, q: &Program, vacant: bool) -> Focus {
        let rent = self.project(q);
        let mut heat = vec![0usize; q.tiers.len()];
        let mut free = vec![vec![0i32; q.ops.len() + 2]; rent.len()];
        for (z, row) in free.iter_mut().enumerate().skip(1) {
            row[0] = (2 * z - 1) as i32
        }
        for (id, (a, b, w)) in q.lives().into_iter().enumerate() {
            if w == 0 {
                continue;
            }
            let z = q.tiers[id];
            if vacant {
                free[z][a] -= 1;
                free[z][b] += 1;
            } else {
                let fee = |k: usize| (w * k) as f64 + rent[k][b] - rent[k][a];
                let cheapest = (1..rent.len()).map(fee).fold(f64::INFINITY, f64::min);
                let delta = ((fee(z) - cheapest).clamp(0., 20.) * 100.).round() as usize;
                if a > 0 {
                    heat[511 + a] += delta
                }
                if b <= q.ops.len() {
                    heat[511 + b] += delta
                }
            }
        }
        if vacant {
            for (z, row) in free.iter().enumerate().skip(1) {
                let mut live = 0;
                for (i, &change) in row.iter().enumerate().take(q.ops.len() + 1) {
                    live += change;
                    if live > 0 && i > 0 {
                        let amount = (rent[z][i + 1] - rent[z][i]) * (live as f64);
                        heat[i + 511] += (amount * 100.).round() as usize;
                    }
                }
            }
        }
        let mut prefix = vec![0; heat.len() + 1];
        for (i, &val) in heat.iter().enumerate() {
            prefix[i + 1] = prefix[i] + val
        }
        Focus { prefix }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rent_transport() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let prices = Prices::parse(&p, include_str!("../../../seeds/best_62036.rents")).unwrap();
        let r = prices.project(&p);
        assert!(
            (r.iter().map(|row| row.last().unwrap()).sum::<f64>()
                - prices.rents.iter().map(|q| q.2).sum::<f64>())
            .abs()
                < 1e-5
        );
        for vacant in [false, true] {
            let focus = prices.focus(&p, vacant);
            assert_eq!(focus.prefix.len(), p.tiers.len() + 1);
        }
    }
}
