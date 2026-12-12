//! Rank feasible label changes at one fixed set of capacity prices.
//!
//! The input oracle may fan out through arbitrary intermediate copies.
//! For every output, minimum-cost matching connects the 31 definitions
//! to 30 addition operands and one final read. Each edge can transfer
//! between tiers. These independent choices relax shared capacity.
//! Their difference is a search signal. An executable improvement
//! still needs a new joint allocation and an independent score.
use super::N;
use serde_json::{json, Value};
use std::collections::HashMap;
use sutro16::{Code, Program};
use sutro_pack::{
    clock::exact::{strip, transfer_scope, Prices},
    expanded::{transfer_sites, Timeline},
    matching, pairpath, relay, unlimited,
};

pub struct Screen {
    unit: i64,
    deduction: i64,
    horizon: usize,
    parent: [i64; 3],
    input: HashMap<Vec<usize>, i64>,
    edge: HashMap<(usize, usize), i64>,
    output: HashMap<Vec<(usize, usize)>, i64>,
    pair: pairpath::Rents,
    any: unlimited::Rents,
    solo: relay::Rents,
}

impl Screen {
    pub fn new(parent: &Program, key: &str, data: &Value) -> Result<Self, String> {
        let (p, _) = strip(parent)?;
        let n = p.ops.len();
        transfer_scope(data, n, n != parent.ops.len())?;
        let spec = &data["relay_paths"];
        if data["ir_sha256"] != key
            || spec["scope"] != "sums"
            || spec.get("sites").is_some()
            || spec.get("motion").is_some()
            || spec["owners"] != json!([])
        {
            return Err("Supply prices for this parent on its original arithmetic clock".into());
        }
        let timeline = Timeline::new(&p, &transfer_sites(n, &[])?)?;
        let q = Prices::from_relay(data, &timeline)?;
        if q.k > 30 {
            return Err("Expected at most 30 priced tiers".into());
        }
        let mut screen = Self {
            unit: q.unit,
            deduction: q.deduction,
            horizon: 2 * n + 1,
            parent: [0; 3],
            input: HashMap::new(),
            edge: HashMap::new(),
            output: HashMap::new(),
            pair: pairpath::Rents::new(&q.prefix, q.unit),
            any: unlimited::Rents::new(&q.prefix, q.unit),
            solo: relay::Rents::new(&q.prefix, q.unit),
        };
        screen.parent = screen.bill(parent)?;
        Ok(screen)
    }

    fn raw(&mut self, reads: &[usize]) -> Result<i64, String> {
        if let Some(&v) = self.input.get(reads) {
            return Ok(v);
        }
        let upper = self.pair.fee(reads);
        let result = self.any.solve(reads, upper, 1_000_000);
        if result.clipped {
            return Err("Incomplete raw input pricing".into());
        }
        let cost = result.cost;
        self.input.insert(reads.to_vec(), cost);
        Ok(cost)
    }

    fn dot(&mut self, events: &[(usize, usize)]) -> Result<i64, String> {
        if let Some(&v) = self.output.get(events) {
            return Ok(v);
        }
        let mut ends = events
            .iter()
            .flat_map(|&(s, m)| std::iter::repeat_n(s, m))
            .collect::<Vec<_>>();
        ends.push(self.horizon);
        let mut costs = vec![];
        for &(s, _) in events {
            let mut row = vec![];
            for &e in &ends {
                row.push(if s >= e {
                    matching::INF
                } else {
                    *self
                        .edge
                        .entry((s, e))
                        .or_insert_with(|| self.solo.private(s, &[e]).fee)
                        as i128
                });
            }
            costs.push(row);
        }
        let value = matching::optimal(&costs)?.cost as i64;
        self.output.insert(events.to_vec(), value);
        Ok(value)
    }

    fn bill(&mut self, p: &Program) -> Result<[i64; 3], String> {
        let mut raw = vec![vec![]; N];
        let mut dot = vec![vec![]; 256];
        let tags = p.tags()?;
        let mut t = 0;
        for (i, op) in p.ops.iter().enumerate() {
            let tag = tags[N + i];
            // Existing partial transfers are removed before pricing.
            // Retain every raw transfer slot and charge gaps at odd ticks.
            if op.code == Code::Copy && tag >> 31 == 0 {
                continue;
            }
            t += 2;
            if op.code == Code::Mul {
                raw[tags[op.a] as usize & 511].push(t);
                raw[tags[op.b] as usize & 511].push(t);
            }
            if op.code != Code::Copy {
                dot[(tag >> 16) as usize].push((t, if op.code == Code::Add { 2 } else { 0 }))
            }
        }
        if self.horizon != t + 1 {
            return Err("Child changed the priced clock".into());
        }
        Ok([
            raw[..256]
                .iter()
                .map(|r| self.raw(r))
                .sum::<Result<_, _>>()?,
            raw[256..]
                .iter()
                .map(|r| self.raw(r))
                .sum::<Result<_, _>>()?,
            dot.iter().map(|d| self.dot(d)).sum::<Result<_, _>>()?,
        ])
    }

    /// Integer numerator changes for A, B and C respectively. Positive
    /// entries indicate a cheaper relaxed assignment at the old prices.
    pub fn compare(&mut self, q: &Program) -> Result<Value, String> {
        let new = self.bill(q)?;
        let changes = std::array::from_fn::<_, 3, _>(|i| self.parent[i] - new[i]);
        Ok(json!({
            "unit":self.unit,
            "basis":self.parent.iter().sum::<i64>()-self.deduction,
            "discount":changes.iter().sum::<i64>(),
            "parts":changes,
        }))
    }
}
