//! Joint selection of contraction indices across both sets of input trees.
//!
//! For two indices u, v each output chooses whether to swap its u and v
//! product slots. The 256 decisions are independent until supplier costs
//! couple them. A row is one pair of A trees and a column one pair of B
//! trees. Tables must agree about the same bit at each intersection.
//! Reuse the binary projection solver for those 32 factors. All sums
//! stay in their original positions and all input reads are reconstructed.
use super::{duplex, factors, Limits, Price, Solution, Stats};
use serde_json::{json, Value};
use sutro16::Program;

pub struct Inner {
    blocks: Vec<duplex::Block>,
    prices: Vec<Price>,
    budget: i32,
    pub pair: [usize; 2],
}

fn quote(block: &duplex::Block, slack: i32) -> Result<Price, String> {
    let (masks, suffix, forward) = block.prices(slack);
    if !masks.iter().any(|&(m, d)| m == 0 && d <= 0) {
        return Err("Missing unchanged contraction indices".into());
    }
    Ok(Price {
        masks,
        suffix,
        forward,
        fallback: false,
    })
}
impl Inner {
    pub fn new(
        f: &duplex::Trace,
        pair: [usize; 2],
        cfg: duplex::Settings,
        budget: i32,
    ) -> Result<Self, String> {
        if pair[0] >= pair[1] || pair[1] >= 16 || !(0..=60).contains(&budget) {
            return Err("Invalid pair or budget".into());
        }
        let mut blocks = Vec::with_capacity(32);
        for i in 0..32 {
            let ids = pair.map(|k| {
                if i < 16 {
                    16 * i + k
                } else {
                    256 + 16 * k + i - 16
                }
            });
            blocks.push(duplex::Block::inputs(f, ids, cfg, true, &[]));
        }
        let mut prices = blocks
            .iter()
            .map(|b| quote(b, 0))
            .collect::<Result<Vec<_>, _>>()?;
        let low = prices.iter().map(Price::minimum).sum::<i32>();
        // Negative moves are always in the initial tables. A positive
        // move needs enough headroom from the other 31 lines.
        for (price, block) in prices.iter_mut().zip(&blocks) {
            let allowance = budget - low + price.minimum();
            if allowance > 0 {
                *price = quote(block, allowance)?;
            }
        }
        Ok(Self {
            blocks,
            prices,
            pair,
            budget,
        })
    }
    pub fn report(&self) -> Value {
        let control = self
            .prices
            .iter()
            .map(|p| p.masks.iter().find(|item| item.0 == 0).unwrap().1)
            .sum::<i32>();
        json!({"pair":self.pair,"budget":self.budget,"control":control,
            "lower":self.prices.iter().map(Price::minimum).sum::<i32>(),
            "masks":self.prices.iter().map(|p|p.masks.len()).collect::<Vec<_>>(),
            "suffix":self.prices.iter().map(|p|p.suffix).sum::<usize>(),
            "forward":self.prices.iter().map(|p|p.forward).sum::<usize>()})
    }
    pub fn solve(&self, limits: Limits) -> (Vec<Solution>, Stats) {
        factors::solve(&self.prices, limits, self.budget)
    }
    pub fn apply(&self, base: &Program, mask: [u16; 32]) -> Result<(Program, i32), String> {
        for i in 0..16 {
            for j in 0..16 {
                if (mask[i] >> j) & 1 != (mask[j + 16] >> i) & 1 {
                    return Err("Row and column disagree on k".into());
                }
            }
        }
        let mut edits = duplex::Edits::new(base);
        let mut cost = 0;
        for (b, m) in self.blocks.iter().zip(mask) {
            cost += b.assign(m, &mut edits)?;
        }
        let p = edits.build()?;
        if p.verify()? as i32 != base.score() as i32 + cost {
            return Err("Input charges do not match assembled product stream".into());
        }
        Ok((p, cost))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_orientations_agree_and_an_isolated_mismatch_fails() {
        let src = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let trace = duplex::Trace::new(src).unwrap();
        let table = Inner::new(
            &trace,
            [2, 6],
            duplex::Settings {
                slots: 0,
                extra: 0,
                control: false,
            },
            0,
        )
        .unwrap();
        let mut values = vec![];
        for mask in [[0; 32], [u16::MAX; 32]] {
            let (q, c) = table.apply(&trace.p, mask).unwrap();
            q.addresses().unwrap();
            values.push(c);
        }
        assert_eq!(values[0], values[1]);
        let mut bad = [0; 32];
        bad[8] = 1;
        assert!(table.apply(&trace.p, bad).is_err());
    }
}
