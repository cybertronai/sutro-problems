//! Coordinate an independent decision at every (k, opposite line)
//! by matching 16 price tables for operand pairs against 16 tables for
//! pairs of complete reductions.
mod trees;
use crate::{duplex, phase::Axis};
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::Program;
pub use trees::crossed;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub slots: usize,
    pub raw_free: usize,
    pub sum_free: usize,
    pub relays: bool,
    pub folds: usize,
    pub slack: i32,
    pub states: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            slots: 0,
            raw_free: 0,
            sum_free: 0,
            relays: false,
            folds: 0,
            slack: 0,
            states: 200_000,
        }
    }
}
struct Price {
    masks: Vec<(u16, i32)>,
    suffix: usize,
    forward: usize,
    fallback: bool,
}
impl Price {
    fn fallback(suffix: usize, forward: usize) -> Self {
        Self {
            masks: vec![(0, 0)],
            suffix,
            forward,
            fallback: true,
        }
    }
    fn minimum(&self) -> i32 {
        self.masks.iter().map(|q| q.1).min().unwrap()
    }
}
#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub struct Problem {
    pub trace: duplex::Trace,
    groups: trees::Groups,
}
impl Problem {
    pub fn new(p: Program) -> Result<Self, String> {
        let groups = trees::Groups::new(&p)?;
        let trace = duplex::Trace::new(p)?;
        Ok(Self { trace, groups })
    }
}
pub struct Board {
    left: Vec<duplex::Block>,
    right: Vec<trees::Pair>,
    costs: Vec<Price>,
    pub id: usize,
    pub setup: [f64; 2],
}
pub fn decode(id: usize) -> Result<(Axis, [usize; 2]), String> {
    let pair = [id / 16 % 16, id % 16];
    if id >= 512 || pair[0] >= pair[1] {
        return Err(format!("invalid line pair {id}"));
    }
    Ok((if id < 256 { Axis::Row } else { Axis::Column }, pair))
}
pub fn pairs(wide: bool) -> Vec<usize> {
    (0..512)
        .filter(|&id| {
            decode(id).is_ok_and(|(axis, [a, b])| {
                wide || match axis {
                    Axis::Row => (a / 5).min(2) == (b / 5).min(2),
                    Axis::Column => a / 8 == b / 8,
                }
            })
        })
        .collect()
}
impl Board {
    pub fn new(problem: &Problem, id: usize, c: Settings) -> Result<Self, String> {
        let t = Instant::now();
        let (axis, pair) = decode(id)?;
        let cfg = duplex::Settings {
            slots: c.slots,
            extra: c.raw_free,
            control: false,
        };
        let left = (0..16)
            .map(|k| duplex::Block::for_grid(&problem.trace, axis, pair, k, cfg))
            .collect::<Vec<_>>();
        let mut costs = left
            .iter()
            .map(|b| {
                let (masks, suffix, forward) = b.prices(c.slack);
                Price {
                    masks,
                    suffix,
                    forward,
                    fallback: false,
                }
            })
            .collect::<Vec<_>>();
        let split = t.elapsed().as_secs_f64();
        let right = (0..16)
            .map(|j| trees::Pair::new(&problem.trace, &problem.groups, axis, pair, j, c))
            .collect::<Vec<_>>();
        costs.extend(right.iter().map(|pair| pair.prices(c)));
        for (i, p) in costs.iter().enumerate() {
            if !p.masks.iter().any(|&(m, d)| m == 0 && d <= 0) {
                return Err(format!("lost identity at {id} line {i}"));
            }
        }
        Ok(Self {
            left,
            right,
            costs,
            id,
            setup: [split, t.elapsed().as_secs_f64() - split],
        })
    }
    pub fn report(&self) -> Value {
        let side = |v: &[Price]| {
            json!({
                "sizes":v.iter().map(|p|p.masks.len()).collect::<Vec<_>>(),
                "negative":v.iter().enumerate().flat_map(|(i,p)|p.masks.iter().filter(|q|q.1<0).map(move|&(m,z)|(i,m,z))).take(128).collect::<Vec<_>>(),
                "mins":v.iter().map(Price::minimum).collect::<Vec<_>>(),
                "baseline":v.iter().map(|p|p.masks.iter().find(|q|q.0==0).unwrap().1).collect::<Vec<_>>(),
                "suffix":v.iter().map(|p|p.suffix).sum::<usize>(),
                "forward":v.iter().map(|p|p.forward).sum::<usize>(),
                "fallback":v.iter().filter(|p|p.fallback).count()
            })
        };
        json!({"pair":self.id,"raw":side(&self.costs[..16]),"sums":side(&self.costs[16..]),
            "peak":self.right.iter().map(|r|r.peak).max(),"setup":self.setup})
    }
    pub fn assign(
        &self,
        base: &Program,
        mask: [u16; 32],
        seed: u64,
    ) -> Result<(Program, i32), String> {
        let mut edits = duplex::Edits::new(base);
        let mut cost = 0;
        for (j, pair) in self.right.iter().enumerate() {
            let v = mask[16 + j];
            if self.costs[16 + j].fallback {
                let [a, b] = decode(self.id)?
                    .1
                    .map(|r| decode(self.id).unwrap().0.out(r, j));
                if v == u16::MAX {
                    edits.q.outputs.swap(a, b)
                } else if v != 0 {
                    return Err("nontrivial mask for fixed reduction".into());
                }
            } else {
                cost += pair.assign(
                    v,
                    &mut edits,
                    if seed == 0 { 0 } else { mix(seed ^ j as u64) },
                )?;
            }
        }
        for (k, b) in self.left.iter().enumerate() {
            cost += b.assign(mask[k], &mut edits)?
        }
        let p = edits.build()?;
        let verified = p.verify()?;
        if verified as i32 != base.score() as i32 + cost {
            return Err(format!(
                "inconsistent prices {} + {cost} != {verified}",
                base.score()
            ));
        }
        Ok((p, cost))
    }
}
mod factors;
pub use factors::project::{Classes, Projection};
pub use factors::{Limits, Solution, Stats};
impl Board {
    pub fn solve(&self, c: Limits, budget: i32) -> (Vec<Solution>, Stats) {
        factors::solve(&self.costs, c, budget)
    }
}
#[cfg(feature = "repair")]
pub mod trial;

pub mod inner;
pub mod joint;

pub mod cube;

pub mod swap;

#[cfg(feature = "repair")]
mod trajectory;
#[cfg(feature = "repair")]
mod trial_rect;

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Code;
    fn seed() -> Program {
        Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap()
    }
    #[test]
    fn line_ledger_accepts_legal_arithmetic_relays() {
        let p = seed();
        let mut edits = duplex::Edits::new(&p);
        let source = p.outputs[0];
        let dst = p.tiers.len();
        edits.inserted.push((
            dst,
            sutro16::Op {
                code: Code::Copy,
                a: source,
                b: source,
            },
            30,
        ));
        edits.q.outputs[0] = dst;
        let p = edits.build().unwrap();
        p.verify().unwrap();
        p.addresses().unwrap();
        let t = Problem::new(p).unwrap();
        let b = Board::new(&t, 1, Settings::default()).unwrap();
        let (q, delta) = b.assign(&t.trace.p, [0; 32], 138).unwrap();
        assert!(delta <= 0);
        assert_eq!(q.verify().unwrap() as i32, t.trace.p.score() as i32 + delta);
        q.addresses().unwrap();
    }
    #[test]
    fn complementary_masks_cost_the_same() {
        let t = Problem::new(seed()).unwrap();
        let b = Board::new(&t, 1, Settings::default()).unwrap();
        let (v, stats) = b.solve(
            Limits {
                nodes: 1000,
                draws: 3,
                seed: 42,
                ..Limits::default()
            },
            0,
        );
        assert!(!v.is_empty());
        assert!(!stats.truncated);
        for q in v {
            for masks in [q.mask, q.mask.map(|m| !m)] {
                let (p, bill) = b.assign(&t.trace.p, masks, 1234).unwrap();
                assert_eq!(bill, q.delta);
                p.addresses().unwrap();
                assert_eq!(p.verify().unwrap() as i32, 62036 + bill);
            }
        }
    }
}
