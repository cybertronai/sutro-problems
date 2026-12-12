//! Resynthesize small neighborhoods around the old and new product positions.
use crate::focus::{mapping, Focus};
use serde_json::Value;
use sutro16::Program;

pub type Interval = (usize, usize);

/// Keep one arithmetic instruction near the center of each shifted window
/// at the same relative offset in its unshifted counterpart.
pub fn translate(p: &Program, q: &Program, windows: &[Interval]) -> Vec<Interval> {
    let matches = mapping(p, q);
    windows
        .iter()
        .map(|&(a, b)| {
            let center = (a + b) / 2;
            let pos = (a..b)
                .filter(|&i| matches[i] != 0)
                .min_by_key(|i| i.abs_diff(center));
            let start = pos
                .map_or(a, |i| matches[i].saturating_sub(i - a))
                .clamp(512, p.tiers.len() - (b - a));
            (start, start + b - a)
        })
        .collect()
}

pub struct Repair {
    pub width: usize,
    pub patches: usize,
    pub budget: usize,
    pub policy: String,
    pub focus: String,
    pub prices: Option<crate::prices::Prices>,
    pub examples: Vec<crate::examples::Example>,
}

impl Default for Repair {
    fn default() -> Self {
        Self {
            width: 0,
            patches: 64,
            budget: 60000,
            policy: "0,4,55,1,18,0,0,0,0,0,0,0,0,7,6,6,1,2,2".to_string(),
            focus: "uniform".into(),
            prices: None,
            examples: Vec::new(),
        }
    }
}

#[derive(Default)]
pub struct Outcome {
    pub best: Option<Program>,
    pub winners: Vec<(usize, usize, i32)>,
    pub counts: Value,
}

impl Repair {
    pub fn intervals(
        &self,
        source: &Program,
        p: &Program,
        anchors: &[usize],
        seed: u64,
    ) -> Result<Vec<Interval>, String> {
        use sutro_copy_search::Mt;
        if self.width == 0 || self.width > p.ops.len() || self.width > 512 || self.patches == 0 {
            return Err("invalid window dimensions".to_string());
        }
        let mut rng = Mt::python(seed);
        let mut tried = vec![false; p.tiers.len()];
        let mut intervals = Vec::new();
        let mut order = anchors.to_vec();
        let explore = if self.focus == "uniform" {
            self.patches
        } else {
            self.patches.saturating_mul(8)
        };
        'outer: for _ in 0..8 {
            rng.shuffle(&mut order);
            for &v in &order {
                let at = (v - rng.below(self.width)).clamp(512, p.tiers.len() - self.width);
                if tried[at] {
                    continue;
                }
                tried[at] = true;
                intervals.push((at, at + self.width));
                if intervals.len() == explore {
                    break 'outer;
                }
            }
        }
        if self.focus == "density" {
            #[cfg(feature = "repair")]
            return Ok(sutro_windows::experiment::density::pick(
                p,
                intervals,
                self.patches,
                &mut sutro_windows::rng::Rng::new(seed),
            ));
            #[cfg(not(feature = "repair"))]
            return Err("density requires building with --features repair".into());
        } else if self.focus == "match" {
            crate::examples::rank(p, &self.examples, &mut intervals, self.patches, &mut rng)
        } else if self.focus != "uniform" {
            let priority = match self.focus.as_str() {
                "rent" | "vacant" => self
                    .prices
                    .as_ref()
                    .ok_or("missing price reference")?
                    .focus(p, self.focus == "vacant"),
                mode => Focus::new(source, p, mode),
            };
            priority.choose(&mut intervals, self.patches, &mut rng);
        }
        Ok(intervals)
    }
    #[cfg(feature = "repair")]
    pub fn run(&self, p: &Program, intervals: &[Interval], seed: u64) -> Result<Outcome, String> {
        use sutro_windows::{native, pack, rng::Rng};
        let seed = (seed & 0x7fff_ffff) as usize;
        let settings = native::Settings {
            budget: self.budget,
            seed,
            jitter: 0,
            extra: -1,
            policy: self.policy.clone(),
        };
        let (offers, counts) = native::search(p, intervals, &settings, 1)?;
        let chosen = pack::select(offers.iter(), &mut Rng::new(seed as u64), 0);
        let mut result = Outcome {
            counts: counts.json(),
            ..Default::default()
        };
        if !chosen.is_empty() {
            let (q, used) = pack::compatible(p, chosen)?;
            result.best = Some(q.program);
            result.winners = used
                .into_iter()
                .map(|iv| (iv.lo, iv.hi, iv.saved()))
                .collect();
        }
        Ok(result)
    }
    #[cfg(not(feature = "repair"))]
    pub fn run(&self, _: &Program, _: &[Interval], _: u64) -> Result<Outcome, String> {
        Err("repair requires building with --features repair".into())
    }
}

#[cfg(all(test, feature = "repair"))]
mod tests {
    use super::*;

    #[test]
    fn dense_windows_retain_distinct_valid_anchors() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let cfg = Repair {
            focus: "density".into(),
            width: 31,
            patches: 70,
            ..Default::default()
        };
        let anchors: Vec<_> = (512..p.tiers.len()).step_by(23).collect();
        let rows = cfg.intervals(&p, &p, &anchors, 859).unwrap();
        assert_eq!(rows, cfg.intervals(&p, &p, &anchors, 859).unwrap());
        assert_eq!(rows.len(), 70);
        assert_eq!(
            rows.iter().collect::<std::collections::BTreeSet<_>>().len(),
            rows.len()
        );
        for (lo, hi) in rows {
            assert!(lo >= 512 && hi <= p.tiers.len() && hi - lo == 31);
            assert!(anchors.iter().any(|a| (lo..hi).contains(a)));
        }
    }
}
