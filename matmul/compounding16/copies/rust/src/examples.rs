//! Reuse local features of intervals that improved a different program.
//! Candidate order and absolute SSA numbering may change between traces.

use crate::repair::Interval;
use sutro16::{Code, Program};
use sutro_copy_search::Mt;

struct Feature {
    family: usize,
    read: [usize; 2],
    tier: usize,
    duration: usize,
    uses: usize,
    step: usize,
}

#[derive(Clone, Debug)]
pub struct Example([u16; 112]);

fn features(p: &Program) -> Vec<Feature> {
    let mut origin: Vec<_> = (0..p.tiers.len()).collect();
    let mut size = vec![0usize; p.tiers.len()];
    let lives = p.lives();
    let mut result = Vec::with_capacity(p.ops.len());
    for (i, op) in p.ops.iter().enumerate() {
        let id = i + 512;
        let family = match op.code {
            Code::Copy => {
                origin[id] = origin[op.a];
                usize::from(origin[id] >= 256)
            }
            Code::Mul => {
                size[id] = 1;
                2
            }
            Code::Add => {
                size[id] = size[op.a] + size[op.b];
                3
            }
        };
        let (a, b, w) = lives[id];
        let read = [p.tiers[op.a].min(8) - 1, p.tiers[op.b].min(8) - 1];
        result.push(Feature {
            family,
            read,
            tier: p.tiers[id].min(8) - 1,
            duration: (b - a).max(1).ilog2().min(5) as usize,
            uses: w.min(4),
            step: size[id].min(16),
        });
    }
    result
}

impl Example {
    fn gather(source: &[Feature], (start, stop): Interval) -> Self {
        let mut row = [0u16; 112];
        let n = stop - start;
        for (i, f) in source[start - 512..stop - 512].iter().enumerate() {
            row[4 * (i * 4 / n) + f.family] += 2;
            row[16 + 8 * f.family + f.tier] += 1;
            row[48 + f.read[0]] += 1;
            if f.family >= 2 {
                row[56 + f.read[1]] += 1
            }
            row[64 + 6 * f.family + f.duration] += 1;
            row[88 + f.uses] += 1;
            row[93 + f.step] += 1;
        }
        Self(row)
    }
    pub fn from(p: &Program, start: usize, width: usize) -> Result<Self, String> {
        if width == 0 || width > 512 || start < 512 || start.saturating_add(width) > p.tiers.len() {
            return Err("invalid archived example interval".into());
        }
        Ok(Self::gather(&features(p), (start, start + width)))
    }
    fn distance(&self, other: &Self) -> usize {
        self.0
            .iter()
            .zip(&other.0)
            .map(|(&a, &b)| a.abs_diff(b) as usize)
            .sum()
    }
}

/// Pick close matches for each archived example in rotation. Prefer separated
/// windows on the first pass, then admit neighboring starts if needed.
pub fn rank(
    p: &Program,
    examples: &[Example],
    intervals: &mut Vec<Interval>,
    keep: usize,
    rng: &mut Mt,
) {
    if intervals.is_empty() || examples.is_empty() {
        return;
    }
    let source = features(p);
    let pool: Vec<_> = intervals
        .iter()
        .map(|&iv| Example::gather(&source, iv))
        .collect();
    let mut orders = Vec::new();
    for sample in examples {
        let mut order: Vec<_> = pool
            .iter()
            .enumerate()
            .map(|(i, f)| (sample.distance(f) + rng.below(25), i))
            .collect();
        order.sort_unstable_by_key(|q| Reverse(*q));
        orders.push(order);
    }
    let radius = ((intervals[0].1 - intervals[0].0) / 3).max(1);
    let mut blocked = vec![false; p.tiers.len()];
    let mut chosen = Vec::new();
    let mut rest = Vec::new();
    let mut seen = vec![false; pool.len()];
    while chosen.len() < keep && orders.iter().any(|q| !q.is_empty()) {
        rng.shuffle(&mut orders);
        for order in &mut orders {
            while let Some((_, i)) = order.pop() {
                if seen[i] {
                    continue;
                }
                seen[i] = true;
                let iv = intervals[i];
                if blocked[iv.0] {
                    rest.push(iv);
                    continue;
                }
                chosen.push(iv);
                blocked[iv.0.saturating_sub(radius)..iv.0 + radius].fill(true);
                break;
            }
            if chosen.len() == keep {
                break;
            }
        }
    }
    chosen.extend(rest.into_iter().take(keep - chosen.len()));
    *intervals = chosen;
}
use std::cmp::Reverse;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn self_match() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let a = Example::from(&p, 1270, 31).unwrap();
        let rows = features(&p);
        assert_eq!(a.distance(&Example::gather(&rows, (1270, 1301))), 0);
        let mut pool = vec![(1024, 1055), (1026, 1057), (1270, 1301)];
        rank(&p, &[a], &mut pool, 2, &mut Mt::python(9));
        assert!(pool.contains(&(1270, 1301)));
        assert_eq!(pool.len(), 2);
    }
}
