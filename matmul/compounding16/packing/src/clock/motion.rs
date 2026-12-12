//! Candidate private times shared by the motion probe and the joint solver.
use sutro16::{Code, Program};
#[derive(Default)]
pub struct Motion {
    pub count: usize,
    pub products: bool,
    pub carry: bool,
    pub deltas: Vec<i32>,
    pub first: usize,
    pub seed: usize,
}

impl Motion {
    /// Pick additions, then generate their private positions in the gaps
    /// between original instructions. A requested offset d crosses |d|
    /// other instructions. Reject crossings of a product or addition of
    /// the same output. Trim neighboring mobile ranges to prevent a swap.
    pub fn positions(&self, p: &Program) -> Result<Vec<(usize, usize)>, String> {
        if self.count == 0 {
            return Ok(vec![]);
        }
        let tags = p.tags()?;
        let mut events = vec![vec![]; 256];
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Copy {
                events[(tags[i + 512] >> 16) as usize].push(i + 1);
            }
        }
        let mut eligible = vec![];
        for bucket in &events {
            for (j, &t) in bucket.iter().enumerate() {
                let target = if self.products { Code::Mul } else { Code::Add };
                if p.ops[t - 1].code != target {
                    continue;
                }
                let prev = if j == 0 { 0 } else { bucket[j - 1] };
                let pair = usize::from(self.carry);
                if self.carry && (bucket.get(j + 1) != Some(&(t + 1)) || p.ops[t].code != Code::Add)
                {
                    continue;
                }
                let next = bucket.get(j + 1 + pair).copied().unwrap_or(p.ops.len() + 1);
                let mut low = prev;
                let mut high = (next - 1).min(p.ops.len() - 1);
                // Between two additions assign the middle gap to the
                // earlier addition, breaking ties in original order.
                if prev > 0 && (self.carry || p.ops[prev - 1].code == target) {
                    low = (prev + t - 1) / 2 + 1;
                }
                if next <= p.ops.len() && (self.carry || p.ops[next - 1].code == target) {
                    high = (t + pair + next - 1) / 2;
                }
                let mut options = vec![];
                for &d in &self.deltas {
                    let after =
                        t as i64 + d as i64 - i64::from(d < 0) + i64::from(self.carry && d > 0);
                    if d != 0 && (low as i64..=high as i64).contains(&after) {
                        options.push((after as usize, t));
                        if self.carry {
                            options.push((after as usize, t + 1))
                        }
                    }
                }
                options.sort_unstable();
                options.dedup();
                if !options.is_empty() {
                    let mut h = t;
                    if self.seed > 0 {
                        h ^= self.seed.wrapping_mul(0x9E3779B97F4A7C15);
                        h = (h ^ (h >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                        h = (h ^ (h >> 27)).wrapping_mul(0x94D049BB133111EB);
                        h ^= h >> 31;
                    }
                    eligible.push((h, t, options));
                }
            }
        }
        eligible.sort_unstable();
        let mut positions = eligible
            .into_iter()
            .skip(self.first)
            .take(self.count)
            .flat_map(|(_, _, list)| list)
            .collect::<Vec<_>>();
        positions.sort_unstable();
        if positions.is_empty() {
            return Err("no eligible alternate times".into());
        }
        Ok(positions)
    }
}

/// Shift indexes on the original timeline into the expanded trace.
/// At gap t the new times come after t's original instruction, in list
/// order. Only these private slots are ignored by the input pricing DP.
pub fn expand(
    positions: &[(usize, usize)],
    lift: &[usize],
    n: usize,
) -> (Vec<Vec<usize>>, Vec<bool>) {
    expand_spaced(positions, lift, n, 1)
}

pub fn expand_spaced(
    positions: &[(usize, usize)],
    lift: &[usize],
    n: usize,
    stride: usize,
) -> (Vec<Vec<usize>>, Vec<bool>) {
    let mut extra = vec![vec![]; n + 2];
    let mut ignore = vec![false; n];
    for (j, &(after, owner)) in positions.iter().enumerate() {
        let t = (after + 1 + j) * stride;
        assert!(lift[after] < t && t < lift[after + 1]);
        extra[lift[owner]].push(t);
        ignore[t - 1] = true;
    }
    (extra, ignore)
}
