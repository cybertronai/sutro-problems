//! Solve windows on a common schedule, then choose a set of repayments.
//! Scheduling a window preserves its exterior interface. Disjoint patches
//! therefore have additive exact gains, checked again when emitted.
use super::{mix, sites::Site, Options, Totals};
use serde_json::{json, Value};
use sutro16::Program;
use sutro_fragment::{apply, solve, Patch, Trace};

pub struct Edit {
    pub site: Site,
    pub patch: Patch,
    pub seed: u64,
}
#[derive(Default)]
pub struct Batch {
    pub edits: Vec<Edit>,
    pub strict: Vec<usize>,
    neutral: Vec<usize>,
    pub gain: usize,
    pub checks: usize,
}
fn clear(a: &Patch, b: &Patch) -> bool {
    a.lo >= b.hi || b.lo >= a.hi
}
impl Batch {
    pub fn explore(
        t: &Trace<'_>,
        sites: &[Site],
        c: Options,
        seed: u64,
        tally: &mut Totals,
    ) -> Result<Self, String> {
        let mut batch = Self::default();
        for &s in sites {
            let tag = s.seed(seed);
            let mut cfg = c.config(tag);
            cfg.extra = if c.carry == 0 { -1 } else { 0 };
            let Some(f) = s.window(t, cfg.mode) else {
                continue;
            };
            let (patch, stats) = solve(&f, cfg)?;
            tally.work.add(stats);
            batch.checks += 1;
            if let Some(patch) = patch {
                tally.strict += usize::from(patch.gain > 0);
                tally.support_hits += usize::from(s.ops.is_some() && patch.gain > 0);
                batch.edits.push(Edit {
                    site: s,
                    patch,
                    seed: tag,
                });
            }
            tally.support_probes += usize::from(s.ops.is_some());
        }
        tally.probes += batch.checks;
        batch.select(c.carry, seed);
        Ok(batch)
    }
    fn select(&mut self, carry: usize, seed: u64) {
        let e = &self.edits;
        let mut strict = Vec::new();
        let mut neutral = Vec::new();
        for (i, p) in e.iter().enumerate() {
            if p.patch.gain > 0 {
                strict.push(i)
            } else {
                neutral.push(i)
            }
        }
        // Weighted interval scheduling. Break equal-gain choices with a
        // seeded preference so another run can preserve different windows.
        strict.sort_unstable_by_key(|&i| (e[i].patch.hi, e[i].patch.lo, i));
        let mut best = vec![(0usize, 0u64); strict.len() + 1];
        let mut pred = vec![None; strict.len() + 1];
        for (i, &j) in strict.iter().enumerate() {
            let p = &e[j].patch;
            let k = strict[..i].partition_point(|&q| e[q].patch.hi <= p.lo);
            let key = (
                best[k].0 + p.gain as usize,
                best[k].1 + (mix(seed ^ j as u64) >> 16),
            );
            if key > best[i] {
                best[i + 1] = key;
                pred[i + 1] = Some(k)
            } else {
                best[i + 1] = best[i]
            }
        }
        let mut n = strict.len();
        self.gain = best[n].0;
        while n > 0 {
            if let Some(k) = pred[n] {
                self.strict.push(strict[n - 1]);
                n = k;
            } else {
                n -= 1;
            }
        }
        self.strict.reverse();
        if carry == 0 {
            return;
        }
        neutral.sort_unstable_by_key(|&j| {
            let p = &e[j].patch;
            let disorder = p.order.windows(2).filter(|x| x[0] > x[1]).count();
            std::cmp::Reverse((disorder.min(2), mix(seed.rotate_left(7) ^ j as u64)))
        });
        for i in neutral {
            if self.neutral.len() == carry {
                break;
            }
            if self
                .strict
                .iter()
                .chain(&self.neutral)
                .all(|&j| clear(&e[i].patch, &e[j].patch))
            {
                self.neutral.push(i);
            }
        }
    }
    pub fn changed(&self, redeem: bool) -> bool {
        !self.neutral.is_empty() || redeem && !self.strict.is_empty()
    }
    pub fn apply(
        &self,
        p: &Program,
        redeem: bool,
        carry: bool,
        tally: &mut Totals,
    ) -> Result<Program, String> {
        let mut edits = vec![];
        if redeem {
            edits.extend(self.strict.iter().map(|&i| &self.edits[i].patch));
        }
        if carry {
            tally.carried += self.neutral.len();
            edits.extend(self.neutral.iter().map(|&i| &self.edits[i].patch));
        }
        if edits.is_empty() {
            return Ok(p.clone());
        }
        let q = apply(p, edits)?;
        if q.score() + if redeem { self.gain } else { 0 } != p.score() {
            return Err("wrong combined repayment".into());
        }
        Ok(q)
    }
    pub fn details(&self) -> Value {
        let rows=self.strict.iter().map(|&i|{
            let x=&self.edits[i];
            json!({"products":[x.site.start,x.site.end],"ops":[x.patch.lo,x.patch.hi],"weight":x.site.weight,"gain":x.patch.gain,"seed":x.seed})
        }).collect::<Vec<_>>();
        json!({"repairs":rows,"gain":self.gain,"ties":self.neutral.len(),"checked":self.checks})
    }
}
