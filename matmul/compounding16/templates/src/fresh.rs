//! Record ordered neighboring products across the walk. Score a prospective
//! order by the frequency of the transitions it would add and remove,
//! including both edges of the cut. Protect one untouched product between
//! selected patches so transition scores add exactly.
use crate::sweep::{Args, ResultSet, Rng};
use crate::trace::Trace;
use crate::walk::Walk;
use crate::N;
use serde_json::json;
use std::collections::BTreeMap;
use sutro16::Program;
use sutro_fragment::{Config, Patch};

#[derive(Default)]
pub struct History {
    counts: BTreeMap<(u32, u32), u32>,
}

fn index(tag: u32) -> u32 {
    (tag >> 16) * 16 + tag.trailing_zeros()
}
impl History {
    fn edge(&self, x: u32, y: u32, affinity: i32) -> i32 {
        let seen = self.counts.get(&(x, y)).copied().unwrap_or(0);
        // Favor consecutive reads from the same raw input when requested.
        // Indices use four bits per coordinate (row, column, k).
        let same_read = (x ^ y) & 0xf0f == 0 || (x ^ y) & 0xff == 0;
        12 / (1 + seen.min(12) as i32) + affinity * i32::from(same_read)
    }
    fn value(&self, order: &[u32], affinity: i32) -> i32 {
        order
            .windows(2)
            .map(|p| self.edge(p[0], p[1], affinity))
            .sum()
    }
    pub fn remember(&mut self, p: &Program) -> Result<(), String> {
        let t = Trace::new(p)?;
        let order = t
            .slots
            .iter()
            .map(|&j| index(t.tags[j + N]))
            .collect::<Vec<_>>();
        for pair in order.windows(2) {
            *self.counts.entry((pair[0], pair[1])).or_default() += 1
        }
        Ok(())
    }
    pub fn choose(&self, p: &Program, a: &Args, c: &Walk) -> Result<ResultSet, String> {
        let t = Trace::new(p)?;
        let table = sutro_fragment::Trace::new(p)?
            .with_late_exports(true)
            .with_forks(c.forks)
            .with_delay(c.delay);
        let mut rng = Rng(a.cfg.seed);
        let label = |&j: &usize| index(t.tags[j + N]);
        let old = t.slots.iter().map(label).collect::<Vec<_>>();
        let mut positions = (a.from..a.to.min(old.len() + 1 - a.width)).collect::<Vec<_>>();
        rng.shuffle(&mut positions);
        let mut items: Vec<(usize, i32, Patch)> = vec![];
        let mut probes = 0;
        for i in positions.into_iter().take(a.count) {
            let j = i + a.width;
            let Some(f) = table.extract(i, j) else {
                continue;
            };
            let lo = i.saturating_sub(1);
            let hi = (j + 1).min(old.len());
            let prior = self.value(&old[lo..hi], c.affinity);
            let mut next = old[lo..hi].to_vec();
            for _ in 0..a.tries {
                let cfg = Config {
                    width: a.cfg.beam,
                    choices: a.cfg.choices,
                    span: c.span,
                    jitter: a.cfg.jitter,
                    pressure: a.cfg.pressure,
                    seed: rng.next(),
                    extra: 0,
                    ..Default::default()
                };
                probes += 1;
                let Some(x) = sutro_fragment::solve(&f, cfg)?.0 else {
                    continue;
                };
                for (v, w) in next[i - lo..j - lo]
                    .iter_mut()
                    .zip(x.order.iter().map(label))
                {
                    *v = w
                }
                let score = self.value(&next, c.affinity) - prior;
                if score > 0 || x.gain > 0 {
                    items.push((i, score, x))
                }
            }
        }
        items.sort_by_key(|x| x.0);
        let mut best = vec![(0, 0); items.len() + 1];
        let mut take = vec![None; items.len() + 1];
        for (i, (start, n, x)) in items.iter().enumerate() {
            let k = items[..i].partition_point(|(pos, _, _)| pos + a.width < *start);
            let v = (best[k].0 + x.gain, best[k].1 + n);
            best[i + 1] = best[i];
            if v > best[i] {
                best[i + 1] = v;
                take[i + 1] = Some(k);
            }
        }
        let mut i = items.len();
        let mut patches = vec![];
        let mut trace = vec![];
        while i > 0 {
            if let Some(k) = take[i] {
                let (at, delta, x) = &items[i - 1];
                patches.push(x);
                if c.trace || x.gain > 0 {
                    trace.push(json!({"at":at,"products":x.order,"saving":x.gain,"novelty":delta}));
                }
                i = k;
            } else {
                i -= 1
            }
        }
        let selected = patches.len();
        patches.reverse();
        let q = sutro_fragment::apply(p, patches)?;
        let after = Trace::new(&q)?;
        let out = after
            .slots
            .iter()
            .map(|&j| index(after.tags[j + N]))
            .collect::<Vec<_>>();
        let delta = self.value(&out, c.affinity) - self.value(&old, c.affinity);
        if (p.score() as i32 - q.score() as i32, delta) != *best.last().unwrap() {
            return Err("adjacent transition accounting mismatch".into());
        }
        let data = json!({"fresh":selected,"tested":probes,"admissible":items.len(),"new_value":delta,"seen":self.counts.len(),"changes":trace});
        Ok(ResultSet {
            q,
            edits: vec![],
            data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frequency_and_shared_port() {
        let mut memory = History::default();
        for x in [0x100, 0x010] {
            assert_eq!(memory.edge(0, x, 4), 16)
        }
        for x in [0x110, 0x101, 0x011, 1] {
            assert_eq!(memory.edge(0, x, 4), 12)
        }
        memory.counts.insert((0, 1), 2);
        assert_eq!(memory.value(&[0, 1, 0], 4), 16);
        assert_eq!(index(0xf3_0080), 0xf37);
    }
}
