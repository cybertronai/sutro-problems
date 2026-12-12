//! An unused copy is a mobile, optional site. Its charge is initially
//! included in the comparison program, so adjust the SAT budget by the
//! exact sum of these temporary reads. Unused sites have no lifetime.
use super::*;

pub(super) fn insert(p: &Program, places: &[(usize, usize)]) -> Result<Program, String> {
    if places.len() > 12 || !places.is_sorted() {
        return Err("unordered templates".into());
    }
    let mut keys = vec![0; p.tiers.len()];
    let mut q = Program {
        ops: Vec::with_capacity(p.ops.len() + places.len()),
        tiers: p.tiers[..N].to_vec(),
        outputs: vec![],
    };
    for (i, key) in keys.iter_mut().enumerate().take(N) {
        *key = i
    }
    let mut j = 0;
    for (i, op) in p.ops.iter().enumerate() {
        while j < places.len() && places[j].0 == i + 1 {
            let from = places[j].1;
            if from >= i + N {
                return Err("unavailable template input".into());
            }
            let x = keys[from];
            q.ops.push(Op {
                code: Code::Copy,
                a: x,
                b: x,
            });
            q.tiers.push(p.tiers[from]);
            j += 1;
        }
        keys[i + N] = q.tiers.len();
        q.ops.push(Op {
            code: op.code,
            a: keys[op.a],
            b: keys[op.b],
        });
        q.tiers.push(p.tiers[i + N]);
    }
    if j != places.len() {
        return Err("invalid template site".into());
    }
    q.outputs = p.outputs.iter().map(|&v| keys[v]).collect();
    Ok(q)
}
impl Trace {
    fn mobile(&self, l: usize, cfg: &Bounds) -> Vec<(usize, usize)> {
        let mut raw = BTreeMap::<u32, Vec<(usize, usize)>>::new();
        for t in l..l + cfg.width {
            let op = self.p.ops[t - 1];
            if op.code == Code::Add {
                continue;
            }
            for v in [op.a, op.b]
                .into_iter()
                .take(if op.code == Code::Copy { 1 } else { 2 })
            {
                if self.tags[v] >> 31 == 1 {
                    raw.entry(self.tags[v]).or_default().push((t, v))
                }
            }
        }
        let mut offers = vec![];
        for uses in raw.values() {
            if uses.len() < 2 {
                continue;
            }
            let mut best = None;
            for (j, &(at, v)) in uses.iter().enumerate().take(uses.len() - 1) {
                let gain = uses[j + 1..]
                    .iter()
                    .map(|&(_, w)| self.p.tiers[w] - 1)
                    .sum::<usize>();
                let span = uses.last().unwrap().0 - at;
                if gain > 0 {
                    let score = (gain * 24 / (span + 4), gain, std::cmp::Reverse(at), v);
                    best = Some(best.map_or(score, |b| score.max(b)));
                }
            }
            if let Some(b) = best {
                offers.push(b)
            }
        }
        offers.sort_unstable_by(|a, b| b.cmp(a));
        let mut places = offers
            .into_iter()
            .take(cfg.insert)
            .map(|(_, _, t, v)| (t.0, v))
            .collect::<Vec<_>>();
        places.sort_unstable();
        places
    }
    pub(super) fn with_templates(
        &mut self,
        l: usize,
        cfg: &Bounds,
        stats: &mut Stats,
    ) -> Result<Option<Edits>, String> {
        if !cfg.routes || !cfg.drop {
            return Err("optional sites require route changes".into());
        }
        let places = self.mobile(l, cfg);
        let mut config = cfg.clone();
        config.insert = 0;
        if places.is_empty() {
            if cfg.require {
                stats.skipped += 1;
                return Ok(None);
            }
            return self.expand(l, &config, stats);
        }
        let p = insert(&self.p, &places)?;
        let addition = places
            .iter()
            .map(|&(_, w)| self.p.tiers[w] as i32)
            .sum::<i32>();
        let mut trace = Self::build(p, true)?;
        config.cost -= addition;
        config.width += places.len();
        stats.slots += places.len();
        if let Some(paths) = self.offers.get(&l) {
            let mut moved = paths.clone();
            for offer in &mut moved {
                offer.stop += places.len();
                for v in &mut offer.flips {
                    if *v >= N {
                        *v += places.partition_point(|&(a, _)| a <= *v - N + 1)
                    }
                }
            }
            trace.offers.insert(l, moved);
        }
        if let Some(mut answer) = trace.expand(l, &config, stats)? {
            answer.place = places;
            answer.delta += addition;
            return Ok(Some(answer));
        }
        Ok(None)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Program {
        Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap()
    }
    #[test]
    fn unchanged_and_forced() {
        let mut trace = Trace::new(seed()).unwrap();
        let mut count = 0;
        for l in (1..=310).step_by(19) {
            let mut cfg = Bounds {
                width: 12,
                radius: 1,
                insert: 3,
                limit: 0,
                gap: 3,
                drop: true,
                routes: true,
                cost: 0,
                ..Default::default()
            };
            let mut stats = Stats::default();
            let e = trace.expand(l, &cfg, &mut stats).unwrap().unwrap();
            let q = e.apply(&trace.p).unwrap();
            assert!(q.verify().unwrap() <= 62036);
            if e.place.is_empty() {
                continue;
            }
            cfg.require = true;
            cfg.cost = 40;
            if let Some(child) = trace.expand(l, &cfg, &mut stats).unwrap() {
                assert!(child
                    .place
                    .iter()
                    .enumerate()
                    .any(|(i, &(t, _))| !child.erase.contains(&(N + t - 1 + i))));
                child.apply(&trace.p).unwrap();
                count += 1;
            }
        }
        assert!(count >= 5)
    }
}
