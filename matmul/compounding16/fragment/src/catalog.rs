//! Reuse solved searches while scanning related archive branches.
//! The beam consumes a fragment's local dependency masks, fees and
//! capacities. Product names and SSA identifiers never affect ranking.
//! The cache only suppresses repeat probes, never supplies candidate code.
use crate::{apply, solve, Config, Fragment, Patch, Stats, Trace};
use std::collections::{hash_map::DefaultHasher, HashSet};
use std::hash::{Hash, Hasher};
use sutro16::Program;

impl Fragment {
    fn signature(&self, cfg: Config) -> u64 {
        let mut h = DefaultHasher::new();
        cfg.hash(&mut h);
        self.delay.hash(&mut h);
        if let Some(opt) = &self.bindings {
            opt.hash(&mut h);
        }
        self.events.hash(&mut h);
        self.partials.hash(&mut h);
        self.relays.hash(&mut h);
        self.moves.hash(&mut h);
        self.initial.hash(&mut h);
        self.free.hash(&mut h);
        (self.bill - self.base).hash(&mut h);
        for r in &self.raw {
            (r.fixed, r.out, r.second, r.jobs, r.bill, r.late, r.forks).hash(&mut h)
        }
        for g in &self.groups {
            (g.jobs, g.inputs.len(), g.tier, g.output, g.copied).hash(&mut h)
        }
        for p in &self.products {
            (p.x, p.y, p.g).hash(&mut h)
        }
        h.finish()
    }
}
#[derive(Default)]
pub struct Shard {
    keys: HashSet<u64>,
    pub tried: usize,
    pub skipped: usize,
    pub stats: Stats,
}
#[derive(Clone, Copy)]
pub struct Probe {
    pub width: usize,
    pub stride: usize,
    pub cfg: Config,
    pub repeat_a: bool,
}
impl Shard {
    fn probe(
        &mut self,
        t: &Trace<'_>,
        c: Probe,
        start: usize,
        step: usize,
    ) -> Result<Vec<(usize, Patch)>, String> {
        let mut hits = vec![];
        for a in (start..=t.mul.len() - c.width).step_by(step) {
            let Some(f) = t.extract_with(a, a + c.width, c.cfg.mode) else {
                continue;
            };
            let timed = f.timed(c.cfg);
            let keyed = timed.as_ref().unwrap_or(&f);
            if keyed.base >= keyed.bill && keyed.bindings.is_none() {
                continue;
            }
            if c.repeat_a
                && !f
                    .raw
                    .iter()
                    .any(|r| t.tags[r.origin] & 256 == 0 && r.jobs.count_ones() >= 2)
            {
                continue;
            }
            if !self.keys.insert(keyed.signature(c.cfg)) {
                self.skipped += 1;
                continue;
            }
            self.tried += 1;
            let (p, s) = solve(&f, c.cfg)?;
            self.stats.add(s);
            if let Some(p) = p {
                if p.gain > 0 {
                    hits.push((a, p))
                }
            }
        }
        Ok(hits)
    }
}
pub type Hit = (Program, Vec<(usize, usize, usize, i32)>);
pub fn probe(t: &Trace<'_>, c: Probe, shards: &mut [Shard]) -> Result<Option<Hit>, String> {
    if c.width == 0 || c.width > 32 || c.stride == 0 || shards.is_empty() {
        return Err("invalid catalogue settings".into());
    }
    let step = shards.len() * c.stride;
    let mut hits = std::thread::scope(|s| {
        let jobs = shards
            .iter_mut()
            .enumerate()
            .map(|(i, b)| s.spawn(move || b.probe(t, c, i * c.stride, step)))
            .collect::<Vec<_>>();
        let mut hits = vec![];
        for j in jobs {
            hits.extend(j.join().unwrap()?)
        }
        Ok::<_, String>(hits)
    })?;
    if hits.is_empty() {
        return Ok(None);
    }
    hits.sort_by_key(|(i, p)| (std::cmp::Reverse(p.gain), *i));
    let mut edits = vec![];
    let mut selected = vec![];
    for (a, p) in &hits {
        if selected
            .iter()
            .all(|q: &&Patch| q.hi <= p.lo || q.lo >= p.hi)
        {
            selected.push(p);
            edits.push((*a, p.lo, p.hi, p.gain));
        }
    }
    Ok(Some((apply(t.p, selected)?, edits)))
}
