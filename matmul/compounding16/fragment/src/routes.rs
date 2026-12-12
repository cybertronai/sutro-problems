//! Retier an arbitrary exterior chain and then resynthesize the interior.
//! An edge crossing the left or right boundary has a distinct role in
//! the interior. Preserve a cheapest route for each pair of such edges,
//! subject to a per-source visit budget, and try combinations of routes
//! using disjoint tiers. No negative cycles are required. The interior
//! schedule can absorb the local over-occupancy of a profitable path.
pub mod displace;
mod network;
pub mod unlock;
use crate::{solve, transfer::Hit, Config, Patch, Stats, Trace, N, T};
use network::{Graph, Router};
use serde_json::{json, Value};
use sutro16::Program;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    pub first: usize,
    pub last: usize,
    pub delta: usize,
    pub slack: i32,
    pub budget: usize,
    pub min_flips: usize,
    pub singles: usize,
    pub doubles: usize,
    pub policy: usize,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 5,
            first: 1,
            last: 16,
            delta: 1,
            slack: 0,
            budget: 80,
            min_flips: 1,
            singles: 8,
            doubles: 0,
            policy: 0,
            cfg: Config::default(),
        }
    }
}

#[derive(Default, Debug)]
pub struct Counts {
    pub pairs: usize,
    pub skipped: usize,
    pub windows: usize,
    pub searches: usize,
    pub visited: usize,
    pub limited: usize,
    pub profiles: usize,
    pub profitable: usize,
    pub trials: [usize; 2],
    pub hits: [usize; 2],
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"pairs":self.pairs,"skipped":self.skipped,"windows":self.windows,"searches":self.searches,"visited":self.visited,"limited_paths":self.limited,"profiles":self.profiles,"profitable":self.profitable,"trials":self.trials,"hits":self.hits,"expanded":self.work.expanded,"generated":self.work.generated,"limited_layers":self.work.limited,"completed":self.work.completed})
    }
}
struct Profile {
    lo: usize,
    hi: usize,
    enter: usize,
    leave: usize,
    gain: i32,
    ids: Vec<usize>,
    key: u64,
}
impl Profile {
    fn tiers(&self) -> u32 {
        1 << self.lo | 1 << self.hi
    }
    fn json(&self) -> Value {
        json!({"tiers":[self.lo,self.hi],"ends":[self.enter,self.leave],"old_gain":self.gain,"flips":self.ids})
    }
    fn rank(&self, policy: usize) -> (i32, i32, u64) {
        let size = self.ids.len().min(9) as i32;
        let gain = self.gain;
        match policy % 6 {
            0 => (-gain, -size, self.key),
            1 => (-size, -gain, self.key),
            2 => (-i32::from(gain > 0), -size, self.key),
            3 => (gain.abs(), -size, self.key),
            4 => (self.enter.abs_diff(self.leave) as i32, -gain, self.key),
            _ => (0, 0, self.key),
        }
    }
}

struct Trial<'a, 'b> {
    t: &'a Trace<'b>,
    temp: &'a mut Program,
    cfg: Config,
    counts: &'a mut Counts,
    start: usize,
    window: (usize, usize),
    best: Option<Hit>,
}
impl Trial<'_, '_> {
    fn attempt(&mut self, paths: &[&Profile]) -> Result<(), String> {
        let t = self.t;
        let (lo, hi) = self.window;
        let mut free = t.free[lo];
        let mut gain = 0;
        let mut since = lo;
        let mut until = hi;
        let mut rank = self.cfg.seed.wrapping_add(self.start as u64);
        for p in paths {
            rank = rank.rotate_left(13) ^ p.key;
            let mut saved = 0;
            for &id in &p.ids {
                let (s, e, w) = t.live[id];
                let old = t.p.tiers[id];
                let z = p.lo + p.hi - old;
                since = since.min(s.saturating_sub(1));
                until = until.max(e);
                if s <= lo && lo < e {
                    free[old] += 1;
                    free[z] -= 1;
                }
                self.temp.tiers[id] = z;
                saved += (old as i32 - z as i32) * w as i32;
            }
            if saved != p.gain {
                return Err("residual path price mismatch".into());
            }
            gain += saved;
        }
        if free.iter().any(|&v| v < 0) {
            return Err("residual path changes exterior capacity".into());
        }
        // Read the temporary prices without rebuilding the complete trace.
        // Its definitions, use counts and product order are unchanged.
        let window = t.slice_core::<false>(lo, hi, self.cfg.mode, 0, 0, Some((self.temp, free)));
        for p in paths {
            for &id in &p.ids {
                self.temp.tiers[id] = t.p.tiers[id];
            }
        }
        let Some(mut f) = window else { return Ok(()) };
        f.bill += gain;
        self.counts.trials[paths.len() - 1] += 1;
        let mut cfg = self.cfg;
        if let Some(h) = &self.best {
            cfg.extra = -h.gain - 1
        }
        let (change, stats) = solve(&f, cfg)?;
        self.counts.work.add(stats);
        let Some(mut edit) = change else {
            return Ok(());
        };
        let saving = edit.gain;
        let mut edits = vec![];
        for p in paths {
            for &id in &p.ids {
                let z = p.lo + p.hi - t.p.tiers[id];
                if id < N + lo {
                    edit.incoming.push((id, z))
                } else if id >= N + hi {
                    edits.push(Patch::replace(id, t.p.ops[id - N], z))
                }
            }
        }
        edits.sort_unstable_by_key(|e| e.lo);
        edits.insert(0, edit);
        let details = json!({"start":self.start,"window":[lo,hi],"routes":paths.iter().map(|p|p.json()).collect::<Vec<_>>(),
                           "gain":saving,"old_gain":gain,"local":saving-gain,"since":since,"until":until,"limited":stats.limited});
        self.counts.hits[paths.len() - 1] += 1;
        self.best = Some(Hit {
            lo: since,
            hi: until,
            edits,
            details,
            gain: saving,
            rank,
        });
        Ok(())
    }
}

fn networks(t: &Trace<'_>, c: Options, counts: &mut Counts) -> Vec<Graph> {
    let mut bins = vec![vec![]; T];
    for (v, &z) in t.p.tiers.iter().enumerate() {
        bins[z].push(v)
    }
    let mut gs = vec![];
    for lo in c.first..c.last {
        for hi in lo + 1..=c.last.min(lo.saturating_add(c.delta)) {
            if bins[hi].is_empty() {
                continue;
            }
            let mut ids = bins[lo].clone();
            ids.extend(&bins[hi]);
            if let Some(g) = Graph::build(t, lo, hi, &ids) {
                counts.pairs += 1;
                gs.push(g)
            } else {
                counts.skipped += 1
            }
        }
    }
    gs
}

/// The same profile can appear via several time arcs. Its prices and
/// tier changes determine the local problem completely.
fn sort_profiles(paths: &mut Vec<Profile>, policy: usize) {
    paths.sort_unstable_by_key(|v| (v.lo, v.hi, v.key, v.enter, v.leave));
    paths.dedup_by(|a, b| a.lo == b.lo && a.hi == b.hi && a.ids == b.ids);
    paths.sort_unstable_by_key(|v| v.rank(policy));
}

pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    starts: &[usize],
    jobs: usize,
) -> Result<(Vec<Hit>, Counts), String> {
    search(t, c, starts, jobs, false)
}
/// Exchange two values spanning the entire window, one a raw input
/// used inside. Exterior paths may reassign further values on either
/// side. Recompute the internal bill with the new persistent prices.
pub fn carriers(
    t: &Trace<'_>,
    c: Options,
    starts: &[usize],
    jobs: usize,
) -> Result<(Vec<Hit>, Counts), String> {
    search(t, c, starts, jobs, true)
}
fn search(
    t: &Trace<'_>,
    c: Options,
    starts: &[usize],
    jobs: usize,
    through: bool,
) -> Result<(Vec<Hit>, Counts), String> {
    if c.first == 0
        || c.first >= c.last
        || c.last >= T
        || c.delta == 0
        || c.budget == 0
        || !(-64..=64).contains(&c.slack)
    {
        return Err("invalid residual search settings".into());
    }
    let mut counts = Counts::default();
    let graphs = networks(t, c, &mut counts);
    let index = through.then(|| network::carriers::Index::new(&graphs, t.p.tiers.len()));
    let mut hits = vec![];
    let run = |offset: usize| -> Result<_, String> {
        let mut n = Counts::default();
        let mut tmp = t.p.clone();
        let mut router = Router::new(t.p.ops.len() + 2);
        let mut finder = through.then(|| network::carriers::Finder::new(t.p.ops.len() + 2));
        let mut own = vec![];
        let mut paths = Vec::new();
        for &start in starts.iter().skip(offset).step_by(jobs.max(1)) {
            let Some(f) = t.extract_with(start, start.saturating_add(c.width), c.cfg.mode) else {
                continue;
            };
            let window = (f.lo, f.hi);
            n.windows += 1;
            paths.clear();
            if let (Some(index), Some(finder)) = (&index, &mut finder) {
                finder.collect(index, &f, c, &mut n, &mut paths);
            } else {
                for graph in &graphs {
                    router.collect(graph, window, c, &mut n, &mut paths);
                }
            }
            sort_profiles(&mut paths, c.policy);
            n.profiles += paths.len();
            n.profitable += paths.iter().filter(|p| p.gain > 0).count();
            let mut trial = Trial {
                t,
                temp: &mut tmp,
                cfg: c.cfg,
                counts: &mut n,
                start,
                window,
                best: None,
            };
            for p in paths.iter().take(c.singles) {
                trial.attempt(&[p])?
            }
            let mut attempts = 0;
            'pairs: for j in 1..paths.len() {
                for i in 0..j {
                    if attempts == c.doubles {
                        break 'pairs;
                    }
                    if paths[i].tiers() & paths[j].tiers() != 0 {
                        continue;
                    }
                    trial.attempt(&[&paths[i], &paths[j]])?;
                    attempts += 1;
                }
            }
            if let Some(h) = trial.best {
                own.push(h)
            }
        }
        Ok((n, own))
    };
    if jobs <= 1 {
        let (mut n, h) = run(0)?;
        n.pairs = counts.pairs;
        n.skipped = counts.skipped;
        return Ok((h, n));
    }
    std::thread::scope(|s| {
        let workers = (0..jobs)
            .map(|offset| s.spawn(move || run(offset)))
            .collect::<Vec<_>>();
        for entry in workers {
            let (n, h) = entry.join().unwrap()?;
            hits.extend(h);
            counts.work.add(n.work);
            counts.profiles += n.profiles;
            counts.profitable += n.profitable;
            counts.searches += n.searches;
            counts.windows += n.windows;
            counts.visited += n.visited;
            counts.limited += n.limited;
            for i in 0..2 {
                counts.hits[i] += n.hits[i];
                counts.trials[i] += n.trials[i];
            }
        }
        Ok::<_, String>(())
    })?;
    hits.sort_by_key(|h| (h.lo, h.hi, h.rank));
    Ok((hits, counts))
}
