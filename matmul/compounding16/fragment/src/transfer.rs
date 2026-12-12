//! Move a partial sum between a resynthesized window and an exterior
//! add. This only uses associativity and commutativity for one output.
//! Intervening instructions stay in order. A lifetime can change across
//! arbitrarily many of them, including the final output read.
mod copy;
use crate::{apply, solve, Config, Fragment, Patch, Stats, Trace, N, P, T};
use serde_json::{json, Value};
use sutro16::{Code, Op, Program};

pub const PULL: usize = 1 << 19;
pub const PUSH: usize = 1 << 20;
pub const SWAP: usize = 1 << 21;
pub const MODES: usize = PULL | PUSH | SWAP;
pub const PREFETCH: usize = 1 << 22;
pub const POSTPONE: usize = 1 << 23;
pub const BYPASS: usize = 1 << 24;
pub const STAGE: usize = 1 << 25;
pub const COPY_MODES: usize = PREFETCH | POSTPONE | BYPASS | STAGE;
pub const ALL: usize = MODES | COPY_MODES;

#[derive(Clone, Copy)]
pub struct Options {
    pub width: usize,
    pub gap: usize,
    pub max_gap: usize,
    pub alternatives: usize,
    pub cfg: Config,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            width: 6,
            gap: 1,
            max_gap: usize::MAX,
            alternatives: 2,
            cfg: Config {
                mode: MODES | crate::reserve::JOINT_BOUND,
                ..Config::default()
            },
        }
    }
}

#[derive(Default, Debug)]
pub struct Counts {
    pub windows: usize,
    pub tried: [usize; 7],
    pub hits: [usize; 7],
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"windows":self.windows,"tried":self.tried,"hits":self.hits,
               "expanded":self.work.expanded,"generated":self.work.generated,
               "limited_layers":self.work.limited,"completed":self.work.completed})
    }
}

pub struct Hit {
    pub gain: i32,
    pub details: Value,
    pub(crate) edits: Vec<Patch>,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) rank: u64,
}
impl Hit {
    pub(crate) fn isolate(&self, t: &Trace<'_>, cfg: Config) -> Result<(Value, Program), String> {
        let w = self.edits[0].order.len();
        crate::isolate::check(
            t,
            self.edits.iter().collect(),
            cfg,
            w,
            cfg.mode & ALL,
            self.details.clone(),
        )
    }
}

/// All arithmetic definitions grouped by output and ordered by birth.
pub struct Index(Vec<Vec<usize>>);
impl Index {
    pub fn new(t: &Trace<'_>) -> Index {
        let mut table = vec![vec![]; 256];
        for (i, &tag) in t.tags.iter().enumerate().skip(N) {
            if tag >> 31 == 0 {
                table[(tag >> 16) as usize].push(i)
            }
        }
        Index(table)
    }
}

fn arrange(t: &Trace<'_>, f: &mut Fragment) -> bool {
    let mut slot = 0;
    f.initial.parts.fill(0);
    for g in &mut f.groups {
        g.start = slot;
        let n = g.inputs.len() + g.jobs.count_ones() as usize;
        if slot + n > P || n > 8 || g.jobs == 0 && n < 2 {
            return false;
        }
        g.inputs.sort_by_key(|&u| t.p.tiers[u]);
        for (i, &v) in g.inputs.iter().enumerate() {
            f.initial.parts[slot + i] = t.p.tiers[v] as u8
        }
        slot += n;
    }
    true
}

struct Search<'a, 'b> {
    t: &'a Trace<'b>,
    c: Options,
    f: &'a Fragment,
    start: usize,
    stats: &'a mut Counts,
    hits: Vec<Hit>,
}
impl Search<'_, '_> {
    fn allowed(&self, dest: usize) -> bool {
        let Some(gap) = dest.checked_sub(N + self.f.hi) else {
            return false;
        };
        self.c.gap <= gap && gap <= self.c.max_gap
    }
    fn attempt(
        &mut self,
        mut local: Fragment,
        kind: usize,
        ids: [usize; 4],
        price: usize,
        until: usize,
        mut edits: Vec<Patch>,
    ) -> Result<(), String> {
        if local.base > local.bill + self.c.cfg.extra || !arrange(self.t, &mut local) {
            return Ok(());
        }
        self.stats.tried[kind] += 1;
        let (patch, work) = solve(&local, self.c.cfg)?;
        self.stats.work.add(work);
        let Some(patch) = patch else { return Ok(()) };
        let gain = patch.gain;
        edits.insert(0, patch);
        self.stats.hits[kind] += 1;
        let operator = [
            "pull", "push", "swap", "prefetch", "postpone", "bypass", "stage",
        ][kind];
        let details = json!({"operator":operator,"start":self.start,"ids":ids,
           "price":price,"window":[local.lo,local.hi],"until":until,"gain":gain,
           "bill":self.f.bill,"exterior":local.bill-self.f.bill,"limited":work.limited});
        let mut rank = self.c.cfg.seed;
        for v in [kind, self.start, price, ids[0], ids[1], ids[2], ids[3]] {
            rank = rank
                .wrapping_mul(6364136223846793005)
                .wrapping_add(v as u64);
            rank ^= rank >> 33;
        }
        self.hits.push(Hit {
            gain,
            details,
            edits,
            lo: local.lo,
            hi: until,
            rank,
        });
        Ok(())
    }

    /// Consume X here and eliminate C = X + Y. The sole consumer of C
    /// reads Y instead. If Y is defined here or later it can be repriced.
    /// The local bill includes the price of C, plus Y's price difference
    /// when its producer is outside the resynthesized window.
    fn pull(&mut self, g: usize, x: usize, y: usize, c: usize) -> Result<(), String> {
        let t = self.t;
        let p = t.p;
        let f = self.f;
        let old = p.tiers[y];
        let end = p.tiers[c];
        let y_here = f.groups.iter().position(|a| a.end == y);
        let first = t.live[y].0.max(f.hi);
        let stop = t.live[c].1;
        let mut tested = 0;
        for z in 1..T {
            if y < f.lo + N && z != old || z > old + end + 1 {
                continue;
            }
            // Until the erased addition we reclaim X and Y. From
            // there to the last use of C we reclaim C instead.
            if !(first..t.live[c].0).all(|k| z == old || z == p.tiers[x] || t.free[k][z] > 0)
                || !(t.live[c].0..stop).all(|k| z == end || t.free[k][z] > 0)
            {
                continue;
            }
            let mut a = f.clone();
            a.groups[g].inputs.push(x);
            a.base += 1;
            a.bill += end as i32;
            let mut edits = vec![];
            if let Some(i) = y_here {
                a.groups[i].tier = z as u8;
                a.base += z as i32 - old as i32;
            } else if old != z {
                edits.push(Patch::replace(y, p.ops[y - N], z));
                a.bill += old as i32 - z as i32
            }
            edits.push(Patch::redirect(c, y));
            let until = if z == end { t.live[c].0 } else { stop };
            self.attempt(a, 0, [f.groups[g].end, x, y, c], z, until, edits)?;
            tested += 1;
            // Outside the local window the first feasible price
            // dominates all subsequent prices for a solitary edit.
            if y_here.is_none() || tested >= self.c.alternatives {
                break;
            }
        }
        Ok(())
    }

    /// Send X through the gap to be added to E just before E's old
    /// consumer C. X and E can both donate their slot to this new add.
    fn push(&mut self, g: usize, x: usize, c: usize) -> Result<(), String> {
        let t = self.t;
        let p = t.p;
        let f = self.f;
        let e = f.groups[g].end;
        let old = p.tiers[e];
        let end = t.live[c].0;
        let xt = p.tiers[x];
        let mut tested = 0;
        for z in 1..T {
            if !(f.hi..end).all(|k| {
                t.free[k][z] + i8::from(z == old) > i8::from(z == xt)
                    && t.free[k][xt] + i8::from(xt == old) > 0
            }) {
                continue;
            }
            let mut a = f.clone();
            a.groups[g].inputs.retain(|&v| v != x);
            a.groups[g].tier = z as u8;
            a.base += z as i32 - old as i32 - 1;
            let tmp = (1..T)
                .find(|&v| v == old || t.free[end - 1][v] > 0)
                .unwrap();
            a.bill -= tmp as i32;
            let exterior = Patch::insert_before(p, c, e, x, tmp);
            self.attempt(a, 1, [e, x, c, tmp], z, end, vec![exterior])?;
            tested += 1;
            if tested >= self.c.alternatives {
                break;
            }
        }
        Ok(())
    }

    /// Exchange an incoming local term X with an equally old summand R
    /// which the original schedule kept alive for a later addition.
    fn swap(&mut self, g: usize, x: usize, r: usize, c: usize) -> Result<(), String> {
        let t = self.t;
        let p = t.p;
        let end = t.live[c].0;
        if p.tiers[x] != p.tiers[r] && (self.f.hi..end).any(|k| t.free[k][p.tiers[x]] == 0) {
            return Ok(());
        }
        let mut a = self.f.clone();
        let other = if p.ops[c - N].a == r {
            p.ops[c - N].b
        } else {
            p.ops[c - N].a
        };
        let exterior = Patch::replace(
            c,
            Op {
                code: Code::Add,
                a: x,
                b: other,
            },
            p.tiers[c],
        );
        let entry = a.groups[g].inputs.iter_mut().find(|u| **u == x).unwrap();
        *entry = r;
        self.attempt(
            a,
            2,
            [self.f.groups[g].end, x, r, c],
            p.tiers[x],
            end,
            vec![exterior],
        )
    }
}

/// Search over every eligible summand at one local product start.
pub fn search_one(
    t: &Trace<'_>,
    idx: &Index,
    start: usize,
    c: Options,
    stats: &mut Counts,
) -> Result<Vec<Hit>, String> {
    let Some(f) = t.extract_with(start, start + c.width, c.cfg.mode) else {
        return Ok(vec![]);
    };
    stats.windows += 1;
    let mut search = Search {
        t,
        c,
        f: &f,
        start,
        stats,
        hits: vec![],
    };
    if c.cfg.mode & COPY_MODES != 0 {
        search.copies()?;
    }
    for (i, g) in f.groups.iter().enumerate() {
        let e = g.end;
        if c.cfg.mode & PUSH != 0 && !g.inputs.is_empty() && !t.reads[e].is_empty() {
            let dest = t.reads[e][0] + N;
            if search.allowed(dest) {
                for &x in &g.inputs {
                    search.push(i, x, dest)?;
                }
            }
        }
        if c.cfg.mode & (PULL | SWAP) == 0 {
            continue;
        }
        let terms = &idx.0[(t.tags[e] >> 16) as usize];
        for &r in terms {
            if r >= f.lo + N {
                break;
            }
            if t.live[r].1 <= f.hi || t.reads[r].is_empty() {
                continue;
            }
            let dest = t.reads[r][0] + N;
            if !search.allowed(dest) || t.p.ops[dest - N].code != Code::Add {
                continue;
            }
            if c.cfg.mode & PULL != 0 {
                let op = t.p.ops[dest - N];
                let y = if op.a == r { op.b } else { op.a };
                search.pull(i, r, y, dest)?;
            }
            if c.cfg.mode & SWAP != 0 {
                for &x in &g.inputs {
                    search.swap(i, x, r, dest)?;
                }
            }
        }
    }
    Ok(search.hits)
}

/// Select disjoint edited lifetimes, maximizing total gain before
/// breaking ties by the number and seeded ranks of neutral moves.
pub(crate) fn select(mut hits: Vec<Hit>) -> Vec<Hit> {
    hits.sort_by_key(|h| (h.hi, h.lo, h.rank));
    let mut best = vec![(0i32, 0usize, 0u128)];
    let mut links = vec![None];
    for (i, h) in hits.iter().enumerate() {
        let prev = hits[..i].partition_point(|u| u.hi <= h.lo);
        let old = best[prev];
        let here = (old.0 + h.gain, old.1 + 1, old.2 + h.rank as u128);
        if here > best[i] {
            best.push(here);
            links.push(Some(prev));
        } else {
            best.push(best[i]);
            links.push(None);
        }
    }
    let mut i = hits.len();
    let mut keep = vec![];
    while i != 0 {
        if let Some(prev) = links[i] {
            keep.push(hits.swap_remove(i - 1));
            i = prev;
        } else {
            i -= 1;
        }
    }
    keep.reverse();
    keep
}
pub fn pack(p: &Program, hits: Vec<Hit>) -> Result<Option<(Program, Value)>, String> {
    let keep = select(hits);
    if keep.is_empty() {
        return Ok(None);
    }
    let q = apply(p, keep.iter().flat_map(|u| u.edits.iter()).collect())?;
    let details = json!(keep.iter().map(|u| &u.details).collect::<Vec<_>>());
    Ok(Some((q, details)))
}

/// Solve independent starts with deterministic assembly regardless of the
/// worker count. Search and packing are separate so a caller can mix widths.
pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    starts: &[usize],
    jobs: usize,
) -> Result<(Vec<Hit>, Counts), String> {
    let idx = Index::new(t);
    let mut counts = Counts::default();
    let mut hits = vec![];
    let run = |offset: usize| -> Result<_, String> {
        let mut own = Counts::default();
        let mut list = vec![];
        for &start in starts.iter().skip(offset).step_by(jobs.max(1)) {
            list.extend(search_one(t, &idx, start, c, &mut own)?);
        }
        Ok((list, own))
    };
    if jobs <= 1 {
        return run(0);
    }
    std::thread::scope(|s| {
        let pool = (0..jobs)
            .map(|offset| s.spawn(move || run(offset)))
            .collect::<Vec<_>>();
        for entry in pool {
            let (own, c) = entry.join().unwrap()?;
            hits.extend(own);
            counts.work.add(c.work);
            counts.windows += c.windows;
            for k in 0..7 {
                counts.tried[k] += c.tried[k];
                counts.hits[k] += c.hits[k];
            }
        }
        Ok::<_, String>(())
    })?;
    hits.sort_by_key(|h| h.lo);
    Ok((hits, counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_each_exterior_move_in_isolation() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p)
            .unwrap()
            .with_delay(1)
            .with_forks(true)
            .with_late_exports(true);
        let idx = Index::new(&t);
        let mut stats = Counts::default();
        for mode in [PULL, PUSH, SWAP, PREFETCH, POSTPONE, BYPASS, STAGE] {
            let cfg = Config {
                mode: mode | crate::reserve::OCCUPIED,
                extra: 3,
                span: 7,
                width: 110,
                ..Default::default()
            };
            let opts = Options {
                cfg,
                ..Default::default()
            };
            let mut verified = 0;
            for a in [152, 392, 3932, 2500, 44]
                .into_iter()
                .chain((0..4090).step_by(7))
            {
                let hits = search_one(&t, &idx, a, opts, &mut stats).unwrap();
                for h in hits {
                    let q = apply(&p, h.edits.iter().collect()).unwrap();
                    assert_eq!(q.verify().unwrap() as i32, 62036 - h.gain);
                    verified += 1;
                    if verified >= 3 {
                        break;
                    }
                }
                if verified >= 3 {
                    break;
                }
            }
            assert!(verified > 0, "mode {mode}");
        }
    }
}
