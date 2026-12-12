//! Price intervals assuming an old value retires before a nearby
//! new value is created. Reinstate the omitted overlap and have the
//! packet solver prove feasibility by constructing actual operations.
//! No solution of the relaxed network can be emitted on its own.
use super::super::{scramble, Z};
use super::{
    deficits, json, label, mass, Attempts, Config, Index, Program, Reverse, Stats, Value, N,
};
use std::collections::BTreeSet;
use sutro16::flow::pooled::assign_intervals;
#[path = "loan.rs"]
mod loan;
#[path = "permit.rs"]
mod permit;
#[path = "tour.rs"]
pub(crate) mod tour;

#[derive(Clone, Copy, Debug)]
struct Overlap {
    old: usize,
    new: usize,
    start: usize,
    stop: usize,
}
impl Overlap {
    fn range(&self) -> [usize; 2] {
        [self.start, self.stop]
    }
}

fn candidates(t: &Index<'_>, c: &Config) -> Vec<Overlap> {
    let n = t.p.ops.len();
    let mut list = vec![];
    for (old, &(a, b, r)) in t.lives.iter().enumerate() {
        if t.p.tiers[old] < c.floor || r == 0 || b > n || b <= a + 1 {
            continue;
        }
        let input = t.tags[old] >> 31 != 0;
        if old >= N && (input && c.broad & 1 == 0 || !input && c.broad & 2 == 0) {
            continue;
        }
        let rank = t.products.partition_point(|&i| i < b - 1);
        if rank < c.start || rank >= c.stop {
            continue;
        }
        for s in b.saturating_sub(c.handoff).max(a + 1)..b {
            let new = N + s - 1;
            let (_, d, uses) = t.lives[new];
            if t.p.tiers[new] < c.floor || d <= b || uses == 0 {
                continue;
            }
            if d <= n {
                let raw = t.tags[new] >> 31 != 0;
                if raw && c.broad & 8 == 0 || !raw && c.broad & 4 == 0 {
                    continue;
                }
            }
            list.push(Overlap {
                old,
                new,
                start: s,
                stop: b,
            })
        }
    }
    list.sort_unstable_by_key(|x| {
        (
            x.stop - x.start,
            scramble(c.seed ^ (x.old as u64) << 32 ^ x.new as u64),
        )
    });
    list
}

#[derive(Debug)]
struct Proposal {
    anchor: Overlap,
    changes: Vec<(usize, usize)>,
    gain: usize,
    burden: usize,
    extent: usize,
    salt: u64,
}
impl Proposal {
    fn project(&self, t: &Index<'_>) -> Result<Program, String> {
        let h = self;
        let p = t.p;
        let mut q = p.clone();
        for &(v, z) in &h.changes {
            q.tiers[v] = z
        }
        if q.score() + h.gain != p.score() {
            return Err("wrong relaxed projection".into());
        }
        Ok(q)
    }
    fn export(&self, t: &Index<'_>, file: &str) -> Result<Value, String> {
        use super::Code;
        let q = self.project(t)?;
        let score = q.verify()?;
        let bad = deficits(&Index::inspect(&q)?);
        if bad.is_empty() {
            return Err("expected an overdrawn provisional graph".into());
        }
        let ops = q
            .ops
            .iter()
            .map(|o| {
                (
                    match o.code {
                        Code::Copy => "copy",
                        Code::Add => "add",
                        Code::Mul => "mul",
                    },
                    o.a,
                    o.b,
                )
            })
            .collect::<Vec<_>>();
        let body = json!({"score":score,"tiers":q.tiers,"outputs":q.outputs,"ops":ops}).to_string();
        std::fs::write(file, &body).map_err(|e| e.to_string())?;
        Ok(json!({"file":file,"nominal":score,"sha":sutro16::sha256(&body),"deficits":bad}))
    }
    fn repair(&self, t: &Index<'_>, c: &Config) -> Result<(Program, Attempts, usize), String> {
        let h = self;
        let q = h.project(t)?;
        let deficits_before = deficits(&Index::inspect(&q)?);
        if deficits_before
            .iter()
            .any(|&[cut, _, _]| cut < h.anchor.start || cut >= h.anchor.stop)
        {
            return Err("unexplained capacity deficit outside overlap".into());
        }
        if (c.loan || !c.permit.is_empty()) && mass(&deficits_before) != h.burden {
            return Err("residual overdraw mismatch".into());
        }
        let mut search = Attempts::default();
        let mut cfg = c.clone();
        if c.loan && c.broad & 16 != 0 && c.symbols.is_empty() {
            let mut ids = vec![];
            for &(i, _) in &h.changes {
                if t.tags[i] >> 31 != 0 {
                    let name = t.tags[i] as usize % N;
                    if ids.len() < c.movers && !ids.contains(&name) {
                        ids.push(name)
                    }
                }
            }
            cfg.symbols = ids;
        }
        cfg.debt = (c.debt + h.gain.saturating_sub(usize::from(!c.keep))).min(128);
        let child = search.repair(q, &cfg)?;
        Ok((child, search, mass(&deficits_before)))
    }
    fn describe(&self, t: &Index<'_>) -> Value {
        let o = self.anchor;
        json!({"range":o.range(),"old":label(t,o.old),"new":label(t,o.new),"predicted":self.gain,"burden":self.burden,"extent":self.extent,"changed":self.changes.len(),"tiers":self.changes})
    }
}
#[derive(Default)]
struct Prices {
    windows: usize,
    pairs: usize,
    changes: usize,
    better: usize,
    duplicates: usize,
    proposals: Vec<Proposal>,
    seen: BTreeSet<Vec<(usize, usize)>>,
    permit: Value,
}

impl Prices {
    fn build(t: &Index<'_>, c: &Config) -> Result<Self, String> {
        let mut out = Self::default();
        let high =
            t.p.tiers
                .iter()
                .enumerate()
                .filter(|(i, z)| **z >= c.floor && t.lives[*i].2 > 0)
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
        let list = candidates(t, c);
        let mut mask = [false; Z];
        for &v in &high {
            mask[t.p.tiers[v]] = true;
        }
        for a in list.into_iter().step_by(c.stride) {
            out.windows += 1;
            let [s, b] = a.range();
            let x = t.p.tiers[a.old];
            let y = t.p.tiers[a.new];
            let mut ids = Vec::with_capacity(high.len());
            let mut lives = Vec::with_capacity(high.len());
            let mut tiers = Vec::with_capacity(high.len());
            for &v in &high {
                let (mut birth, mut end, reads) = t.lives[v];
                if c.broad & 16 != 0 {
                    if birth >= s && end <= b {
                        continue;
                    }
                    if birth >= s && birth < b {
                        birth = b
                    }
                    if end > s && end <= b {
                        end = s
                    }
                } else if v == a.old {
                    end = s;
                } else if v == a.new {
                    birth = b;
                }
                ids.push(v);
                lives.push((birth, end, reads));
                tiers.push(t.p.tiers[v]);
            }
            let mut pairs = vec![];
            for z in c.floor..Z {
                if !mask[z] {
                    continue;
                }
                for (w, &used) in mask.iter().enumerate().skip(z + 1) {
                    if !used {
                        continue;
                    }
                    let near = |k: usize| x.abs_diff(k).min(y.abs_diff(k));
                    let gap = near(z).max(near(w));
                    if gap <= c.project && near(z).min(near(w)) == 0 {
                        pairs.push((gap, z, w));
                    }
                }
            }
            pairs.sort_unstable();
            let salt = scramble(c.seed ^ ((a.old as u64) << 32) ^ a.new as u64);
            for cycle in 0..c.cycles {
                if cycle > 0 {
                    pairs.sort_unstable_by_key(|&(_, z, w)| {
                        scramble(salt ^ ((z as u64) << 8) ^ w as u64 ^ (cycle as u64) << 16)
                    });
                }
                let mut n = 0;
                for &(_, z, w) in &pairs {
                    out.pairs += 1;
                    n += assign_intervals(
                        &lives,
                        &mut tiers,
                        z,
                        w,
                        salt ^ cycle as u64,
                        usize::from(c.broad & 32 != 0 || cycle > 0),
                    )?;
                }
                if n == 0 {
                    break;
                }
                out.changes += n;
                let mut gain = 0isize;
                let mut edits = vec![];
                for ((&i, &z), &(_, _, r)) in ids.iter().zip(&tiers).zip(&lives) {
                    let old = t.p.tiers[i];
                    if old != z {
                        edits.push((i, z));
                        gain += (old as isize - z as isize) * r as isize;
                    }
                }
                if gain < 0 {
                    return Err("projected assignment increased its own objective".into());
                }
                if edits.is_empty() || gain == 0 && c.broad & 32 == 0 {
                    continue;
                }
                out.better += usize::from(gain > 0);
                if !out.seen.insert(edits.clone()) {
                    out.duplicates += 1;
                    continue;
                }
                out.proposals.push(Proposal {
                    anchor: a,
                    changes: edits,
                    gain: gain as usize,
                    burden: 0,
                    extent: 0,
                    salt,
                });
            }
        }
        out.proposals.sort_unstable_by_key(|x| {
            (
                Reverse(x.gain),
                x.anchor.stop - x.anchor.start,
                x.changes.len(),
                x.salt,
            )
        });
        Ok(out)
    }
}

pub(super) fn run(p: &Program, parent: &str, c: &Config) -> Result<(Program, Value), String> {
    let t = Index::new(p)?;
    let prices = if !c.permit.is_empty() {
        permit::collect(&t, parent, c)?
    } else if c.loan {
        loan::collect(&t, c)?
    } else {
        Prices::build(&t, c)?
    };
    let provisional = if c.provisional.is_empty() {
        Value::Null
    } else {
        prices
            .proposals
            .get(c.candidate)
            .ok_or("provisional candidate index unavailable")?
            .export(&t, &c.provisional)?
    };
    let mut best = None;
    let mut best_rank = None;
    let mut stats = Stats::default();
    let mut windows = 0;
    let mut complete = 0;
    let mut solved = 0;
    let mut trials = vec![];
    let mut winner = Value::Null;
    let cap = if (c.loan || !c.permit.is_empty()) && c.mode & 4194304 != 0 {
        0
    } else if c.trials == 0 {
        usize::MAX
    } else {
        c.trials
    };
    for (i, h) in prices.proposals.iter().take(cap).enumerate() {
        let (child, search, before) = h.repair(&t, c)?;
        stats.add(&search.stats);
        windows += search.windows;
        complete += search.complete;
        let left = mass(&deficits(&Index::inspect(&child)?));
        let success = left == 0;
        let mut selected = false;
        if success {
            solved += 1;
            child.addresses()?;
            let rank = (child.score(), child.ops.len());
            if best_rank.is_none_or(|old| rank < old) {
                best_rank = Some(rank);
                winner = h.describe(&t);
                winner["index"] = json!(i);
                winner["history"] = json!(search.history);
                best = Some(child);
                selected = true;
            }
        }
        if i < 32 || c.detail || selected {
            trials.push(json!({"index":i,"overlap":h.anchor.range(),"predicted":h.gain,
                "before":before,"after":left,"windows":search.windows,"states":search.stats.states}));
        }
        if success && best_rank.is_some_and(|x| x.0 < p.score()) && c.mode & 8388608 == 0 {
            break;
        }
    }
    let top = prices
        .proposals
        .iter()
        .take(6)
        .map(|p| p.describe(&t))
        .collect::<Vec<_>>();
    let row = json!({"permit":prices.permit,"provisional":provisional,"parent":parent,"initial":p.score(),"resolve":c.resolve,"fixed":c.fixed,"wired":c.wired,
        "projection":{"overlaps":prices.windows,"pairs":prices.pairs,"changes":prices.changes,"positive":prices.better,
        "duplicates":prices.duplicates,"unique":prices.proposals.len(),"leaders":top},
        "trials":trials,"winner":winner,"repaired":solved,"solved":best.is_some(),
        "windows":windows,"complete":complete,"stats":stats.json(),"states":stats.states,
        "score":p.score(),"sha":parent,"copies":p.ops.len()-7936});
    Ok((best.unwrap_or_else(|| p.clone()), row))
}
