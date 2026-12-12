//! Change storage or partial-sum consumers, then solve the interval
//! covering all overfull cuts. An uncolored proposal is only a solver state.
//! Completed candidates are always colored and replayed before ingestion.
mod pairs;

use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{thread, time::Instant};
use sutro_windows::experiment::{LANE, Plan, ResultStep};
use sutro_windows::native::{self, Counts, Interval, Settings};
use sutro_windows::pack::{self, Candidate};
use sutro_windows::rng::Rng;
use sutro16::{Archive, Code, Op, Program};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Edit {
    Split {
        source: usize,
        first: usize,
        last: usize,
    },
    Contract {
        copy: usize,
    },
    Reprice {
        value: usize,
    },
    Exchange {
        x: usize,
        y: usize,
        early: usize,
        late: usize,
    },
}
#[derive(Clone, Copy, Debug)]
struct Revision {
    edit: Edit,
    tier: usize,
    delta: i32,
    congestion: Option<(usize, usize, usize)>,
    center: usize,
}
impl Revision {
    fn json(&self) -> Value {
        let change = match self.edit {
            Edit::Split {
                source,
                first,
                last,
            } => json!({"split":source,"first":first,"last":last}),
            Edit::Contract { copy } => json!({"contract":copy}),
            Edit::Reprice { value } => json!({"reprice":value}),
            Edit::Exchange { x, y, early, late } => {
                json!({"exchange":[x,y],"early":early,"late":late})
            }
        };
        json!({"edit":change,"tier":self.tier,"delta":self.delta,"pressure":self.congestion})
    }
    fn materialize(&self, p: &Program) -> Program {
        let n = p.tiers.len();
        let mut q = Program {
            ops: Vec::with_capacity(n - 511),
            tiers: p.tiers.clone(),
            outputs: p.outputs.clone(),
        };
        match self.edit {
            Edit::Split {
                source,
                first,
                last,
            } => {
                q.tiers.insert(first, self.tier);
                for (i, &op) in p.ops.iter().enumerate() {
                    let time = i + 512;
                    if first == time {
                        q.ops.push(Op {
                            code: Code::Copy,
                            a: source,
                            b: source,
                        })
                    }
                    let rename = |v: usize| {
                        if v == source && (first..=last).contains(&time) {
                            first
                        } else {
                            v + usize::from(v >= first)
                        }
                    };
                    q.ops.push(Op {
                        code: op.code,
                        a: rename(op.a),
                        b: rename(op.b),
                    });
                }
                for v in &mut q.outputs {
                    *v += usize::from(*v >= first)
                }
            }
            Edit::Contract { copy } => {
                let src = p.ops[copy - 512].a;
                q.tiers[src] = self.tier;
                q.tiers.remove(copy);
                let rename = |v: usize| {
                    if v == copy {
                        src
                    } else {
                        v - usize::from(v > copy)
                    }
                };
                for (i, &op) in p.ops.iter().enumerate() {
                    if i + 512 == copy {
                        continue;
                    }
                    q.ops.push(Op {
                        code: op.code,
                        a: rename(op.a),
                        b: rename(op.b),
                    });
                }
                for v in &mut q.outputs {
                    *v = rename(*v)
                }
            }
            Edit::Reprice { value } => {
                q.ops.clone_from(&p.ops);
                q.tiers[value] = self.tier;
            }
            Edit::Exchange { x, y, early, late } => {
                q.ops.clone_from(&p.ops);
                q.tiers[x] = self.tier;
                let mut replace = |at: usize, old: usize, new: usize| {
                    let op = &mut q.ops[at - 512];
                    if op.a == old {
                        op.a = new;
                    } else {
                        assert_eq!(op.b, old);
                        op.b = new;
                    }
                };
                replace(early, x, y);
                replace(late, y, x);
            }
        }
        q
    }
    fn windows(&self, n: usize, width: usize, probes: usize, rng: &mut Rng) -> Vec<Interval> {
        let (a, b, _) = self.congestion.unwrap_or((self.center, self.center, 0));
        let lo = 512.max((b + 1).saturating_sub(width));
        let hi = (n - width).min(a - 1);
        let mut result = Vec::new();
        if hi < lo {
            return result;
        }
        let origin = match self.edit {
            Edit::Split { first, .. } => first,
            Edit::Contract { copy } => copy,
            Edit::Reprice { value } => value,
            Edit::Exchange { early, .. } => early,
        };
        for pass in 0..probes {
            let l = match pass {
                1 if self.congestion.is_none() && matches!(self.edit, Edit::Exchange { .. }) => {
                    let Edit::Exchange { late, .. } = self.edit else {
                        unreachable!()
                    };
                    (late - rng.below(width)).clamp(512, n - width)
                }
                // When possible leave the changed copy outside the DP
                // so the original position of its users can be repaired.
                0 if origin < hi && origin >= lo => origin + 1 + rng.below(hi - origin),
                1 => lo,
                2 => hi,
                _ => lo + rng.below(hi - lo + 1),
            };
            let window = (l, l + width);
            if !result.contains(&window) {
                result.push(window)
            }
        }
        result
    }
}

struct Profile {
    uses: Vec<Vec<usize>>,
    full: Vec<Vec<usize>>,
}
impl Profile {
    fn new(p: &Program) -> Self {
        let n = p.tiers.len();
        let mut uses = vec![Vec::new(); n];
        for (i, op) in p.ops.iter().enumerate() {
            uses[op.a].push(512 + i);
            if op.code != Code::Copy {
                uses[op.b].push(512 + i)
            }
        }
        for &v in &p.outputs {
            uses[v].push(n)
        }
        let mut deltas = vec![[0i32; 32]; n + 2];
        for (v, &k) in p.tiers.iter().enumerate() {
            let begin = 512.max(v + 1);
            let end = *uses[v].last().expect("unread parent definition");
            deltas[begin][k] += 1;
            deltas[end + 1][k] -= 1;
        }
        let mut full = vec![Vec::new(); 32];
        let mut active = [0i32; 32];
        for (t, row) in deltas.iter().enumerate().take(n + 1).skip(512) {
            for k in 1..32 {
                active[k] += row[k];
                if active[k] == (2 * k - 1) as i32 {
                    full[k].push(t)
                }
            }
        }
        Self { uses, full }
    }
    fn pressure(&self, k: usize, first: usize, last: usize) -> Option<(usize, usize, usize)> {
        if first > last {
            return None;
        }
        let times = &self.full[k];
        let a = times.partition_point(|&v| v < first);
        let b = times.partition_point(|&v| v <= last);
        (a < b).then(|| (times[a], times[b - 1], b - a))
    }
    fn changes(
        &self,
        p: &Program,
        kind: &str,
        max_span: Option<usize>,
        tier_limit: usize,
        toll: i32,
    ) -> Vec<Revision> {
        let mut output = Vec::new();
        let mut store = |change: Revision| {
            if change.delta > toll {
                return;
            }
            if let (Some((a, b, _)), Some(width)) = (change.congestion, max_span)
                && (a <= 512 || b - a + 1 >= width)
            {
                return;
            }
            output.push(change);
        };
        if kind == "partial" {
            // Both partials are live before the earlier read. Their inner
            // indices are disjoint, and both feed the same final dot.
            // Swapping their users keeps every use after its definition.
            let tags = p.tags().expect("verified parent");
            let mut dots = vec![Vec::<(usize, usize)>::new(); 256];
            for (v, &tag) in tags.iter().enumerate().skip(512) {
                if tag >> 31 != 0 || self.uses[v].len() != 1 || self.uses[v][0] == p.tiers.len() {
                    continue;
                }
                dots[(tag >> 16) as usize].push((self.uses[v][0], v));
            }
            for dot in &mut dots {
                dot.sort_unstable();
                for (i, &(early, x)) in dot.iter().enumerate() {
                    for &(late, y) in &dot[i + 1..] {
                        if early == late || y >= early {
                            continue;
                        }
                        debug_assert_eq!(tags[x] & tags[y] & 0xffff, 0);
                        let (xk, yk) = (p.tiers[x], p.tiers[y]);
                        for k in 1..=tier_limit.max(xk) {
                            let delta = k as i32 - xk as i32;
                            if delta > toll {
                                break;
                            }
                            if xk == yk && k == xk {
                                continue;
                            }
                            let lo = if k == xk { early + 1 } else { x + 1 };
                            let hi = if k == yk { early } else { late };
                            store(Revision {
                                edit: Edit::Exchange { x, y, early, late },
                                tier: k,
                                delta,
                                congestion: self.pressure(k, lo, hi),
                                center: early,
                            });
                        }
                    }
                }
            }
            return output;
        }
        if kind != "contract" {
            for (v, uses) in self.uses.iter().enumerate() {
                if v >= 512 && p.ops[v - 512].code != Code::Copy {
                    continue;
                }
                let old = p.tiers[v] as i32;
                for (i, &first) in uses.iter().enumerate() {
                    for (j, &last) in uses[i..].iter().enumerate() {
                        let degree = (j + 1) as i32;
                        for k in 1..=tier_limit.min((old - 1) as usize) {
                            let delta = old + degree * (k as i32 - old);
                            if delta > toll {
                                break;
                            }
                            // A new copy lies immediately before its first
                            // user. The old cut t maps to t+1 over this run.
                            let congestion = self
                                .pressure(k, first, last)
                                .map(|(a, b, n)| (a + 1, b + 1, n));
                            store(Revision {
                                edit: Edit::Split {
                                    source: v,
                                    first,
                                    last,
                                },
                                tier: k,
                                delta,
                                congestion,
                                center: first + 1,
                            });
                        }
                    }
                }
            }
        }
        if kind != "split" {
            for (i, op) in p.ops.iter().enumerate() {
                if op.code != Code::Copy {
                    continue;
                }
                let id = i + 512;
                let x = op.a;
                let xk = p.tiers[x];
                let yk = p.tiers[id];
                let before = self.uses[x].len();
                let after = self.uses[id].len();
                let end = (*self.uses[x].last().unwrap()).max(*self.uses[id].last().unwrap());
                for k in 1..=tier_limit.max(xk).max(yk) {
                    let delta =
                        (k * (before + after - 1)) as i32 - (xk * before + yk * after) as i32;
                    if delta > toll {
                        break;
                    }
                    let mut lo = 512.max(x + 1);
                    let mut hi = end;
                    if k == xk {
                        lo = self.uses[x].last().unwrap() + 1
                    }
                    if k == yk {
                        hi = id
                    }
                    let shift = |t: usize| t - usize::from(t > id);
                    let mut pressure = self.pressure(k, lo, hi);
                    // A long-lived source may also outlast the removed
                    // copy. In that case the target tier must fit both
                    // an earlier prefix and a later suffix.
                    if k == yk
                        && k != xk
                        && let Some((a, b, c)) =
                            self.pressure(k, self.uses[id].last().unwrap() + 1, end)
                    {
                        pressure = Some(if let Some((u, _, d)) = pressure {
                            (u, b, c + d)
                        } else {
                            (a, b, c)
                        });
                    }
                    let congestion = pressure.map(|(a, b, n)| (shift(a), shift(b), n));
                    store(Revision {
                        edit: Edit::Contract { copy: id },
                        tier: k,
                        delta,
                        congestion,
                        center: id,
                    });
                }
            }
        }
        output
    }
    fn revisions(
        &self,
        p: &Program,
        plan: &Plan,
        tier_limit: usize,
        toll: i32,
        rng: &mut Rng,
    ) -> Vec<Revision> {
        let mut output = self.changes(p, &plan.kind, Some(plan.width), tier_limit, toll);
        // Shuffle within a broad score band. Favor short conflicts while
        // retaining an opportunity for concentrated high-pressure runs.
        rng.shuffle(&mut output);
        if plan.stride > 1 {
            output.sort_by_cached_key(|rev| {
                let mut priority = rng.below(256) as i32;
                if let Some((a, b, count)) = rev.congestion {
                    priority += (b - a) as i32 + 3 * count as i32;
                }
                priority + 10 * rev.delta.max(-4)
            });
        }
        if plan.count > 0 {
            output.truncate(plan.count)
        }
        output
    }
}

#[derive(Clone, Copy, Debug)]
struct Draft {
    primary: Revision,
    partner: Option<Revision>,
}

pub struct Options {
    pub tiers: usize,
    pub toll: i32,
    pub probes: usize,
    pub pair: bool,
}

struct Trial {
    stats: Counts,
    candidate: Option<Candidate>,
    row: Value,
}
fn solve(
    parent: &Candidate,
    draft: Draft,
    plan: &Plan,
    seed: usize,
    probes: usize,
) -> Result<Trial, String> {
    let (p, rev) = draft.materialize(&parent.program);
    let goal = parent.score as i32 + plan.extra;
    let subtotal = parent.score as i32 + rev.delta;
    if p.score() as i32 != subtotal {
        return Err(format!("invalid price for {draft:?}"));
    }
    if rev.congestion.is_none() && subtotal <= goal {
        let c = Candidate::parse(p.emit()?)?;
        if c.program != p {
            return Err("direct assignment changed semantics".into());
        }
        return Ok(Trial {
            stats: Counts::default(),
            candidate: Some(c),
            row: json!({"mode":"direct"}),
        });
    }
    let mut rng = Rng::new(seed as u64);
    let windows = rev.windows(p.tiers.len(), plan.width, probes, &mut rng);
    let cfg = Settings {
        budget: plan.budget,
        extra: goal - subtotal,
        jitter: plan.jitter,
        seed,
        policy: plan
            .policy
            .replace("SPAN", &(plan.width - 3).min(20).to_string()),
    };
    let (patches, stats) = native::search(&p, &windows, &cfg, 1)?;
    if let Some(patch) = patches.iter().max_by_key(|q| q.saved()) {
        let (new, _) = pack::compatible(&p, vec![patch])?;
        if new.score as i32 > goal {
            return Err("physical repair missed target".into());
        }
        Ok(Trial {
            stats,
            candidate: Some(new),
            row: json!({"mode":"repair","settings":cfg.json(),
            "intervals":windows,"accepted":[patch.lo,patch.hi,patch.saved()]}),
        })
    } else {
        Ok(Trial {
            stats,
            candidate: None,
            row: Value::Null,
        })
    }
}
pub fn expand(
    parent: &Candidate,
    plan: &Plan,
    mut archive: Option<&mut Archive>,
    options: Options,
) -> Result<Vec<ResultStep>, String> {
    let Options {
        tiers,
        toll,
        probes,
        pair,
    } = options;
    let begin = Instant::now();
    if !(4..=256).contains(&plan.width)
        || plan.jobs == 0
        || tiers == 0
        || tiers >= 32
        || probes == 0
        || !(-512..=512).contains(&toll)
        || !(-10000..=10000).contains(&plan.extra)
        || parent.program.tiers.iter().any(|&v| v >= 32)
    {
        return Err("unsupported copy search dimensions".into());
    }
    let mut rng = Rng::new(plan.seed as u64);
    let profile = Profile::new(&parent.program);
    let revisions = if pair {
        pairs::select(&profile, &parent.program, plan, tiers, toll, &mut rng)
    } else {
        profile
            .revisions(&parent.program, plan, tiers, toll, &mut rng)
            .into_iter()
            .map(|primary| Draft {
                primary,
                partner: None,
            })
            .collect()
    };
    if let Some(db) = archive.as_deref_mut() {
        let kind = match (pair, plan.kind.as_str()) {
            (true, "partial") => "paired partial-sum exchanges",
            (true, _) => "paired copy changes",
            (false, "partial") => "partial-sum exchanges",
            (false, _) => "copy changes",
        };
        db.brief(
            LANE,
            "active",
            &format!(
                "Explore {} {kind} and repair overfull tiers inside {}-operation windows.",
                revisions.len(),
                plan.width
            ),
            Some(&parent.sha),
        )?;
    }
    let next = AtomicUsize::new(0);
    let solved = AtomicUsize::new(0);
    let mut stats = Counts::default();
    let mut found = Vec::new();
    thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::new();
        for _ in 0..plan.jobs.min(revisions.len()) {
            handles.push(scope.spawn(|| -> Result<_, String> {
                let mut total = Counts::default();
                let mut results = Vec::new();
                loop {
                    if plan.limit > 0 && solved.load(Ordering::Relaxed) >= plan.limit {
                        break;
                    }
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&revision) = revisions.get(idx) else {
                        break;
                    };
                    let start = Instant::now();
                    let seed = plan.seed.wrapping_add(idx * 7919) & 0x7fff_ffff;
                    let trial = solve(parent, revision, plan, seed, probes)?;
                    total.add(trial.stats);
                    if let Some(new) = trial.candidate {
                        solved.fetch_add(1, Ordering::Relaxed);
                        results.push((idx, trial.row, new, start.elapsed().as_secs_f64()));
                    }
                }
                Ok((total, results))
            }));
        }
        for handle in handles {
            let (total, mut results) = handle.join().map_err(|_| "copy worker failed")??;
            stats.add(total);
            found.append(&mut results);
        }
        Ok(())
    })?;
    found.sort_by_key(|x| x.0);
    let tested = next.load(Ordering::Relaxed).min(revisions.len());
    let mut rows = Vec::new();
    for (idx, mut row, new, seconds) in found {
        let draft = revisions[idx];
        let rev = draft.primary;
        row["before"] = json!(parent.score);
        row["parent"] = json!(parent.sha);
        row["sha"] = json!(new.sha);
        row["score"] = json!(new.score);
        row["revision"] = rev.json();
        if let Some(second) = draft.partner {
            row["partner"] = second.json();
        }
        row["seconds"] = json!(seconds);
        if let Some(db) = archive.as_deref_mut() {
            let action = match rev.edit {
                Edit::Contract { .. } => "Remove a copy and reprice its source",
                Edit::Split { .. } => "Stage a new copy for a consecutive run of users",
                Edit::Reprice { .. } => "Reprice an existing value",
                Edit::Exchange { .. } => "Exchange two overlapping partial sums for one dot",
            };
            let other = if pair {
                " while another value frees an overlapping slot"
            } else {
                ""
            };
            let note = format!(
                "{action}{other}. Repair overfull slots with {}-operation windows. Seed {}.",
                plan.width, plan.seed
            );
            let receipt = db.submit(&new.text, &parent.sha, LANE, &note, seconds)?;
            if receipt.score != new.score || receipt.sha != new.sha {
                return Err("archive score mismatch".into());
            }
            row["archive"] = json!({"seq":receipt.seq,"status":receipt.status});
        }
        let mut priced = None;
        if let Some(bounds) = plan.flow {
            let next = sutro_windows::experiment::reprice(&new, bounds, archive.as_deref_mut())?;
            if next.candidate.is_some() {
                priced = Some(next);
            } else {
                row["flow_check"] = next.row;
            }
        }
        rows.push(ResultStep {
            row,
            candidate: Some(new),
        });
        if let Some(next) = priced {
            rows.push(next);
        }
    }
    rows.push(ResultStep {
        candidate: None,
        row: json!({"mode":"copies","parent":parent.sha,
        "evaluated":tested,"successes":rows.len(),"stats":stats.json(),"plan":plan.json(),
        "tiers":tiers,"toll":toll,"probes":probes,"pair":pair,"seconds":begin.elapsed().as_secs_f64()}),
    });
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Args;
    use std::collections::BTreeMap;
    #[test]
    fn paired_copy_changes_preserve_symbols_and_charge_every_read() {
        let mut plan = Args::parse(std::iter::empty())
            .unwrap()
            .plan(false)
            .unwrap();
        plan.width = 28;
        plan.count = 512;
        plan.extra = -1;
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let parent = p.verify().unwrap() as i32;
        let profile = Profile::new(&p);
        let mut rng = Rng::new(141287);
        let drafts = pairs::select(&profile, &p, &plan, 8, 2, &mut rng);
        assert_eq!(drafts.len(), plan.count);
        let mut covered = [false; 3];
        for draft in drafts.iter().step_by(3) {
            let partner = draft.partner.unwrap();
            let (q, rev) = draft.materialize(&p);
            assert_eq!(
                q.verify().unwrap() as i32,
                parent + draft.primary.delta + partner.delta
            );
            assert_eq!(q.addresses().is_ok(), rev.congestion.is_none(), "{draft:?}");
            for edit in [draft.primary.edit, partner.edit] {
                covered[match edit {
                    Edit::Split { .. } => 0,
                    Edit::Contract { .. } => 1,
                    Edit::Reprice { .. } => 2,
                    Edit::Exchange { .. } => unreachable!(),
                }] = true;
            }
            if let Some((first, last, _)) = rev.congestion {
                for (lo, hi) in rev.windows(q.tiers.len(), plan.width, 4, &mut rng) {
                    assert!(lo < first && hi > last);
                }
            }
        }
        assert_eq!(covered, [true; 3]);
    }
    #[test]
    fn predicted_cost_and_pressure_match_materialized_traces() {
        let mut plan = Args::parse(std::iter::empty())
            .unwrap()
            .plan(false)
            .unwrap();
        plan.width = 46;
        plan.count = 0;
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let parent = p.verify().unwrap() as i32;
        for kind in ["split", "contract", "partial"] {
            plan.kind = kind.to_string();
            let variants = Profile::new(&p).revisions(&p, &plan, 10, 3, &mut Rng::new(442187));
            assert!(variants.len() > 30);
            for &rev in variants.iter().take(80) {
                let q = rev.materialize(&p);
                assert_eq!(q.verify().unwrap() as i32, parent + rev.delta);
                let mut events = BTreeMap::new();
                for ((start, stop, _), tier) in q.lives().into_iter().zip(&q.tiers) {
                    if *tier == rev.tier {
                        *events.entry(start + 512).or_insert(0i32) += 1;
                        *events.entry(stop + 512).or_insert(0) -= 1;
                    }
                }
                let mut live = 0;
                let mut bad = Vec::new();
                for t in 512..=q.tiers.len() {
                    live += events.get(&t).copied().unwrap_or_default();
                    if live > (2 * rev.tier - 1) as i32 {
                        bad.push(t)
                    }
                }
                let span = bad.first().copied().zip(bad.last().copied());
                assert_eq!(rev.congestion.map(|x| (x.0, x.1)), span, "{rev:?}");
                assert_eq!(q.addresses().is_ok(), bad.is_empty());
            }
        }
    }
}
