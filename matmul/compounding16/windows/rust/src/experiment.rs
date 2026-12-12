//! Native candidate selection, remote endpoint sampling and replay.
pub mod density;
mod rotate;
mod spread;
use crate::native::{self, Interval, Patch, Settings};
use crate::pack::{self, Candidate};
use crate::rng::Rng;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashSet};
use std::time::Instant;
use sutro16::{Archive, Code, Program};

pub const LANE: &str = "rust_windows";
pub const UP: &str = "0,1,55,1,SPAN,0,0,0,0,0,0,0,0,9,6,9,1,2,2";
pub const DOWN: &str = "0,1,55,1,SPAN,0,0,0,0,0,0,0,0,7,6,6,1,2,2";
pub type Phase = (usize, usize, usize);
#[derive(Clone, Debug)]
pub struct Plan {
    pub seed: usize,
    pub width: usize,
    pub budget: usize,
    pub jobs: usize,
    pub stride: usize,
    pub offset: usize,
    pub stop: usize,
    pub limit: usize,
    pub extra: i32,
    pub jitter: usize,
    pub policy: String,
    pub chain: bool,
    pub spread: bool,
    pub uphill_only: bool,
    pub kind: String,
    pub distance: usize,
    pub remote_only: bool,
    pub repair: Vec<Phase>,
    pub repair_policy: String,
    pub count: usize,
    pub paired_radius: usize,
    pub flow: Option<Phase>,
    pub rotate: usize,
    pub focus: Vec<Interval>,
    pub follow: Vec<Phase>,
}
impl Plan {
    pub fn json(&self) -> Value {
        json!({"seed":self.seed,"width":self.width,"budget":self.budget,"jobs":self.jobs,
        "stride":self.stride,"offset":self.offset,"stop":self.stop,"limit":self.limit,"extra":self.extra,
        "jitter":self.jitter,"policy":self.policy,"chain":self.chain,"spread":self.spread,"uphill_only":self.uphill_only,
        "kind":self.kind,"distance":self.distance,"remote_only":self.remote_only,"repair":self.repair,
        "repair_policy":self.repair_policy,"count":self.count,"paired_radius":self.paired_radius,
        "flow":self.flow,"rotate":self.rotate,"focus":self.focus,"follow":self.follow})
    }
}

// One point list per start. Endpoints outside the edited interval are
// relevant even when there are no other changes close to that interval.
fn endpoints(p: &Program, patches: &[Patch], kind: &str, distance: usize) -> Vec<Vec<usize>> {
    let n = p.tiers.len();
    let mut uses = vec![Vec::new(); n];
    for (i, o) in p.ops.iter().enumerate() {
        uses[o.a].push(512 + i);
        if o.code != Code::Copy {
            uses[o.b].push(512 + i)
        }
    }
    let mut result = vec![Vec::new(); n];
    for q in patches {
        let changes = q
            .incoming
            .iter()
            .map(|x| x.0)
            .chain(q.ops.iter().filter_map(|row| {
                let v = row[0] as usize;
                (v < n && row[4] as usize != p.tiers[v]).then_some(v)
            }));
        let dst = &mut result[q.lo];
        for v in changes {
            let raw = v < 512 || p.ops[v - 512].code == Code::Copy;
            if (kind == "input" && !raw) || (kind == "sum" && raw) {
                continue;
            }
            if v >= 512 && v < q.lo && q.lo - v >= distance {
                dst.push(v)
            }
            for &x in &uses[v] {
                if (x < q.lo && q.lo - x >= distance) || (x >= q.hi && x - q.hi >= distance) {
                    dst.push(x)
                }
            }
        }
        dst.sort_unstable();
        dst.dedup();
    }
    result
}
fn remap(p: &Program, q: &Program, anchors: &mut BTreeSet<usize>) {
    let locate = |x: &Program| {
        x.ops
            .iter()
            .enumerate()
            .filter_map(|(i, o)| (o.code != Code::Copy).then_some(i + 512))
            .collect::<Vec<_>>()
    };
    let old = locate(p);
    let new = locate(q);
    assert_eq!(old.len(), new.len());
    *anchors = anchors
        .iter()
        .map(|&v| new[old.partition_point(|&x| x < v).min(new.len() - 1)])
        .collect();
}
fn starts(
    p: &Program,
    anchors: &BTreeSet<usize>,
    width: usize,
    count: usize,
    rng: &mut Rng,
) -> Vec<Interval> {
    let mut order = anchors.iter().copied().collect::<Vec<_>>();
    let mut result = Vec::new();
    let mut seen = HashSet::new();
    for _ in 0..8 {
        rng.shuffle(&mut order);
        for &v in &order {
            let l = (v - rng.below(width)).clamp(512, p.tiers.len() - width);
            if seen.insert(l) {
                result.push((l, l + width));
            }
            if result.len() == count {
                return result;
            }
        }
    }
    result
}
fn cuts(p: &Program) -> Vec<usize> {
    let mut roots = (0..p.tiers.len()).collect::<Vec<_>>();
    let mut events = Vec::new();
    for (i, op) in p.ops.iter().enumerate() {
        if op.code == Code::Copy {
            roots[i + 512] = roots[op.a];
        }
        if op.code == Code::Mul {
            let raw = roots[op.a].min(roots[op.b]);
            events.push((i + 512, raw % 16 / 2));
        }
    }
    let mut answer = Vec::new();
    for i in 5..events.len().saturating_sub(5) {
        let (position, k) = events[i];
        if k != events[i - 1].1
            && events[i..i + 5].iter().filter(|x| x.1 == k).count() >= 4
            && events[i - 5..i].iter().filter(|x| x.1 == k).count() <= 1
        {
            answer.push(position)
        }
    }
    answer
}

pub struct ResultStep {
    pub row: Value,
    pub candidate: Option<Candidate>,
}

/// Check a fixed-graph assignment after archiving the original window
/// child. Any further saving receives a separate replay and parent edge.
pub fn reprice(
    parent: &Candidate,
    bounds: Phase,
    archive: Option<&mut Archive>,
) -> Result<ResultStep, String> {
    let start = Instant::now();
    let (first, last, width) = bounds;
    let mut p = parent.program.clone();
    let stats = sutro16::flow::improve(&mut p, first, last, width)?;
    let mut row = json!({"mode":"flow","parent":parent.sha,"before":parent.score,"bounds":bounds,
        "edits":stats.edits,"savings":stats.savings,"pairs":stats.pairs,"scanned":stats.scanned,
        "seconds":start.elapsed().as_secs_f64()});
    if stats.savings == 0 {
        return Ok(ResultStep {
            row,
            candidate: None,
        });
    }
    let new = Candidate::parse(p.emit()?)?;
    if new.program != p || new.score + stats.savings != parent.score {
        return Err("flow assignment or score diverged on replay".into());
    }
    row["sha"] = json!(new.sha);
    row["score"] = json!(new.score);
    if let Some(db) = archive {
        let receipt=db.submit(&new.text,&parent.sha,LANE,
            &format!("Reassign intervals between tiers {first} through {last} after a window rewrite. Maximum gap {width}."),
            start.elapsed().as_secs_f64())?;
        if receipt.sha != new.sha || receipt.score != new.score {
            return Err("flow archive mismatch".into());
        }
        row["archive"] =
            json!({"seq":receipt.seq,"status":receipt.status,"verify_seconds":receipt.verify_s});
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(ResultStep {
        row,
        candidate: Some(new),
    })
}

pub fn expand(
    parent: &Candidate,
    plan: &Plan,
    archive: Option<&mut Archive>,
) -> Result<Vec<ResultStep>, String> {
    expand_one(parent, plan, archive, &mut Vec::new(), 0)
}

/// Reuse one pool of physical edits for several packs. Each sibling has
/// its own deterministic tie stream, parent, exact replay and repair search.
pub fn siblings(
    parent: &Candidate,
    plan: &Plan,
    mut archive: Option<&mut Archive>,
    branches: usize,
    recompute: bool,
) -> Result<Vec<ResultStep>, String> {
    if branches == 0 || !plan.spread {
        return Err("spread expects at least one sibling".into());
    }
    let alternatives = ["order", "fees", "edges", "boundary", "both", "remote"]
        .into_iter()
        .filter(|&kind| kind != plan.kind)
        .collect::<Vec<_>>();
    let mut pool = Vec::new();
    let mut rows = Vec::new();
    for branch in 0..branches {
        if recompute {
            pool.clear();
        }
        let mut variant = plan.clone();
        if branch > 0 {
            variant.kind = alternatives[(branch - 1) % alternatives.len()].to_owned();
        }
        rows.extend(expand_one(
            parent,
            &variant,
            archive.as_deref_mut(),
            &mut pool,
            branch,
        )?);
    }
    Ok(rows)
}
fn expand_one(
    parent: &Candidate,
    plan: &Plan,
    mut archive: Option<&mut Archive>,
    pool: &mut Vec<Patch>,
    branch: usize,
) -> Result<Vec<ResultStep>, String> {
    let started = Instant::now();
    let mut rng = Rng::new(plan.seed as u64);
    let mut anchors = BTreeSet::new();
    let mut hot = BTreeSet::<usize>::new();
    let mut rows: Vec<ResultStep> = Vec::new();
    let mut current = parent;
    let mut phases = vec![(plan.width, plan.budget, plan.count)];
    if plan.chain {
        phases.extend(&plan.repair)
    }
    let follow_at = phases.len();
    phases.extend(&plan.follow);
    for (step, (width, budget, count)) in phases.into_iter().enumerate() {
        let start = Instant::now();
        let p = &current.program;
        if !(4..=256).contains(&width) || plan.stride == 0 || width > p.ops.len() {
            return Err("unsupported window width or stride".into());
        }
        let mut windows;
        if step == 0 {
            let offset = if plan.chain {
                rng.below(plan.stride)
            } else {
                plan.offset
            };
            let stop = p.tiers.len() - width + 1;
            let stop = if plan.stop == 0 {
                stop
            } else {
                stop.min(plan.stop)
            };
            windows = (512usize.saturating_add(offset)..stop)
                .step_by(plan.stride)
                .map(|l| (l, l + width))
                .collect::<Vec<_>>();
            if !plan.focus.is_empty() {
                windows.retain(|&(l, r)| {
                    plan.focus
                        .iter()
                        .any(|&(a, b)| (a..=b).contains(&((l + r) / 2)))
                });
            }
            if plan.paired_radius > 0 {
                let key = cuts(p);
                windows.retain(|&(l, r)| {
                    key.iter()
                        .any(|&v| v.abs_diff((l + r) / 2) <= plan.paired_radius)
                });
            }
            rng.shuffle(&mut windows);
            if count != 0 && !plan.chain && plan.kind == "dense" {
                windows = density::pick(p, windows, count, &mut rng);
            } else if count != 0 {
                windows.truncate(count)
            }
        } else if step >= follow_at {
            let mut selected = BTreeSet::new();
            for &v in &hot {
                let center = v.saturating_sub(width / 2);
                let first = 512.max(center.saturating_sub(count));
                let last = (p.tiers.len() - width).min(center.saturating_add(count));
                selected.extend(first..=last);
            }
            windows = selected.into_iter().map(|l| (l, l + width)).collect();
        } else if plan.spread && plan.kind == "dense" {
            let pool = starts(p, &anchors, width, count.saturating_mul(6), &mut rng);
            windows = density::pick(p, pool, count, &mut rng);
        } else {
            windows = starts(p, &anchors, width, count, &mut rng);
        }
        if windows.is_empty() {
            break;
        }
        let reused = branch > 0 && step == 0 && !pool.is_empty();
        let note = if step >= follow_at {
            format!("Check {width}-operation windows near recent savings")
        } else if step != 0 && plan.spread && plan.kind == "dense" {
            format!("Repair {width}-operation windows with repeated input reads and expensive sums")
        } else if step != 0 && plan.spread && plan.kind == "cluster" {
            format!("Repair {width}-operation windows where products now reuse an input sooner")
        } else if step != 0 && plan.spread && plan.kind == "remote" {
            format!("Repair {width}-operation windows near repriced exterior values")
        } else if step != 0 && plan.spread && plan.kind == "fees" {
            format!("Repair {width}-operation windows near repriced products")
        } else if step != 0 && plan.spread {
            format!("Repair {width}-operation windows near changed product orders")
        } else if step != 0 {
            format!("Repair {width}-operation windows near changed lifetime endpoints")
        } else if plan.spread {
            let goal = match plan.kind.as_str() {
                "fees" => "changes in product fees",
                "edges" => "changes in adjacent products",
                "pairs" => "crossings between paired inner indices",
                "boundary" => "changes in boundary prices",
                "cluster" => "shorter gaps between products that share an input",
                "remote" => "the number of distant lifetime changes",
                _ => "product displacement",
            };
            format!("Rank {width}-operation rewrites by savings and {goal}")
        } else if plan.uphill_only {
            format!("Explore costlier {width}-operation rewrites that change distant reads")
        } else if plan.chain {
            format!("Explore {width}-operation rewrites that change distant reads")
        } else if plan.kind == "dense" && count > 0 {
            format!("Rank {width}-operation windows by repeated input uses and sum prices")
        } else if plan.paired_radius > 0 {
            format!(
                "Match storage near changes of paired inner indices in {width}-operation windows"
            )
        } else {
            format!("Rebuild {width}-operation windows and verify the combined assignment")
        };
        if let Some(db) = archive.as_deref_mut() {
            let description = if reused {
                format!("{note}. Reuse {} offers from the same parent.", pool.len())
            } else {
                format!(
                    "{note}. Rust selected {} starts with a budget of {budget} states each.",
                    windows.len()
                )
            };
            db.brief(LANE, "active", &description, Some(&current.sha))?;
        }
        let policy = if step > 0 {
            &plan.repair_policy
        } else {
            &plan.policy
        };
        let cfg = Settings {
            budget,
            extra: if step > 0 { -1 } else { plan.extra },
            jitter: if step > 0 { 0 } else { plan.jitter },
            seed: if plan.chain {
                rng.below(10_000_000)
            } else {
                plan.seed
            },
            policy: policy.replace("SPAN", &(width - 3).min(20).to_string()),
        };
        let queue = Instant::now();
        let mut current_offers = Vec::new();
        if branch > 0 && step == 0 {
            rng = Rng::new(
                (plan.seed as u64).wrapping_add(0x5badf00du64.wrapping_mul(branch as u64)),
            );
        }
        let stats = if reused {
            native::Counts::default()
        } else {
            let (new, stats) = native::search(p, &windows, &cfg, plan.jobs)?;
            if step == 0 {
                *pool = new;
            } else {
                current_offers = new;
            }
            stats
        };
        let offers = if step == 0 {
            pool.as_slice()
        } else {
            current_offers.as_slice()
        };
        let queue_time = queue.elapsed().as_secs_f64();
        let points = if step == 0 && plan.chain && (!plan.spread || plan.kind == "remote") {
            endpoints(p, offers, &plan.kind, plan.distance)
        } else {
            Vec::new()
        };
        let eligible = offers.iter().filter(|q| {
            points.is_empty()
                || q.saved() > 0
                || (!points[q.lo].is_empty() && (!plan.uphill_only || q.saved() < 0))
        });
        let eligible_count = eligible.clone().count();
        let chosen = if step == 0 && plan.spread {
            spread::select(p, offers, plan, &mut rng, &points)
        } else {
            pack::select(eligible, &mut rng, if step == 0 { plan.limit } else { 0 })
        };
        let mut row = json!({"step":step,"width":width,"parent":current.sha,"before":current.score,
            "settings":cfg.json(),"stats":stats.json(),"eligible":eligible_count,"branch":branch,"reused":reused,
            "queue_seconds":queue_time,"plan":plan.json()});
        let mut candidate = None;
        if !chosen.is_empty() {
            let (new, chosen) = pack::compatible(p, chosen)?;
            row["pack"] = json!(
                chosen
                    .iter()
                    .map(|q| (q.lo, q.hi, q.saved()))
                    .collect::<Vec<_>>()
            );
            row["score"] = json!(new.score);
            row["sha"] = json!(new.sha);
            if !plan.follow.is_empty() {
                hot.extend(
                    chosen
                        .iter()
                        .filter(|q| q.saved() > 0)
                        .map(|q| (q.lo + q.hi) / 2),
                );
                if !hot.is_empty() {
                    remap(p, &new.program, &mut hot);
                }
                row["recent"] = json!(hot);
            }
            if plan.spread && step == 0 {
                let (positions, changed, pairs) = spread::anchors(p, &new.program, &plan.kind);
                anchors = positions;
                row["changed_products"] = json!(changed);
                row["changed_pairs"] = json!(pairs);
                if plan.kind == "remote" {
                    if plan.remote_only {
                        anchors.clear();
                    }
                    let mut remote = BTreeSet::new();
                    for q in &chosen {
                        remote.extend(points[q.lo].iter().copied());
                    }
                    remap(p, &new.program, &mut remote);
                    row["remote_count"] = json!(remote.len());
                    anchors.extend(remote);
                }
                if plan.kind == "boundary" || anchors.is_empty() {
                    let mut edges = BTreeSet::new();
                    for q in &chosen {
                        edges.extend([q.lo, q.hi - 1]);
                    }
                    remap(p, &new.program, &mut edges);
                    anchors.extend(edges);
                }
                row["anchors"] = json!(anchors);
            } else if plan.chain {
                for q in &chosen {
                    if step == 0 {
                        anchors.extend(points[q.lo].iter().copied())
                    }
                    if step > 0 || !plan.remote_only {
                        anchors.extend([q.lo, q.hi - 1]);
                    }
                }
                remap(p, &new.program, &mut anchors);
                row["anchors"] = json!(anchors);
            }
            if let Some(db) = archive.as_deref_mut() {
                let n = chosen.len();
                let noun = if n == 1 { "change" } else { "changes" };
                let part = if branch > 0 {
                    format!(" Branch {branch}.")
                } else {
                    String::new()
                };
                let receipt = db.submit(
                    &new.text,
                    &current.sha,
                    LANE,
                    &format!("{note}. Applied {n} {noun}. Seed {}.{part}", plan.seed),
                    start.elapsed().as_secs_f64(),
                )?;
                if receipt.sha != new.sha || receipt.score != new.score {
                    return Err("archive verification mismatch".into());
                }
                row["archive"] = json!({"seq":receipt.seq,"status":receipt.status,"verify_seconds":receipt.verify_s});
            }
            candidate = Some(new);
        }
        let empty = candidate.is_none();
        row["seconds"] = json!(start.elapsed().as_secs_f64());
        row["elapsed"] = json!(started.elapsed().as_secs_f64());
        let mut priced = None;
        if let (Some(bounds), Some(origin)) = (plan.flow, &candidate) {
            let mut next = reprice(origin, bounds, archive.as_deref_mut())?;
            if let Some(child) = &next.candidate {
                rotate::mark(&origin.program, &child.program, &mut anchors);
                next.row["branch"] = json!(branch);
                next.row["after_step"] = json!(step);
                priced = Some(next);
            } else {
                row["flow_check"] = next.row;
            }
        }
        let mut rotated = None;
        if step == 0
            && plan.rotate > 0
            && let Some(origin) = priced
                .as_ref()
                .and_then(|next| next.candidate.as_ref())
                .or(candidate.as_ref())
        {
            rotated = rotate::run(
                p,
                origin,
                plan,
                branch,
                archive.as_deref_mut(),
                &mut anchors,
            )?;
        }
        rows.push(ResultStep { row, candidate });
        if let Some(next) = priced {
            rows.push(next);
        }
        if let Some(next) = rotated {
            rows.push(next);
        }
        if step == 0 && empty {
            break;
        }
        current = rows
            .iter()
            .rev()
            .find_map(|r| r.candidate.as_ref())
            .unwrap_or(parent);
    }
    Ok(rows)
}
