//! Reoptimize the changed product sites with independent, bounded window
//! synthesis. Identify products by input and output, so that added or removed
//! copies cannot make the anchors stale after a successful pass.
use super::{store, CandidateRun, Settings, LANE};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Program};
use sutro_schedule16::ties::Ties;
use sutro_windows::{
    native::{self, Interval},
    pack,
    rng::Rng,
};

#[derive(Default)]
struct Targets {
    // Each raw has exactly 16 consumers in distinct output rows or columns.
    lanes: Vec<u16>,
    paid: Vec<usize>,
}
impl Targets {
    fn new(report: &Value) -> Result<Self, String> {
        let mut lanes = vec![0u16; 512];
        let mut paid = Vec::new();
        for event in report["events"].as_array().ok_or("missing events")? {
            let raw = event["shared"].as_u64().ok_or("missing input")? as usize;
            let other = event["partner"].as_u64().map(|n| n as usize);
            for (j, dot) in event["dots"]
                .as_array()
                .ok_or("missing dots")?
                .iter()
                .enumerate()
            {
                let raw = event["roots"]
                    .get(j)
                    .and_then(|x| x.as_u64())
                    .map_or(raw, |x| x as usize);
                let dot = dot.as_u64().ok_or("bad dot")? as usize;
                if dot >= 256 || raw >= 512 || other.is_some_and(|x| x >= 512) {
                    return Err("target is outside the matrix".into());
                }
                let lane = if raw < 256 { dot % 16 } else { dot / 16 };
                lanes[raw] |= 1 << lane;
                if let Some(other) = other {
                    lanes[other] |= 1 << lane;
                }
                if event["gain"].as_i64().is_some_and(|g| g < 0) {
                    for input in std::iter::once(raw).chain(other) {
                        let k = if input < 256 {
                            input % 16
                        } else {
                            (input - 256) / 16
                        };
                        paid.push(dot * 16 + k);
                    }
                }
            }
        }
        paid.sort_unstable();
        paid.dedup();
        Ok(Self { lanes, paid })
    }
    fn marks(&self, p: &Program) -> Vec<Vec<usize>> {
        let n = p.tiers.len();
        let mut raw = (0..n).collect::<Vec<_>>();
        let mut use_at = vec![0; n];
        let mut marks = vec![vec![]; 4];
        for (i, op) in p.ops.iter().enumerate() {
            let v = 512 + i;
            use_at[op.a] = v;
            use_at[op.b] = v;
            match op.code {
                Code::Copy => raw[v] = raw[op.a],
                Code::Add => (),
                Code::Mul => {
                    let x = raw[op.a];
                    let y = raw[op.b];
                    let (a, b) = (x.min(y), x.max(y));
                    if self.lanes[a] & (1 << (b % 16)) != 0 || self.lanes[b] & (1 << (a / 16)) != 0
                    {
                        marks[0].push(v);
                    }
                }
            }
        }
        for i in 0..marks[0].len() {
            let v = marks[0][i];
            let op = p.ops[v - 512];
            for mut u in [op.a, op.b] {
                if u >= 512 {
                    marks[1].push(u);
                }
                for _ in 0..3 {
                    if use_at[u] != 0 {
                        marks[2].push(use_at[u]);
                    }
                    if u < 512 {
                        break;
                    }
                    u = p.ops[u - 512].a;
                    if u >= 512 {
                        marks[3].push(u);
                    }
                }
            }
            let mut u = use_at[v];
            for j in [1, 2, 3] {
                if u == 0 {
                    break;
                }
                marks[j].push(u);
                u = use_at[u];
            }
        }
        marks
    }

    fn windows(&self, p: &Program, w: usize, limit: usize, seed: u32) -> Vec<Interval> {
        let n = p.tiers.len();
        let mut rng = Ties::new(seed);
        let mut starts = Vec::new();
        let mut seen = vec![false; n];
        let mut marks = self.marks(p);
        for lane in &mut marks {
            lane.sort_unstable();
            lane.dedup();
            rng.shuffle(lane);
        }
        for radius in [w / 4, w / 7, w / 12, 0, 0] {
            for group in &marks {
                for &v in group {
                    let s = v.saturating_sub(rng.below(w)).clamp(512, n - w);
                    if seen[s.saturating_sub(radius)..=s + radius].contains(&true) {
                        continue;
                    }
                    seen[s] = true;
                    starts.push((s, s + w));
                    if starts.len() == limit {
                        return starts;
                    }
                }
            }
        }
        starts
    }
}

pub(super) fn polish(
    cfg: &Settings,
    stem: &Path,
    original: &str,
    candidate: &mut CandidateRun,
    seed: u32,
    mut archive: Option<&mut Archive>,
) -> Result<(), String> {
    let Some(text) = &mut candidate.ir else {
        return Ok(());
    };
    let targets =
        if cfg.repair_focus == 0 || candidate.report["spent"].as_i64().is_some_and(|v| v > 0) {
            Some(Targets::new(&candidate.report)?)
        } else {
            None
        };
    let old = if cfg.repair_focus == 0 {
        vec![]
    } else {
        charges(&Program::parse(original)?)?
    };
    let mut p = Program::parse(text)?;
    let mut repairs = vec![];
    let mut allowance = cfg.stage_spend;
    let mut paid = targets.as_ref().map_or_else(Vec::new, |q| q.paid.clone());
    if !paid.is_empty() {
        candidate.report["paid_products"] = json!(paid);
    }
    for (pass, &w) in cfg.stage.iter().chain(&cfg.repair).enumerate() {
        let stage = pass < cfg.stage.len();
        let limit = if stage {
            cfg.stage_limit
        } else {
            cfg.repair_limit
        };
        let tick = Instant::now();
        if w == 0 || w > p.ops.len() {
            return Err("invalid repair width".into());
        }
        let seed = seed.wrapping_add(127 * pass as u32) & 0x7fff_ffff;
        let mut intervals = if cfg.repair_focus == 0 {
            targets.as_ref().unwrap().windows(&p, w, limit, seed)
        } else {
            focus(&old, &p, w, limit, seed, cfg.repair_focus)?
        };
        if !stage && !paid.is_empty() {
            intervals = cover_paid(&p, &paid, &intervals, w, limit, seed)?;
        }
        let policy = if stage {
            &cfg.stage_policy
        } else {
            &cfg.repair_policy
        }
        .replace("SPAN", &w.saturating_sub(2).min(18).to_string());
        let settings = native::Settings {
            budget: if stage {
                cfg.stage_budget
            } else {
                cfg.repair_budget
            },
            seed: seed as usize,
            jitter: if stage { cfg.stage_jitter } else { 0 },
            extra: if stage { i32::from(allowance > 0) } else { -1 },
            policy,
        };
        let parent = sha256(text);
        let (offers, counts) = native::search(&p, &intervals, &settings, 1)?;
        let mut chosen = pack::select(offers.iter(), &mut Rng::new(seed as u64), 0);
        if stage && cfg.stage_keep > 0 {
            let mut rng = Ties::new(seed);
            let mut ranked = Vec::new();
            for offer in offers.iter().filter(|q| q.saved() <= 0) {
                let distance = excursion(&p, offer)?;
                if distance != 0 {
                    ranked.push((distance * (1 + rng.below(4)), rng.tie(), offer));
                }
            }
            ranked.sort_unstable_by_key(|r| std::cmp::Reverse((r.0, r.1)));
            let max = chosen.len() + cfg.stage_keep;
            let mut left = allowance;
            for (_, _, q) in ranked {
                let charge = (-q.saved()) as usize;
                if charge <= left && chosen.iter().all(|p| p.hi <= q.lo || p.lo >= q.hi) {
                    left -= charge;
                    chosen.push(q);
                }
                if chosen.len() >= max {
                    break;
                }
            }
        }
        let mut report = json!({"stage":stage,"width":w, "settings":settings.json(), "counts":counts.json(),
                            "before":p.score(), "parent":parent});
        if !chosen.is_empty() {
            let (q, selected) = pack::compatible(&p, chosen)?;
            let seconds = tick.elapsed().as_secs_f64();
            if (stage && q.score > p.score() + allowance) || (!stage && q.score >= p.score()) {
                return Err("unexpected repair score".into());
            }
            if stage && allowance > 0 {
                let before = charges(&p)?;
                for patch in selected.iter().filter(|q| q.saved() < 0) {
                    allowance -= (-patch.saved()) as usize;
                    for (i, cost) in before.iter().enumerate() {
                        if (patch.lo..patch.hi).contains(&cost.id) {
                            paid.push(i);
                        }
                    }
                }
            }
            let sha = sha256(&q.text);
            let name = stem.with_extension(format!("repair-{pass:02}.ir"));
            store(name, &q.text)?;
            report["child"] = json!(sha);
            report["choices"] = json!(selected
                .iter()
                .map(|m| (m.lo, m.hi, m.saved()))
                .collect::<Vec<_>>());
            if let Some(arc) = archive.as_deref_mut() {
                let focus = match cfg.repair_focus {
                    0 => "near the exchanged products and their input copies",
                    1 => "where individual product or reduction costs rose",
                    2 => "where total local read cost rose",
                    3 => "where input costs rose",
                    5 => "where the product order changed",
                    6 => "where movements crossed an inner-index pair boundary",
                    7 => "at costly changes to input access order",
                    _ => "where reduction or product signatures changed",
                };
                let action = if stage {
                    "Redistribute read cost within"
                } else {
                    "Repair"
                };
                let note = format!(
                    "{action} {} of {} width-{w} regions {focus}. Seed {seed}.",
                    selected.len(),
                    intervals.len()
                );
                let r = arc.submit(&q.text, &parent, LANE, &note, seconds)?;
                if r.sha != sha || r.score != q.score {
                    return Err("repair receipt mismatch".into());
                }
                report["receipt"] =
                    json!({"seq":r.seq,"status":r.status,"score":r.score,"sha":r.sha});
                println!(
                    "{} repair {pass} {} {} {}",
                    cfg.tag,
                    r.status,
                    r.score,
                    &r.sha[..16]
                );
            }
            p = q.program;
            *text = q.text;
        }
        report["elapsed"] = json!(tick.elapsed().as_secs_f64());
        report["score"] = json!(p.score());
        repairs.push(report);
    }
    candidate.report["repairs"] = json!(repairs);
    candidate.report["stage_spent"] = json!(cfg.stage_spend - allowance);
    candidate.report["final_score"] = json!(p.score());
    candidate.report["final_child"] = json!(sha256(text));
    Ok(())
}

#[derive(Default, Clone, Copy)]
struct Charge {
    id: usize,
    cost: i32,
    inputs: i32,
    shape: (u32, usize, usize),
}

/// A product pays the reads of both inputs, plus the cost of the copies that
/// were created en route and have not already been paid for. Every arithmetic
/// result pays for exactly one eventual read. Products match by inner index.
/// Within an output, additions match in time order even after reassociation.
fn charges(p: &Program) -> Result<Vec<Charge>, String> {
    let tags = p.tags()?;
    let mut setup = vec![0; p.tiers.len()];
    let mut rank = [0usize; 256];
    let mut costs = vec![Charge::default(); 7936];
    for (i, op) in p.ops.iter().enumerate() {
        let v = 512 + i;
        let a = p.tiers[op.a];
        let b = p.tiers[op.b];
        let tag = tags[v];
        let dot = (tag >> 16) as usize;
        let (index, inputs) = match op.code {
            Code::Copy => {
                setup[v] = setup[op.a] + a;
                setup[op.a] = 0;
                continue;
            }
            Code::Mul => {
                let x = a + b + setup[op.a] + setup[op.b];
                setup[op.a] = 0;
                setup[op.b] = 0;
                (dot * 16 + tag.trailing_zeros() as usize, x as i32)
            }
            Code::Add => {
                if rank[dot] >= 15 {
                    return Err("too many additions".into());
                }
                rank[dot] += 1;
                (4096 + dot * 15 + rank[dot] - 1, 0)
            }
        };
        let cost = inputs + p.tiers[v] as i32;
        costs[index] = Charge {
            id: v,
            inputs,
            cost,
            shape: (tag, a.min(b), a.max(b)),
        };
    }
    if costs.iter().any(|q| q.id == 0)
        || costs.iter().map(|q| q.cost).sum::<i32>() != p.score() as i32
    {
        return Err("unmatched arithmetic costs".into());
    }
    Ok(costs)
}
fn focus(
    old: &[Charge],
    p: &Program,
    w: usize,
    limit: usize,
    seed: u32,
    mode: usize,
) -> Result<Vec<Interval>, String> {
    let current = charges(p)?;
    let n = p.tiers.len();
    let mut difference = vec![0; n + 1];
    let mut priority = vec![0; n + 1];
    let mut movement = vec![0; 4096];
    if mode >= 5 {
        let order = |q: &[Charge]| {
            let mut ids: Vec<_> = (0..4096).collect();
            ids.sort_unstable_by_key(|&j| q[j].id);
            ids
        };
        let before = order(old);
        let after = order(&current);
        let mut rank = vec![0; 4096];
        for (r, &j) in before.iter().enumerate() {
            rank[j] = r;
        }
        for (r, &j) in after.iter().enumerate() {
            let displaced = r.abs_diff(rank[j]) as i32;
            let block = |i: usize| (i % 16) / 2;
            let crossed = if rank[j] < r {
                &before[rank[j] + 1..=r]
            } else {
                &before[r..rank[j]]
            };
            let stops = crossed.iter().filter(|&&q| block(q) != block(j)).count() as i32;
            movement[j] = match mode {
                5 => displaced,
                6 => 4 * stops + displaced,
                _ => displaced * (current[j].inputs - old[j].inputs).max(0),
            };
        }
    }
    for (idx, (a, b)) in old.iter().zip(current).enumerate() {
        let diff = if mode == 3 {
            b.inputs - a.inputs
        } else {
            b.cost - a.cost
        };
        let changed = i32::from(a.shape != b.shape || a.inputs != b.inputs || a.cost != b.cost);
        difference[b.id + 1] = diff;
        priority[b.id + 1] = match mode {
            4 => changed,
            5..=7 => changed + movement.get(idx).copied().unwrap_or(0) * 4,
            _ => changed + diff.max(0) * 6,
        };
    }
    for i in 512..n {
        difference[i + 1] += difference[i];
        priority[i + 1] += priority[i];
    }
    let mut rng = Ties::new(seed);
    let mut ranks = Vec::new();
    for lo in 512..=n - w {
        let hi = lo + w;
        let delta = difference[hi] - difference[lo];
        let score = priority[hi] - priority[lo];
        if score <= 0 {
            continue;
        }
        // Weight a cost increase in the interior more than one at the edge,
        // keeping a variety of start offsets around the same anchor.
        let margin = w / 4;
        let center = priority[hi - margin] - priority[lo + margin];
        let value = match mode {
            2 => score + 30 * delta.max(0) + center / 2,
            _ => score + center + delta.max(0),
        };
        ranks.push((value * (1 + rng.below(5) as i32), rng.tie(), lo));
    }
    ranks.sort_unstable_by(|a, b| b.cmp(a));
    let mut intervals = vec![];
    let mut used = vec![false; n];
    for radius in [w / 4, w / 10, 0] {
        for &(_, _, lo) in &ranks {
            if used[lo.saturating_sub(radius)..=lo + radius].contains(&true) {
                continue;
            }
            intervals.push((lo, lo + w));
            used[lo] = true;
            if intervals.len() == limit {
                return Ok(intervals);
            }
        }
    }
    Ok(intervals)
}

/// Rank tied local rewrites by the area between the old and new cumulative
/// read-cost curves. Sampling both curves at the same fractional progress
/// avoids favoring a longer schedule purely for having more steps.
fn excursion(p: &Program, q: &native::Patch) -> Result<usize, String> {
    let mut old = vec![0usize];
    for op in &p.ops[q.lo - 512..q.hi - 512] {
        let charge = p.tiers[op.a]
            + if op.code == Code::Copy {
                0
            } else {
                p.tiers[op.b]
            };
        old.push(old.last().unwrap() + charge);
    }
    let mut new = vec![0usize];
    let mut known = q.incoming.clone();
    for &[id, kind, a, b, z] in &q.ops {
        let get = |v: i32| -> Result<usize, String> {
            let v = v as usize;
            known
                .iter()
                .rev()
                .find(|q| q.0 == v)
                .map(|q| q.1)
                .or_else(|| p.tiers.get(v).copied())
                .ok_or_else(|| "unknown patch input".into())
        };
        let charge = get(a)? + if kind == 0 { 0 } else { get(b)? };
        new.push(new.last().unwrap() + charge);
        known.push((id as usize, z as usize));
    }
    let samples = (new.len() - 1).max(old.len() - 1);
    let mut value = 0;
    for j in 1..=samples {
        value += old[j * (old.len() - 1) / samples].abs_diff(new[j * (new.len() - 1) / samples]);
    }
    Ok(value)
}

/// Reserve part of the next search for regions where the last stage
/// deliberately raised the price. Follow arithmetic identities across
/// subsequent renumbering and changes in copy count.
fn cover_paid(
    p: &Program,
    paid: &[usize],
    ordinary: &[Interval],
    w: usize,
    limit: usize,
    seed: u32,
) -> Result<Vec<Interval>, String> {
    let current = charges(p)?;
    let mut anchors: Vec<_> = paid.iter().map(|&i| current[i].id).collect();
    let mut rng = Ties::new(seed);
    let mut out = Vec::new();
    let mut seen = vec![false; p.tiers.len()];
    let count = (limit / 3).max(1);
    let rounds = count.div_ceil(anchors.len().max(1)).clamp(4, w.max(4));
    'fill: for _ in 0..rounds {
        rng.shuffle(&mut anchors);
        for &id in &anchors {
            let lo = id
                .saturating_sub(rng.below(w))
                .clamp(512, p.tiers.len() - w);
            if seen[lo] {
                continue;
            }
            seen[lo] = true;
            out.push((lo, lo + w));
            if out.len() >= count {
                break 'fill;
            }
        }
    }
    for &(lo, hi) in ordinary {
        if out.len() >= limit {
            break;
        }
        if !seen[lo] {
            out.push((lo, hi));
            seen[lo] = true;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identify_expensive_products() {
        let selected = Targets::new(&json!({"events":[
            {"shared":301,"dots":[189,221],"gain":-1},
            {"shared":0,"partner":1,"dots":[0,1],"gain":-2},
            {"shared":301,"dots":[13,29],"gain":0}
        ]}))
        .unwrap();
        assert_eq!(
            selected.paid,
            vec![0, 1, 16, 17, 189 * 16 + 2, 221 * 16 + 2]
        );
    }
    #[test]
    fn unchanged_prefix_has_zero_distance() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let mut ops = Vec::new();
        for (i, op) in p.ops.iter().take(17).enumerate() {
            let code = match op.code {
                Code::Copy => 0,
                Code::Mul => 1,
                Code::Add => 2,
            };
            ops.push([
                (512 + i) as i32,
                code,
                op.a as i32,
                op.b as i32,
                p.tiers[512 + i] as i32,
            ]);
        }
        let patch = native::Patch {
            lo: 512,
            hi: 529,
            before: 0,
            after: 0,
            ops,
            incoming: vec![],
        };
        assert_eq!(excursion(&p, &patch).unwrap(), 0);
        let all = charges(&p).unwrap();
        let intervals = cover_paid(&p, &[0, 128], &[], 27, 40, 405).unwrap();
        assert!(!intervals.is_empty());
        for (a, b) in intervals {
            assert!(a >= 512 && b <= p.tiers.len() && b - a == 27);
            assert!((a..b).contains(&all[0].id) || (a..b).contains(&all[128].id));
        }
    }
    #[test]
    fn conserved_cost_and_valid_anchors() {
        let mut p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let old = charges(&p).unwrap();
        assert_eq!(old.iter().map(|x| x.cost).sum::<i32>(), 62036);
        let tag = p.tags().unwrap()[old[0].id];
        let anchor = Targets::new(&json!({"events":[{"shared":0,"dots":[tag>>16]}]})).unwrap();
        assert_eq!(anchor.marks(&p)[0], vec![old[0].id]);
        let windows = anchor.windows(&p, 30, 20, 1101);
        assert!(!windows.is_empty());
        assert!(windows[0].0 <= old[0].id && windows[0].1 > old[0].id);
        let consumer = 511 + p.lives()[old[0].id].1;
        p.tiers[old[0].id] += 1;
        for mode in 1..=7 {
            let intervals = focus(&old, &p, 24, 30, 222, mode).unwrap();
            assert!(!intervals.is_empty());
            for (a, b) in intervals {
                assert!(a >= 512 && b <= p.tiers.len() && b - a == 24);
                // Changing the tier at birth also changes the signature
                // of the operation reading the result.
                assert!((a..b).contains(&old[0].id) || (a..b).contains(&consumer));
            }
        }
    }
}
