//! Chain row-packet assignments, tier changes and local fragment repairs.
//! Analysis and control arms use separate random streams so removing a
//! component does not consume any draws from the other components.
use super::{
    plan::{line_plan, Settings, Stats},
    trace::{Axis, Trace},
    Config,
};
use serde_json::{json, Value};
use sutro16::{flow, Code, Program};
use sutro_copy_search::Mt;
use sutro_fragment::{self as frag, Patch};

fn lines(c: &Config, seed: u32) -> Vec<(Axis, usize, Vec<usize>, u32)> {
    let mut rng = Mt::native(seed ^ 0xa083490e);
    let mut groups = Vec::new();
    if c.axes & 1 != 0 {
        for block in [0..5, 5..10, 10..16] {
            for line in 0..16 {
                let mut team = block.clone().collect::<Vec<_>>();
                if team.len() > c.rows {
                    rng.shuffle(&mut team);
                    team.truncate(c.rows);
                    team.sort_unstable()
                }
                groups.push((Axis::Row, line, team, rng.seed32()));
            }
        }
    }
    if c.axes & 2 != 0 {
        for block in [0..8, 8..16] {
            for line in 0..16 {
                let mut team = block.clone().collect::<Vec<_>>();
                rng.shuffle(&mut team);
                team.truncate(c.rows);
                team.sort_unstable();
                groups.push((Axis::Column, line, team, rng.seed32()));
            }
        }
    }
    rng.shuffle(&mut groups);
    groups.truncate(c.lines);
    groups
}
pub fn assign(
    p: &Program,
    c: &Config,
    seed: u32,
    stats: &mut Stats,
) -> Result<(Program, Value), String> {
    let mut trail = vec![];
    let mut q = p.clone();
    let mut spend = c.spend;
    for (axis, line, owners, draw) in lines(c, seed) {
        let t = Trace::new(&q)?;
        let settings = Settings {
            mode: c.mode,
            noise: c.noise,
            spend,
            seed: draw,
            thin: c.thin,
            extend: c.extend,
            retier: c.retier,
        };
        if let Some(step) = line_plan(&t, axis, line, &owners, settings, stats)? {
            spend -= step.cost.max(0);
            q = step.child;
            if c.detail || step.cost != 0 {
                trail.push(step.detail)
            }
        }
    }
    Ok((q, json!(trail)))
}
#[derive(Clone, Copy, Debug)]
struct Feature {
    tag: u32,
    charge: usize,
    relay: usize,
    vacancy: i32,
}
fn features(trace: &Trace<'_>) -> Vec<Feature> {
    let p = trace.p;
    let mut out = vec![];
    let mut credit = 0;
    for (i, op) in p.ops.iter().enumerate() {
        match op.code {
            Code::Copy => credit += p.tiers[op.a],
            Code::Mul => {
                let free = &trace.free[i + 1];
                let vacancy =
                    free[1] as i32 * 5 + free[2] as i32 * 3 + free[3] as i32 * 2 + free[4] as i32;
                out.push(Feature {
                    tag: trace.tags[i + 512],
                    charge: p.tiers[op.a] + p.tiers[op.b],
                    relay: credit,
                    vacancy,
                });
                credit = 0;
            }
            _ => {}
        }
    }
    out
}
/// Weight windows where a cheaper capture almost reaches a product.
/// Birth and last-use cuts of copies project to intervals between products.
fn seams(t: &Trace<'_>, w: usize, focus: usize) -> Vec<usize> {
    let q = t.p;
    let mut rank = vec![0usize; q.ops.len() + 2];
    let mut score = vec![0usize; 4097 - w];
    for (i, op) in q.ops.iter().enumerate() {
        rank[i + 1] = rank[i] + usize::from(op.code == Code::Mul)
    }
    for (i, op) in q.ops.iter().enumerate() {
        if op.code != Code::Mul {
            continue;
        }
        let at = rank[i];
        for x in [op.a, op.b] {
            let raw = (t.tags[x] & 511) as usize;
            for &y in &t.aliases[raw] {
                let from = q.tiers[x];
                let to = q.tiers[y];
                if from <= to {
                    continue;
                }
                let (a, b, _) = t.life[y];
                let edge = if a > i && focus != 7 {
                    rank[a]
                } else if b <= i && focus != 6 {
                    rank[b]
                } else {
                    continue;
                };
                let start = (at + 1).max(edge).saturating_sub(w);
                let end = at.min(edge).min(score.len() - 1);
                if start > end {
                    continue;
                }
                let direct =
                    (y >= 512 && q.ops[y - 512].a == x) || (x >= 512 && q.ops[x - 512].a == y);
                let weight = if direct { 9 } else { 3 }
                    + if to == 1 { 5 } else { 0 }
                    + if from <= 4 { 3 } else { 0 };
                for (j, a) in score.iter_mut().enumerate().take(end + 1).skip(start) {
                    let trim = (at.min(edge) - j).min(j + w - (at + 1).max(edge));
                    *a += weight * if trim <= 1 { 2 } else { 1 };
                }
            }
        }
    }
    score
}
/// For an instruction j the inclusive range of product-window starts
/// containing j is [rank_after(j)-width, rank_before(j)], clipped to
/// valid starts. Each read or lifetime therefore contributes on a small
/// number of intervals. A difference table accumulates every window in
/// linear time for one fixed width.
fn rotation_signal(trace: &Trace<'_>, old: &[usize], width: usize, focus: usize) -> Vec<usize> {
    let q = trace.p;
    let life = &trace.life;
    let mut rank = vec![0usize; q.ops.len() + 1];
    for (i, op) in q.ops.iter().enumerate() {
        rank[i + 1] = rank[i] + usize::from(op.code == Code::Mul)
    }
    let n = rank[q.ops.len()] - width + 1;
    let low = |j: usize| {
        if j == q.ops.len() {
            n
        } else {
            rank[j + 1].saturating_sub(width)
        }
    };
    let high = |j: usize| (rank[j] + 1).min(n);
    let mut diff = vec![[0i32; 6]; n + 1];
    let mut add = |j: usize, lo: usize, hi: usize, x: i32| {
        if lo < hi {
            diff[lo][j] += x;
            diff[hi][j] -= x
        }
    };
    let mut freed = vec![0i32; q.tiers.len()];
    let mut outside = vec![0usize; q.tiers.len()];
    for (v, &z) in q.tiers.iter().enumerate() {
        if z == old[v] {
            continue;
        }
        let (a, b, reads) = life[v];
        let charge = z as i32 - old[v] as i32;
        let w = match z.min(old[v]) {
            1 => 8,
            2 => 5,
            3 => 3,
            4..=6 => 2,
            _ => 1,
        };
        let delta = charge * w;
        freed[v] = delta;
        let last = low(b - 1);
        if a > 0 {
            let l = low(a - 1);
            let r = high(a - 1);
            outside[v] = r;
            add(0, last.max(l), r, charge * reads as i32);
            add(1, last.max(l), r, delta.abs());
            add(2, l, r.min(last), delta);
        }
        // Held through both boundaries. Values whose final reader is
        // inside the window have already released the tier at that cut.
        add(3, outside[v], last, delta);
    }
    for (j, op) in q.ops.iter().enumerate() {
        for &x in &[op.a, op.b][..if op.code == Code::Copy { 1 } else { 2 }] {
            if freed[x] == 0 {
                continue;
            }
            let l = low(j);
            let r = high(j);
            add(4, l.max(outside[x]), r, q.tiers[x] as i32 - old[x] as i32);
            add(5, l, r, freed[x].abs());
        }
    }
    let mut acc = [0; 6];
    diff[..n]
        .iter()
        .map(|row| {
            for (x, y) in acc.iter_mut().zip(row) {
                *x += *y;
            }
            let [interior, changed, relief, through, incoming, displacement] = acc;
            let flex = interior.max(0);
            let exits = relief.max(0);
            let available = through.max(0);
            let entries = incoming.max(0);
            (match focus {
                10 => flex * 40 + changed + displacement / 2,
                11 => entries * 20 + available * 8 + exits * 3 + displacement,
                12 => displacement + changed + through.abs() * 3 + relief.abs(),
                _ => flex * 18 + entries * 12 + exits * 3 + available * 5 + changed + displacement,
            }) as usize
        })
        .collect()
}
/// Attribute neutral tier changes to the windows that can spend them.
/// Held-through values have fixed residency, unlike internal values whose
/// reads can be repriced by the local search. Count both at exact cuts.
#[cfg(test)]
fn direct_rotation_signal(q: &Program, old: &[usize], width: usize, focus: usize) -> Vec<usize> {
    let life = q.lives();
    let mut charge = vec![0i32; q.tiers.len()];
    let mut freed = vec![0i32; q.tiers.len()];
    let mut held = vec![0i32; q.ops.len() + 2];
    for (v, &z) in q.tiers.iter().enumerate() {
        if z == old[v] {
            continue;
        }
        let (a, b, _) = life[v];
        charge[v] = z as i32 - old[v] as i32;
        // A low-tier vacancy receives more weight than a high-tier one.
        let w = match z.min(old[v]) {
            1 => 8,
            2 => 5,
            3 => 3,
            4..=6 => 2,
            _ => 1,
        };
        freed[v] = charge[v] * w;
        held[a] += freed[v];
        held[b] -= freed[v];
    }
    for i in 1..held.len() {
        held[i] += held[i - 1]
    }
    let mul = q
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (op.code == Code::Mul).then_some(i))
        .collect::<Vec<_>>();
    let mut scores = Vec::with_capacity(mul.len() - width + 1);
    for a in 0..=mul.len() - width {
        let l = if a == 0 { 0 } else { mul[a - 1] + 1 };
        let r = mul.get(a + width).copied().unwrap_or(q.ops.len());
        let mut interior = 0;
        let mut incoming = 0;
        let mut changed = 0;
        let mut through = held[l];
        let mut relief = 0;
        let mut displacement = 0;
        for i in l..r {
            let op = q.ops[i];
            let v = i + 512;
            let (_, end, reads) = life[v];
            if end <= r {
                interior += charge[v] * reads as i32;
                changed += freed[v].abs();
            } else {
                relief += freed[v];
            }
            for &x in &[op.a, op.b][..if op.code == Code::Copy { 1 } else { 2 }] {
                if charge[x] == 0 {
                    continue;
                }
                if life[x].0 <= l {
                    incoming += charge[x];
                    if life[x].1 == i + 1 {
                        through -= freed[x]
                    }
                }
                displacement += freed[x].abs();
            }
        }
        let flex = interior.max(0);
        let exits = relief.max(0);
        let available = through.max(0);
        let entries = incoming.max(0);
        let value = match focus {
            10 => flex * 40 + changed + displacement / 2,
            11 => entries * 20 + available * 8 + exits * 3 + displacement,
            12 => displacement + changed + through.abs() * 3 + relief.abs(),
            _ => flex * 18 + entries * 12 + exits * 3 + available * 5 + changed + displacement,
        };
        scores.push(value as usize);
    }
    scores
}
pub fn repair(
    base: &Program,
    q: &Program,
    c: &Config,
    seed: u32,
) -> Result<(Program, Value), String> {
    repair_after(
        base,
        q,
        None,
        c,
        seed,
        &[],
        &mut crate::adaptive::History::new(),
    )
}
pub fn repair_after(
    base: &Program,
    q: &Program,
    before_rotate: Option<&[usize]>,
    c: &Config,
    seed: u32,
    areas: &[(usize, usize)],
    history: &mut crate::adaptive::History,
) -> Result<(Program, Value), String> {
    if c.targets == 0 {
        return Ok((q.clone(), json!({})));
    }
    let mut rng = Mt::native(seed ^ 0xf293a1b7);
    let before = features(&Trace::new(base)?);
    let trace = Trace::new(q)?;
    let after = features(&trace);
    let count = before.len();
    let width = if c.width > 0 {
        c.width
    } else {
        [5, 6, 7, 8, 9, 10, 12][rng.below(7)]
    };
    let n = count - width + 1;
    let mut rank = vec![];
    let mut prefix = vec![0usize; count + 1];
    let focus = if c.focus == 0 {
        rng.below(4) + 1
    } else {
        c.focus
    };
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        let changed = usize::from(a.tag != b.tag);
        let rise = b.charge.saturating_sub(a.charge).min(7);
        let shift = (b.vacancy - a.vacancy).unsigned_abs() as usize;
        let lift = (b.vacancy - a.vacancy).max(0) as usize;
        let value = match focus {
            1 => changed + 4 * rise + 3 * shift,
            2 => changed * 3 + rise + shift,
            3 => lift * 4 + b.relay.saturating_sub(a.relay),
            4 => rise * 5 + shift,
            6..=16 => changed + rise + shift,
            _ => 0,
        };
        prefix[i + 1] = prefix[i] + value
    }
    let seam = if focus >= 10 {
        rotation_signal(&trace, before_rotate.unwrap_or(&q.tiers), width, focus)
    } else if focus >= 6 {
        seams(&trace, width, focus)
    } else {
        vec![]
    };
    let pressure = if c.compress > 0 || c.feedback > 0 {
        history.windows(&trace, width, c.compress >= 2)
    } else {
        vec![]
    };
    let bridges = if focus >= 14 {
        let scores = crate::bridge::scores(&trace, width, focus);
        if c.feedback > 0 {
            history.bridges(&scores, width)
        }
        scores
    } else {
        vec![]
    };
    for i in 0..n {
        let x = prefix[i + width] - prefix[i];
        let signal = if focus >= 14 {
            bridges[i] * 4 + seam[i] + x.min(8)
        } else if focus >= 10 {
            seam[i] * 4 + x.min(8)
        } else if focus >= 6 {
            seam[i] * (1 + x.min(8) * if focus == 9 { 0 } else { 2 })
        } else {
            x.min(72)
        };
        let scale = if (c.band.0..c.band.1).contains(&i)
            || c.sites.iter().any(|&site| i <= site && site < i + width)
        {
            c.boost
        } else {
            1
        };
        let near = if areas.iter().any(|&(lo, hi)| i < hi && i + width > lo) {
            18
        } else {
            1
        };
        let relay = if c.compress == 0 {
            1
        } else {
            1 + pressure[i] / 8
        };
        let score = (1 + signal) * (1 + rng.below(65535)) * scale * near * relay;
        rank.push((score, i))
    }
    rank.sort_unstable_by(|a, b| b.cmp(a));
    if let Some(i) = c.window {
        if i >= n {
            return Err("window outside the product list".into());
        }
        rank = vec![(0, i)]
    }
    let offset = rng.below(width);
    let terms = frag::Trace::new(q)?
        .with_late_exports(true)
        .with_forks(true)
        .with_delay(c.delay);
    let mut settings = frag::Config {
        width: c.beam,
        span: if c.span == 0 { width } else { c.span },
        choices: 3,
        extra: if c.neutral { 0 } else { -1 },
        jitter: if c.neutral { 90 } else { 17 },
        seed: seed as u64,
        guide: 90,
        pressure: [30, 65, 90][rng.below(3)],
        mode: (if c.joint {
            frag::reserve::JOINT_BOUND
        } else {
            0
        }) | (if c.edges {
            frag::timing::BOUNDARY_COPIES
        } else {
            0
        }) | frag::timing::exports(c.timing)
            | frag::timing::partials(c.partials)
            | frag::timing::sum_relays(c.sum_relays)
            | frag::timing::relays(c.raw_relays)
            | if c.pool_outputs {
                frag::timing::POOL_OUTPUTS
            } else {
                0
            },
    };
    if let Some(pressure) = c.pressure {
        settings.pressure = pressure
    }
    let mut checked = 0;
    let mut slack = 0;
    if c.probe > 0 && c.window.is_none() {
        // Rank a larger shortlist using cheap lower bounds before
        // allocating beam work. A detached export can change this
        // estimate. It is never used to reject a candidate as infeasible.
        for (score, i) in rank.iter_mut().take(c.targets.saturating_mul(c.probe)) {
            if let Some(f) = terms.extract_with(*i, *i + width, settings.mode) {
                let gap = f.bill - f.base - frag::reserve::joint(&f);
                checked += 1;
                slack += usize::from(gap > 0);
                *score = score.saturating_mul(1 + gap.clamp(0, 5) as usize * 3);
            }
        }
        rank.sort_unstable_by(|a, b| b.cmp(a));
    }
    let mut state = frag::Stats::default();
    let mut hits = vec![];
    let mut trip = vec![];
    let mut used = 0;
    let mut zones = vec![vec![0usize; 2 + n / width]; 2];
    let mut expanded = 0;
    let mut limit = 0;
    let mut starts = Vec::new();
    for (_, i) in rank {
        let zone = (i + offset) / width;
        let bin = (i / width) & 1;
        if zones[bin][zone] >= 2 && c.targets * width < count {
            continue;
        }
        let Some(f) = terms.extract_with(i, i + width, settings.mode) else {
            continue;
        };
        zones[bin][zone] += 1;
        settings.seed = c.draw.unwrap_or_else(|| rng.seed32()) as u64;
        let (hit, s) = frag::solve(&f, settings)?;
        if c.compress >= 2 || c.feedback > 0 {
            history.tested(i + width / 2, hit.is_some());
        }
        expanded += s.expanded;
        limit += s.limited;
        state.add(s);
        if let Some(patch) = hit {
            trip.push((i, patch.lo, patch.hi, patch.gain, settings.seed));
            hits.push(patch)
        }
        if c.detail {
            starts.push(i)
        }
        used += 1;
        if used == c.targets {
            break;
        }
    }
    let selected = if c.lean {
        crate::lean::choose(&hits)
    } else {
        let mut selected = Vec::<&Patch>::new();
        hits.sort_by_key(|p| -p.gain);
        for p in &hits {
            if selected
                .iter()
                .all(|other| p.hi <= other.lo || p.lo >= other.hi)
            {
                selected.push(p)
            }
        }
        selected
    };
    let mut info = json!({"windows":used,"focus":focus,"width":width,"pressure":settings.pressure,"expanded":expanded,"limited":limit,
        "generated":state.generated,"retained":state.retained,"peak":state.peak,"edits":selected.len()});
    if c.probe > 0 {
        info["probed"] = json!(checked);
        info["positive_slack"] = json!(slack);
    }
    if c.detail {
        info["starts"] = json!(starts)
    }
    if c.detail || hits.iter().any(|p| p.gain > 0) {
        info["hits"] = json!(trip)
    }
    let p = if selected.is_empty() {
        q.clone()
    } else if c.lean {
        let saved = selected
            .iter()
            .map(|s| (s.hi - s.lo) as i32 - s.operations() as i32)
            .sum::<i32>();
        let r = frag::apply(q, selected)?;
        if saved != q.ops.len() as i32 - r.ops.len() as i32 || r.score() == q.score() && saved < 0 {
            return Err("packed repair copy accounting mismatch".into());
        }
        info["saved"] = json!(saved);
        r
    } else if c.trim {
        let (p, kept) = trim_patches(q, selected)?;
        info["skipped_longer"] = json!(info["edits"].as_u64().unwrap() - kept as u64);
        info["edits"] = json!(kept);
        p
    } else {
        frag::apply(q, selected)?
    };
    if p.score() > q.score() {
        return Err("repair increased cost".into());
    }
    Ok((p, info))
}
/// Each patch preserves the number of multiplication and addition
/// instructions. An unchanged multiplication between patches therefore
/// measures their cumulative copy-count change. Adjacent patches without
/// such an anchor are kept or omitted as a group.
fn trim_patches(q: &Program, mut selected: Vec<&Patch>) -> Result<(Program, usize), String> {
    selected.sort_by_key(|s| s.lo);
    let child = frag::apply(q, selected.clone())?;
    let ranks = |p: &Program| {
        p.ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| (op.code == Code::Mul).then_some(i))
            .collect::<Vec<_>>()
    };
    let before = ranks(q);
    let after = ranks(&child);
    if before.len() != after.len() {
        return Err("repair changed the product count".into());
    }
    let mut keep = Vec::new();
    let mut start = 0;
    let mut shift = 0isize;
    for (j, p) in selected.iter().enumerate() {
        let k = before.partition_point(|&i| i < p.hi);
        if selected
            .get(j + 1)
            .is_some_and(|next| k == before.len() || before[k] >= next.lo)
        {
            continue;
        }
        let delta = if k == before.len() {
            child.ops.len() as isize - q.ops.len() as isize
        } else {
            after[k] as isize - before[k] as isize
        };
        let group = &selected[start..=j];
        if delta <= shift || group.iter().any(|a| a.gain > 0) {
            keep.extend_from_slice(group);
        }
        shift = delta;
        start = j + 1;
    }
    let expected = child.score();
    let count = keep.len();
    let out = if count == selected.len() {
        child
    } else if count == 0 {
        q.clone()
    } else {
        frag::apply(q, keep)?
    };
    if out.score() != expected || out.score() == q.score() && out.ops.len() > q.ops.len() {
        return Err("copy pruning changed weighted gain".into());
    }
    Ok((out, count))
}
pub fn rotate(p: &mut Program, c: &Config, seed: u32) -> Result<usize, String> {
    if c.rotate == 0 {
        return Ok(0);
    }
    let mut rng = Mt::native(seed ^ 0x7d09e741);
    let mut tiers = vec![];
    let ceiling = if c.deep { 22 } else { 10 };
    for a in 1..ceiling {
        for b in a + 1..=(a + 2).min(ceiling) {
            tiers.push((a, b))
        }
    }
    rng.shuffle(&mut tiers);
    tiers.truncate(1 + rng.below(tiers.len()));
    let ops = flow::walk(p, &tiers, c.rotate, |n| rng.below(n))?;
    Ok(ops.into_iter().map(|x| x.2).sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interval_scores_match_each_cut() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let trace = Trace::new(&p).unwrap();
        let mut rng = Mt::native(6501);
        for count in [1, 11, 101] {
            let old = p
                .tiers
                .iter()
                .map(|&z| {
                    if rng.below(101) < count {
                        1 + rng.below(23)
                    } else {
                        z
                    }
                })
                .collect::<Vec<_>>();
            for width in [1, 4, 7, 10, 15, 24] {
                for focus in [10, 11, 12, 13] {
                    let direct = direct_rotation_signal(&p, &old, width, focus);
                    let fast = rotation_signal(&trace, &old, width, focus);
                    for (i, (a, b)) in fast.iter().zip(&direct).enumerate() {
                        assert_eq!(a,b,"first differing window {i}, count {count}, width {width}, focus {focus}");
                    }
                    assert_eq!(direct.len(), fast.len());
                }
            }
        }
    }
}
