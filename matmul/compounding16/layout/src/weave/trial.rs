//! Alternate coordinated changes to a complete pair of lines with
//! short arithmetic rewrites and reassignment of storage lifetimes.
pub use super::trial_rect::Rectangle;
use super::{decode, mix, Board, Limits, Problem, Settings};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use sutro16::{
    attribution::{self, UNIT},
    flow, Code, Program,
};
use sutro_copy_search::Mt;
use sutro_fragment::{apply, reserve, solve, timing, Config, Patch, Trace, VARIED};

#[derive(Clone, Debug)]
pub struct Options {
    pub ids: Vec<usize>,
    pub pricing: Settings,
    pub search: Limits,
    pub steps: usize,
    pub period: usize,
    pub stir: usize,
    pub width: usize,
    pub beam: usize,
    pub targets: usize,
    pub reach: usize,
    pub relays: [usize; 2],
    pub delay: usize,
    pub focus: usize,
    pub rotate: usize,
    pub settle: usize,
    pub neutral: bool,
    pub vary: bool,
    pub no_grid: bool,
    pub tandem: usize,
    pub trellis_band: Option<[usize; 2]>,
    pub free: usize,
    pub sites: usize,
    pub post: usize,
    pub trail: usize,
    pub method: usize,
    pub post_mode: Option<usize>,
    pub post_focus: usize,
    pub post_targets: usize,
    pub post_flow: usize,
    pub post_span: usize,
    pub rectangles: Option<Rectangle>,
}

pub(super) fn stream(seed: u64, id: u64) -> Mt {
    Mt::native(mix(seed ^ id.wrapping_mul(0x9e3779b97f4a7c15)) as u32)
}
fn recipe(c: &Options, seed: u64, neutral: bool) -> Config {
    let mut r = stream(seed, 1);
    let mode = VARIED
        | reserve::JOINT_BOUND
        | timing::BOUNDARY_COPIES
        | timing::POOL_OUTPUTS
        | timing::relays(c.relays[0])
        | timing::sum_relays(c.relays[1])
        | r.below(2);
    Config {
        width: c.beam,
        span: 7,
        seed,
        extra: if neutral { 0 } else { -1 },
        jitter: if neutral {
            [19, 68, 124, 193][r.below(4)]
        } else {
            19
        },
        pressure: [30, 55, 90, 120][r.below(4)],
        mode,
        ..Config::default()
    }
}

#[derive(Default)]
struct Repair {
    proposed: usize,
    tried: usize,
    changed: usize,
    savings: Vec<(usize, usize, i32)>,
}
impl Repair {
    fn report(&self) -> Value {
        json!({"proposed":self.proposed,"tried":self.tried,"changed":self.changed,"savings":self.savings})
    }
}
fn repair(
    p: &Program,
    c: &Options,
    starts: &[usize],
    width: usize,
    solver: Config,
) -> Result<(Option<Program>, Repair), String> {
    let t = Trace::new(p)?
        .with_late_exports(true)
        .with_forks(true)
        .with_delay(c.delay as u8);
    let mut keep = Vec::<Patch>::new();
    let mut n = Repair {
        proposed: starts.len(),
        ..Repair::default()
    };
    for &i in starts {
        let Some(f) = t.extract_with(i, i + width, solver.mode) else {
            continue;
        };
        if keep.iter().any(|q| q.lo < f.hi && f.lo < q.hi) {
            continue;
        }
        n.tried += 1;
        if let Some(q) = solve(&f, solver)?.0 {
            if q.gain > 0 {
                n.savings.push((q.lo, q.hi, q.gain));
            }
            keep.push(q);
        }
    }
    n.changed = keep.len();
    let q = if keep.is_empty() {
        None
    } else {
        Some(apply(p, keep.iter().collect())?)
    };
    Ok((q, n))
}

/// Measure how much of each interval up to the next product has an
/// available address. A zero-duration gap uses the cut at the product.
fn vacancies(p: &Program) -> Vec<i32> {
    const K: usize = 10;
    let mut events = vec![[0i16; K]; p.ops.len() + 2];
    for (v, (a, b, _)) in p.lives().into_iter().enumerate() {
        let z = p.tiers[v];
        if z < K {
            events[a][z] += 1;
            events[b][z] -= 1;
        }
    }
    let mut booked = [0i16; K];
    let mut total = 0;
    let mut span = 0;
    let mut begun = false;
    let mut out = Vec::with_capacity(4096);
    for (i, d) in events.iter().take(p.ops.len() + 1).enumerate() {
        if i > 0 && p.ops[i - 1].code == Code::Mul {
            if begun {
                out.push(total / span);
            }
            total = 0;
            span = 0;
            begun = true;
        }
        for z in 1..K {
            booked[z] += d[z];
            if booked[z] < (2 * z - 1) as i16 {
                total += 144 / z as i32;
            }
        }
        span += 1;
    }
    out.push(total / span);
    out
}
fn candidates(old: &Program, p: &Program, c: &Options, seed: u64) -> Result<Vec<usize>, String> {
    let before = attribution::analyze(old)?;
    let after = attribution::analyze(p)?;
    let original = vacancies(old);
    let current = vacancies(p);
    let line = |a: &attribution::Attribution| {
        let mut keys = vec![0; 4096];
        let mut indices = (0..4096).collect::<Vec<_>>();
        indices.sort_unstable_by_key(|&u| a.ticks[u]);
        for (i, &u) in indices.iter().enumerate() {
            keys[i] = u;
        }
        keys
    };
    let a = line(&before);
    let b = line(&after);
    let mut rng = stream(seed, 2);
    let mut choices = Vec::new();
    for i in 0..4096 {
        let k = b[i];
        let mut value = 0;
        let mut rise = |f: usize, x: u64, y: u64| {
            if c.focus & f != 0 {
                value += (x.saturating_sub(y) * 100 / UNIT) as usize;
            }
        };
        let sum = |u: &[u64]| u.iter().sum::<u64>();
        rise(1, sum(&after.terms[k][..2]), sum(&before.terms[k][..2]));
        rise(2, sum(&after.terms[k]), sum(&before.terms[k]));
        rise(4, sum(&after.terms[k]), sum(&before.terms[a[i]]));
        if c.focus & 8 != 0 {
            value += (current[i] - original[i]).max(0) as usize;
        }
        if c.focus & 16 != 0 && a[i] != k {
            value += 48;
        }
        if c.focus & 32 != 0 && current[i] != original[i] {
            value += 32;
        }
        if c.focus & 64 == 0
            && before.terms[k] == after.terms[k]
            && a[i] == k
            && current[i] == original[i]
        {
            continue;
        }
        if c.focus & 256 != 0 && a[i] != k {
            continue;
        }
        choices.push(((1 + value) * (1 + rng.below(4)), rng.next(), i));
    }
    choices.sort_unstable_by(|a, b| b.cmp(a));
    let mut starts = BTreeSet::new();
    let mut order = Vec::new();
    for pass in 0..=1 {
        for &(_, _, i) in &choices {
            if starts.len() >= c.targets {
                return Ok(order);
            }
            let begin = i.saturating_sub(rng.below(c.reach)).min(4096 - c.reach);
            let d = c.reach / 3;
            if c.focus & 128 != 0
                && pass == 0
                && starts
                    .range(begin.saturating_sub(d)..=begin + d)
                    .next()
                    .is_some()
            {
                continue;
            }
            if starts.insert(begin) {
                order.push(begin);
            }
        }
    }
    Ok(order)
}

/// Count arithmetic groups with genuinely different sets of inner
/// indices, ignoring which of the two opposite outputs named the group.
fn differences(a: &Program, b: &Program, id: usize) -> Result<(usize, usize), String> {
    let (axis, pair) = decode(id)?;
    let sequence = |p: &Program| -> Result<_, String> {
        let tags = p.tags()?;
        let mut result = Vec::new();
        let mut sets = Vec::new();
        for (op, &tag) in p.ops.iter().zip(&tags[512..]) {
            if op.code == Code::Mul {
                result.push(tag);
            }
            if op.code == Code::Add {
                let out = (tag >> 16) as usize;
                let x = if axis == crate::phase::Axis::Row {
                    out / 16
                } else {
                    out % 16
                };
                let y = if axis == crate::phase::Axis::Row {
                    out % 16
                } else {
                    out / 16
                };
                if pair.contains(&x) {
                    sets.push((y, tag as u16));
                }
            }
        }
        sets.sort_unstable();
        Ok((result, sets))
    };
    let (old, from) = sequence(a)?;
    let (new, to) = sequence(b)?;
    let products = old.iter().zip(new).filter(|(a, b)| **a != *b).count();
    let mut common = 0;
    let mut i = 0;
    for group in to {
        while i < from.len() && from[i] < group {
            i += 1;
        }
        if i < from.len() && from[i] == group {
            i += 1;
            common += 1;
        }
    }
    Ok((products, from.len() - common))
}
fn mutation(
    p: &Program,
    c: &Options,
    id: usize,
    seed: u64,
) -> Result<(Option<Program>, Value), String> {
    let problem = Problem::new(p.clone())?;
    let b = Board::new(&problem, id, c.pricing)?;
    let search = Limits { seed, ..c.search };
    let (solutions, stats) = b.solve(search, 0);
    let mut report = json!({"id":id,"free":stats.freedom,"lower":stats.lower,"nodes":stats.nodes,
        "choices":solutions.len(),"fallback":b.costs.iter().filter(|v|v.fallback).count()});
    let mut selected = None;
    let mut rank = None;
    let mut conflicts = 0;
    let target = 30 + mix(seed) % 90;
    for (i, mut choice) in solutions.into_iter().enumerate() {
        if choice.flips() > 128 {
            choice.mask = choice.mask.map(|m| !m);
        }
        let key = (choice.delta, (choice.flips() as u64).abs_diff(target));
        if rank.is_some_and(|r| r <= key) {
            continue;
        }
        let (q, cost) = b.assign(
            p,
            choice.mask,
            if c.vary { mix(seed ^ i as u64) } else { 0 },
        )?;
        if cost != choice.delta {
            return Err("matched cost mismatch".into());
        }
        if q.addresses().is_err() {
            conflicts += 1;
            continue;
        }
        let (count, sets) = differences(p, &q, id)?;
        if count != 2 * choice.flips() {
            return Err("unexpected product permutation".into());
        }
        report["products"] = json!(count);
        report["subtrees"] = json!(sets);
        report["pattern"] = json!(&choice.mask[..16]);
        report["partial"] = json!(choice.partial());
        rank = Some(key);
        selected = Some(q);
    }
    report["conflicts"] = json!(conflicts);
    Ok((selected, report))
}
fn rotate(p: &mut Program, c: &Options, seed: u64) -> Result<usize, String> {
    let mut r = stream(seed, 4);
    let mut pairs = Vec::new();
    if c.rotate > 0 {
        for _ in 0..=r.below(c.rotate) {
            let z = match r.below(6) {
                0 | 1 => 1 + r.below(5),
                2 => 5 + r.below(5),
                3 | 4 => 9 + r.below(7),
                _ => 16 + r.below(8),
            };
            pairs.push((z, z + [1, 1, 1, 2, 2, 3][r.below(6)]));
        }
    }
    let mut count = 0;
    if !pairs.is_empty() {
        count = flow::walk(p, &pairs, 1 + r.below(18), |n| r.below(n))?
            .iter()
            .map(|t| t.2)
            .sum()
    }
    if c.settle > 0 {
        count += flow::improve(p, 1, 30, c.settle)?
            .edits
            .iter()
            .map(|q| q.2)
            .sum::<usize>();
    }
    Ok(count)
}
pub fn run(old: &Program, c: &Options, seed: u64) -> Result<(Program, Value), String> {
    let mut p = old.clone();
    let mut n = 0;
    let mut moved = 0;
    let mut subtrees = 0;
    let mut changed = 0;
    let mut crossings = 0;
    let mut rects = 0;
    let mut quartets = 0;
    let mut frames = Vec::new();
    let mut tested = 0;
    let before = old.score();
    let mut ids = c.ids.clone();
    if let Some(band) = c.trellis_band {
        let problem = Problem::new(old.clone())?;
        ids.retain(|&id| !active_crossings(&problem, id, band).is_empty());
        if ids.is_empty() {
            return Err("no line pair touches the trellis band".into());
        }
    }
    for i in 0..c.steps {
        let base = p.clone();
        let step = mix(seed.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15)));
        let mut r = stream(step, 6);
        let id = ids[r.below(ids.len())];
        let mut frame = json!({"step":i,"seed":step});
        if c.stir > 0 {
            let width = c.width.saturating_sub(r.below(3)).max(3);
            let starts = (0..c.stir)
                .map(|_| r.below(4097 - width))
                .collect::<Vec<_>>();
            let (q, d) = repair(&p, c, &starts, width, recipe(c, step, true))?;
            if let Some(q) = q {
                p = q;
            }
            frame["stir"] = d.report();
        }
        frame["first"] = json!(p.score());
        if !c.no_grid && i % c.period == 0 {
            let (q, report) = mutation(&p, c, id, mix(step))?;
            if let Some(q) = q {
                p = q;
                n += 1;
                moved += report["products"].as_u64().unwrap();
                subtrees += report["subtrees"].as_u64().unwrap();
            }
            frame["lines"] = report;
        }
        frame["woven"] = json!(p.score());
        if c.tandem > 0 {
            let (q, report) = tandem(&p, c, id, &frame["lines"], step)?;
            if let Some(q) = q {
                p = q;
                crossings += 1;
                moved += report["chosen"]["products"].as_u64().unwrap_or(0);
                subtrees += report["chosen"]["subtrees"].as_u64().unwrap_or(0);
            }
            frame["crossing"] = report;
        }
        if let Some(rect) = c.rectangles.as_ref().filter(|_| c.trail == 0) {
            let (q, report) = super::trial_rect::select(&p, c, rect, step)?;
            tested += report["tested"].as_u64().unwrap() as usize;
            if let Some(q) = q {
                p = q;
                if rect.classes.is_some() {
                    quartets += 1;
                } else {
                    rects += 1;
                }
                moved += report["chosen"]["moved"].as_u64().unwrap();
            }
            frame[if rect.classes.is_some() {
                "quartet"
            } else {
                "rectangle"
            }] = report;
        }
        let edits = rotate(&mut p, c, step)?;
        frame["rotations"] = json!(edits);
        frame["placed"] = json!(p.score());
        changed += edits;
        if c.targets > 0 && p != base && p.score() >= before {
            let starts = candidates(&base, &p, c, step)?;
            let (q, d) = repair(
                &p,
                c,
                &starts,
                c.reach,
                recipe(c, mix(step ^ 137), c.neutral),
            )?;
            if let Some(q) = q {
                p = q;
            }
            tested += d.tried;
            frame["repair"] = d.report();
        }
        if c.settle > 0 {
            flow::improve(&mut p, 1, 30, c.settle)?;
        }
        if c.post > 0 && p.score() >= before {
            let (q, data) = polish(&p, c, step)?;
            p = q;
            tested += data["focused"].as_u64().unwrap() as usize;
            changed += data["exchanges"].as_u64().unwrap() as usize;
            if let Some(t) = data.get("trail") {
                tested += t["repairs"].as_u64().unwrap() as usize;
                if !t["winner"].is_null() {
                    quartets += 1;
                    moved += t["changed"].as_u64().unwrap();
                }
            }
            frame["follow"] = data;
        }
        let score = p.verify()?;
        if score > before {
            return Err("unexpected walk loss".into());
        }
        frame["score"] = json!(score);
        frames.push(frame);
        if score < before {
            break;
        }
    }
    p.addresses()?;
    Ok((
        p,
        json!({"seed":seed,"steps":frames.len(),"lines":n,"crossings":crossings,"rectangles":rects,"quartets":quartets,"products":moved,"subtrees":subtrees,"rotations":changed,"tested":tested,"frames":frames}),
    ))
}

/// Test the most changed product windows under a provisional schedule,
/// including both endpoints of a swap. A repair can recover a small
/// increase at one endpoint using savings at the other endpoint.
pub fn bridge(
    old: &Program,
    p: Program,
    c: &Options,
    seed: u64,
) -> Result<(Program, Value), String> {
    bridge_compared(old, p, c, seed, false)
}

/// In the paired control, give the parent exactly the same ordered lists
/// of product ranks, widths, solver settings and number of passes. The
/// sampled windows come from the proposal. Which of them can be packed
/// in one pass may differ under the parent.
pub fn bridge_compared(
    old: &Program,
    mut p: Program,
    c: &Options,
    seed: u64,
    compare: bool,
) -> Result<(Program, Value), String> {
    let mut baseline = compare.then(|| old.clone());
    let mut control_tested = 0;
    let mut sampled = Vec::new();
    if let Some(q) = &mut baseline {
        if c.settle > 0 {
            flow::improve(q, 1, 30, c.settle)?;
        }
    }
    let control_placed = baseline.as_ref().map(Program::score);
    let initial = p.score();
    let before = old.score();
    let mut steps = Vec::new();
    if c.settle > 0 {
        flow::improve(&mut p, 1, 30, c.settle)?;
    }
    let placed = p.score();
    let ids = |p: &Program| -> Result<Vec<u32>, String> {
        let tags = p.tags()?;
        Ok(p.ops
            .iter()
            .enumerate()
            .filter(|(_, o)| o.code == Code::Mul)
            .map(|(i, _)| tags[i + 512])
            .collect())
    };
    let ends = ids(old)?
        .into_iter()
        .zip(ids(&p)?)
        .enumerate()
        .filter_map(|(i, (a, b))| (a != b).then_some(i))
        .collect::<Vec<_>>();
    let mut tested = 0;
    for i in 0..c.steps {
        if p == *old || p.score() < before {
            break;
        }
        let key = mix(seed.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15)));
        let mut r = stream(key, 3);
        let width = (c.reach.saturating_sub(r.below(3))).max(4);
        let mut starts = BTreeSet::new();
        let mut order = Vec::new();
        for j in 0..width {
            for &at in &ends {
                let b = at.saturating_sub((j + width / 2) % width).min(4096 - width);
                if starts.insert(b) {
                    order.push(b);
                }
            }
        }
        let mut cfg = c.clone();
        cfg.reach = width;
        for b in candidates(old, &p, &cfg, key)? {
            if starts.insert(b) {
                order.push(b);
            }
        }
        order.truncate(c.targets);
        let solver = recipe(c, key, c.neutral && i + 1 < c.steps);
        let (q, n) = repair(&p, c, &order, width, solver)?;
        if let Some(control) = &mut baseline {
            sampled.push((width, order.clone()));
            let (next, details) = repair(control, c, &order, width, solver)?;
            control_tested += details.tried;
            if let Some(next) = next {
                *control = next;
            }
            if c.settle > 0 {
                flow::improve(control, 1, 30, c.settle)?;
            }
        }
        let mut report = n.report();
        report["width"] = json!(width);
        tested += n.tried;
        if let Some(q) = q {
            p = q;
        }
        if c.settle > 0 {
            flow::improve(&mut p, 1, 30, c.settle)?;
        }
        report["score"] = json!(p.score());
        steps.push(report);
    }
    let residual = ids(old)?
        .into_iter()
        .zip(ids(&p)?)
        .filter(|(a, b)| a != b)
        .count();
    let mut report = json!({"initial":initial,"placed":placed,"endpoints":ends,"residual":residual,"tested":tested,"repairs":steps});
    if let Some(q) = baseline {
        let sha = sutro16::sha256(&q.emit()?);
        let ranks = sutro16::sha256(&json!(sampled).to_string());
        report["control"] = json!({"score":q.verify()?,"sha":sha,"ranks":ranks,"tested":control_tested,"placed":control_placed});
    }
    Ok((p, report))
}

/// Follow a changed row incidence with a sharing attempt between the
/// corresponding columns. Each attempt reuses the same immutable trace.
fn active_crossings(problem: &Problem, id: usize, [from, until]: [usize; 2]) -> Vec<[usize; 2]> {
    let (axis, pair) = decode(id).expect("validated line pair");
    let mut keys = Vec::new();
    for k in 0..16 {
        for m in 0..16 {
            if pair
                .iter()
                .any(|&r| (from..until).contains(&problem.groups.ranks[axis.out(r, m) * 16 + k]))
            {
                keys.push([k, m]);
            }
        }
    }
    keys
}
fn routed(
    problem: &Problem,
    c: &Options,
    id: usize,
    band: [usize; 2],
    seed: u64,
) -> Result<(Option<Program>, Value), String> {
    use super::{joint, Projection};
    let projection = Projection::new(problem, id)?;
    let mut keys = active_crossings(problem, id, band);
    stream(seed, 75).shuffle(&mut keys);
    let mut tries = 0;
    let mut accepted = 0;
    let mut best = None;
    let mut priority = None;
    let mut report = Value::Null;
    let before = &problem.trace.p;
    for [k, m] in keys.into_iter().take(c.tandem) {
        tries += 1;
        let limits = joint::Limits {
            settings: c.pricing,
            width: c.beam,
            budget: 0,
            seed: if c.vary {
                mix(seed ^ ((k * 16 + m) as u64))
            } else {
                0
            },
            hold: false,
            free: c.free,
            sites: c.sites,
        };
        let (Some(q), data) = joint::trellis::search(problem, &projection, [k, m], limits)? else {
            continue;
        };
        let quote = &data["quotes"][0];
        let count = quote["products"].as_u64().unwrap() as usize;
        let gain = before.score() - q.score();
        let rank = (gain, !quote["apart"]["feasible"].as_bool().unwrap(), count);
        accepted += 1;
        if priority.is_none_or(|v| rank > v) {
            let (changed, sets) = differences(before, &q, id)?;
            if changed != count {
                return Err("unexpected trellis label count".into());
            }
            report = json!({"at":[id,k,m],"fees":quote["fees"],"class":quote["class"],
                "apart":quote["apart"],"products":changed,"subtrees":sets,"gain":gain});
            priority = Some(rank);
            best = Some(q);
        }
        if gain > 0 {
            break;
        }
    }
    Ok((
        best,
        json!({"tries":tries,"accepted":accepted,"chosen":report}),
    ))
}
fn tandem(
    p: &Program,
    c: &Options,
    id: usize,
    lines: &Value,
    seed: u64,
) -> Result<(Option<Program>, Value), String> {
    use super::joint;
    let problem = Problem::new(p.clone())?;
    if let Some(band) = c.trellis_band {
        return routed(&problem, c, id, band, seed);
    }
    let (axis, pair) = decode(id)?;
    let mut active = Vec::new();
    if let Some(masks) = lines["pattern"].as_array() {
        for (k, v) in masks.iter().enumerate() {
            let mask = v.as_u64().unwrap();
            for j in 0..16 {
                if mask >> j & 1 != 0 {
                    active.push((k, j));
                }
            }
        }
    }
    let mut r = stream(seed, 27);
    let mut best = None;
    let mut report = Value::Null;
    let mut priority = None;
    let mut tries = 0;
    for i in 0..c.tandem {
        let (k, j) = if active.is_empty() {
            (r.below(16), r.below(16))
        } else {
            active[r.below(active.len())]
        };
        let m = pair[r.below(2)];
        let offset = if axis == crate::phase::Axis::Row {
            256
        } else {
            0
        };
        let j2 = j ^ if r.below(3) == 0 { 1 } else { 1 + r.below(7) };
        let line = offset + 16 * j.min(j2) + j.max(j2);
        let limits = joint::Limits {
            settings: Settings {
                folds: c.pricing.folds.min(1),
                slots: c.pricing.slots.min(1),
                relays: true,
                ..Settings::default()
            },
            width: c.beam,
            budget: 0,
            seed: mix(seed ^ i as u64),
            hold: true,
            free: c.free,
            sites: c.sites,
        };
        tries += 1;
        let (Some(q), stats) = joint::solve(&problem, line, k, m, limits)? else {
            continue;
        };
        if q == *p {
            continue;
        }
        let shifts = p.tiers.iter().zip(&q.tiers).filter(|(a, b)| a != b).count();
        let rank = (
            stats.delta.unwrap(),
            std::cmp::Reverse(stats.fees[0].abs()),
            std::cmp::Reverse(shifts),
        );
        if priority.is_none_or(|v| rank < v) {
            report =
                json!({"at":[line,k,m],"fees":stats.fees,"delta":stats.delta,"changed":shifts});
            priority = Some(rank);
            best = Some(q);
        }
        if stats.fees[0] != 0 || stats.delta.is_some_and(|d| d < 0) {
            break;
        }
    }
    Ok((best, json!({"tries":tries,"chosen":report})))
}
fn polish(p: &Program, c: &Options, seed: u64) -> Result<(Program, Value), String> {
    use sutro_fragment::walk;
    let key = mix(seed ^ 0xfdb915ea6f79);
    let mode = c.post_mode.unwrap_or_else(|| {
        (recipe(c, key, false).mode & !1)
            | walk::sample(6)
            | if c.neutral { walk::CHAIN } else { 0 }
    });
    let cfg = Config {
        seed: key,
        width: c.beam,
        mode,
        pressure: 30,
        span: c.post_span,
        ..Config::default()
    };
    let policy = walk::Options {
        cfg,
        steps: c.post,
        targets: c.post_targets,
        mask: c.method,
        focus: c.post_focus,
        late: true,
        forks: true,
        delay: c.delay as u8,
        through: true,
        width: c.width,
        flow: c.post_flow,
        polish: c.reach,
        ..walk::Options::default()
    };
    if c.trail > 0 {
        super::trajectory::search(p, c, policy, key)
    } else {
        walk::search(p, policy)
    }
}
