//! Compose equal-cost strip reassignments before solving windows around
//! their changed input demands. The strip changes retain product order,
//! while a fragment repair can choose a new order inside its window.
use crate::{
    duplex,
    phase::{self, Axis},
};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use sutro16::{flow, Code, Program};
use sutro_copy_search::Mt;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub fragment: usize,
    pub neutral: bool,
    pub forks: bool,
    pub delay: u8,
    pub beam: usize,
    pub pairs: usize,
    pub width: usize,
    pub count: usize,
    pub budget: usize,
    pub flow: usize,
    pub rotate: usize,
    pub cfg: duplex::Settings,
}
// Operation ID, product identity, reads at this product and its leading
// copies, and the multiplication ranks of the two operand definitions.
type ProductFeatures = (usize, u32, [usize; 2], [usize; 2]);
fn features(p: &Program) -> Result<Vec<ProductFeatures>, String> {
    let tags = p.tags()?;
    let mut ids = vec![];
    let mut seq = vec![0; 512];
    let mut cost = 0;
    for (i, op) in p.ops.iter().enumerate() {
        let a = p.tiers[op.a];
        if op.code == Code::Copy {
            cost += a
        }
        if op.code == Code::Mul {
            ids.push((
                i + 512,
                tags[i + 512],
                [a + p.tiers[op.b], cost],
                [seq[op.a], seq[op.b]],
            ));
            cost = 0;
        }
        seq.push(ids.len());
    }
    Ok(ids)
}
pub fn run(old: &Program, cfg: Settings, seed: u32) -> Result<(Program, Value), String> {
    let mut rng = Mt::native(seed);
    let mut pairs = Vec::new();
    for axis in [Axis::Row, Axis::Column] {
        for pair in phase::pairs(axis) {
            pairs.push((axis, pair))
        }
    }
    rng.shuffle(&mut pairs);
    let mut trace = duplex::Trace::new(old.clone())?;
    let mut moves = Vec::new();
    for &(axis, pair) in pairs.iter().take(cfg.pairs) {
        let (q, info) = duplex::search(&trace, axis, pair, cfg.cfg)?;
        if q != trace.p {
            moves.push(json!([axis.name(), pair, info["mask"], info["removed"]]));
            trace = duplex::Trace::new(q)?;
        }
    }
    let mut p = trace.p;
    let direct = p.score();
    let removed = old.ops.len() as isize - p.ops.len() as isize;
    let mut rotations = 0;
    if cfg.rotate > 0 {
        let mut tiers = Vec::new();
        for lo in 1..13 {
            for hi in lo + 1..=(lo + 2).min(13) {
                tiers.push((lo, hi))
            }
        }
        rng.shuffle(&mut tiers);
        tiers.truncate(3 + rng.below(15));
        rotations = flow::walk(&mut p, &tiers, cfg.rotate, |n| rng.below(n))?
            .iter()
            .map(|x| x.2)
            .sum()
    }
    if cfg.flow > 0 {
        flow::improve(&mut p, 1, 29, cfg.flow)?;
    }
    let placed = p.score();
    let before = features(old)?;
    let after = features(&p)?;
    let mut options = Vec::new();
    let mut products = 0;
    for (i, (a, b)) in before.iter().zip(after).enumerate() {
        let (t, tag, cost, sources) = b;
        let increase = (cost[0] + cost[1]).saturating_sub(a.2[0] + a.2[1]);
        let changed = tag != a.1;
        products += usize::from(changed);
        let points = increase.min(4) * 4
            + 3 * usize::from(a.2 != cost)
            + usize::from(changed)
            + 2 * usize::from(sources != a.3);
        options.push((points * (1 + rng.below(3)), rng.next(), t, i));
    }
    options.sort_unstable_by(|a, b| b.cmp(a));
    let mut windows = BTreeSet::new();
    let mut repairs = Vec::new();
    if cfg.fragment > 0 {
        let w = cfg.fragment;
        if !(3..=24).contains(&w) {
            return Err("fragment width must be in 3..=24".into());
        }
        let trace = sutro_fragment::Trace::new(&p)?
            .with_late_exports(true)
            .with_forks(cfg.forks)
            .with_delay(cfg.delay);
        let options_cfg = sutro_fragment::Config {
            width: cfg.beam,
            span: 6,
            choices: 3,
            jitter: 19,
            seed: seed as u64,
            extra: if cfg.neutral { 0 } else { -1 },
            guide: 90,
            pressure: [30, 60, 90, 120][rng.below(4)],
            mode: 0,
        };
        let mut selected = Vec::new();
        for &(_, _, _, i) in &options {
            if windows.len() >= cfg.count {
                break;
            }
            let start = i.saturating_sub(rng.below(w)).min(4096 - w);
            if !windows.insert((start, start + w)) {
                continue;
            }
            let Some(block) = trace.extract(start, start + w) else {
                continue;
            };
            if selected
                .iter()
                .any(|q: &sutro_fragment::Patch| q.lo < block.hi && block.lo < q.hi)
            {
                continue;
            }
            if let Some(q) = sutro_fragment::solve(&block, options_cfg)?.0 {
                if q.gain > 0 || (cfg.neutral && q.gain == 0 && !q.order.is_sorted()) {
                    selected.push(q)
                }
            }
        }
        if !selected.is_empty() {
            repairs.extend(selected.iter().map(|q| (q.lo, q.hi, q.gain)));
            p = sutro_fragment::apply(&p, selected.iter().collect())?
        }
    } else {
        let width = cfg.width;
        if !(5..=64).contains(&width) {
            return Err("repair width must be in 5..=64".into());
        }
        for &(_, _, t, _) in &options {
            if windows.len() >= cfg.count {
                break;
            }
            let a = t
                .saturating_sub(rng.below(width))
                .clamp(512, p.tiers.len() - width);
            windows.insert((a, a + width));
        }
        if !windows.is_empty() {
            let policy =
                sutro_windows::experiment::DOWN.replace("SPAN", &(width - 3).min(20).to_string());
            let positions = windows.iter().copied().collect::<Vec<_>>();
            if let Some(q) = sutro_windows::repair(
                &p,
                &positions,
                cfg.budget,
                (seed & 0x7fff_ffff) as usize,
                1,
                &policy,
            )? {
                p = q
            }
        }
    }
    let score = p.verify()?;
    p.addresses()?;
    Ok((
        p,
        json!({"seed":seed,"products":products,"direct":direct,"placed":placed,"score":score,"removed":removed,
        "moves":moves,"rotated":rotations,"windows":windows.len(),"repairs":repairs}),
    ))
}
/// Compare the endpoints. The total number of positions affected before
/// the repair steps can be larger than the differences that survive.
fn endpoint(old: &Program, new: &Program) -> Result<Value, String> {
    let ids = |p: &Program| -> Result<Vec<u32>, String> {
        let tags = p.tags()?;
        Ok(p.ops
            .iter()
            .zip(&tags[512..])
            .filter_map(|(op, &tag)| (op.code == Code::Mul).then_some(tag))
            .collect())
    };
    let products = ids(old)?
        .into_iter()
        .zip(ids(new)?)
        .filter(|(a, b)| a != b)
        .count();
    let mut add = 0;
    let mut copy = 0;
    let mut mul = 0;
    let mut output = 0;
    for (p, sign) in [(old, -1i32), (new, 1i32)] {
        for op in &p.ops {
            let a = sign * p.tiers[op.a] as i32;
            let b = sign * p.tiers[op.b] as i32;
            match op.code {
                Code::Copy => copy += a,
                Code::Mul => mul += a + b,
                Code::Add => add += a + b,
            }
        }
        output += sign * p.outputs.iter().map(|&v| p.tiers[v] as i32).sum::<i32>();
    }
    if add + copy + mul + output != new.score() as i32 - old.score() as i32 {
        return Err("endpoint price mismatch".into());
    }
    Ok(
        json!({"products":products,"fewer_copies":old.ops.len() as i32-new.ops.len() as i32,
        "cost_change":{"add":add,"copy":copy,"mul":mul,"output":output}}),
    )
}
pub fn walk(
    old: &Program,
    cfg: Settings,
    seed: u32,
    rounds: usize,
) -> Result<(Program, Value), String> {
    if rounds <= 1 {
        let (p, mut info) = run(old, cfg, seed)?;
        info["endpoint"] = endpoint(old, &p)?;
        return Ok((p, info));
    }
    let mut p = old.clone();
    let mut stages = Vec::new();
    let mut products = 0;
    let mut windows = 0;
    for i in 0..rounds {
        let trial = seed.wrapping_add((i as u32).wrapping_mul(65537)) & 0x7fff_ffff;
        let (q, data) = run(&p, cfg, trial)?;
        products += data["products"].as_u64().unwrap();
        windows += data["windows"].as_u64().unwrap();
        stages.push(data);
        p = q;
    }
    let score = p.score();
    let endpoint = endpoint(old, &p)?;
    Ok((
        p,
        json!({"seed":seed,"products":products,"score":score,"windows":windows,"stages":stages,"endpoint":endpoint}),
    ))
}
