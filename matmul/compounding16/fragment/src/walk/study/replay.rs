//! Counterfactual replay with independent streams for proposals, price
//! exchanges and follow-up solves. Each arm advances its own full graph,
//! including neutral follow-ups. A skipped mutation still receives the
//! original proposal's exchange and follow-up budget.
use super::*;
mod tune;
use tune::{Change, Trial};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Omit {
    None,
    Parity,
    Single,
    Saddle,
    Reprice,
    Marginal,
    Frontier,
    FrontierPool,
    FrontierReads,
    FrontierRelay,
    FrontierFork,
    FrontierJoint,
    Smooth,
    SmoothMin,
    Circulation,
    Strands,
    Retire,
    Matrix,
    Pack,
    Inputs,
    Links,
    Project,
    Dots,
    Aliases,
    Triple,
    Exchange,
    FinalFlow,
    Carry,
    EqualCost,
    Relays,
    Pool,
    Repricing,
    Ranked,
    Mutation(usize),
    FollowUp(usize),
    Tune(Change, usize),
}
impl Omit {
    fn skips(self, f: &Frame) -> bool {
        self == Self::Mutation(f.round)
            || self == Self::Parity && f.kind == 14
            || self == Self::Single && f.kind == 3
            || self == Self::Saddle && f.kind == 15
            || self == Self::Reprice && f.kind == 16
            || self == Self::Marginal && f.kind == 17
            || self == Self::Frontier && f.kind == 18
    }
    fn mode(self) -> usize {
        match self {
            Self::EqualCost => crate::VARIED,
            Self::Relays => crate::timing::sum_relays(7),
            Self::Pool => crate::timing::POOL_OUTPUTS,
            _ => 0,
        }
    }
}
fn run(
    frames: &[Frame],
    mut c: Options,
    omit: Omit,
    mut trial: Option<&mut Trial<'_>>,
) -> Result<(Program, Value), String> {
    let baseline = omit == Omit::None;
    c.cfg.mode &= !omit.mode();
    if omit == Omit::Triple {
        c.mask &= !TRIPLE;
    }
    if omit == Omit::Strands {
        c.mask &= !(STRANDS | UNSEEN | RETIRE | MATRIX);
    }
    if omit == Omit::Matrix {
        c.mask = (c.mask & !MATRIX) | STRANDS;
    }
    if omit == Omit::Pack {
        c.mask &= !PACK;
    }
    if omit == Omit::FrontierPool {
        c.mask &= !FRONTIER_POOL
    }
    if omit == Omit::FrontierReads {
        c.mask &= !FRONTIER_READS
    }
    if omit == Omit::FrontierRelay {
        c.mask &= !FRONTIER_RELAY
    }
    if omit == Omit::FrontierFork {
        c.mask &= !FRONTIER_FORK
    }
    if omit == Omit::FrontierJoint {
        c.mask &= !FRONTIER_JOINT
    }
    if omit == Omit::Smooth {
        c.mask &= !(SMOOTH | SMOOTH_MIN | CIRCULATION);
    }
    if omit == Omit::SmoothMin {
        c.mask = (c.mask & !(SMOOTH_MIN | CIRCULATION)) | SMOOTH;
    }
    if omit == Omit::Circulation {
        c.mask = (c.mask & !CIRCULATION) | SMOOTH_MIN;
    }
    if omit == Omit::Inputs {
        c.mask &= !INPUTS;
    }
    if omit == Omit::Retire {
        c.mask = (c.mask & !RETIRE) | STRANDS;
    }
    if omit == Omit::Dots {
        c.mask = (c.mask & !(DOTS | ALIASES)) | REASSIGN;
    }
    if omit == Omit::Aliases {
        c.mask = (c.mask & !ALIASES) | DOTS;
    }
    if omit == Omit::Project {
        c.mask = (c.mask & !PROJECT) | LINKS;
    } else if omit == Omit::Links {
        c.mask &= !(PROJECT | LINKS);
    }
    c.audit = 0;
    let mut q = frames[0].before.clone();
    let before = q.score();
    let mut carried = 0;
    let mut accepted = 0;
    let mut tested = 0;
    let mut steps = 0;
    let mut final_step = 0;
    for f in frames {
        steps += 1;
        final_step = f.round;
        if let Some(t) = trial.as_deref_mut() {
            t.observe(f.round, "before", &q, c)?;
        }
        let mut next = if omit.skips(f) {
            q.clone()
        } else {
            let mut cfg = c;
            if f.kind == 14 && omit == Omit::Repricing {
                cfg.mask &= !BOTH_SIDES;
            }
            let t = configured(&q, c)?;
            match omit {
                Omit::Tune(change, step) if f.kind == 17 && (step == 0 || step == f.round) => {
                    change.run(&t, c, f)?
                }
                _ => perturb(&t, cfg, &mut f.proposal.clone(), f.kind, &mut vec![])?,
            }
            .unwrap_or_else(|| q.clone())
        };
        if baseline && (f.before != q || f.edited != next) {
            return Err(format!("mutation replay diverged at {}", f.round));
        }
        accepted += usize::from(next != q);
        if let Some(t) = trial.as_deref_mut() {
            t.change(f, &next);
            t.observe(f.round, "edited", &next, c)?;
        }
        if omit != Omit::Exchange {
            exchange_profile(
                &mut next,
                c,
                &mut f.exchange.clone(),
                omit == Omit::Ranked,
                None,
            )?;
        }
        if baseline && f.priced != next {
            return Err(format!("tier exchange replay diverged at {}", f.round));
        }
        if let Some(t) = trial.as_deref_mut() {
            t.observe(f.round, "priced", &next, c)?;
        }
        if f.plan.width != 0 && next.score() >= before && omit != Omit::FollowUp(f.round) {
            let mut plan = f.plan.clone();
            plan.cfg.mode &= !omit.mode();
            let (edits, count) = probe(&configured(&next, c)?, c, &mut f.probe.clone(), &plan)?;
            tested += count;
            if baseline && count != f.count {
                return Err(format!("probe replay diverged at {}", f.round));
            }
            if !edits.is_empty() {
                let mut child = apply(&next, edits.iter().collect())?;
                if !matches!(omit, Omit::Exchange | Omit::FinalFlow) && c.mask & FINAL_FLOW != 0 {
                    sutro16::flow::improve(&mut child, 1, 31, 2)?;
                }
                if child.score() < before || omit != Omit::Carry {
                    if child.score() == before {
                        carried += edits.len();
                    }
                    next = child;
                }
            }
        }
        q = next;
        if q.score() < before {
            break;
        }
    }
    let report = json!({"mutations":accepted,"frames":steps,"last":final_step,"probes":tested,"carried":carried});
    Ok((q, report))
}
fn omissions(frames: &[Frame], c: Options, depth: usize) -> Vec<(&'static str, Omit)> {
    let mut arms = vec![
        ("none", Omit::None),
        ("parity", Omit::Parity),
        ("ordinary", Omit::Single),
        ("tier exchanges", Omit::Exchange),
        ("final tier pass", Omit::FinalFlow),
        ("neutral carry", Omit::Carry),
        ("secondary score", Omit::EqualCost),
        ("sum relays", Omit::Relays),
        ("terminal pricing", Omit::Pool),
        ("parity flow", Omit::Repricing),
    ];
    if c.mask & (REASSIGN | VACANCIES | DOTS | ALIASES) != 0 {
        arms.push(("ranked assignment", Omit::Ranked))
    }
    if c.mask & (DOTS | ALIASES) != 0 {
        arms.push(("flexible reduction reads", Omit::Dots))
    }
    if c.mask & ALIASES != 0 {
        arms.push(("flexible raw reads", Omit::Aliases))
    }
    if c.mask & SADDLE != 0 {
        arms.push(("overlapping repair", Omit::Saddle))
    }
    if c.mask & TRIPLE != 0 {
        arms.push(("three tiers", Omit::Triple))
    }
    if c.mask & REPRICE != 0 {
        arms.push(("repriced schedule", Omit::Reprice))
    }
    if c.mask & MARGINAL != 0 {
        arms.push(("cut pricing", Omit::Marginal))
    }
    if c.mask & FRONTIER != 0 {
        arms.push(("joint schedules and prices", Omit::Frontier))
    }
    if c.mask & FRONTIER_POOL != 0 {
        arms.push(("merged proposals", Omit::FrontierPool))
    }
    if c.mask & FRONTIER_READS != 0 {
        arms.push(("reader prices in selection", Omit::FrontierReads))
    }
    if c.mask & FRONTIER_RELAY != 0 {
        arms.push(("transfers in selection", Omit::FrontierRelay))
    }
    if c.mask & FRONTIER_FORK != 0 {
        arms.push(("paired copy reconstruction", Omit::FrontierFork))
    }
    if c.mask & FRONTIER_JOINT != 0 {
        arms.push(("joint raw forks", Omit::FrontierJoint))
    }
    if c.mask & (SMOOTH | SMOOTH_MIN | CIRCULATION) != 0 {
        arms.push(("bounded cut prices", Omit::Smooth))
    }
    if c.mask & (SMOOTH_MIN | CIRCULATION) != 0 {
        arms.push(("ramp selection", Omit::SmoothMin))
    }
    if c.mask & CIRCULATION != 0 {
        arms.push(("minimum variation circulation", Omit::Circulation))
    }
    if c.mask & (STRANDS | UNSEEN | RETIRE | MATRIX) != 0 {
        arms.push(("chronological raw assignment", Omit::Strands))
    }
    if c.mask & MATRIX != 0 {
        arms.push(("finite mask domains", Omit::Matrix))
    }
    if c.mask & PACK != 0 {
        arms.push(("packed follow-ups", Omit::Pack))
    }
    if c.mask & INPUTS != 0 {
        arms.push(("multiple incoming versions", Omit::Inputs))
    }
    if c.mask & RETIRE != 0 {
        arms.push(("cross-tier retirement", Omit::Retire))
    }
    if c.mask & (LINKS | PROJECT) != 0 {
        arms.push(("new links", Omit::Links))
    }
    if c.mask & PROJECT != 0 {
        arms.push(("projected parity", Omit::Project))
    }
    if depth >= 3 {
        arms.extend(
            frames
                .iter()
                .map(|f| ("one mutation", Omit::Mutation(f.round))),
        )
    }
    if depth >= 4 {
        arms.extend(
            frames
                .iter()
                .filter(|f| f.plan.width != 0)
                .map(|f| ("one follow-up", Omit::FollowUp(f.round))),
        )
    }
    arms
}
pub(super) fn compare(
    rec: &Record,
    c: Options,
    actual: &Program,
    depth: usize,
    checks: &mut Checks,
) -> Result<Value, String> {
    let arms = omissions(&rec.frames, c, depth);
    let mut rows = vec![];
    for (name, omit) in arms {
        let (q, mut row) = run(&rec.frames, c, omit, None)?;
        if omit == Omit::None && q != *actual {
            return Err("full carry replay diverged".into());
        }
        row["omitted"] = json!(name);
        if let Omit::Mutation(i) | Omit::FollowUp(i) = omit {
            row["step"] = json!(i)
        }
        row["score"] = json!(q.verify()?);
        row["child"] = json!(retain(checks, q)?);
        rows.push(row);
    }
    Ok(Value::Array(rows))
}
