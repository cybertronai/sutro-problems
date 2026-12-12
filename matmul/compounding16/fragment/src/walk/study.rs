//! Retain the actual input of each accepted follow-up. The observation
//! borrows the same draws as the search and consumes none of them.
use super::*;
use sutro16::sha256;
mod direct;
mod prices;
mod replay;
mod settle;
mod summary;
mod window;
type Checks = std::collections::BTreeMap<String, Program>;
pub(super) type Visitor<'a> = dyn FnMut(usize, &Program) -> Result<(), String> + 'a;
/// Observe accepted states after the first price exchange and before
/// the follow-up solver. The visitor borrows the program, consumes no
/// walk randomness and can be used even with targets set to zero.
pub fn stream(
    p: &Program,
    c: Options,
    mut visit: impl FnMut(usize, &Program) -> Result<(), String>,
) -> Result<(Program, Value), String> {
    let (q, report, _) = super::run(p, c, None, Some(&mut visit))?;
    Ok((q, report))
}
fn retain(checks: &mut Checks, q: Program) -> Result<String, String> {
    let hash = sha256(&q.emit()?);
    checks.entry(hash.clone()).or_insert(q);
    Ok(hash)
}
fn configured(p: &Program, c: Options) -> Result<Trace<'_>, String> {
    Ok(Trace::new(p)?
        .with_delay(c.delay)
        .with_forks(c.forks)
        .with_late_exports(c.late)
        .with_alias_slots(slots(c)))
}

struct Frame {
    round: usize,
    proposal: Draw,
    exchange: Draw,
    probe: Draw,
    kind: usize,
    count: usize,
    plan: Plan,
    before: Program,
    edited: Program,
    priced: Program,
    patches: Vec<Patch>,
    gains: Vec<(usize, usize, i32)>,
}
#[derive(Default)]
pub(super) struct Record {
    frames: Vec<Frame>,
}
impl Record {
    pub(super) fn observe(
        &mut self,
        step: audit::Step<'_>,
        before: &Program,
        edited: &Program,
        priced: &Program,
        patches: &[Patch],
    ) {
        self.frames.push(Frame {
            round: step.number,
            proposal: step.proposal_draw,
            exchange: step.exchange_draw,
            probe: step.probe_draw,
            kind: step.kind,
            count: step.count,
            plan: step.plan.clone(),
            before: before.clone(),
            edited: edited.clone(),
            priced: priced.clone(),
            patches: patches.to_vec(),
            gains: patches
                .iter()
                .filter(|v| v.gain != 0)
                .map(|p| (p.lo, p.hi, p.gain))
                .collect(),
        });
    }
}
/// Stop at the same endpoint as the ordinary walk. The third return
/// value is the input of its last measured follow-up, if any.
pub fn trace(p: &Program, c: Options) -> Result<(Program, Value, Option<Program>), String> {
    let results = inspect(p, c, 0)?;
    Ok((results.program, results.report, results.precursor))
}
pub struct Study {
    pub program: Program,
    pub report: Value,
    pub precursor: Option<Program>,
    pub controls: std::collections::BTreeMap<String, Program>,
    frames: Vec<Frame>,
}
impl Study {
    /// Follow-up patches for a recorded round, including neutral edits.
    /// Their SSA names refer to that round's post-exchange snapshot.
    /// The optional final tier pass runs after applying these patches.
    pub fn repairs(&self, round: usize) -> Option<&[Patch]> {
        self.frames
            .iter()
            .find(|f| f.round == round)
            .map(|f| f.patches.as_slice())
    }

    /// Round number and schedules before a mutation, after it, and
    /// after the ensuing tier exchange. Includes direct improvements.
    pub fn snapshots(&self) -> impl Iterator<Item = (usize, &Program, &Program, &Program)> {
        self.frames
            .iter()
            .map(|f| (f.round, &f.before, &f.edited, &f.priced))
    }
}
fn parity_steps(
    rec: &Record,
    c: Options,
    checks: &mut Checks,
    report: &mut Value,
) -> Result<Value, String> {
    let mut rows = vec![];
    for frame in rec.frames.iter().filter(|s| s.kind == 14) {
        let mut r = frame.proposal;
        let (w, _, cfg) = setup(c, &mut r);
        let t = configured(&frame.before, c)?;
        let proposal = routes::choose_parity(&t, c, cfg, w, &mut r)?;
        let Some((h, opt)) = proposal.filter(|(h, _)| h.program == frame.edited) else {
            return Err(format!("parity replay diverged at {}", frame.round));
        };
        if h.gain > 0 && frame.round == rec.frames.last().unwrap().round {
            let pair = h.details["pair"].as_u64().ok_or("missing line pair")? as usize;
            report["direct_study"] = direct::study(rec, c, pair, opt, checks)?;
        }
        rows.push(json!({"step":frame.round,"edit":h.details,
            "before":sha256(&frame.before.emit()?),"edited":sha256(&frame.edited.emit()?),
            "width":opt.width,"mask":opt.mask,"cap":opt.cap,"far":opt.length,
            "steps":opt.steps,"slack":opt.slack,"budget":opt.budget,"bases":opt.bases,
            "reassign":opt.reassign,"delta":opt.delta,"seed":cfg.seed,"beam":cfg.width,
            "jitter":cfg.jitter,"mode":cfg.mode,"pressure":cfg.pressure,"span":cfg.span}));
    }
    Ok(Value::Array(rows))
}
/// Level one tests winning windows independently. Level two repeats
/// the walk with specific components disabled and all other streams
/// matched. Levels three and four omit one mutation or one follow-up.
pub fn inspect(p: &Program, c: Options, level: usize) -> Result<Study, String> {
    if level > 4 {
        return Err("expected study level 0 to 4".into());
    }
    let mut record = Record::default();
    let (q, mut report, _) = super::run(p, c, Some(&mut record), None)?;
    let mut controls = Checks::new();
    if level > 0 && !record.frames.is_empty() {
        report["window_study"] = window::study(&record, c, &mut controls)?;
        report["parity_steps"] = parity_steps(&record, c, &mut controls, &mut report)?;
        if report["savings"]["final_exchange"]
            .as_i64()
            .is_some_and(|g| g > 0)
        {
            report["settlement"] =
                settle::study(record.frames.last().unwrap(), c, &q, &mut controls)?;
        }
    }
    if level >= 2 {
        let accepted = report["accepted"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .sum::<usize>();
        if record.frames.is_empty() || record.frames.len() != accepted {
            return Err("matched replay requires at least one accepted mutation".into());
        }
        report["matched"] = replay::compare(&record, c, &q, level, &mut controls)?;
    }
    let Some(last) = record.frames.iter().rev().find(|f| f.plan.width != 0) else {
        return Ok(Study {
            program: q,
            report,
            precursor: None,
            controls,
            frames: record.frames,
        });
    };
    let t = Trace::new(&last.priced)?;
    let wins = last
        .gains
        .iter()
        .map(|&(a, b, g)| {
            let rank = t.mul.partition_point(|v| v.at < a);
            let end = t.mul.partition_point(|v| v.at < b);
            (rank, end, a, b, g)
        })
        .collect::<Vec<_>>();
    report["last_probe"] = json!({"round":last.round,"operator":last.kind,"wins":wins,
        "proposal_seed":last.proposal.0,"exchange_seed":last.exchange.0,"probe_seed":last.probe.0,
        "width":last.plan.width,"seed":last.plan.cfg.seed,"pressure":last.plan.cfg.pressure,"jitter":last.plan.cfg.jitter,
        "before":sha256(&last.before.emit()?),"edited":sha256(&last.edited.emit()?),"priced":sha256(&last.priced.emit()?)});
    Ok(Study {
        program: q,
        report,
        precursor: Some(last.priced.clone()),
        controls,
        frames: record.frames,
    })
}
