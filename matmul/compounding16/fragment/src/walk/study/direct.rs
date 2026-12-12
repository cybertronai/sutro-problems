//! Replay a directly profitable line exchange at the same pair on
//! each earlier state. Keep the candidate ranking seed fixed while the
//! incidence system and all capacity constraints change with the graph.
use super::*;
use crate::parity;

pub(super) fn study(
    rec: &Record,
    c: Options,
    pair: usize,
    opt: parity::Options,
    checks: &mut Checks,
) -> Result<Value, String> {
    let last = rec.frames.last().unwrap();
    let solve = |p: &Program, settings: parity::Options| {
        parity::sweep(&configured(p, c)?, settings, Some(pair), 0, 1)
    };
    let probe = |p: &Program| -> Result<Value, String> {
        let (hit, n) = solve(p, opt)?;
        Ok(json!([hit.map(|h| h.gain), n.work.limited]))
    };
    let mut stages = vec![];
    for frame in &rec.frames {
        let before = probe(&frame.before)?;
        let (edit, price) = if frame.round == last.round {
            (Value::Null, Value::Null)
        } else {
            (probe(&frame.edited)?, probe(&frame.priced)?)
        };
        stages.push(json!([frame.round, frame.kind, before, edit, price]));
    }
    let mut isolated = vec![];
    for (name, settings) in [
        ("none", opt),
        (
            "local repairs",
            parity::Options {
                mask: opt.mask | parity::DIRECT,
                ..opt
            },
        ),
        ("reassignment", parity::Options { reassign: 0, ..opt }),
        ("additional bases", parity::Options { bases: 0, ..opt }),
        (
            "charged triples",
            parity::Options {
                mask: opt.mask & !parity::TRIPLES,
                ..opt
            },
        ),
        (
            "additional bases and triples",
            parity::Options {
                mask: opt.mask & !parity::TRIPLES,
                bases: 0,
                ..opt
            },
        ),
    ] {
        let (hit, n) = solve(&last.before, settings)?;
        if name == "none" && hit.as_ref().is_none_or(|h| h.program != last.edited) {
            return Err("isolated direct exchange diverged".into());
        }
        let mut row = json!({"omitted":name,"gain":hit.as_ref().map(|h|h.gain),"limited":n.work.limited,"flows":n.flows,"solves":n.solved});
        if let Some(h) = hit {
            row["costs"] = json!(window::charges(&h.program));
            row["score"] = json!(h.program.verify()?);
            row["child"] = json!(retain(checks, h.program)?)
        }
        isolated.push(row);
    }
    Ok(
        json!({"pair":pair,"before":window::charges(&last.before),"stages":stages,"isolated":isolated}),
    )
}
