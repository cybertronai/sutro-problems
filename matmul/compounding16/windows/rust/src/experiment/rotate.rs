//! Sample equivalent interval placements on the tiers most affected by
//! the recent window changes. All selected cycles are checked by replay.
use super::{LANE, Plan, ResultStep, spread};
use crate::{pack::Candidate, rng::Rng};
use serde_json::json;
use std::collections::BTreeSet;
use std::time::Instant;
use sutro16::{Archive, Program};

pub(super) fn mark(origin: &Program, child: &Program, anchors: &mut BTreeSet<usize>) {
    let changed = |v: usize| origin.tiers[v] != child.tiers[v];
    for (i, op) in child.ops.iter().enumerate() {
        if changed(i + 512) || changed(op.a) || changed(op.b) {
            anchors.insert(i + 512);
        }
    }
}

pub(super) fn run(
    base: &Program,
    origin: &Candidate,
    plan: &Plan,
    branch: usize,
    archive: Option<&mut Archive>,
    anchors: &mut BTreeSet<usize>,
) -> Result<Option<ResultStep>, String> {
    let start = Instant::now();
    let mut p = origin.program.clone();
    let (lo, hi, width) = plan.flow.unwrap_or((2, 8, 2));
    let hi = hi.min(*p.tiers.iter().max().unwrap());
    // Align products by coordinates even if inputs were copied or products
    // moved. Only changed input prices vote for the affected tiers.
    let mut weights = [0usize; 32];
    for (old, new) in spread::charges(base).into_iter().zip(spread::charges(&p)) {
        for (x, y) in old.into_iter().zip(new) {
            if x != y {
                weights[x] += 1;
                weights[y] += 1;
            }
        }
    }
    let seed = (plan.seed as u64).wrapping_add(0xe129bdfu64.wrapping_mul(1 + branch as u64));
    let mut rng = Rng::new(seed);
    let mut ranked = Vec::new();
    for a in lo..hi {
        for b in a + 1..=hi.min(a.saturating_add(width)) {
            let w = weights[a] + weights[b];
            if w == 0 {
                continue;
            }
            ranked.push((w * (20 + rng.below(81)), a, b));
        }
    }
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    let pairs = ranked
        .iter()
        .take(1 + rng.below(3))
        .map(|&(_, a, b)| (a, b))
        .collect::<Vec<_>>();
    if pairs.is_empty() {
        return Ok(None);
    }
    let edits = sutro16::flow::walk(&mut p, &pairs, plan.rotate, |n| rng.below(n))?;
    if p.tiers == origin.program.tiers {
        return Ok(None);
    }
    let new = Candidate::parse(p.emit()?)?;
    if new.program != p || new.score > origin.score {
        return Err("cycle walk increased the score or changed on replay".into());
    }
    let mut changed = BTreeSet::new();
    mark(&origin.program, &p, &mut changed);
    anchors.extend(&changed);
    let mut row = json!({"mode":"rotate","branch":branch,"parent":origin.sha,
        "before":origin.score,"score":new.score,"sha":new.sha,"seed":seed,"pairs":pairs,
        "limit":plan.rotate,"events":edits,"changed":changed});
    if let Some(db) = archive {
        let changes = edits.iter().map(|t| t.2).sum::<usize>();
        let receipt = db.submit(
            &new.text,
            &origin.sha,
            LANE,
            &format!("Rotate {changes} placements on tiers affected by product fees. Seed {seed}."),
            start.elapsed().as_secs_f64(),
        )?;
        if receipt.sha != new.sha || receipt.score != new.score {
            return Err("cycle archive mismatch".into());
        }
        row["archive"] =
            json!({"seq":receipt.seq,"status":receipt.status,"verify_seconds":receipt.verify_s});
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(Some(ResultStep {
        row,
        candidate: Some(new),
    }))
}
