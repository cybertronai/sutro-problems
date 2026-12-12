//! Route all sixteen uses of an input together. Remove every copy of
//! that input and optimize against the physical room left by the rest of
//! the program. Transfer slots may be inserted at every instruction gap.
mod backward;
mod calendar;
pub mod dot;
mod joint;
pub mod paired;
mod reduction;
mod witness;

use backward::Work;
use calendar::Index;
use serde_json::{json, Value};
use sutro16::{sha256, Program};

const N: usize = 512;
const TIERS: usize = 32;

pub struct ResultSet {
    pub best: Option<Program>,
    pub report: Value,
}

/// Inspect individual replacements, or accept strict ones immediately
/// and repeat complete passes to a fixed point. Order 0 visits inputs
/// in index order. Order 1 reverses on every pass. Higher values seed
/// a deterministic shuffle. An isolated scan checks a single input.
pub fn scan(
    p: &Program,
    width: u32,
    order: Option<u64>,
    input: Option<usize>,
) -> Result<ResultSet, String> {
    if !(1..=16).contains(&width)
        || input.is_some_and(|r| r >= N)
        || input.is_some() && order.is_some()
    {
        return Err("Choose width 1..16 and either one input 0..511 or a pass order".into());
    }
    let mut work = Work::default();
    let mut current = p.clone();
    let mut best = None;
    let mut best_score = p.verify()?;
    let mut edits = vec![];
    let mut seed = order.unwrap_or(0);
    let mut sequence = input.map_or_else(|| (0..N).collect::<Vec<_>>(), |r| vec![r]);
    let (mut passes, mut inspected, mut blocked, mut savings) = (0, 0, 0, 0usize);
    let (mut states, mut events, mut peak, mut widest) = (0, 0, 0, 0);
    loop {
        let accepted = edits.len();
        passes += 1;
        if order == Some(1) {
            sequence.reverse()
        }
        if order.is_some_and(|n| n > 1) {
            for j in 1..sequence.len() {
                sequence.swap(j, crate::labels::draw(&mut seed, j + 1));
            }
        }
        let mut it = sequence.iter().copied().peekable();
        while it.peek().is_some() {
            let index = Index::new(&current, &[])?;
            let mut replace = None;
            for r in it.by_ref() {
                inspected += 1;
                work.prepare(&index, r);
                let before = index.inputs[r].cost;
                // The extra unit distinguishes a tie from no route
                // within the original cost at the chosen width.
                let quote = work.run::<false>(width, before + 1);
                states += quote.states;
                events += quote.events;
                peak = peak.max(quote.peak);
                widest = widest.max(quote.max_width);
                blocked += usize::from(quote.cost > before);
                if quote.cost >= before {
                    continue;
                }
                let path = work.run::<true>(width, before);
                if path.cost != quote.cost {
                    return Err("Relay cost changed during tracing".into());
                }
                let q = path.apply(r, &index, &work, true)?;
                let score = q.score();
                let digest = sha256(&q.emit()?);
                edits.push(json!([r, before, path.cost, score, digest]));
                savings += (before - path.cost) as usize;
                if order.is_some() {
                    replace = Some(q);
                    break;
                }
                if score < best_score {
                    best_score = score;
                    best = Some(q)
                }
            }
            if let Some(q) = replace {
                current = q
            }
        }
        if order.is_none() || edits.len() == accepted {
            break;
        }
    }
    if order.is_some() && !edits.is_empty() {
        best = Some(current)
    }
    let report = json!({
        "width":width,"input":input,"order":order,
        "passes":passes,"inspected":inspected,"blocked":blocked,
        "states":states,"events":events,"peak":peak,"widest":widest,
        "savings":savings,"edits":edits,
    });
    Ok(ResultSet { best, report })
}

/// Apply a sequence of strict improvements to the current program.
/// Recompute every selected path. An entry records the input number,
/// old and new input charges, cumulative score and complete IR digest.
pub fn replay(mut p: Program, edits: &[Value]) -> Result<Program, String> {
    let mut work = Work::default();
    for row in edits {
        let (r, old, new, score, key): (usize, u32, u32, usize, String) =
            serde_json::from_value(row.clone()).map_err(|e| e.to_string())?;
        let index = Index::new(&p, &[])?;
        if r >= N || index.inputs[r].cost != old || new >= old {
            return Err(format!("Invalid raw relay for input {r}"));
        }
        work.prepare(&index, r);
        let path = work.run::<true>(16, old);
        if path.cost != new {
            return Err(format!("Wrong relay price for input {r}"));
        }
        p = path.apply(r, &index, &work, true)?;
        if p.score() != score || sha256(&p.emit()?) != key {
            return Err(format!("Unexpected intermediate program for input {r}"));
        }
    }
    Ok(p)
}

#[cfg(test)]
mod tests;
