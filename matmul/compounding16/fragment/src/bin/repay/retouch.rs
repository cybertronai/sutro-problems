//! Revisit a nearby product pair on a second mathematical axis. One
//! endpoint has participated in a previous projected contact or repair.
//! The price of a nested exchange is measured before the next repair.
use super::{charge, mix, parity, Layout, Options, Program, Targets, Totals};
use serde_json::{json, Value};

pub fn next(
    p: &mut Program,
    targets: &mut Targets,
    c: Options,
    prior: usize,
    base: usize,
    seed: u64,
    stats: &mut Totals,
) -> Result<Value, String> {
    let layout = Layout::new(p)?;
    let choices = targets.neighbors(&layout, c.parity.width, prior, seed, c.parity.mask);
    if choices.is_empty() {
        return Ok(Value::Null);
    }
    let balance = p.score().saturating_sub(base);
    let mut adopted = None;
    let trace = c.trace(p)?;
    for (n, (id, at)) in choices.into_iter().take(c.retouch).enumerate() {
        let stamp = mix(seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul(id as u64));
        let cost = usize::from(balance < c.credit && n < c.retouch.div_ceil(2));
        let settings = charge::Request {
            debt: cost,
            roots: c.request.roots.min(8),
            attempts: c.request.attempts.min(3),
            target: Some(at),
            ..c.request
        };
        let opts = parity::Options {
            cap: 2,
            cfg: c.config(stamp),
            ..c.parity
        };
        stats.secondary += 1;
        let (offers, _) = charge::menu(&trace, id, opts, settings)?;
        if let Some(q) = offers.into_iter().find(|e| {
            e.contacts
                .iter()
                .any(|c| c.pair.iter().any(|&u| u.abs_diff(at) <= 2))
        }) {
            adopted = Some((id, at, q));
            break;
        }
    }
    let Some((id, at, entry)) = adopted else {
        return Ok(Value::Null);
    };
    let old = p.score();
    let new = entry.change.program.score();
    if new > old.max(base + c.credit) {
        return Err("secondary exchange exceeded the price allowance".into());
    }
    stats.second_hits += 1;
    stats.second_paid += usize::from(new > old);
    *p = entry.change.program;
    targets.extend(&layout, &Layout::new(p)?, &entry.contacts);
    Ok(
        json!({"pair":id,"anchor":at,"before":old,"after":new,"sites":entry.contacts.len(),"changed":entry.change.details["changed"]}),
    )
}
