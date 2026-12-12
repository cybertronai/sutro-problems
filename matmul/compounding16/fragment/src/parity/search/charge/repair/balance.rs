//! Rebuild the parity system on a provisionally overfull graph.
//! A second exchange can release scarce slots before the order solve.
//! The pressure changes of individual switches are added before pricing,
//! so moving a violation to another tier incurs that tier's actual cost.
use super::{mix, Contact, Counts, Plan, Trace, N, T};
use crate::parity::{self, search::collect, switches::Labels, Options, Switch};
use serde_json::{json, Value};
use std::cmp::Reverse;
use sutro16::Program;

#[derive(Clone, Copy, Default, Debug)]
pub struct Balance {
    /// Number of complementary pairs tested per extension.
    pub lines: usize,
    /// Number of additional line systems to build.
    pub depth: usize,
    /// Bit 1 accepts relocation, 2 requires a different axis, 4
    /// keeps uncompensated roots, 8 prefers a direct price saving.
    pub mask: usize,
}
#[derive(Clone, Copy, Debug, Default)]
struct Shift {
    freed: usize,
    added: usize,
}
fn shift(t: &Trace<'_>, switches: &[Switch]) -> Shift {
    let mut events = vec![];
    for &s in switches {
        if let Some((l, r, z, w)) = s.impact {
            events.extend([(z, l, 1), (z, r, -1), (w, l, -1), (w, r, 1)]);
        }
        if s.pick.active() {
            s.pick.pressure(t, s, &mut events)
        }
    }
    events.sort_unstable();
    let mut ans = Shift::default();
    let mut demand = 0i32;
    let mut at = 0;
    for (z, k, d) in events {
        if demand != 0 {
            for cut in at..k {
                let prior = -(t.free[cut][z] as i32);
                let delta = (prior + demand).max(0) - prior.max(0);
                if delta < 0 {
                    ans.freed += (-delta) as usize
                } else {
                    ans.added += delta as usize
                }
            }
        }
        at = k;
        demand += d;
    }
    debug_assert_eq!(demand, 0);
    ans
}

fn components(tag: u32) -> [usize; 3] {
    let x = tag as usize;
    if tag >> 31 == 0 {
        return [x >> 20, (x >> 16) & 15, 16];
    }
    if x & 256 == 0 {
        [(x >> 4) & 15, 16, x & 15]
    } else {
        [16, x & 15, (x >> 4) & 15]
    }
}

fn pairs(t: &Trace<'_>, prior: &Plan, seen: &[usize], c: Options, policy: Balance) -> Vec<usize> {
    let mut filled = [false; T];
    for &(_, _, z) in &prior.bad {
        filled[z] = true
    }
    let mut scores = [0usize; 768];
    for (v, &(start, end, reads)) in t.live.iter().enumerate() {
        let own = t.p.tiers[v];
        if !filled[own] {
            continue;
        }
        let mut coverage = 0;
        for &(l, r, z) in &prior.bad {
            if z == own {
                coverage += end.min(r).saturating_sub(start.max(l))
            }
        }
        if coverage == 0 {
            continue;
        }
        for (axis, x) in components(t.tags[v]).into_iter().enumerate() {
            if x == 16
                || c.mask & [parity::ROWS, parity::COLUMNS, parity::INNER][axis] == 0
                || policy.mask & 2 != 0 && axis == prior.id / 256
            {
                continue;
            }
            for y in 0..16 {
                if x != y {
                    let id = axis * 256 + 16 * x.min(y) + x.max(y);
                    scores[id] += coverage * (1 + reads.min(4));
                }
            }
        }
    }
    let mut ids = (0..768)
        .filter(|v| scores[*v] != 0 && !seen.contains(v))
        .collect::<Vec<_>>();
    ids.sort_unstable_by_key(|&id| {
        Reverse(scores[id] * (128 + (mix(prior.key ^ id as u64) as usize & 255)))
    });
    ids
}

fn choose(
    t: &Trace<'_>,
    prior: &Plan,
    seen: &[usize],
    mut c: Options,
    policy: Balance,
    n: &mut Counts,
) -> Option<(Plan, Shift)> {
    c.mask &= !(parity::DEFICIT | parity::PROJECT | parity::LINKS | parity::NEUTRAL);
    c.cap = 80;
    c.cfg.extra += prior.gain;
    c.cfg.seed = mix(prior.key.rotate_left(11) ^ c.cfg.seed);
    let labels = Labels::new(t, c.mask);
    let mut order = vec![];
    for id in pairs(t, prior, seen, c, policy)
        .into_iter()
        .take(policy.lines * 8)
    {
        let list = labels.choices(t, c, id);
        let mut best = 0;
        for s in &list {
            if s.impact.is_none() && !s.pick.active() {
                continue;
            }
            let d = shift(t, std::slice::from_ref(s));
            if d.freed > 0 {
                let released = d.freed * 256 / (d.added + 1);
                best = best.max(released + d.freed);
            }
        }
        if best > 0 {
            let priority = best * (96 + (mix(c.cfg.seed ^ id as u64) as usize & 255));
            order.push((Reverse(priority), id, list));
        }
    }
    order.sort_unstable_by_key(|u| (u.0, u.1));
    let mut chosen = None;
    let mut key = None;
    let mut counts = parity::Counts::default();
    for (_, id, list) in order.into_iter().take(policy.lines) {
        n.side_lines += 1;
        let forest = labels.forests(t, c, id);
        for p in collect(t, id, c, list, &forest, &mut counts) {
            n.side_candidates += 1;
            if p.gain + c.cfg.extra < 0 {
                continue;
            }
            let d = shift(t, &p.switches);
            if d.freed == 0 || d.added >= d.freed && policy.mask & 1 == 0 {
                continue;
            }
            let score = (d.freed as i64 - d.added as i64) * 256
                + p.gain as i64 * if policy.mask & 8 != 0 { 512 } else { 32 };
            let k = (score + (mix(p.key) as i64 & 127), p.key);
            if key.is_none_or(|x| k > x) {
                key = Some(k);
                chosen = Some((p, d));
            }
        }
    }
    chosen
}
fn deficits(t: &Trace<'_>) -> Vec<(usize, usize, usize)> {
    let mut result = vec![];
    for z in 1..T {
        let mut start = None;
        for (i, u) in t.free.iter().enumerate() {
            if u[z] < 0 {
                start.get_or_insert(i);
            } else if let Some(l) = start.take() {
                result.push((l, i, z));
            }
        }
    }
    result.sort_unstable();
    result
}
fn new_links(t: &Trace<'_>, view: &Trace<'_>, width: usize) -> Vec<Contact> {
    let mut links = vec![];
    let values = |tag: u32| {
        let dot = (tag >> 16) as usize;
        let k = tag.trailing_zeros() as usize;
        [(dot & 240) + k, k * 16 + dot % 16, dot]
    };
    for (i, x) in view.mul.iter().enumerate() {
        let a = values(view.tags[x.at + N]);
        let old = values(t.tags[x.at + N]);
        for j in i + 1..(i + width).min(t.mul.len()) {
            let y = view.mul[j];
            let b = values(view.tags[y.at + N]);
            let prior = values(t.tags[y.at + N]);
            for kind in 0..3 {
                if a[kind] == b[kind] && old[kind] != prior[kind] {
                    let fee = |id: usize| {
                        let op = view.p.ops[id];
                        let u = if kind == 2 {
                            id + N
                        } else if ((view.tags[op.a] >> 8) & 1) as usize == kind {
                            op.a
                        } else {
                            op.b
                        };
                        view.p.tiers[u]
                    };
                    let weight = (1 + fee(x.at) + fee(y.at)).min(16) * (width + 2 - (j - i));
                    links.push(Contact {
                        kind,
                        pair: [i, j],
                        weight,
                    })
                }
            }
        }
    }
    links.sort_unstable_by_key(|v| (Reverse(v.weight), v.pair, v.kind));
    links
}

pub(super) struct Combined {
    pub meta: Plan,
    pub log: Vec<Value>,
}
fn area(t: &Trace<'_>) -> usize {
    t.free
        .iter()
        .flat_map(|x| x.iter())
        .filter(|&&v| v < 0)
        .map(|&v| v.unsigned_abs() as usize)
        .sum()
}

pub(super) fn stage(
    t: &Trace<'_>,
    root: &Plan,
    raw: &mut Program,
    c: Options,
    policy: Balance,
    contacts: &mut Vec<Contact>,
    n: &mut Counts,
) -> Result<Option<Combined>, String> {
    let mut meta = Plan {
        id: root.id,
        partner: None,
        switches: root.switches.clone(),
        changed: root.changed,
        bad: root.bad.clone(),
        gain: root.gain,
        key: root.key,
    };
    let mut seen = vec![root.id];
    let mut log = vec![];
    for _ in 0..policy.depth {
        if meta.bad.is_empty() {
            break;
        }
        let view = Trace::build(raw, false)?;
        let Some((other, d)) = choose(&view, &meta, &seen, c, policy, n) else {
            break;
        };
        let expected = area(&view) + d.added - d.freed;
        for &s in &other.switches {
            s.change(raw)
        }
        let next = Trace::build(raw, false)?;
        if area(&next) != expected
            || t.p.score() as i32 - raw.score() as i32 != meta.gain + other.gain
        {
            return Err("unmatched pressure change".into());
        }
        let changed = next
            .mul
            .iter()
            .filter(|v| t.tags[v.at + N] != next.tags[v.at + N])
            .count() as u32;
        if changed == 0 {
            return Ok(None);
        }
        log.push(json!({"pair":other.id,"gain":other.gain,"freed":d.freed,"added":d.added,
            "remaining":expected,"changed":changed,
            "switches":other.switches.iter().map(|s|(s.x,s.y,s.cut,s.reverse,s.gain)).collect::<Vec<_>>()}));
        seen.push(other.id);
        meta.key = mix(meta.key ^ other.key);
        meta.gain += other.gain;
        meta.changed = changed;
        meta.switches.extend(other.switches);
        meta.bad = deficits(&next);
        n.side_steps += 1;
        n.released += d.freed;
        n.relocated += d.added;
    }
    if log.is_empty() && policy.mask & 4 == 0 {
        return Ok(None);
    }
    if !log.is_empty() {
        *contacts = new_links(t, &Trace::build(raw, false)?, c.width);
        n.composed += 1;
    }
    Ok(Some(Combined { meta, log }))
}
