//! Test a calendar hint on the physical IR. Arithmetic ranks are one-based.
//! Keep raw slots where they are, then allow whole trajectories to select
//! new slots on the expanded timeline. Partial terms retain their labels.
use super::{clock::Clock, settle, Archive, Config, Index, Instant, Rates, Value, LANE};
use crate::{json, sha256, Code, Program, N};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn pairs(c: &Config, parent: &str) -> Result<Vec<[usize; 2]>, String> {
    if let Some(pair) = c.swap {
        return Ok(vec![pair]);
    }
    let bytes = std::fs::read(&c.calendar).map_err(|e| e.to_string())?;
    let records: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if records["sha"] != parent {
        return Err("calendar identifies a different parent".into());
    }
    let mut ids = vec![];
    for x in records["negative"]
        .as_array()
        .ok_or("missing calendar records")?
        .iter()
        .take(c.stop)
        .skip(c.start)
        .step_by(c.stride)
    {
        let key: [usize; 2] = serde_json::from_value(x[4].clone()).map_err(|e| e.to_string())?;
        if key[0] == 0 || key[0] >= key[1] || key[1] > 7936 {
            return Err("invalid calendar pair".into());
        }
        ids.push(key);
        if ids.len() == c.trials {
            break;
        }
    }
    Ok(ids)
}

// Order is a permutation of zero-based arithmetic ranks. A strict swap,
// both rotations, then whole contiguous packets crossing the same cut.
// A permutation with a forward dependency will be rejected below.
#[derive(Clone, Debug)]
struct Order {
    lo: usize,
    permutation: Vec<usize>,
}
fn moves([left, right]: [usize; 2], span: usize) -> Vec<Order> {
    let lo = left - 1;
    let hi = right;
    let mut orders = vec![];
    let mut seen = BTreeSet::new();
    let mut push = |mut a: usize, mut permutation: Vec<usize>| {
        while permutation
            .last()
            .is_some_and(|&j| j + 1 == a + permutation.len())
        {
            permutation.pop();
        }
        let skip = permutation
            .iter()
            .enumerate()
            .take_while(|(j, x)| a + j == **x)
            .count();
        a += skip;
        permutation.drain(..skip);
        if permutation.is_empty() || !seen.insert((a, permutation.clone())) {
            return;
        }
        orders.push(Order { lo: a, permutation })
    };
    let mut order = (lo..hi).collect::<Vec<_>>();
    order.swap(0, hi - lo - 1);
    push(lo, order);
    if span == 0 {
        return orders;
    }
    for size in 1..=span {
        for offset in 0..size {
            if let Some(a) = lo.checked_sub(offset) {
                let b = a + size;
                if b < hi {
                    push(a, (b..hi).chain(a..b).collect())
                }
            }
            let b = hi + offset;
            if b <= 7936 && b.saturating_sub(size) > lo {
                let a = b - size;
                push(lo, (a..b).chain(lo..a).collect());
            }
        }
        // Exchange a packet ending at left with another beginning at
        // right. Allow the intervening arithmetic to retain its order.
        for first in 1..=size {
            for second in 1..=size {
                if first.max(second) != size || left < first || right + second > 7937 {
                    continue;
                }
                let a = left - first;
                let b = right - 1 + second;
                push(a, (hi - 1..b).chain(left..hi - 1).chain(a..left).collect())
            }
        }
    }
    orders
}
// Require a second exact transposition, keeping the other packet's edits.
// Interleaved ranges are allowed when neither endpoint was moved.
fn companion(o: Order, pair: Option<[usize; 2]>) -> Option<Order> {
    let Some([a, b]) = pair else { return Some(o) };
    let lo = o.lo.min(a - 1);
    let hi = (o.lo + o.permutation.len()).max(b);
    let mut ids = (lo..hi).collect::<Vec<_>>();
    ids[o.lo - lo..o.lo - lo + o.permutation.len()].copy_from_slice(&o.permutation);
    let (u, v) = (a - 1 - lo, b - 1 - lo);
    if ids[u] != a - 1 || ids[v] != b - 1 {
        return None;
    }
    ids.swap(u, v);
    Some(Order {
        lo,
        permutation: ids,
    })
}
struct Proposed {
    program: Program,
    lo: usize,
    hi: usize,
    names: Vec<usize>,
    redirected: usize,
    reassigned: usize,
}

// Replace a forward arithmetic dependency by a term of the same
// output whose old deadline is later. Every term is consumed once.
// A later replacement may in turn have to wait for another product.
fn repair(q: &mut Program, symbols: &[u32], lo: usize) -> Option<usize> {
    let n = q.ops.len();
    let mut count = 0;
    for i in lo..n {
        let op = q.ops[i];
        let limit = if op.code == Code::Copy { 1 } else { 2 };
        for side in 0..limit {
            let v = if side == 0 { q.ops[i].a } else { q.ops[i].b };
            if v < N + i {
                continue;
            }
            let group = symbols[v] >> 16;
            let mut choice = None;
            let mut best = None;
            for j in i + 1..n {
                let later = q.ops[j];
                let limit = if later.code == Code::Copy { 1 } else { 2 };
                for (field, &u) in [later.a, later.b][..limit].iter().enumerate() {
                    if u >= N + i || symbols[u] >> 16 != group {
                        continue;
                    }
                    let key = (v >= N + j, j - i, q.tiers[u].abs_diff(q.tiers[v]), u);
                    if best.is_none_or(|b| key < b) {
                        best = Some(key);
                        choice = Some((j, field, u));
                    }
                }
                if best.is_some_and(|x| !x.0) {
                    break;
                }
            }
            let (j, field, u) = choice?;
            let set = |q: &mut Program, i: usize, field: usize, x: usize| {
                if field == 1 {
                    q.ops[i].b = x
                } else {
                    q.ops[i].a = x;
                    if q.ops[i].code == Code::Copy {
                        q.ops[i].b = x
                    }
                }
            };
            set(q, i, side, u);
            set(q, j, field, v);
            count += 1;
        }
    }
    Some(count)
}
fn propose(
    t: &Index<'_>,
    ops: &[usize],
    order: &Order,
    k: usize,
    inventory: bool,
) -> Option<Proposed> {
    let slots = &ops[order.lo..order.lo + order.permutation.len()];
    let lo = slots[0];
    let hi = slots[slots.len() - 1] + 1;
    let mut q = t.p.clone();
    let mut map = (N + lo..N + hi).collect::<Vec<_>>();
    let mut weights = [0usize; N];
    for (&slot, &index) in slots.iter().zip(&order.permutation) {
        let old = ops[index];
        q.ops[slot] = t.p.ops[old];
        q.tiers[N + slot] = t.p.tiers[N + old];
        map[old - lo] = N + slot;
        if slot != old && q.ops[slot].code == Code::Mul {
            for v in [q.ops[slot].a, q.ops[slot].b] {
                let id = t.tags[v] as usize % N;
                weights[id] += 10 + slot.abs_diff(old) + usize::from(old + 1 == t.lives[v].1) * 5;
            }
        }
    }
    let lift = |v: usize| {
        if v >= N + lo && v < N + hi {
            map[v - N - lo]
        } else {
            v
        }
    };
    let mut redirected = 0;
    let mut need = false;
    for (i, o) in q.ops.iter_mut().enumerate().skip(lo) {
        let mut adopt = |v: usize| -> Option<usize> {
            let next = lift(v);
            if next < N + i {
                return Some(next);
            }
            if t.tags[v] >> 31 == 0 {
                if !inventory {
                    return None;
                }
                need = true;
                return Some(next);
            }
            // A moved product may have crossed a raw copy. Its source is
            // chosen afresh by the flow. Supply a valid provisional edge.
            let name = t.tags[v] as usize % N;
            weights[name] += 100;
            redirected += 1;
            let mut u = v;
            while u >= N + i {
                u = t.p.ops[u - N].a
            }
            Some(u)
        };
        o.a = adopt(o.a)?;
        o.b = if o.code == Code::Copy {
            o.a
        } else {
            adopt(o.b)?
        };
        if i < hi && o.code == Code::Copy && t.tags[N + i] >> 31 != 0 {
            weights[t.tags[N + i] as usize % N] += 6;
        }
    }
    for v in &mut q.outputs {
        *v = lift(*v)
    }
    let mut names = (0..N).filter(|&v| weights[v] > 0).collect::<Vec<_>>();
    names.sort_unstable_by_key(|&id| (std::cmp::Reverse(weights[id]), id));
    names.truncate(k);
    let reassigned = if need {
        let mut tags = t.tags.clone();
        for (i, &j) in map.iter().enumerate() {
            tags[j] = t.tags[N + lo + i]
        }
        repair(&mut q, &tags, lo)?
    } else {
        0
    };
    q.verify().ok()?;
    Some(Proposed {
        program: q,
        lo,
        hi,
        names,
        redirected,
        reassigned,
    })
}
pub(super) fn run(
    t: &Index<'_>,
    parent: &str,
    c: &Config,
    db: &mut Archive,
    start: Instant,
    rates: Rates,
) -> Result<Value, String> {
    let tasks = pairs(c, parent)?;
    let positions =
        t.p.ops
            .iter()
            .enumerate()
            .filter_map(|(i, o)| (o.code != Code::Copy).then_some(i))
            .collect::<Vec<_>>();
    if positions.len() != 7936 {
        return Err("calendar requires classical arithmetic counts".into());
    }
    let mut cases = Vec::new();
    let mut seen = BTreeSet::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut choices = 0;
    let mut accepted = 0;
    let mut proposed = 0;
    let mut invalid = 0;
    let mut best = None;
    let initial = t.p.score();
    let target = initial + c.debt - usize::from(!c.keep);
    let mut grade = (usize::MAX, usize::MAX, 0usize);
    let mut winner = Value::Null;
    'outer: for (task, &pair) in tasks.iter().enumerate() {
        for o in moves(pair, c.bundle) {
            let Some(o) = companion(o, c.partner) else {
                continue;
            };
            if !seen.insert(o.permutation.clone()) {
                continue;
            }
            let Some(x) = propose(t, &positions, &o, c.carriers, c.inventory) else {
                invalid += 1;
                continue;
            };
            proposed += 1;
            let mut cfg = c.clone();
            if !x.names.is_empty() && c.mode & 8589934592 == 0 {
                cfg.roster = x.names;
                cfg.carriers = 0;
            }
            let mut clock = Clock::new(&rates, x.lo, x.hi, x.program.ops.len() + 1, c.pad);
            let lives = x.program.lives();
            if c.mode & 33554432 == 0 {
                clock.tighten(&lives)?;
            }
            let mut d = settle::Detail::default();
            let (lower, child) = d.run(
                &x.program,
                &lives,
                &cfg,
                &clock,
                target,
                c.mode & 67108864 != 0,
            )?;
            choices += d.choices;
            *counts.entry(d.outcome.clone()).or_default() += 1;
            let row = json!({"task":task,"hint":pair,"cuts":[x.lo,x.hi],"ranks":o.permutation.iter().map(|j|j+1).collect::<Vec<_>>(),
                "redirected":x.redirected,"reassigned":x.reassigned,"lower":lower,"assignment":d.json(),"tiers":d.edits});
            if c.detail || cases.len() < 8 {
                cases.push(row.clone());
            }
            if let Some(q) = child {
                accepted += 1;
                let rank = (
                    q.score(),
                    q.ops.len(),
                    usize::MAX - d.changed - d.raw.changed - d.rewired,
                );
                if rank < grade {
                    grade = rank;
                    best = Some(q);
                    winner = row;
                    if rank.0 < initial && c.mode & 8388608 == 0 {
                        break 'outer;
                    }
                }
            }
        }
    }
    let child = best.as_ref().unwrap_or(t.p);
    let score = child.verify()?;
    child.addresses()?;
    let text = child.emit()?;
    let key = sha256(&text);
    if !c.expected.is_empty() && key != c.expected {
        return Err(format!("unexpected calendar result {key}"));
    }
    if db.official(&text)?["score"] != score || Program::parse(&text)?.verify()? != score {
        return Err("calendar endpoint failed verification".into());
    }
    let mut row = json!({"windows":proposed,"complete":accepted,"states":choices,"stats":{"limited":0,"clipped":0,"skipped":invalid},
        "sha":key,"score":score,"copies":child.ops.len()-7936,"parent":parent,"initial":initial,"solved":best.is_some(),"winner":winner,
        "calendar":{"certificate":rates.digest,"pairs":tasks.len(),"target":target,"outcomes":counts,"detail":cases}});
    if c.submit && (score < initial || c.keep && score == initial && key != parent) {
        let note=format!("Reorder a calendar packet around arithmetic ranks {} and {} and reroute whole raw trajectories on the physical timeline.",winner["hint"][0],winner["hint"][1]);
        let rec = db.submit(&text, parent, LANE, &note, start.elapsed().as_secs_f64())?;
        if rec.sha != key || rec.score != score {
            return Err("calendar submission mismatch".into());
        }
        row["receipt"] = json!([rec.seq, rec.status]);
    }
    if !c.output.is_empty() && best.is_some() {
        std::fs::write(&c.output, text).map_err(|e| e.to_string())?
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interleaved_companion_is_exact_and_disjoint() {
        let swap = || moves([4, 7], 0).remove(0);
        assert!(companion(swap(), Some([3, 4])).is_none());
        let left = companion(swap(), Some([2, 5])).unwrap();
        assert_eq!(left.lo, 1);
        assert_eq!(left.permutation, [4, 2, 6, 1, 5, 3]);
        let right = companion(swap(), Some([5, 9])).unwrap();
        assert_eq!(right.lo, 3);
        assert_eq!(right.permutation, [6, 8, 5, 3, 7, 4]);
    }
    #[test]
    fn bundled_swaps_preserve_the_other_ranks() {
        for pair in [[1, 2], [4, 7], [1343, 1346], [7934, 7936]] {
            let entries = moves(pair, 4);
            assert!(entries.len() > 3);
            for row in entries {
                let mut ids = row.permutation;
                ids.sort_unstable();
                assert_eq!(ids, (row.lo..row.lo + ids.len()).collect::<Vec<_>>());
                assert!(row.lo + ids.len() <= 7936);
            }
        }
    }
}
