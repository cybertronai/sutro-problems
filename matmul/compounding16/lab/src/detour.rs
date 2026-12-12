//! Pay for a product permutation locally. Try to recover the cost by
//! reordering its surroundings, rescheduling copies and reassigning tiers.
//! Each proposed increase stays private. A tie is carried to the next pass
//! only if at least one of the proposed pair inversions actually survived.
mod overlap;
use crate::arm::Trial;
use serde_json::{json, Value};
use std::cmp::Reverse;
use sutro16::{flow, sha256, Code, Program};
use sutro_copy_search::Mt;
use sutro_fragment::{
    apply, cache::motif, parity::marginal::frontier::forks::order, reserve, solve, solve_at,
    timing, Config, Patch, Trace, VARIED,
};

const N: usize = 512;
const PAIRS: [[usize; 2]; 8] = [
    [1, 2],
    [1, 2],
    [1, 2],
    [1, 3],
    [1, 4],
    [1, 5],
    [2, 3],
    [1, 3],
];

struct Edit {
    at: usize,
    width: usize,
    seed: u64,
    patch: Patch,
    priority: i32,
}

fn trace(p: &Program) -> Result<Trace<'_>, String> {
    Ok(Trace::new(p)?
        .with_delay(1)
        .with_alias_slots(7)
        .with_forks(true)
        .with_late_exports(true))
}

fn config(seed: u64, width: usize, extra: i32) -> Config {
    Config {
        seed,
        width,
        extra,
        span: 0,
        choices: 3,
        pressure: 45,
        jitter: 22,
        mode: reserve::JOINT_BOUND
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | timing::sum_relays(1)
            | VARIED,
        ..Config::default()
    }
}

fn candidates(p: &Program, arm: &str, rng: &mut Mt, budget: usize) -> Result<Vec<Edit>, String> {
    let t = trace(p)?;
    let mut list = vec![];
    for _ in 0..budget {
        let width = if arm == "detour_large" {
            10 + rng.below(4)
        } else {
            6 + rng.below(6)
        };
        let mut at = rng.below(4097 - width);
        if arm == "detour_ends" {
            at = rng.below(802 - width) + if rng.below(2) == 0 { 0 } else { 3295 };
        }
        let charge = match arm {
            "detour_neutral" => 0,
            "detour_distant" => 2,
            _ => 1,
        };
        let seed = rng.next() as u64;
        let c = config(seed, if width > 10 { 236 } else { 138 }, charge);
        let Some(f) = t.extract_with(at, at + width, c.mode) else {
            continue;
        };
        let Some(patch) = solve_at(&f, c)?.0 else {
            continue;
        };
        if patch.gain != -charge || patch.order.len() != width {
            return Err("Unexpected paid permutation or charge".into());
        }
        let changed = inversions(&patch.order).count();
        if changed == 0 {
            continue;
        }
        let m = motif(&f);
        let distance = patch
            .order
            .windows(2)
            .map(|p| p[0].saturating_sub(p[1]))
            .max()
            .unwrap_or(0);
        let value = match arm {
            "detour_distant" => 3 * distance + changed,
            "detour_target" => 14usize.saturating_sub(changed),
            _ => changed.min(9) + m.reuse.iter().sum::<i32>().max(0).min(9) as usize,
        };
        list.push(Edit {
            patch,
            at,
            width,
            seed,
            priority: ((1 + value) * (5 + rng.below(31))) as i32,
        });
    }
    list.sort_unstable_by_key(|e| (Reverse(e.priority), e.seed));
    Ok(list)
}

fn inversions(indices: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    indices.iter().enumerate().flat_map(|(i, &a)| {
        indices[i + 1..]
            .iter()
            .copied()
            .filter(move |&b| a > b)
            .map(move |b| (a, b))
    })
}

fn kept(p: &Program, q: &Program, edits: &[&Edit]) -> Result<(usize, usize), String> {
    // Compare mathematical (i,j,k) labels, not instruction indices in the
    // rebuilt program. Input copies may have been inserted or removed.
    let old = p.tags()?;
    let tags = q.tags()?;
    let key = |v: u32| ((v >> 16) * 16 + v.trailing_zeros()) as usize;
    let mut by_term = [usize::MAX; 4096];
    for (i, op) in q.ops.iter().enumerate() {
        if op.code == Code::Mul {
            by_term[key(tags[i + N])] = i;
        }
    }
    let (mut all, mut held) = (0, 0);
    for e in edits {
        for (u, v) in inversions(&e.patch.order) {
            all += 1;
            held += usize::from(by_term[key(old[u + N])] < by_term[key(old[v + N])]);
        }
    }
    Ok((held, all))
}

fn window(
    p: &Program,
    edits: &[&Edit],
    rng: &mut Mt,
    target: usize,
) -> Result<(Program, Value), String> {
    let t = trace(p)?;
    let mut best = p.score();
    let mut found = None;
    let mut record = Value::Null;
    for _ in 0..22 {
        let e = edits[rng.below(edits.len())];
        let width = (e.width + 2 + rng.below(5)).min(16);
        let at = (e.at + e.width / 2 + rng.below(width))
            .saturating_sub(width)
            .min(4096 - width);
        let cfg = config(rng.next() as u64, 335, -1);
        let Some(f) = t.extract_with(at, at + width, cfg.mode) else {
            continue;
        };
        if let Some(patch) = solve(&f, cfg)?.0 {
            let mut out = apply(p, vec![&patch])?;
            flow::improve(&mut out, 1, 31, 2)?;
            let score = out.verify()?;
            if score < best {
                record = json!({"at":at,"width":width,"seed":cfg.seed,"saved":p.score()-score});
                best = score;
                found = Some(out);
                if score < target {
                    break;
                }
            }
        }
    }
    Ok((found.unwrap_or_else(|| p.clone()), record))
}

pub(crate) fn propose(arm: &str, p: &Program, seed: u64, size: usize) -> Result<Trial, String> {
    if arm.starts_with("detour_link") {
        return overlap::propose(arm, p, seed, size);
    }
    let mut draw = Mt::python(seed ^ 4817303);
    let mut q = p.clone();
    let base = q.verify()?;
    let mut log = vec![];
    let mut accepted = 0;
    let mut offered = 0;
    let mut solved = 0;
    let mut total = 0;
    let mut held = 0;
    let mut repeated = 0;
    let rounds = (size / 62).clamp(1, 38);
    for _ in 0..rounds {
        let budget = 36 + draw.below(32);
        let choices = candidates(&q, arm, &mut draw, budget)?;
        offered += choices.len();
        if choices.is_empty() {
            continue;
        }
        let limit = match arm {
            "detour_pairs" => 2,
            "detour_target" | "detour_single" | "detour_large" => 1,
            "detour_neutral" => 3,
            _ => 1 + draw.below(3),
        };
        let mut edits = Vec::<&Edit>::new();
        for edit in &choices {
            if edits
                .iter()
                .all(|e| e.patch.hi <= edit.patch.lo || edit.patch.hi <= e.patch.lo)
            {
                edits.push(edit);
            }
            if edits.len() == limit {
                break;
            }
        }
        let mut stage = apply(&q, edits.iter().map(|e| &e.patch).collect())?;
        let initial = stage.verify()?;
        let charge = edits.iter().map(|e| -e.patch.gain).sum::<i32>();
        if initial as i32 != base as i32 + charge {
            return Err("Permutation energy mismatch".into());
        }
        let early = draw.below(2) > 0;
        if early {
            flow::improve(&mut stage, 1, 31, 2)?;
        }
        let pair = PAIRS[draw.below(PAIRS.len())];
        let d = if arm == "detour_target" {
            5
        } else {
            2 + draw.below(3)
        };
        let regroup = arm == "detour_sums" || draw.below(2) == 0;
        let mut bounds = (0, usize::MAX);
        if arm != "detour_global" {
            let padding = 32 + draw.below(124);
            // Bounds are in the collapsed sequence. Include space for
            // removed copies before the first proposed change.
            bounds.0 = edits
                .iter()
                .map(|e| e.patch.lo)
                .min()
                .unwrap()
                .saturating_sub(512 + padding);
            bounds.1 = edits.iter().map(|e| e.patch.hi).max().unwrap() + padding;
        }
        let opts = order::Options {
            lead: d,
            lag: d,
            lo: bounds.0,
            hi: bounds.1,
            seed: 1 + draw.next() as u64,
        };
        let solver = if regroup {
            order::reorder_terms
        } else {
            order::reorder
        };
        let result = solver(&Trace::new(&stage)?, pair, opts)?;
        let mut trial = result.assignment.program;
        solved += 1;
        let ordered = trial.verify()?;
        flow::improve(&mut trial, 1, 31, 2)?;
        let settled = trial.verify()?;
        if settled > ordered || ordered > initial {
            return Err("Order optimization increased its input".into());
        }
        let mut hit = Value::Null;
        if settled >= base && settled <= base + 3 {
            (trial, hit) = window(&trial, &edits, &mut draw, base)?;
        }
        let score = trial.verify()?;
        let (survivors, pairs) = kept(&q, &trial, &edits)?;
        let carry = score < base || score == base && survivors > 0;
        if score <= base {
            repeated += 1;
        }
        total += pairs;
        if carry {
            held += survivors;
        }
        let mut row = json!({"edits":edits.iter().map(|e|[e.at as u64,e.width as u64,e.seed]).collect::<Vec<_>>(),
           "charge":charge,"before_flow":early,"tiers":pair,"shift":d,"terms":regroup,"order_seed":opts.seed,
           "ordered":ordered,"assigned":settled,"window":hit,"score":score,"inversions":pairs,
           "kept":survivors,"accepted":carry});
        if score < base {
            row["parent"] = json!(sha256(&q.emit()?));
            row["intermediate"] = json!(sha256(&stage.emit()?));
        }
        log.push(row);
        if carry {
            accepted += 1;
            q = trial;
            if score < base {
                break;
            }
        }
    }
    let saved = base - q.verify()?;
    q.addresses()?;
    Ok(Trial{child:q,note:format!("Combined {offered} candidate permutations in {solved} trials at seed {seed}. Kept {accepted} moves and saved {saved}."),
       stats:json!({"passes":log,"steps":rounds,"offered":offered,"solved":solved,"recovered":repeated,"accepted":accepted,
           "retained":held,"pairs":total,"saved":saved})})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positions() {
        assert_eq!(
            inversions(&[8, 11, 10, 5]).collect::<Vec<_>>(),
            [(8, 5), (11, 10), (11, 5), (10, 5)]
        );
    }
    #[test]
    fn can_spend_only_inside() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        for arm in ["detour", "detour_pairs", "detour_neutral"] {
            let next = propose(arm, &p, 730215, 142).unwrap();
            assert!(next.child.verify().unwrap() <= p.score());
            assert!(next.stats["solved"].as_u64().unwrap() > 0);
        }
    }
}
