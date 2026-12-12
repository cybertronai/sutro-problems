//! Insert a paid permutation, then reconsider a second window across
//! one of its boundaries. A complete order solve can swap operand
//! suppliers while it reassigns tiers and recovers the extra cost.
//! A mutant must still carry a real inversion to count as a useful tie.
use super::*;

fn around(p: &Program, first: &Edit, arm: &str, rng: &mut Mt) -> Result<Option<Edit>, String> {
    let t = trace(p)?;
    let mut best: Option<Edit> = None;
    let paid = arm == "detour_link_paid";
    let at = first.at;
    let end = at + first.width;
    for _ in 0..if arm == "detour_link_wide" { 18 } else { 12 } {
        let w = if arm == "detour_link_wide" {
            10 + rng.below(6)
        } else {
            7 + rng.below(6)
        };
        let overlap = 1 + rng.below(w.min(first.width) - 1);
        let b = if rng.below(2) == 0 {
            at.saturating_sub(w - overlap)
        } else {
            end - overlap
        };
        if b + w > 4096 || (b >= at && b + w <= end) {
            continue;
        }
        let edge = if b < at { at } else { end };
        let seed = rng.next() as u64;
        let c = config(seed, if w > 11 { 286 } else { 144 }, i32::from(paid));
        let Some(f) = t.extract_with(b, b + w, c.mode) else {
            continue;
        };
        let Some(patch) = solve(&f, c)?.0 else {
            continue;
        };
        if patch.gain < -c.extra || patch.order.len() != w {
            return Err("Invalid overlapping proposal".into());
        }
        let mut order = patch.order.clone();
        order.sort_unstable();
        let boundary = order[edge - b];
        let crosses = inversions(&patch.order)
            .filter(|&(u, v)| u >= boundary && v < boundary)
            .count();
        if crosses == 0 && patch.gain <= 0 {
            continue;
        }
        // A direct saving always wins. On equal cost, prefer changes
        // involving contributions on both sides of the first window.
        let priority = patch.gain * 10000 + (crosses.min(36) * 11 + rng.below(47)) as i32;
        if best.as_ref().is_none_or(|old| priority > old.priority) {
            let win = patch.gain > 0;
            best = Some(Edit {
                at: b,
                width: w,
                seed,
                patch,
                priority,
            });
            if win {
                break;
            }
        }
    }
    Ok(best)
}

// Removing internal copies may shift a position. The number of
// preceding arithmetic instructions is a lower bound on its new index.
fn band(p: &Program, start: usize, end: usize, pad: usize) -> Result<(usize, usize), String> {
    let (mut mul, mut math) = (0, 0usize);
    let mut lo = None;
    for (i, op) in p.ops.iter().enumerate() {
        if op.code == Code::Mul {
            if mul == start {
                lo = Some(math.saturating_sub(pad));
            }
            if mul == end {
                return Ok((lo.ok_or("Invalid repair interval")?, i + pad));
            }
            mul += 1;
        }
        if op.code != Code::Copy {
            math += 1;
        }
    }
    if mul != 4096 || end != mul {
        return Err("Missing repair endpoint".into());
    }
    Ok((lo.ok_or("Missing repair start")?, p.ops.len()))
}

pub(super) fn propose(arm: &str, p: &Program, seed: u64, size: usize) -> Result<Trial, String> {
    let mut rng = Mt::python(seed ^ 20501723);
    let mut current = p.clone();
    let base = current.verify()?;
    let (mut offered, mut paired, mut kept_pairs, mut saved, mut accepted) = (0, 0, 0, 0, 0);
    let mut tally = vec![];
    let rounds = (size / 62).clamp(1, 38);
    for _ in 0..rounds {
        let style = match arm {
            "detour_link_edges" => "detour_ends",
            "detour_link_pivot" => "detour_target",
            "detour_link_wide" => "detour_large",
            "detour_link_fork" => "detour_neutral",
            _ => "detour_single",
        };
        let n = 12 + rng.below(13);
        let choices = candidates(&current, style, &mut rng, n)?;
        offered += choices.len();
        let Some(first) = choices.first() else {
            continue;
        };
        let after = apply(&current, vec![&first.patch])?;
        if after.verify()? as i32 != base as i32 - first.patch.gain {
            return Err("Initial permutation cost mismatch".into());
        }
        let mut at = first.at;
        let mut end = first.at + first.width;
        let second = around(&after, first, arm, &mut rng)?;
        let mut log =
            json!({"at":first.at,"width":first.width,"seed":first.seed,"gain":first.patch.gain});
        let mut state = if let Some(edit) = &second {
            paired += 1;
            at = at.min(edit.at);
            end = end.max(edit.at + edit.width);
            log["second"] = json!([edit.at as u64, edit.width as u64, edit.seed]);
            log["second_gain"] = json!(edit.patch.gain);
            let result = apply(&after, vec![&edit.patch])?;
            if result.verify()? as i32 != after.score() as i32 - edit.patch.gain {
                return Err("Overlapping permutation cost mismatch".into());
            }
            result
        } else {
            after
        };
        log["entered"] = json!(state.score());
        if arm == "detour_link_early" || rng.below(3) == 0 {
            flow::improve(&mut state, 1, 31, 2)?;
        }
        let mut path = vec![];
        let passes = if arm == "detour_link_sweep" {
            3
        } else {
            1 + usize::from(rng.below(5) == 0)
        };
        for j in 0..passes {
            if state.score() < base {
                break;
            }
            let tier = if passes == 3 {
                j + 2
            } else {
                [2, 2, 2, 3, 3, 4, 5][rng.below(7)]
            };
            let shift = if arm == "detour_link_pivot" {
                5
            } else {
                3 + rng.below(2)
            };
            let (lo, hi) = band(&state, at, end, 48 + rng.below(180))?;
            let gap = [8, 12, 16][rng.below(3)];
            let f = order::Flexibility {
                terms: true,
                raw_swaps: gap,
                term_swaps: gap,
                alias_reads: true,
                bridges: matches!(
                    arm,
                    "detour_link_bridges"
                        | "detour_link_bypass"
                        | "detour_link_sweep"
                        | "detour_link_fork"
                ),
                bypass: arm == "detour_link_bypass",
                ..Default::default()
            };
            let opts = order::Options {
                lo,
                hi,
                lead: shift,
                lag: shift,
                seed: rng.next() as u64 + 1,
            };
            let outcome = order::reorder_with(&Trace::new(&state)?, [1, tier], opts, f)?;
            let sc = outcome.counts.score;
            let mut q = outcome.assignment.program;
            if q.verify()? != sc || sc > state.score() {
                return Err("Tier repair cost mismatch".into());
            }
            flow::improve(&mut q, 1, 31, 2)?;
            if q.verify()? > sc {
                return Err("Repair increased cost".into());
            }
            path.push(json!({"tier":tier,"shift":shift,"gap":gap,"seed":opts.seed,"lo":lo,"hi":hi,
                "after":q.score(),"order":sc,"swaps":outcome.counts.exchanges,"bridges":outcome.counts.bridges,
                "rewired":outcome.counts.rebindings}));
            state = q;
        }
        log["orders"] = json!(path);
        if state.score() >= base {
            let mut spots = vec![first];
            if let Some(e) = second.as_ref() {
                spots.push(e);
            }
            let (repaired, details) = window(&state, &spots, &mut rng, base)?;
            log["window"] = details;
            state = repaired;
        }
        let score = state.verify()?;
        let (retained, all) = kept(&current, &state, &[first])?;
        let carry = score < base || score == base && retained > 0;
        log["score"] = json!(score);
        log["kept"] = json!(retained);
        log["pairs"] = json!(all);
        log["accepted"] = json!(carry);
        if score < base {
            log["parent"] = json!(sha256(&current.emit()?));
        }
        tally.push(log);
        if carry {
            accepted += 1;
            kept_pairs += retained;
            current = state;
            if score < base {
                saved = base - score;
                break;
            }
        }
    }
    current.addresses()?;
    Ok(Trial{child:current,note:format!("Considered {offered} permutations, overlapped {paired} and retained {kept_pairs} inversions at seed {seed}. Saved {saved}."),
        stats:json!({"passes":tally,"steps":tally.len(),"offered":offered,"overlaps":paired,"accepted":accepted,"retained":kept_pairs,"saved":saved})})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn surrounding_arithmetic_is_included() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        for (start, end) in [(0, 9), (2300, 2326), (4083, 4096)] {
            let (lo, hi) = band(&p, start, end, 7).unwrap();
            let mul = p
                .ops
                .iter()
                .enumerate()
                .filter(|(_, o)| o.code == Code::Mul)
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            assert!(lo <= mul[start] && hi > mul[end - 1]);
        }
    }
    #[test]
    fn repeats_at_fixed_seed() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let a = propose("detour_link_edges", &p, 6698131, 186).unwrap();
        let b = propose("detour_link_edges", &p, 6698131, 186).unwrap();
        assert_eq!(a.stats, b.stats);
        assert!(a.child == b.child && a.child.verify().unwrap() <= p.score());
    }
}
