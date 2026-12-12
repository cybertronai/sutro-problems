//! Recheck the state *after* implementing neutral repairs. The ordinary walk
//! proposes a new mutation before pricing any more windows. This independent
//! pass sees the same sequence of intermediate programs without consuming any
//! draws from the walk. Its ranking is a heuristic, never a feasibility cut.
use crate::regions::{bills, Bill};
use serde_json::{json, Value};
use std::cmp::Reverse;
use sutro16::{sha256, Program};
use sutro_copy_search::Mt;
use sutro_fragment::{apply, solve, walk, Config, Stats, Trace};

fn order(b: &[Bill]) -> Vec<usize> {
    let last = b.iter().map(|v| v.tick).max().unwrap_or(0);
    let mut at = vec![usize::MAX; last + 1];
    for (i, v) in b.iter().enumerate() {
        at[v.tick] = i
    }
    at.retain(|&v| v != usize::MAX);
    at
}

// A cut aligns if the products on the left are the same set. A changed
// aligned cut can separate *different* coalesced edits, exposing a new
// interaction. Also reward increases in cost billed to the same products.
pub(crate) fn candidates(
    a: &[Bill],
    b: &[Bill],
    width: usize,
    lo: usize,
    rng: &mut Mt,
    uniform: bool,
) -> Vec<usize> {
    let order_a = order(a);
    let order_b = order(b);
    let n = order_b.len();
    let mut pos = vec![0; n];
    for (i, k) in order_a.iter().enumerate() {
        pos[*k] = i;
    }
    let mut aligned = vec![true; n + 1];
    let mut moved = vec![0; n + 1];
    let mut changed = vec![0; n + 1];
    let mut charge = vec![0; n + 1];
    let mut high = 0;
    for (i, &k) in order_b.iter().enumerate() {
        high = high.max(pos[k]);
        aligned[i + 1] = high == i;
        moved[i + 1] = moved[i] + i32::from(pos[k] != i);
        changed[i + 1] = changed[i] + i32::from(a[k].signature != b[k].signature || pos[k] != i);
        charge[i + 1] = charge[i] + b[k].cost - a[k].cost;
    }
    let mut ranks = Vec::with_capacity(n);
    for i in lo.saturating_sub(width - 1)..=n - width {
        let j = i + width;
        let d = changed[j] - changed[i];
        if d == 0 {
            continue;
        }
        let h = i + width / 2;
        let border = (h - 2..=h + 2)
            .any(|x| aligned[x] && changed[x] != changed[i] && changed[j] != changed[x]);
        let shift = (moved[j] - moved[i]).min(3);
        let rise = (charge[j] - charge[i]).clamp(0, 8);
        let rank = if uniform {
            0
        } else {
            18 * i32::from(border) + 5 * shift + 6 * rise + 2 * d.min(5)
        };
        ranks.push((Reverse(rank + rng.below(42) as i32), rng.next(), i));
    }
    ranks.sort_unstable();
    // In the first half, spread out the centers to avoid spending all
    // of the extra budget checking many offsets of one patch.
    let mut blocked = vec![false; n];
    let mut out = Vec::with_capacity(ranks.len());
    let mut wait = vec![];
    for (_, _, i) in ranks {
        if blocked[i] {
            wait.push(i);
            continue;
        }
        out.push(i);
        blocked[i.saturating_sub(width / 3)..=i + width / 3].fill(true);
    }
    out.extend(wait);
    out
}

pub fn search(old: &Program, c: walk::Options, arm: &str) -> Result<(Program, Value), String> {
    let s = walk::study::inspect(old, c, 0)?;
    let mut best = s.program.score();
    let mut answer = None;
    let mut frames = 0usize;
    let mut tested = 0;
    let mut clipped = 0;
    let mut total = Stats::default();
    let mut result = Value::Null;
    let mut rng = Mt::python(c.cfg.seed ^ 526949697);
    let lo = if arm == "revisit_spread" { 0 } else { 3328 };
    let width = if arm == "revisit_wide" { 12 } else { 10 };
    let quota = if width == 12 { 46 } else { 104 };
    let points = s.snapshots().collect::<Vec<_>>();
    for (i, &(number, _, _, prior)) in points.iter().enumerate() {
        if arm == "revisit_final" && i + 1 != points.len() {
            continue;
        }
        let next = points.get(i + 1).map(|p| p.1).unwrap_or(&s.program);
        if prior == next || next.score() != old.score() {
            continue;
        }
        let row = if arm == "revisit_final" {
            (lo - (width - 1)..=4096 - width).collect::<Vec<_>>()
        } else {
            candidates(
                &bills(prior)?,
                &bills(next)?,
                width,
                lo,
                &mut rng,
                arm == "revisit_even",
            )
        };
        let t = Trace::new(next)?
            .with_delay(c.delay)
            .with_forks(c.forks)
            .with_late_exports(c.late);
        frames += 1;
        let mut count = 0;
        for start in row {
            if count >= quota && arm != "revisit_final" {
                break;
            }
            let Some(f) = t.extract_with(start, start + width, c.cfg.mode) else {
                continue;
            };
            let cfg = Config {
                extra: -1,
                span: 0,
                width: if width > 10 { 220 } else { 170 },
                pressure: 90,
                jitter: 19,
                seed: rng.next() as u64,
                ..c.cfg
            };
            let (edit, stats) = solve(&f, cfg)?;
            clipped += usize::from(stats.limited > 0);
            total.add(stats);
            tested += 1;
            count += 1;
            if let Some(hit) = edit {
                let mut candidate = apply(next, vec![&hit])?;
                let direct = candidate.verify()?;
                if hit.gain <= 0 || direct + hit.gain as usize != next.score() {
                    return Err("repair accounting mismatch".into());
                }
                let settle = sutro16::flow::improve(&mut candidate, 1, 31, 2)?;
                let score = candidate.verify()?;
                candidate.addresses()?;
                if score + settle.savings != direct {
                    return Err("tier settlement mismatch".into());
                }
                if score < best {
                    result = json!({"round":number,"precursor":sha256(&next.emit()?),"stage":count,"products":[start,start+width],"ops":[f.lo,f.hi],"gain":hit.gain,"flow":settle.savings,"seed":cfg.seed,"limited":stats.limited});
                    answer = Some(candidate);
                    best = score;
                }
            }
        }
        if answer.is_some() {
            break;
        }
    }
    let mut report = s.report;
    report["revisit"] = json!({"frames":frames,"width":width,"probes":tested,"clipped":clipped,"expanded":total.expanded,"gain":s.program.score()-best,"hit":result});
    Ok((answer.unwrap_or(s.program), report))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranking_permutation_and_support() {
        let a = (0..60)
            .map(|i| Bill {
                tick: i * 2 + 512,
                cost: i as i32,
                signature: i as u64,
            })
            .collect::<Vec<_>>();
        let mut b = a.clone();
        let mut rng = Mt::python(4);
        assert!(candidates(&a, &b, 10, 12, &mut rng, false).is_empty());
        b[4].signature = 10;
        b[30].tick = a[41].tick;
        b[41].tick = a[30].tick;
        b[57].cost += 1;
        b[57].signature = 759;
        for w in [10, 12] {
            let support = (0..=60 - w)
                .filter(|&i| i + w > 12 && [4, 30, 41, 57].iter().any(|k| (i..i + w).contains(k)))
                .collect::<Vec<_>>();
            for random in [false, true] {
                let mut hits = candidates(&a, &b, w, 12, &mut rng, random);
                hits.sort_unstable();
                assert_eq!(hits, support);
            }
        }
    }
}
