//! A second interval can pay the debts on both sides of a gap. Select
//! disjoint combined intervals by exact weighted interval scheduling.
use super::{mix, starts, Config, Counts, Options, Patch, Trace};
use crate::solve;
use serde_json::{json, Value};

struct Choice {
    lo: usize,
    hi: usize,
    a: usize,
    end: usize,
    at: usize,
    patch: Patch,
    gain: i32,
}
fn select(mut choices: Vec<Choice>) -> Vec<Choice> {
    choices.sort_by_key(|x| (x.hi, x.lo));
    let mut scores = vec![(0i32, 0usize, 0usize)];
    let mut links = vec![None];
    for (i, p) in choices.iter().enumerate() {
        let at = choices[..i].partition_point(|x| x.hi <= p.lo);
        let (gain, anchors, pairs) = scores[at];
        let count = p.end - p.a;
        let score = (gain + p.gain, anchors + count, pairs + count - 1);
        if score > scores[i] {
            scores.push(score);
            links.push(Some(at));
        } else {
            scores.push(scores[i]);
            links.push(None)
        }
    }
    let mut out = vec![];
    while let Some(p) = choices.pop() {
        if let Some(at) = links[choices.len() + 1] {
            out.push(p);
            choices.truncate(at)
        }
    }
    out.reverse();
    out
}
pub(super) fn choose(
    t: &Trace<'_>,
    c: Options,
    mode: usize,
    first: &[Patch],
    reverse: &[Patch],
    ranks: &[usize],
    n: &mut Counts,
) -> Result<Vec<super::Repair>, String> {
    let mut choices = vec![];
    for (i, &a) in ranks.iter().enumerate() {
        let mut trial = |b: usize, end: usize| -> Result<(), String> {
            let debt = c.debt * (end - i) as i32;
            let Some(f) = t.extract_with(b, b + c.right, c.cfg.mode) else {
                return Ok(());
            };
            let left = &reverse[i];
            let right = &reverse[end - 1];
            if f.lo >= left.hi || f.hi <= right.lo {
                return Ok(());
            }
            if end == i + 1 {
                let floor = if i == 0 { 0 } else { reverse[i - 1].hi };
                let limit = reverse.get(end).map_or(t.p.ops.len(), |p| p.lo);
                if f.lo < floor || f.hi > limit || f.lo <= left.lo && f.hi >= right.hi {
                    return Ok(());
                }
            } else if f.lo <= left.lo || f.hi >= right.hi {
                return Ok(());
            }
            n.trials += 1;
            let cfg = Config {
                extra: c.cfg.extra - debt,
                ..c.cfg
            };
            let (q, stats) = solve(&f, cfg)?;
            n.second.add(stats);
            if let Some(patch) = q {
                choices.push(Choice {
                    lo: left.lo.min(f.lo),
                    hi: right.hi.max(f.hi),
                    a: i,
                    end,
                    at: b,
                    gain: patch.gain - debt,
                    patch,
                });
            }
            Ok(())
        };
        if mode & 1 != 0 {
            for b in starts(a, t.mul.len(), c) {
                trial(b, i + 1)?
            }
        }
        if mode & 2 != 0 {
            let Some(&next) = ranks.get(i + 1) else {
                continue;
            };
            let mut candidates = (a + 1..a + c.width)
                .filter(|&b| next < b + c.right && b + c.right < next + c.width)
                .map(|b| (mix(c.cfg.seed ^ b as u64), b))
                .collect::<Vec<_>>();
            candidates.sort_unstable();
            for (_, b) in candidates.into_iter().take(c.steps) {
                trial(b, i + 2)?
            }
        }
    }
    let mut paid = vec![];
    for p in select(choices) {
        n.retained += p.end - p.a;
        n.strict += usize::from(p.gain > 0);
        let windows = |edits: &[Patch]| {
            edits[p.a..p.end]
                .iter()
                .map(|q| (q.lo, q.hi))
                .collect::<Vec<_>>()
        };
        let detail: Value = json!({"starts":ranks[p.a..p.end],"first":windows(first),"middle":windows(reverse),
             "next":p.at,"second":[p.patch.lo,p.patch.hi],"debt":p.patch.gain-p.gain,
             "repaid":p.patch.gain,"gain":p.gain});
        paid.push((p.a, p.end, p.patch, detail));
    }
    Ok(paid)
}
