//! Some repairs can interfere even when all of their individual bills
//! tie. Fork each accepted step again at its priced program and keep a
//! subset of its non-overlapping, zero-cost patches. Reopen local windows
//! before and after the global tier assignment. Never materialize patches
//! on a different program from the one against which they were priced.
use crate::turns::Trajectory;
use serde_json::{json, Value};
use sutro16::{flow, sha256, Program};
use sutro_copy_search::Mt;
use sutro_fragment::{apply, walk};

pub(crate) struct Alternative<'a> {
    pub pass: usize,
    pub original: &'a Program,
    pub some: Program,
    pub priced: Program,
    pub after: &'a Program,
}

pub fn search(p: &Program, c: walk::Options, arm: &str) -> Result<(Program, Value), String> {
    let s = walk::study::inspect(p, c, 0)?;
    let mut branch = vec![];
    let mut profile = vec![];
    let mut best = s.program.score();
    let mut saved = None;
    let mut direct = Value::Null;
    let path = s.snapshots().collect::<Vec<_>>();
    for (i, &(pass, _, _, here)) in path.iter().enumerate() {
        let after = path.get(i + 1).map(|p| p.1).unwrap_or(&s.program);
        let all = s.repairs(pass).ok_or("lost repair list")?;
        if all.is_empty() || all.iter().any(|e| e.gain != 0) {
            continue;
        }
        let mut rng = Mt::python(c.cfg.seed ^ 58397794 ^ (pass as u64 * 312871));
        let parity = rng.below(2);
        let threshold = [30, 45, 50, 60, 75][rng.below(5)];
        let block = [16, 32, 64, 128, 256][rng.below(5)];
        let keep = all
            .iter()
            .enumerate()
            .filter(|(at, e)| match arm {
                "sets_all" | "sets_tiers" => true,
                "sets_bands" => (e.lo / block) % 2 == parity,
                "sets_interleave" => at % 2 == parity,
                "sets_copies" => e.operations() != e.hi - e.lo || rng.below(100) < 30,
                _ => rng.below(100) < threshold,
            })
            .map(|(_, e)| e)
            .collect::<Vec<_>>();
        let count = keep.len();
        if count == 0 {
            continue;
        }
        let some = apply(here, keep)?;
        let mut priced = some.clone();
        let start = some.score();
        let mut swaps = 0;
        if matches!(arm, "sets_tiers" | "sets_cross" | "sets_cycle") {
            let n = if arm == "sets_cycle" { 4 } else { 1 };
            for _ in 0..n {
                let (z, w) = [
                    (1, 2),
                    (1, 3),
                    (2, 3),
                    (2, 4),
                    (3, 4),
                    (4, 5),
                    (5, 6),
                    (6, 7),
                    (7, 8),
                    (3, 5),
                ][rng.below(10)];
                swaps +=
                    flow::pooled::assign(&mut priced, z, w, rng.next() as u64, 1 + rng.below(2))?;
            }
        }
        let flow = flow::improve(&mut priced, 1, 31, 2)?;
        let score = priced.verify()?;
        if start != here.score() || score > start || score + flow.savings > start {
            return Err("unmatched subset cost".into());
        }
        profile.push(json!([pass, all.len(), count, swaps, start - score]));
        if score < best {
            best = score;
            direct = json!({"pass":pass,"gain":start-score,"base":sha256(&here.emit()?),"subset":sha256(&some.emit()?)});
            saved = Some(priced.clone());
        }
        branch.push(Alternative {
            pass,
            original: here,
            some,
            priced,
            after,
        });
    }
    let base = saved.as_ref().unwrap_or(&s.program);
    let work = Trajectory::alternatives(&branch, base)?;
    let (q, mut result) = work.run(c, arm)?;
    if q.score() > best {
        return Err("failed to keep best partial repair".into());
    }
    result["selection"] = json!(profile);
    result["direct"] = direct;
    result["baseline"] = json!(s.program.score());
    result["gain"] = json!(s.program.score() - q.score());
    let mut report = s.report;
    report["sets"] = result;
    Ok((q, report))
}
