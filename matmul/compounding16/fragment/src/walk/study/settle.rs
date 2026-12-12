//! Isolate a gain in the last tier-pair pass. Reapply single repairs
//! and greedily remove unnecessary repairs from the full proposal. A
//! successful subset is a witness, not a minimum-cardinality claim.
use super::*;

struct ResultPair {
    before: Program,
    after: Program,
    gain: usize,
    cycles: Vec<(usize, usize, usize, usize)>,
}
impl ResultPair {
    fn run(p: &Program, edits: &[&Patch]) -> Result<Self, String> {
        let before = if edits.is_empty() {
            p.clone()
        } else {
            apply(p, edits.to_vec())?
        };
        let mut after = before.clone();
        let stats = sutro16::flow::improve(&mut after, 1, 31, 2)?;
        Ok(Self {
            before,
            after,
            gain: stats.savings,
            cycles: stats.edits,
        })
    }
    fn register(self, edits: &[&Patch], checks: &mut Checks) -> Result<Value, String> {
        let life = self.before.lives();
        let mut changes = vec![];
        for (u, &z) in self.before.tiers.iter().enumerate() {
            let y = self.after.tiers[u];
            if y != z {
                changes.push((u, z, y, life[u]))
            }
        }
        let windows = edits
            .iter()
            .map(|p| (p.lo, p.hi, p.gain))
            .collect::<Vec<_>>();
        let mut row = json!({"windows":windows,"cycles":self.cycles,"gain":self.gain,
            "changes":changes,"before":self.before.score(),"after":self.after.score()});
        row["input"] = json!(retain(checks, self.before)?);
        row["child"] = json!(retain(checks, self.after)?);
        Ok(row)
    }
}
pub(super) fn study(
    f: &Frame,
    c: Options,
    actual: &Program,
    checks: &mut Checks,
) -> Result<Value, String> {
    let t = configured(&f.priced, c)?;
    let (edits, count) = probe(&t, c, &mut f.probe.clone(), &f.plan)?;
    if count != f.count {
        return Err("settlement probe count diverged".into());
    }
    let mut group = edits.iter().collect::<Vec<_>>();
    let full = ResultPair::run(t.p, &group)?;
    if full.after != *actual {
        return Err("final settlement replay diverged".into());
    }
    let baseline = ResultPair::run(t.p, &[])?;
    let mut rows = vec![];
    for &p in &group {
        let v = ResultPair::run(t.p, &[p])?;
        if v.after.score() < t.p.score() && v.gain > 0 {
            rows.push(v.register(&[p], checks)?)
        }
    }
    let mut summary = json!({"tested":group.len(),"singles":rows,"baseline":baseline.gain,
        "full":full.register(&group,checks)?});
    if rows.is_empty() {
        for i in (0..group.len()).rev() {
            let mut possible = group.clone();
            possible.remove(i);
            let v = ResultPair::run(t.p, &possible)?;
            if v.after.score() < t.p.score() && v.gain > 0 {
                group = possible
            }
        }
        let reduced = ResultPair::run(t.p, &group)?;
        summary["reduced"] = reduced.register(&group, checks)?;
    }
    Ok(summary)
}
