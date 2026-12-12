//! Test a winning product interval at every stage of every preceding
//! proposal. Ranks stay fixed. A permutation can change the products in
//! that interval, so this is a timing comparison on a single trajectory.
use super::*;
pub(super) fn charges(p: &Program) -> [usize; 4] {
    let mut out = [0; 4];
    for op in &p.ops {
        let a = p.tiers[op.a];
        let b = p.tiers[op.b];
        match op.code {
            Code::Copy => out[0] += a,
            Code::Mul => out[1] += a + b,
            Code::Add => out[2] += a + b,
        }
    }
    out[3] = p.outputs.iter().map(|&v| p.tiers[v]).sum();
    out
}
fn probe_one(
    p: &Program,
    c: Options,
    a: usize,
    b: usize,
    cfg: Config,
) -> Result<Option<(i32, usize)>, String> {
    let Some(f) = configured(p, c)?.extract_with(a, b, cfg.mode) else {
        return Ok(None);
    };
    let (e, s) = solve(&f, Config { extra: -1, ..cfg })?;
    Ok(Some((e.map_or(0, |p| p.gain), s.limited)))
}
pub(super) fn study(rec: &Record, c: Options, checks: &mut Checks) -> Result<Value, String> {
    let last = rec.frames.last().unwrap();
    let mut windows = vec![];
    let t = configured(&last.priced, c)?;
    let cfg = last.plan.cfg;
    let mut plateau = true;
    for &(lo, hi, gain) in &last.gains {
        let a = t.mul.partition_point(|p| p.at < lo);
        let b = t.mul.partition_point(|p| p.at < hi);
        let mut stages = vec![];
        for f in &rec.frames {
            let before = probe_one(&f.before, c, a, b, cfg)?;
            let edited = probe_one(&f.edited, c, a, b, cfg)?;
            let priced = probe_one(&f.priced, c, a, b, cfg)?;
            stages.push(json!([f.round, f.kind, before, edited, priced]));
        }
        let mut row = json!({"region":[lo,hi],"products":[a,b],"gain":gain,"stages":stages});
        if b > a
            && b - a <= 10
            && row["stages"]
                .as_array()
                .unwrap()
                .last()
                .is_some_and(|s| s[3] != s[4] || s[4][1].as_u64().unwrap_or(0) > 0)
        {
            row["pricing"] = prices::study(last, c, (lo, hi), (a, b), checks)?;
        }
        if t.slice_with(lo, hi, cfg.mode).is_some() {
            let mut cases = vec![];
            for (name, mode) in [
                ("none", 0),
                ("secondary", crate::VARIED),
                ("sum relays", crate::timing::sum_relays(7)),
                ("pool", crate::timing::POOL_OUTPUTS),
                ("all mode bits", usize::MAX),
            ] {
                let Some(f) = t.slice_with(lo, hi, cfg.mode & !mode) else {
                    cases.push(json!({"omitted":name,"gain":null,"limited":0,"unavailable":true}));
                    continue;
                };
                let (e, s) = solve(
                    &f,
                    Config {
                        mode: cfg.mode & !mode,
                        extra: -1,
                        ..cfg
                    },
                )?;
                let mut summary =
                    json!({"omitted":name,"gain":e.as_ref().map(|v|v.gain),"limited":s.limited});
                if let Some(e) = e {
                    let q = apply(&last.priced, vec![&e])?;
                    summary["order"] = json!(e.order);
                    summary["score"] = json!(q.score());
                    summary["costs"] = json!(charges(&q));
                    summary["child"] = json!(retain(checks, q)?);
                    plateau = false;
                }
                cases.push(summary)
            }
            row["isolated"] = Value::Array(cases);
        }
        windows.push(row);
    }
    Ok(json!({"before":charges(&last.priced),"windows":windows,"no_fixed_improvement":plateau}))
}
