//! Separate the last tier walk, individual exact pair assignments and
//! settlement. Test all neutral projections of the observed price edits
//! with a birth or retirement in the saving interval when there are at
//! most ten of them. These checks do not change the search itself.
use super::*;

struct Check {
    c: Options,
    rank: (usize, usize),
    cfg: Config,
}
impl Check {
    fn solve(&self, q: &Program, checks: &mut Checks) -> Result<Value, String> {
        let t = configured(q, self.c)?;
        let (a, b) = self.rank;
        let Some(f) = t.extract_with(a, b, self.cfg.mode) else {
            return Ok(Value::Null);
        };
        let (e, n) = solve(&f, self.cfg)?;
        let mut row =
            json!({"region":[f.lo,f.hi],"gain":e.as_ref().map_or(0,|p|p.gain),"limited":n.limited});
        if let Some(e) = e {
            let child = apply(q, vec![&e])?;
            row["child"] = json!(retain(checks, child)?);
        }
        Ok(row)
    }
}
pub(super) fn study(
    last: &Frame,
    c: Options,
    (lo, hi): (usize, usize),
    rank: (usize, usize),
    checks: &mut Checks,
) -> Result<Value, String> {
    let probe = Check {
        c,
        rank,
        cfg: Config {
            span: 0,
            width: last.plan.cfg.width.max(16384),
            extra: -1,
            ..last.plan.cfg
        },
    };
    let mut samples = vec![
        (json!("before"), last.before.clone()),
        (json!("edited"), last.edited.clone()),
    ];
    let mut q = last.edited.clone();
    exchange_profile(
        &mut q,
        c,
        &mut last.exchange.clone(),
        false,
        Some(&mut |a, b, p| {
            let phase = match (a, b) {
                (0, 0) => json!("walk"),
                (0, 1) => json!("settle"),
                (0, 2) => json!("three tiers"),
                _ => json!([a, b]),
            };
            samples.push((phase, p.clone()))
        }),
    )?;
    if q != last.priced {
        return Err("pricing replay diverged".into());
    }
    let mut rows = vec![];
    let mut prior = &last.before;
    for (phase, p) in &samples {
        let mut row = probe.solve(p, checks)?;
        if row.is_null() {
            row = json!({"gain":null})
        }
        row["phase"] = phase.clone();
        row["changes"] = json!(p
            .tiers
            .iter()
            .zip(&prior.tiers)
            .filter(|(x, y)| x != y)
            .count());
        prior = p;
        rows.push(row);
    }
    let lives = q.lives();
    let mut edits = vec![];
    for (u, &(s, e, _)) in lives.iter().enumerate() {
        let a = last.edited.tiers[u];
        let b = last.priced.tiers[u];
        if a != b && ((lo < s && s <= hi) || (lo < e && e <= hi)) {
            edits.push((u, a, b, s, e))
        }
    }
    let mut controls = vec![];
    if !edits.is_empty() && edits.len() <= 10 {
        let mut masks = (1usize..(1usize << edits.len())).collect::<Vec<_>>();
        masks.sort_unstable_by_key(|mask| mask.count_ones());
        for mask in masks {
            if controls.len() >= 32 {
                break;
            }
            let mut p = last.edited.clone();
            let mut changed = vec![];
            for (j, &(u, _, b, _, _)) in edits.iter().enumerate() {
                if mask >> j & 1 != 0 {
                    p.tiers[u] = b;
                    changed.push(u)
                }
            }
            if p.score() != last.edited.score() || Trace::new(&p).is_err() {
                continue;
            }
            let mut row = probe.solve(&p, checks)?;
            if row.is_null() {
                continue;
            }
            row["edits"] = json!(changed);
            row["input"] = json!(retain(checks, p)?);
            controls.push(row);
        }
    }
    Ok(json!({"beam":probe.cfg.width,"span":0,"stages":rows,"touching":edits,"neutral":controls}))
}
