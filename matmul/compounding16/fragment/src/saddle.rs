//! Cross a local cost increase with two overlapping schedules. Several
//! disjoint first schedules share one rebuilt trace. An inverse patch
//! cancels a trial unless a shifted second window pays its whole debt.
use crate::{apply, replay::inverses, solve, solve_at, Config, Patch, Stats, Trace};
use serde_json::{json, Value};
use sutro16::Program;
mod packed;
pub mod reprice;
type Repair = (usize, usize, Patch, Value);

#[derive(Clone, Copy)]
pub struct Options {
    pub width: usize,
    pub right: usize,
    pub steps: usize,
    pub gap: usize,
    pub debt: i32,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 5,
            right: 7,
            steps: 4,
            gap: 5,
            debt: 1,
            cfg: Config::default(),
        }
    }
}
#[derive(Default)]
pub struct Counts {
    pub anchors: usize,
    pub installed: usize,
    pub trials: usize,
    pub retained: usize,
    pub strict: usize,
    pub first: Stats,
    pub second: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"anchors":self.anchors,"installed":self.installed,
           "trials":self.trials,"retained":self.retained,"strict":self.strict,
           "expanded":[self.first.expanded,self.second.expanded],
           "generated":[self.first.generated,self.second.generated],
           "limited_layers":[self.first.limited,self.second.limited]})
    }
}
pub struct Hit {
    pub program: Program,
    pub details: Value,
    pub isolated: Vec<(Value, Program)>,
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn starts(a: usize, n: usize, c: Options) -> Vec<usize> {
    let mut draws = vec![];
    for overlap in 1..c.width.min(c.right) {
        let key = mix(c.cfg.seed ^ ((a as u64) << 32) ^ overlap as u64);
        for b in [
            (a + overlap).checked_sub(c.right),
            Some(a + c.width - overlap),
        ]
        .into_iter()
        .flatten()
        {
            if b + c.right <= n {
                draws.push((mix(key ^ b as u64), b))
            }
        }
    }
    draws.sort_unstable();
    draws.into_iter().take(c.steps).map(|p| p.1).collect()
}
/// First windows are selected greedily by product rank with a minimum
/// gap between them. The second width is used on either side. Each
/// second window must cover only part of its anchor, and at least one
/// product on the other side. Strict changes are also replayed alone.
pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    requested: &[usize],
) -> Result<(Option<Hit>, Counts), String> {
    pack(t, c, requested, 0)
}
/// Mask zero uses the chronological greedy rule of sweep. For exact
/// interval packing, select single debts (1), pairs (2) or both (3).
pub fn pack(
    t: &Trace<'_>,
    c: Options,
    requested: &[usize],
    mask: usize,
) -> Result<(Option<Hit>, Counts), String> {
    let mut n = Counts::default();
    if !(2..=32).contains(&c.width)
        || !(2..=32).contains(&c.right)
        || !(1..=4).contains(&c.debt)
        || c.steps == 0
        || c.cfg.extra > 0
        || mask > 3
    {
        return Err("invalid settings for overlapping repairs".into());
    }
    let mut anchors = requested.to_vec();
    anchors.sort_unstable();
    anchors.dedup();
    let mut first: Vec<Patch> = vec![];
    let mut ranks = vec![];
    let mut next = 0;
    for a in anchors {
        if a < next || a > t.mul.len() - c.width {
            continue;
        }
        let Some(f) = t.extract_with(a, a + c.width, c.cfg.mode) else {
            continue;
        };
        if first.last().is_some_and(|p| p.hi > f.lo) {
            continue;
        }
        n.anchors += 1;
        let (p, stats) = solve_at(
            &f,
            Config {
                extra: c.debt,
                ..c.cfg
            },
        )?;
        n.first.add(stats);
        let Some(p) = p else { continue };
        if p.gain != -c.debt {
            return Err("first-window debt mismatch".into());
        }
        next = (a + c.width).saturating_add(c.gap);
        first.push(p);
        ranks.push(a)
    }
    n.installed = first.len();
    if first.is_empty() {
        return Ok((None, n));
    }
    let middle = apply(t.p, first.iter().collect())?;
    let reverse = inverses(t.p, &first)?;
    let rebuilt = Trace::new(&middle)?
        .with_forks(t.forks)
        .with_late_exports(t.late)
        .with_alias_slots(t.alias_slots)
        .with_delay(t.delay);
    let paid = if mask != 0 {
        packed::choose(&rebuilt, c, mask, &first, &reverse, &ranks, &mut n)?
    } else {
        let mut paid: Vec<Repair> = vec![];
        let mut floor = 0;
        for (i, &a) in ranks.iter().enumerate() {
            let limit = reverse.get(i + 1).map_or(middle.ops.len(), |p| p.lo);
            let mut winner: Option<(usize, Patch)> = None;
            let original = &reverse[i];
            for b in starts(a, t.mul.len(), c) {
                let Some(f) = rebuilt.extract_with(b, b + c.right, c.cfg.mode) else {
                    continue;
                };
                if f.lo < floor
                    || f.hi > limit
                    || f.lo >= original.hi
                    || f.hi <= original.lo
                    || (f.lo <= original.lo && f.hi >= original.hi)
                {
                    continue;
                }
                let extra = c.cfg.extra - c.debt;
                let cfg = Config {
                    extra: winner.as_ref().map_or(extra, |(_, w)| -w.gain - 1),
                    ..c.cfg
                };
                n.trials += 1;
                let (second, stats) = solve(&f, cfg)?;
                n.second.add(stats);
                if let Some(q) = second {
                    winner = Some((b, q))
                }
            }
            floor = winner
                .as_ref()
                .map_or(original.hi, |(_, q)| q.hi.max(original.hi));
            if let Some((b, q)) = winner {
                n.retained += 1;
                n.strict += usize::from(q.gain > c.debt);
                let detail = json!({"start":a,"first":[first[i].lo,first[i].hi],"middle":[original.lo,original.hi],
             "next":b,"second":[q.lo,q.hi],"debt":c.debt,"repaid":q.gain,"gain":q.gain-c.debt});
                paid.push((i, i + 1, q, detail));
            }
        }
        paid
    };
    if paid.is_empty() {
        return Ok((None, n));
    }
    let mut kept = reverse.iter().map(Some).collect::<Vec<_>>();
    let mut isolated = vec![];
    for (i, end, q, row) in &paid {
        if q.gain > c.debt * (end - i) as i32 {
            let mut only = reverse.iter().collect::<Vec<_>>();
            only.splice(*i..*end, [q]);
            let child = apply(&middle, only)?;
            let mut item = row.clone();
            item["isolated"] = json!(sutro16::sha256(&child.emit()?));
            item["score"] = json!(child.score());
            isolated.push((item, child))
        }
        kept[*i] = Some(q);
        kept[i + 1..*end].fill(None)
    }
    let program = apply(&middle, kept.into_iter().flatten().collect())?;
    let details = json!(paid.into_iter().map(|(_, _, _, d)| d).collect::<Vec<_>>());
    Ok((
        Some(Hit {
            program,
            details,
            isolated,
        }),
        n,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn any_subset_of_temporary_edits_can_be_removed() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p)
            .unwrap()
            .with_delay(1)
            .with_forks(true)
            .with_late_exports(true);
        let mut batch = vec![];
        let cfg = Config {
            extra: 1,
            span: 0,
            width: 300,
            mode: crate::VARIED
                | crate::reserve::JOINT_BOUND
                | crate::timing::POOL_OUTPUTS
                | crate::timing::BOUNDARY_COPIES,
            ..Default::default()
        };
        for at in (0..4090).step_by(9) {
            let Some(f) = t.extract_with(at, at + 5, cfg.mode) else {
                continue;
            };
            let Some(change) = solve_at(&f, cfg).unwrap().0 else {
                continue;
            };
            assert_eq!(change.gain, -1);
            batch.push(change);
        }
        assert!(batch.len() > 100);
        assert!(batch.iter().any(|e| e.operations() != e.hi - e.lo));
        let middle = apply(&p, batch.iter().collect()).unwrap();
        let reverse = inverses(&p, &batch).unwrap();
        assert_eq!(middle.score(), p.score() + batch.len());
        assert!(apply(&middle, reverse.iter().collect()).unwrap() == p);
        for start in 0..3 {
            let kept = batch
                .iter()
                .enumerate()
                .filter_map(|(i, e)| (i % 3 != start).then_some(e))
                .collect();
            let expected = apply(&p, kept).unwrap();
            let actual = apply(&middle, reverse.iter().skip(start).step_by(3).collect()).unwrap();
            assert!(actual == expected);
        }
    }
}
