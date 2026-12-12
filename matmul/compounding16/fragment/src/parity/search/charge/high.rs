//! Retire a long-lived input at its first load, or leave it in place
//! until its next access and bypass a remote high copy. Change low-tier
//! execution order near each overfull cut while grouping all high
//! endpoints affected by the moving bands into one capacity constraint.
//! Finally choose physical tiers for all high values by chain packing.
//! No packed intermediate enters an archive.
mod chains;
mod modify;
mod roles;
use super::Trace;
use crate::parity::marginal::frontier::forks::{order, triple::loans};
use crate::{N, T};
pub use chains::{repack, Cover};
use serde_json::{json, Value};
use sutro16::{Code, Program};

const TEMP: usize = T - 1;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// First pooled high tier.
    pub floor: usize,
    /// Zero uses the original high population peak.
    pub peak: usize,
    pub radius: usize,
    pub tiers: [usize; 2],
    pub order: order::Options,
    /// 1 local terms, 2 raw aliases, 4 bridges, 8 secondary ordering.
    pub flex: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            floor: 14,
            peak: 0,
            radius: 14,
            tiers: [1, 2],
            order: order::Options {
                lead: 6,
                lag: 6,
                ..Default::default()
            },
            flex: 1,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct Exchange {
    /// Original zero-based operation indices of high copies to bypass.
    pub remove: Vec<usize>,
    /// Pairs of the low copy which supplies a new high relay and
    /// the operation after which to place it.
    pub split: Vec<(usize, usize)>,
    /// As for split, with an explicit destination tier and the first
    /// ancestor copy still needed beyond the insertion gap.
    pub relays: Vec<[usize; 3]>,
    pub trim: bool,
    /// Extra bands in original operation coordinates.
    pub bands: Vec<[usize; 2]>,
    /// (column, row/column pair, original operation interval).
    pub roles: Vec<(bool, [usize; 2], [usize; 2])>,
    /// Optional low-tier reassignments before solving the order.
    pub reprice: Vec<[usize; 2]>,
    /// (tier, slot count, optional dearer tier sharing one slot).
    pub loan: Option<[usize; 3]>,
    /// Old operations whose results may move into the loan.
    pub release: Vec<usize>,
    /// Within this original interval, match each new high birth to a
    /// free address from a high root with two or more reads.
    pub matching: Option<[usize; 2]>,
    /// Recenter an instruction after another one before the DP.
    pub relocations: Vec<[usize; 2]>,
    /// Assign a proposed tier to an original instruction result.
    pub prices: Vec<[usize; 2]>,
}
#[derive(Default, Debug)]
pub struct Counts {
    pub trials: usize,
    pub blocked: usize,
    pub limited: usize,
    pub solves: usize,
    pub feasible: usize,
    pub visits: usize,
    pub orders: usize,
    pub conflicts: Vec<[usize; 2]>,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"trials":self.trials,"blocked":self.blocked,"limited":self.limited,"solves":self.solves,"feasible":self.feasible,"visits":self.visits,"orders":self.orders,"conflicts":self.conflicts})
    }
}
pub struct Outcome {
    pub program: Program,
    pub details: Value,
}
fn population(p: &Program, floor: usize) -> Vec<usize> {
    let mut delta = vec![0i32; p.ops.len() + 2];
    for (v, (s, e, _)) in p.lives().into_iter().enumerate() {
        if p.tiers[v] >= floor {
            delta[s] += 1;
            delta[e] -= 1
        }
    }
    let mut count = 0;
    delta
        .into_iter()
        .map(|d| {
            count += d;
            count as usize
        })
        .collect()
}

fn merge(mut intervals: Vec<[usize; 2]>) -> Vec<[usize; 2]> {
    intervals.sort_unstable();
    let mut out = Vec::<[usize; 2]>::new();
    for [lo, hi] in intervals {
        if let Some(last) = out.last_mut().filter(|q| q[1] >= lo) {
            last[1] = last[1].max(hi);
        } else if lo < hi {
            out.push([lo, hi])
        }
    }
    out
}
pub fn attempt(
    t: &Trace<'_>,
    settings: Settings,
    change: Exchange,
    counts: &mut Counts,
) -> Result<Option<Outcome>, String> {
    inspect(t, settings, change, counts, None)
}

/// As for attempt, optionally report the size of the order search and
/// its terminal condition even when no schedule survives.
pub fn inspect(
    t: &Trace<'_>,
    settings: Settings,
    change: Exchange,
    counts: &mut Counts,
    mut report: Option<&mut Value>,
) -> Result<Option<Outcome>, String> {
    if let Some(slot) = report.as_deref_mut() {
        *slot = Value::Null;
    }
    let c = settings;
    let [a, b] = c.tiers;
    if !(3..TEMP).contains(&c.floor)
        || c.flex > 15
        || a == 0
        || b <= a
        || b >= c.floor
        || c.radius > 1024
        || change
            .bands
            .iter()
            .any(|&[l, r]| l > r || r > t.p.ops.len())
    {
        return Err("unsupported high settings".into());
    }
    counts.trials += 1;
    let old = population(t.p, c.floor);
    let initial = *old.iter().max().unwrap();
    let mut limit = if c.peak == 0 { initial } else { c.peak };
    let edit = modify::stage(t, change.clone(), c.floor)?;
    let mut p = edit.p;
    for &(col, pair, [l, r]) in &change.roles {
        if r > t.p.ops.len() || l >= r {
            return Err("invalid role interval".into());
        }
        roles::exchange(&mut p, pair, col, [edit.original[l], edit.original[r]])?;
    }
    for &[j, z] in &change.prices {
        if j >= t.p.ops.len() || edit.original[j] >= edit.original[j + 1] || z == 0 || z >= T {
            return Err("invalid repriced value".into());
        }
        p.tiers[N + edit.original[j]] = z;
    }
    let indices = modify::relocate(&mut p, &edit.original, &change.relocations)?;
    for &[a, b] in &change.reprice {
        if a == 0 || b <= a || b >= c.floor {
            return Err("unsupported low pair".into());
        }
        crate::parity::aliases::assign(&mut p, a, b, c.order.seed, 0)?;
    }
    let live = p.lives();
    let mut occupied = population(&p, c.floor);
    let provisional = *occupied.iter().max().unwrap();
    let mut selected = vec![false; p.tiers.len()];
    if let Some([l, r]) = change.matching {
        if l >= r || r > t.p.ops.len() {
            return Err("invalid matching range".into());
        }
        let (l, r) = (edit.original[l], edit.original[r]);
        let mut delta = vec![0i32; occupied.len()];
        for (v, &(s, e, w)) in live.iter().enumerate() {
            if p.tiers[v] >= c.floor
                && ((s == 0 && l < e && e <= r && w >= 2) || (s > l && s <= r && e > r && w == 1))
            {
                selected[v] = true;
                delta[s] += 1;
                delta[e] -= 1;
            }
        }
        let mut count = 0;
        for (x, d) in occupied.iter_mut().zip(delta) {
            count += d;
            *x = count as usize;
        }
        limit = if c.peak == 0 { occupied[0] } else { c.peak };
    }
    let mut intervals = change
        .bands
        .iter()
        .map(|&[l, r]| [edit.original[l], edit.original[r]])
        .collect::<Vec<_>>();
    let n = p.ops.len();
    let mut add =
        |j: usize| intervals.push([j.saturating_sub(c.radius), (j + 1 + c.radius).min(n)]);
    for j in edit.points {
        add(indices[edit.original[j]])
    }
    for &[j, k] in &change.relocations {
        add(edit.original[j]);
        add(edit.original[k]);
    }
    let mut conflicts = vec![];
    for (j, &here) in occupied.iter().enumerate().take(n + 1) {
        if here > limit {
            if j == 0 || j == n {
                counts.blocked += 1;
                return Ok(None);
            }
            add(j);
            conflicts.push([j, j + 1]);
        }
    }
    let conflicts = merge(conflicts);
    counts.conflicts.clone_from(&conflicts);
    let view = Trace::build(&p, false)?;
    for (j, f) in view.free.iter().enumerate().take(n + 1) {
        if f[..c.floor].iter().any(|&v| v < 0) {
            add(j)
        }
    }
    let bands = merge(intervals);
    let mut constant = 0;
    let mut pool = vec![];
    let mut fixed = vec![];
    let left = bands.first().map_or(0, |x| x[0]);
    let right = bands.last().map_or(0, |x| x[1]);
    for (v, &(s, e, _)) in live.iter().enumerate() {
        if p.tiers[v] < c.floor {
            continue;
        }
        if change.matching.is_some() {
            if selected[v] {
                pool.push(v)
            } else {
                fixed.push(v)
            }
        } else if left < s && s <= right || left < e && e <= right {
            pool.push(v)
        } else {
            fixed.push(v);
            constant += usize::from(s <= left && right < e)
        }
    }
    if constant > limit {
        counts.blocked += 1;
        return Ok(None);
    }
    let cap = (limit - constant).min(pool.len());
    if cap > 2 * TEMP - 1 || pool.len() > 120 {
        counts.limited += 1;
        return Ok(None);
    }
    let mut reserve = [0i8; T];
    reserve[TEMP] = (2 * TEMP - 1 - cap) as i8;
    let fixed_price = chains::assign(&mut p, &live, &fixed, c.floor)?;
    if fixed_price.peak + (c.floor - 1).pow(2) > (TEMP - 1).pow(2) {
        counts.limited += 1;
        return Ok(None);
    }
    for &v in &pool {
        p.tiers[v] = TEMP;
    }
    let mut mobile = vec![a, b];
    let mut borrowed = None;
    if let Some([first, width, last]) = change.loan {
        if c.tiers != [1, 2]
            || first < 3
            || first >= c.floor
            || width == 0
            || width > if last == 0 { 5 } else { 3 }
            || last != 0 && (last <= first || last >= c.floor)
        {
            return Err("unsupported high-order loans".into());
        }
        let mut unused = (3..TEMP)
            .rev()
            .filter(|z| *z != first && *z != last && !p.tiers.contains(z));
        let x = unused.next().ok_or("no spare first label")?;
        let y = if last == 0 {
            0
        } else {
            unused.next().ok_or("no spare second label")?
        };
        for &i in &change.release {
            if i >= t.p.ops.len() || edit.original[i] >= edit.original[i + 1] {
                return Err("invalid loan source".into());
            }
            let here = N + indices[edit.original[i]];
            p.tiers[here] = if p.tiers[here] == first {
                x
            } else if p.tiers[here] == last {
                y
            } else {
                return Err(format!("loan source {i} has wrong tier {}", p.tiers[here]));
            };
        }
        mobile.extend([x, y]);
        borrowed = Some((
            [x, y],
            loans::Loans {
                first,
                last,
                width,
                ..Default::default()
            },
        ))
    } else if !change.release.is_empty() {
        return Err("released lifetimes require a loan".into());
    }
    let view = Trace::build(&p, false)?;
    if view.free[0][TEMP] < reserve[TEMP] || view.free[n][TEMP] < reserve[TEMP] {
        counts.blocked += 1;
        return Ok(None);
    }
    let mut clock = vec![0; n + 1];
    for (i, u) in p.ops.iter().enumerate() {
        let omit = u.code == Code::Copy
            && mobile.contains(&p.tiers[N + i])
            && mobile.contains(&p.tiers[u.a]);
        clock[i + 1] = clock[i] + usize::from(!omit)
    }
    let collapsed = bands
        .iter()
        .map(|&[l, r]| [clock[l], clock[r]])
        .collect::<Vec<_>>();
    let flex = order::Flexibility {
        local_terms: c.flex & 1 != 0,
        alias_reads: c.flex & 2 != 0,
        bridges: c.flex & 4 != 0,
        tie_mask: if c.flex & 8 != 0 { 257 } else { 0 },
        ..Default::default()
    };
    counts.solves += 1;
    let watch = report.map(|slot|{
        *slot=json!({"bands":bands,"collapsed":collapsed,"high_endpoints":pool.len(),"high_limit":cap});
        &mut slot["work"]
    });
    let result = if let Some((labels, loan)) = borrowed {
        loans::reserve_slots(
            &view,
            labels,
            loan,
            c.order,
            flex,
            &collapsed,
            (reserve, watch),
        )?
    } else {
        order::reserve_slots(&view, c.tiers, c.order, flex, &collapsed, (reserve, watch))?
    };
    let Some(answer) = result else {
        return Ok(None);
    };
    let mut q = answer.assignment.program;
    let ids = (0..q.tiers.len())
        .filter(|&v| q.tiers[v] >= c.floor)
        .collect::<Vec<_>>();
    let next_live = q.lives();
    let color = chains::assign(&mut q, &next_live, &ids, c.floor)?;
    if change.matching.is_none() && color.peak > limit {
        return Err("grouped capacity was exceeded".into());
    }
    let score = q.verify()?;
    q.addresses()?;
    counts.feasible += 1;
    counts.visits += answer.counts.visits;
    counts.orders += answer.counts.orders;
    let details = json!({"initial_peak":initial,"staged_peak":provisional,"peak":color.peak,"cap":limit,"high_cost":color.cost,
        "loads":color.weights,"score":score,"remove":change.remove,"split":change.split,"relays":change.relays,"trim":change.trim,
        "movable":pool.len(),"temporary_cap":cap,"conflicts":conflicts,"bands":bands,"collapsed":collapsed,
        "changes":answer.changes,"order":answer.counts.json()});
    Ok(Some(Outcome {
        program: q,
        details,
    }))
}
