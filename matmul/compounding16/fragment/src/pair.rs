//! Two independent fragment beams linked by an explicitly chosen set of
//! partial sums and input aliases. The unchanged span between them is
//! priced at every read and checked at every cut.
use crate::{solve, Config, Fragment, Patch, Slots, Stats, Trace, N, NIL, P, T};
use serde_json::{json, Value};
mod transport;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    pub right: usize,
    pub gap: usize,
    pub far: usize,
    pub cap: usize,
    pub mask: usize,
    pub slack: i32,
    pub steps: usize,
    pub delta: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 7,
            right: 7,
            gap: 2,
            far: 700,
            cap: 7,
            mask: 15,
            slack: 2,
            steps: 1,
            delta: 2,
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub left: usize,
    pub pairs: usize,
    pub choices: usize,
    pub planned: usize,
    pub priced: usize,
    pub shifts: usize,
    pub swaps: usize,
    pub first: usize,
    pub second: usize,
    pub hits: usize,
    pub work: Stats,
}
impl Counts {
    pub fn add(&mut self, c: Self) {
        self.left += c.left;
        self.pairs += c.pairs;
        self.choices += c.choices;
        self.planned += c.planned;
        self.priced += c.priced;
        self.shifts += c.shifts;
        self.swaps += c.swaps;
        self.first += c.first;
        self.second += c.second;
        self.hits += c.hits;
        self.work.add(c.work);
    }
    pub fn json(&self) -> Value {
        json!({"left":self.left,"pairs":self.pairs,"choices":self.choices,"planned":self.planned,
       "priced":self.priced,"shifts":self.shifts,"swaps":self.swaps,
       "first":self.first,"second":self.second,"hits":self.hits,
       "expanded":self.work.expanded,"generated":self.work.generated,
       "limited_layers":self.work.limited,"complete_paths":self.work.completed})
    }
}
pub struct Win {
    pub l: Patch,
    pub r: Patch,
    pub details: Value,
}
impl Win {
    pub fn gain(&self) -> i32 {
        self.l.gain + self.r.gain
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Raw(usize, usize),
    Sum(usize, usize),
}
#[derive(Clone, Copy)]
struct Link {
    id: usize,
    z: usize,
    uses: i32,
    kind: Kind,
}
#[derive(Clone, Copy)]
struct Shift {
    l: usize,
    r: usize,
    id: usize,
    early: bool,
}
#[derive(Clone)]
struct Proposal {
    shift: Option<Shift>,
    change: Vec<(Link, usize)>,
    gap: i32,
    delta: Slots,
}
fn links(t: &Trace<'_>, l: &Fragment, r: &Fragment) -> Vec<Link> {
    let mut list = vec![];
    for (j, h) in r.groups.iter().enumerate() {
        for &v in &h.inputs {
            if v < l.lo + N || v >= l.hi + N {
                continue;
            }
            if let Some(i) = l.groups.iter().position(|g| g.end == v) {
                list.push(Link {
                    id: v,
                    z: t.p.tiers[v],
                    uses: 0,
                    kind: Kind::Sum(i, j),
                });
            }
        }
    }
    for (j, y) in r.raw.iter().enumerate() {
        let v = y.origin;
        if v < l.lo + N || v >= l.hi + N || t.live[v].1 > r.hi {
            continue;
        }
        if let Some(i) = l.raw.iter().position(|x| x.exit == v) {
            let uses = t.reads[v]
                .iter()
                .filter(|&&k| k >= l.hi && k < r.lo)
                .count() as i32;
            list.push(Link {
                id: v,
                z: t.p.tiers[v],
                uses,
                kind: Kind::Raw(i, j),
            });
        }
    }
    list
}
fn choices(
    t: &Trace<'_>,
    l: &Fragment,
    r: &Fragment,
    c: Options,
    counts: &mut Counts,
) -> Vec<Proposal> {
    let list = links(t, l, r);
    if list.is_empty() {
        return vec![];
    }
    counts.pairs += 1;
    let mut room = t.free[l.hi];
    for line in &t.free[l.hi + 1..=r.lo] {
        for z in 1..T {
            room[z] = room[z].min(line[z])
        }
    }
    let mut shifts = vec![None];
    if c.mask & 1 != 0 {
        for a in &list {
            if let Kind::Sum(i, j) = a.kind {
                for &id in &r.groups[j].inputs {
                    if id < l.lo + N {
                        shifts.push(Some(Shift {
                            l: i,
                            r: j,
                            id,
                            early: true,
                        }))
                    }
                }
                for &id in &l.groups[i].inputs {
                    shifts.push(Some(Shift {
                        l: i,
                        r: j,
                        id,
                        early: false,
                    }))
                }
            }
        }
    }
    let mut plans = vec![];
    for shift in shifts {
        let mut delta = [0i8; T];
        if let Some(v) = shift {
            delta[t.p.tiers[v.id]] = if v.early { 1 } else { -1 }
        }
        let mut propose = |change: &[(Link, usize)]| {
            let mut d = delta;
            let mut gap = 0;
            for &(u, z) in change {
                d[u.z] += 1;
                d[z] -= 1;
                gap += (u.z as i32 - z as i32) * u.uses;
                if let Kind::Raw(i, _) = u.kind {
                    let other = l.raw[i].second;
                    if other != 0 && other < z as u8 {
                        return;
                    }
                }
            }
            if (1..T).any(|z| room[z] + d[z] < 0) {
                return;
            }
            counts.choices += 1;
            if shift.is_some() {
                counts.shifts += 1
            }
            if change.len() == 2 {
                counts.swaps += 1
            }
            plans.push(Proposal {
                shift,
                change: change.to_vec(),
                gap,
                delta: d,
            })
        };
        if shift.is_some() {
            propose(&[])
        }
        for (i, &u) in list.iter().enumerate() {
            if u.z > c.cap {
                continue;
            }
            let raw = matches!(u.kind, Kind::Raw(..));
            if c.mask & (if raw { 2 } else { 4 }) != 0 {
                for z in 1..=c.cap {
                    if z != u.z && z.abs_diff(u.z) <= c.delta && room[z] + delta[z] >= 1 {
                        propose(&[(u, z)])
                    }
                }
            }
            if c.mask & 8 != 0 {
                for &v in &list[..i] {
                    if v.z == u.z || v.z > c.cap || v.z.abs_diff(u.z) > c.delta {
                        continue;
                    }
                    propose(&[(u, v.z), (v, u.z)]);
                }
            }
        }
    }
    plans
}
fn update_parts(f: &mut Fragment, t: &Trace<'_>, prices: &[(Link, usize)]) -> bool {
    let mut slot = 0;
    f.initial.parts.fill(0);
    for g in &mut f.groups {
        let z = |v: usize| {
            prices
                .iter()
                .find(|(u, _)| u.id == v)
                .map(|p| p.1)
                .unwrap_or(t.p.tiers[v]) as u8
        };
        g.inputs.sort_by_key(|&v| z(v));
        g.start = slot;
        slot += g.inputs.len() + g.jobs.count_ones() as usize;
        if slot > P || slot - g.start > 8 || g.jobs == 0 && g.inputs.len() < 2 {
            return false;
        }
        for (i, &v) in g.inputs.iter().enumerate() {
            f.initial.parts[g.start + i] = z(v)
        }
    }
    true
}
fn alter(t: &Trace<'_>, a: &Fragment, b: &Fragment, p: &Proposal) -> Option<(Fragment, Fragment)> {
    let (mut l, mut r) = (a.clone(), b.clone());
    if let Some(Shift {
        l: i,
        r: j,
        id,
        early,
    }) = p.shift
    {
        if early {
            l.groups[i].inputs.push(id);
            l.base += 1;
            r.groups[j].inputs.retain(|&v| v != id);
            r.base -= 1;
        } else {
            r.groups[j].inputs.push(id);
            r.base += 1;
            l.groups[i].inputs.retain(|&v| v != id);
            l.base -= 1;
        }
    }
    for &(u, z) in &p.change {
        match u.kind {
            Kind::Raw(i, j) => {
                let x = &mut l.raw[i];
                x.out = z as u8;
                l.base -= x.minimum;
                l.base += x.prepare(l.initial.mobile[i]);
                let y = &mut r.raw[j];
                r.initial.mobile[j] = z as u8;
                r.base -= y.minimum;
                r.base += y.prepare(z as u8);
            }
            Kind::Sum(i, _) => {
                l.groups[i].tier = z as u8;
                l.base += z as i32 - u.z as i32;
            }
        }
    }
    for z in 1..T {
        r.free[z] += p.delta[z]
    }
    if !update_parts(&mut l, t, &[]) || !update_parts(&mut r, t, &p.change) {
        return None;
    }
    Some((l, r))
}
fn test(
    t: &Trace<'_>,
    a: &Fragment,
    b: &Fragment,
    c: Options,
    cfg: Config,
    p: &Proposal,
    counts: &mut Counts,
) -> Result<Option<Win>, String> {
    let Some((l, r)) = alter(t, a, b, p) else {
        return Ok(None);
    };
    evaluate((a, b), (l, r), c, cfg, p, counts)
}
fn evaluate(
    (a, b): (&Fragment, &Fragment),
    (l, r): (Fragment, Fragment),
    c: Options,
    cfg: Config,
    p: &Proposal,
    counts: &mut Counts,
) -> Result<Option<Win>, String> {
    let charge = (l.base - a.base) + (r.base - b.base) - p.gap;
    if charge > c.slack * 2 {
        return Ok(None);
    }
    counts.planned += 1;
    let left_first = cfg.mode & 1 == 0;
    let (first, second, orig) = if left_first { (&l, &r, a) } else { (&r, &l, b) };
    let mut allowance = first.base - orig.base + c.slack;
    if cfg.mode & crate::reserve::OCCUPIED != 0 {
        let other = crate::reserve::occupied(second, cfg);
        allowance = allowance.min(second.bill - other + p.gap + cfg.extra);
        if first.base > first.bill + allowance && cfg.mode & crate::timing::MODES == 0 {
            return Ok(None);
        }
    }
    counts.priced += 1;
    let (q, s) = solve(
        first,
        Config {
            extra: allowance,
            ..cfg
        },
    )?;
    counts.work.add(s);
    let Some(q) = q else { return Ok(None) };
    let first_work = s;
    counts.first += 1;
    let maxloss = cfg.extra + q.gain + p.gap;
    let (other, s) = solve(
        second,
        Config {
            extra: maxloss,
            ..cfg
        },
    )?;
    counts.work.add(s);
    let Some(other) = other else { return Ok(None) };
    counts.second += 1;
    let (l, mut r) = if left_first { (q, other) } else { (other, q) };
    let gain = l.gain + r.gain + p.gap;
    if gain < -cfg.extra {
        return Err("underpriced handoff".into());
    }
    counts.hits += 1;
    let detail = json!({"windows":[[l.lo,l.hi],[r.lo,r.hi]],"prices":p.change.iter()
             .map(|&(u,z)|(u.id,u.z,z,u.uses)).collect::<Vec<_>>(),
             "transfer":p.shift.map(|v|(v.id,v.early)),
             "expanded":first_work.expanded+s.expanded,"limited":first_work.limited+s.limited,
             "gains":[l.gain,p.gap,r.gain],"gain":gain});
    r.gain += p.gap;
    Ok(Some(Win {
        l,
        r,
        details: detail,
    }))
}
pub fn search_one(
    t: &Trace<'_>,
    start: usize,
    c: Options,
    cfg: Config,
    counts: &mut Counts,
) -> Result<Vec<Win>, String> {
    let mut wins = vec![];
    let Some(l) = t.extract(start, start + c.width) else {
        return Ok(wins);
    };
    counts.left += 1;
    let mut right = vec![];
    if c.mask & 48 != 0 {
        for k in 1..=c.steps {
            right.push(start + c.width + k)
        }
    }
    if c.mask & 15 != 0 {
        for v in l
            .groups
            .iter()
            .map(|g| g.end)
            .chain(l.raw.iter().map(|x| x.exit))
            .filter(|&v| v != NIL)
        {
            let e = t.live[v].1;
            if e <= l.hi + c.gap || e > l.hi + c.far {
                continue;
            }
            let j = t.mul.partition_point(|p| p.at < e);
            let seed = cfg
                .seed
                .wrapping_add(v as u64)
                .wrapping_mul(0x9e3779b97f4a7c15);
            for k in 0..c.steps.min(c.right) {
                let offset = 1 + (((seed >> 32) as usize + k * c.right / c.steps) % c.right);
                let u = j.saturating_sub(offset);
                if u > start + c.width && u + c.right <= t.mul.len() {
                    right.push(u)
                }
            }
        }
    }
    right.sort_unstable();
    right.dedup();
    for u in right {
        let Some(r) = t.extract(u, u + c.right) else {
            continue;
        };
        if r.lo < l.hi + c.gap || r.lo == l.hi {
            continue;
        }
        if c.mask & 48 != 0 {
            transport::run(t, &l, &r, c, cfg, counts, &mut wins)?;
        }
        if c.mask & 15 == 0 {
            continue;
        }
        for plan in choices(t, &l, &r, c, counts) {
            if let Some(win) = test(t, &l, &r, c, cfg, &plan, counts)? {
                wins.push(win);
            }
        }
    }
    Ok(wins)
}
