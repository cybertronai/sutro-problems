//! Simultaneously move arithmetic groups in opposite directions between
//! separated windows. Rebuild the input aliases on both sides, including
//! a possible new copy solely for carrying a matrix entry across the gap.
mod assign;
use crate::{
    reserve, solve, splice::RangeMin, transfer::Hit, Config, Fragment, Group, Mask, Product, Slots,
    Stats, Trace, M, N, NIL, T,
};
use serde_json::{json, Value};

pub const SEND: usize = 1;
pub const SWAP: usize = 2;
pub const TERMS: usize = 4;
pub const STAGE: usize = 8;
pub const POOL: usize = 16;
pub const CHEAP: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    pub right: usize,
    pub gap: usize,
    pub far: usize,
    pub steps: usize,
    pub mask: usize,
    pub cap: usize,
    pub scratch: usize,
    pub slack: i32,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 5,
            right: 5,
            gap: 1,
            far: 1,
            steps: 1,
            mask: 31,
            cap: 6,
            scratch: 3,
            slack: 3,
            cfg: Config::default(),
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub windows: usize,
    pub pairs: usize,
    pub plans: usize,
    pub rebased: usize,
    pub staged: usize,
    pub priced: usize,
    pub tried: usize,
    pub second: usize,
    pub hits: [usize; 3],
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"windows":self.windows,"pairs":self.pairs,"plans":self.plans,"rebased":self.rebased,"staged":self.staged,"priced":self.priced,
            "tried":self.tried,"second":self.second,"hits":self.hits,"expanded":self.work.expanded,"generated":self.work.generated,
            "limited_layers":self.work.limited,"completed":self.work.completed})
    }
}
pub struct Index {
    aliases: Vec<Vec<usize>>,
    range: RangeMin,
}
impl Index {
    pub fn new(t: &Trace<'_>) -> Self {
        let mut aliases = vec![vec![]; N];
        for (id, &tag) in t.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[(tag & 511) as usize].push(id)
            }
        }
        Self {
            aliases,
            range: RangeMin::new(t.free.clone()),
        }
    }
}
#[derive(Clone, Copy)]
struct Edit {
    select: [usize; 2],
    terms: Option<[Mask; 2]>,
    pooled: bool,
}
impl Edit {
    fn kind(&self) -> usize {
        if self.terms.is_some() {
            2
        } else if self.select.contains(&NIL) {
            0
        } else {
            1
        }
    }
    fn key(&self, seed: u64) -> u64 {
        let mut v = seed;
        for i in 0..2 {
            v = (v ^ self.select[i] as u64).wrapping_mul(0x9e3779b97f4a7c15);
            v ^= self.terms.map_or(0, |m| m[i]) as u64;
        }
        (v ^ (v >> 31)).wrapping_add(self.pooled as u64)
    }
}
struct Dispatch {
    groups: [Vec<Group>; 2],
    products: [Vec<Product>; 2],
    change: Slots,
    moved: [Vec<usize>; 2],
    missing: bool,
}
fn dispatch(t: &Trace<'_>, p: [&Fragment; 2], x: Edit) -> Option<Dispatch> {
    let mut d = Dispatch {
        groups: Default::default(),
        products: Default::default(),
        change: [0; T],
        moved: Default::default(),
        missing: false,
    };
    let mut map = [[NIL; M]; 2];
    for side in 0..2 {
        for (i, g) in p[side].groups.iter().enumerate() {
            let mut item = g.clone();
            item.jobs = 0;
            let mut target = side;
            if x.terms.is_none() && x.select[side] == i {
                target = 1 - side;
                if x.pooled {
                    item.tier = p[target].groups[x.select[target]].tier
                }
                // The old left result disappears from the gap. A result
                // advancing from the right occupies its new price there.
                let sign = if side == 0 { 1 } else { -1 };
                let z = if side == 0 { g.tier } else { item.tier };
                d.change[z as usize] += sign;
                for &v in &g.inputs {
                    d.change[t.p.tiers[v]] -= sign
                }
            }
            map[side][i] = d.groups[target].len();
            if d.groups[target].len() == M {
                return None;
            }
            d.groups[target].push(item);
        }
    }
    let right_input = |x: usize| {
        p[1].raw
            .iter()
            .any(|r| (t.tags[r.origin] & 511) as usize == x)
    };
    for side in 0..2 {
        for (i, v) in p[side].products.iter().enumerate() {
            let mut item = *v;
            let sym = |j: usize| (t.tags[p[side].raw[j].origin] & 511) as usize;
            item.x = sym(v.x);
            item.y = sym(v.y);
            let take = if let Some(m) = x.terms {
                m[side] & (1 << i) != 0
            } else {
                x.select[side] == v.g
            };
            let target = if take { 1 - side } else { side };
            item.g = if take && x.terms.is_some() {
                map[target][x.select[target]]
            } else {
                map[side][v.g]
            };
            if take {
                d.moved[side].push(v.id - N);
                if target == 1 && (!right_input(item.x) || !right_input(item.y)) {
                    d.missing = true
                }
            }
            if d.products[target].len() == M {
                return None;
            }
            d.products[target].push(item)
        }
    }
    if d.products.iter().any(Vec::is_empty) {
        return None;
    }
    Some(d)
}
fn enumerate(t: &Trace<'_>, p: [&Fragment; 2], mask: usize) -> Vec<Edit> {
    let mut options = vec![];
    let movable = |g: &Group| {
        g.jobs != 0 && g.inputs.iter().all(|&v| v < N + p[0].lo) && t.live[g.end].1 > p[1].hi
    };
    for (side, f) in p.iter().enumerate() {
        if mask & SEND != 0 {
            for (i, _) in f.groups.iter().enumerate().filter(|(_, g)| movable(g)) {
                let mut select = [NIL; 2];
                select[side] = i;
                options.push(Edit {
                    select,
                    terms: None,
                    pooled: false,
                })
            }
        }
    }
    for (i, a) in p[0].groups.iter().enumerate() {
        for (j, b) in p[1].groups.iter().enumerate() {
            let select = [i, j];
            if movable(a) && movable(b) {
                if mask & SWAP != 0 {
                    options.push(Edit {
                        select,
                        terms: None,
                        pooled: false,
                    })
                }
                if mask & POOL != 0 && a.output && b.output && a.tier != b.tier {
                    options.push(Edit {
                        select,
                        terms: None,
                        pooled: true,
                    })
                }
            }
            // Any two branches of the same output may exchange terms,
            // even when an intermediate add separates the two groups.
            if mask & TERMS != 0 && t.tags[a.end] >> 16 == t.tags[b.end] >> 16 {
                let subsets = |all: Mask| {
                    let mut out = vec![0];
                    let mut m = all;
                    while m != 0 {
                        if m == all || m.count_ones() <= 2 {
                            out.push(m)
                        }
                        m = (m - 1) & all;
                    }
                    out
                };
                let left = subsets(a.jobs);
                let right = subsets(b.jobs);
                for &l in &left {
                    for &r in &right {
                        if l | r != 0 {
                            options.push(Edit {
                                select,
                                terms: Some([l, r]),
                                pooled: false,
                            })
                        }
                    }
                }
            }
        }
    }
    options
}

struct Candidate {
    x: Edit,
    q: [Fragment; 2],
    moved: [Vec<usize>; 2],
    since: usize,
    staged: Vec<usize>,
    estimate: i32,
    key: u64,
}
fn solve_both(
    t: &Trace<'_>,
    v: Candidate,
    c: Options,
    n: &mut Counts,
) -> Result<Option<Hit>, String> {
    let [l, r] = v.q;
    let a = l.bill - reserve::occupied(&l, c.cfg);
    let b = r.bill - reserve::occupied(&r, c.cfg);
    if a + b + c.cfg.extra < 0 {
        return Ok(None);
    }
    n.tried += 1;
    let first = if c.cfg.mode & 1 == 0 { a <= b } else { a > b };
    let (one, two, credit) = if first { (&l, &r, b) } else { (&r, &l, a) };
    let (q, s) = solve(
        one,
        Config {
            extra: c.cfg.extra + credit,
            ..c.cfg
        },
    )?;
    n.work.add(s);
    let Some(q) = q else { return Ok(None) };
    n.second += 1;
    let (other, w) = solve(
        two,
        Config {
            extra: c.cfg.extra + q.gain,
            ..c.cfg
        },
    )?;
    n.work.add(w);
    let Some(other) = other else { return Ok(None) };
    let (left, right) = if first { (q, other) } else { (other, q) };
    let gain = left.gain + right.gain;
    n.hits[v.x.kind()] += 1;
    let anchors = |side: usize| {
        let p = if side == 0 { &left } else { &right };
        t.mul.partition_point(|u| u.at < p.lo)
    };
    let details = json!({"windows":[[left.lo,left.hi,left.gain],[right.lo,right.hi,right.gain]],
      "starts":[anchors(0),anchors(1)],"gain":gain,"sent":v.moved,"pooled":v.x.pooled,
      "operation":(["send","swap","terms"][v.x.kind()]),"staged":v.staged,"since":v.since,
      "limited":s.limited+w.limited});
    Ok(Some(Hit {
        lo: v.since,
        hi: right.hi,
        rank: v.key,
        gain,
        edits: vec![left, right],
        details,
    }))
}

fn joint(
    t: &Trace<'_>,
    idx: &Index,
    p: [&Fragment; 2],
    c: Options,
    n: &mut Counts,
) -> Result<Option<Hit>, String> {
    let labels = assign::Labels::new(t, p);
    let mut choices = Vec::new();
    let target = p
        .iter()
        .map(|f| f.base)
        .sum::<i32>()
        .saturating_add(c.slack);
    for x in enumerate(t, p, c.mask) {
        n.plans += 1;
        let Some(d) = dispatch(t, p, x) else { continue };
        let stages = if d.missing && c.mask & STAGE != 0 {
            c.scratch.min(T - 1)
        } else {
            0
        };
        for scratch in 0..=stages + 1 {
            if scratch == 1 && (c.mask & CHEAP == 0 || !d.missing) {
                continue;
            }
            let Some((q, since, staged)) = assign::plan(t, idx, p, &labels, &d, scratch) else {
                continue;
            };
            n.rebased += 1;
            n.staged += usize::from(!staged.is_empty());
            let estimate = q.iter().map(|v| v.base).sum::<i32>();
            if estimate > target {
                continue;
            }
            let key = x.key(c.cfg.seed ^ scratch as u64);
            choices.push(Candidate {
                x,
                q,
                since,
                staged,
                moved: d.moved.clone(),
                estimate,
                key,
            });
        }
    }
    n.priced += choices.len();
    choices.sort_unstable_by_key(|v| (v.estimate, v.key));
    let mut best: Option<Hit> = None;
    for v in choices.into_iter().take(c.cap) {
        let mut settings = c;
        if let Some(h) = best.as_ref() {
            settings.cfg.extra = -h.gain - 1
        }
        if let Some(h) = solve_both(t, v, settings, n)? {
            best = Some(h)
        }
    }
    Ok(best)
}

pub fn search_one(
    t: &Trace<'_>,
    idx: &Index,
    start: usize,
    c: Options,
    n: &mut Counts,
) -> Result<Vec<Hit>, String> {
    let mut hits = vec![];
    let Some(left) = t.extract_with(start, start.saturating_add(c.width), c.cfg.mode) else {
        return Ok(hits);
    };
    n.windows += 1;
    let first = start + c.width;
    let Some(max) = t.mul.len().checked_sub(first.saturating_add(c.right)) else {
        return Ok(hits);
    };
    if max < c.gap {
        return Ok(hits);
    }
    let maximum = if c.far > c.gap { c.far.min(max) } else { max };
    let mut gaps = Vec::new();
    let mut key = c.cfg.seed ^ (start as u64);
    for step in 0..c.steps.min(maximum - c.gap + 1) {
        key = key.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1);
        let gap = if step == 0 || c.far <= c.gap {
            c.gap + step
        } else {
            c.gap + ((key ^ (key >> 29)) as usize % (maximum - c.gap + 1))
        };
        if gaps.contains(&gap) {
            continue;
        }
        gaps.push(gap);
        let at = first + gap;
        let Some(right) = t.extract_with(at, at + c.right, c.cfg.mode) else {
            continue;
        };
        if left.hi > right.lo {
            // Adjacent product runs can both claim the operations
            // between the last left and first right multiplication.
            if gap == 0 {
                for cut in right.lo..=left.hi {
                    if let (Some(a), Some(b)) = (
                        t.slice_with(left.lo, cut, c.cfg.mode),
                        t.slice_with(cut, right.hi, c.cfg.mode),
                    ) {
                        n.pairs += 1;
                        if let Some(h) = joint(t, idx, [&a, &b], c, n)? {
                            hits.push(h)
                        }
                    }
                }
            }
            continue;
        }
        n.pairs += 1;
        if let Some(h) = joint(t, idx, [&left, &right], c, n)? {
            hits.push(h)
        }
    }
    Ok(hits)
}
pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    starts: &[usize],
    jobs: usize,
) -> Result<(Vec<Hit>, Counts), String> {
    let idx = Index::new(t);
    let mut counts = Counts::default();
    let mut hits = vec![];
    let run = |offset: usize| -> Result<_, String> {
        let mut n = Counts::default();
        let mut own = vec![];
        for &start in starts.iter().skip(offset).step_by(jobs.max(1)) {
            own.extend(search_one(t, &idx, start, c, &mut n)?)
        }
        Ok((own, n))
    };
    if jobs <= 1 {
        return run(0);
    }
    std::thread::scope(|s| {
        let workers = (0..jobs)
            .map(|offset| s.spawn(move || run(offset)))
            .collect::<Vec<_>>();
        for entry in workers {
            let (own, n) = entry.join().unwrap()?;
            hits.extend(own);
            counts.work.add(n.work);
            counts.windows += n.windows;
            counts.pairs += n.pairs;
            counts.plans += n.plans;
            counts.rebased += n.rebased;
            counts.staged += n.staged;
            counts.priced += n.priced;
            counts.tried += n.tried;
            counts.second += n.second;
            for k in 0..3 {
                counts.hits[k] += n.hits[k]
            }
        }
        Ok::<_, String>(())
    })?;
    hits.sort_by_key(|h| (h.lo, h.hi, h.rank));
    Ok((hits, counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_a_new_alias_bridging_two_rebuilt_windows() {
        let p = sutro16::Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p)
            .unwrap()
            .with_delay(1)
            .with_forks(true)
            .with_late_exports(true);
        let idx = Index::new(&t);
        let c = Options {
            cfg: Config {
                mode: reserve::JOINT_BOUND | crate::timing::BOUNDARY_COPIES,
                extra: 4,
                width: 90,
                span: 6,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut stats = Counts::default();
        for i in 0..500 {
            let Some(l) = t.extract_with(i, i + 3, c.cfg.mode) else {
                continue;
            };
            let Some(r) = t.extract_with(i + 4, i + 7, c.cfg.mode) else {
                continue;
            };
            let pair = [&l, &r];
            let labels = assign::Labels::new(&t, pair);
            for x in enumerate(&t, pair, SEND | SWAP | TERMS) {
                let Some(d) = dispatch(&t, pair, x) else {
                    continue;
                };
                if !d.missing {
                    continue;
                }
                for scratch in 2..=5 {
                    let Some((q, since, staged)) =
                        assign::plan(&t, &idx, pair, &labels, &d, scratch)
                    else {
                        continue;
                    };
                    assert!(!staged.is_empty());
                    let v = Candidate {
                        x,
                        q,
                        since,
                        staged,
                        moved: d.moved.clone(),
                        estimate: 0,
                        key: 0,
                    };
                    let Some(h) = solve_both(&t, v, c, &mut stats).unwrap() else {
                        continue;
                    };
                    let q = crate::apply(&p, h.edits.iter().collect()).unwrap();
                    assert_eq!(q.verify().unwrap() as i32, 62036 - h.gain);
                    return;
                }
            }
        }
        panic!("no feasible staged exchange found");
    }
}
