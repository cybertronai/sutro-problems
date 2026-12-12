//! Repartition summands between two outgoing branches of one result.
//! A branch may also be live across the whole window, with a consumer
//! arbitrarily far downstream. In that case bind its new definition at
//! the consumer and use the incoming old definition in the new reduction.
use crate::{
    bits, ports, solve, transfer::Hit, Config, Fragment, Group, Mask, Patch, Stats, Trace, M, N, P,
};
use serde_json::{json, Value};

pub const INSIDE: usize = 1;
pub const ACROSS: usize = 2;
pub const FORWARD: usize = 4;
pub const REPRICE: usize = 8;
pub const COPY: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    pub mask: usize,
    pub cap: usize,
    pub gap: usize,
    pub far: usize,
    pub alternatives: usize,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 5,
            mask: 15,
            cap: 6,
            gap: 0,
            far: usize::MAX,
            alternatives: 3,
            cfg: Config::default(),
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub windows: usize,
    pub proposed: usize,
    pub feasible: usize,
    pub solved: usize,
    pub forwarded: usize,
    pub remote: usize,
    pub hits: [usize; 2],
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"windows":self.windows,"plans":self.proposed,"feasible":self.feasible,"solved":self.solved,"forwarded":self.forwarded,"remote":self.remote,
            "hits":self.hits,"expanded":self.work.expanded,"generated":self.work.generated,"limited_layers":self.work.limited,"completed":self.work.completed})
    }
}
pub struct Index {
    sums: Vec<Vec<usize>>,
    prices: ports::Index,
}
impl Index {
    pub fn new(t: &Trace<'_>) -> Self {
        let mut sums = vec![vec![]; 256];
        for (u, &tag) in t.tags.iter().enumerate().skip(N) {
            if tag >> 31 == 0 && !t.reads[u].is_empty() {
                sums[(tag >> 16) as usize].push(u)
            }
        }
        Self {
            sums,
            prices: ports::Index::new(t),
        }
    }
}

#[derive(Clone, Copy)]
enum Branch {
    Local(usize),
    Remote(usize),
}
#[derive(Clone, Copy)]
struct Plan {
    a: usize,
    b: Branch,
    left: Mask,
    copy: bool,
}
impl Plan {
    fn other(self, t: &Trace<'_>, f: &Fragment) -> Group {
        match self.b {
            Branch::Local(i) => f.groups[i].clone(),
            Branch::Remote(u) => Group {
                end: u,
                start: 0,
                inputs: vec![u],
                jobs: 0,
                tier: t.p.tiers[u] as u8,
                output: false,
                copied: false,
                relay: 0,
            },
        }
    }
}
struct Candidate {
    local: Fragment,
    pass: Option<(usize, usize)>,
    until: usize,
    remote: Option<usize>,
    rank: u64,
    ends: [usize; 2],
    left: Mask,
}

fn number(g: &Group) -> usize {
    g.inputs.len() + g.jobs.count_ones() as usize
}
fn base(g: &Group) -> i32 {
    g.inputs.len() as i32 + g.tier as i32 - 2
}
fn count_pass(g: &Group) -> bool {
    g.jobs == 0 && g.inputs.len() == 1
}
fn build(t: &Trace<'_>, idx: &Index, f: &Fragment, p: Plan, c: Options) -> Option<Candidate> {
    let mut q = f.clone();
    let mut left = f.groups[p.a].clone();
    let mut right = p.other(t, f);
    let ends = [left.end, right.end];
    let remote = if let Branch::Remote(u) = p.b {
        Some(u)
    } else {
        None
    };
    let other = if let Branch::Local(i) = p.b {
        i
    } else {
        q.groups.len()
    };
    q.base -= base(&left);
    if remote.is_none() {
        q.base -= base(&right)
    }
    left.jobs = 0;
    right.jobs = 0;
    let mut terms = std::mem::take(&mut left.inputs);
    terms.append(&mut right.inputs);
    let mut j = 0;
    for u in terms {
        let dst = if p.left & (1 << j) != 0 {
            &mut left
        } else {
            &mut right
        };
        dst.inputs.push(u);
        j += 1;
    }
    for (i, v) in q.products.iter_mut().enumerate() {
        if v.g != p.a && v.g != other {
            continue;
        }
        if p.left & (1 << j) != 0 {
            v.g = p.a;
            left.jobs |= 1 << i
        } else {
            v.g = other;
            right.jobs |= 1 << i
        }
        j += 1;
    }
    if left.jobs == f.groups[p.a].jobs && left.inputs == f.groups[p.a].inputs {
        return None;
    }
    let mut drop = None;
    let mut pass = None;
    let mut until = q.hi;
    let mut allow_pricing = c.mask & REPRICE != 0;
    if p.copy && !count_pass(&left) && !count_pass(&right) {
        return None;
    }
    for (i, g) in [(p.a, &mut left), (other, &mut right)] {
        if count_pass(g) {
            let v = g.inputs[0];
            if p.copy {
                g.copied = true
            } else {
                if c.mask & FORWARD == 0 || drop.is_some() {
                    return None;
                }
                // The original input remains live. Removing the group
                // keeps this slot reserved for the whole mutable window.
                let z = t.p.tiers[v];
                if z != g.tier as usize {
                    until = t.live[g.end].1;
                    if idx.prices.available(q.hi, until, z) == 0 {
                        return None;
                    }
                    allow_pricing = false
                }
                pass = Some((g.end, v));
                drop = Some(i);
                continue;
            }
        }
        if number(g) > 8 || g.jobs == 0 && !g.copied && q.delay == 0 {
            return None;
        }
        q.base += base(g);
    }
    q.groups[p.a] = left;
    if remote.is_some() {
        q.groups.push(right)
    } else {
        q.groups[other] = right
    }
    if let Some(i) = drop {
        q.groups.remove(i);
        for v in &mut q.products {
            if v.g > i {
                v.g -= 1
            }
        }
    }
    if q.groups.len() + q.events.len() > M {
        return None;
    }
    q.initial.parts.fill(0);
    let mut start = 0;
    for g in &mut q.groups {
        g.start = start;
        start += number(g);
        if start > P {
            return None;
        }
        g.inputs.sort_by_key(|&u| t.p.tiers[u]);
        for (k, &v) in g.inputs.iter().enumerate() {
            q.initial.parts[g.start + k] = t.p.tiers[v] as u8
        }
    }
    if allow_pricing {
        idx.prices.attach(t, &mut q, c.alternatives)?
    }
    if q.base > q.bill + c.cfg.extra {
        return None;
    }
    let mut rank = c.cfg.seed;
    for v in [q.lo, ends[0], ends[1], p.left as usize, p.copy as usize] {
        rank = (rank ^ v as u64).wrapping_mul(0x9e3779b97f4a7c15);
        rank ^= rank >> 29;
    }
    Some(Candidate {
        local: q,
        pass,
        until,
        remote,
        rank,
        ends,
        left: p.left,
    })
}

fn try_one(
    t: &Trace<'_>,
    v: Candidate,
    c: Options,
    start: usize,
    n: &mut Counts,
) -> Result<Option<Hit>, String> {
    n.solved += 1;
    n.forwarded += usize::from(v.pass.is_some());
    n.remote += usize::from(v.remote.is_some());
    let (a, s) = solve(&v.local, c.cfg)?;
    n.work.add(s);
    let Some(mut a) = a else { return Ok(None) };
    let shift = a.outgoing(t);
    let mut hi = shift
        .iter()
        .map(|u| u.3)
        .max()
        .unwrap_or(v.until)
        .max(v.until);
    if let Some((e, u)) = v.pass {
        a.forward(e, u)
    }
    let mut edits = vec![];
    if let Some(u) = v.remote {
        let at = t.reads[u][0];
        let temp = t.live.len() + u;
        a.remap(u, temp)?;
        edits.push(Patch::substitute(t.p, at, u, temp));
        hi = hi.max(at + 1);
    }
    n.hits[usize::from(v.remote.is_some())] += 1;
    let lo = a.lo;
    let gain = a.gain;
    let details = json!({"window":[lo,a.hi],"start":start,"ends":v.ends,"left":v.left,"forward":v.pass,"remote":v.remote,"until":hi,"outgoing":shift,"gain":gain,"limited":s.limited});
    edits.insert(0, a);
    Ok(Some(Hit {
        lo,
        hi,
        gain,
        rank: v.rank,
        details,
        edits,
    }))
}

pub fn search_one(
    t: &Trace<'_>,
    idx: &Index,
    start: usize,
    c: Options,
    n: &mut Counts,
) -> Result<Option<Hit>, String> {
    let Some(f) = t.extract_with(start, start.saturating_add(c.width), c.cfg.mode) else {
        return Ok(None);
    };
    n.windows += 1;
    let mut choices = vec![];
    for (a, g) in f.groups.iter().enumerate() {
        let label = t.tags[g.end] >> 16;
        let mut branches = vec![];
        if c.mask & INSIDE != 0 {
            for (i, r) in f.groups.iter().enumerate().skip(a + 1) {
                if t.tags[r.end] >> 16 == label {
                    branches.push(Branch::Local(i))
                }
            }
        }
        if c.mask & ACROSS != 0 {
            for &u in &idx.sums[label as usize] {
                if u >= f.lo + N {
                    break;
                }
                let at = t.reads[u][0];
                if at >= f.hi && (c.gap..=c.far).contains(&(at - f.hi)) {
                    branches.push(Branch::Remote(u))
                }
            }
        }
        for b in branches {
            let mut p = Plan {
                a,
                b,
                left: 0,
                copy: false,
            };
            let r = p.other(t, &f);
            if g.jobs | r.jobs == 0 {
                continue;
            }
            let count = number(g) + number(&r);
            for left in 1..bits(count) {
                let size = left.count_ones() as usize;
                if size > 8 || count - size > 8 {
                    continue;
                }
                p.left = left;
                for copy in 0..=usize::from(c.mask & COPY != 0 && (size == 1 || count - size == 1))
                {
                    p.copy = copy == 1;
                    n.proposed += 1;
                    if let Some(v) = build(t, idx, &f, p, c) {
                        choices.push(v)
                    }
                }
            }
        }
    }
    n.feasible += choices.len();
    choices.sort_unstable_by_key(|v| (v.local.base, v.rank));
    let mut best: Option<Hit> = None;
    for v in choices.into_iter().take(c.cap) {
        let mut settings = c;
        if let Some(old) = best.as_ref() {
            settings.cfg.extra = -old.gain - 1
        }
        if let Some(h) = try_one(t, v, settings, start, n)? {
            best = Some(h)
        }
    }
    Ok(best)
}

pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    starts: &[usize],
    jobs: usize,
) -> Result<(Vec<Hit>, Counts), String> {
    let idx = Index::new(t);
    let run = |offset: usize| -> Result<_, String> {
        let mut n = Counts::default();
        let mut hits = vec![];
        for &a in starts.iter().skip(offset).step_by(jobs.max(1)) {
            if let Some(h) = search_one(t, &idx, a, c, &mut n)? {
                hits.push(h)
            }
        }
        Ok((hits, n))
    };
    if jobs <= 1 {
        return run(0);
    }
    let mut hits = vec![];
    let mut n = Counts::default();
    std::thread::scope(|s| {
        let workers = (0..jobs)
            .map(|k| s.spawn(move || run(k)))
            .collect::<Vec<_>>();
        for entry in workers {
            let (own, x) = entry.join().unwrap()?;
            hits.extend(own);
            n.work.add(x.work);
            n.windows += x.windows;
            n.proposed += x.proposed;
            n.feasible += x.feasible;
            n.solved += x.solved;
            n.forwarded += x.forwarded;
            n.remote += x.remote;
            for k in 0..2 {
                n.hits[k] += x.hits[k]
            }
        }
        Ok::<_, String>(())
    })?;
    hits.sort_by_key(|h| (h.lo, h.hi, h.rank));
    Ok((hits, n))
}
