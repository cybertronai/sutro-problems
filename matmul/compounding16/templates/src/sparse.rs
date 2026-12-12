//! Select and replan complete reductions over larger temporal gaps.
//! Reschedule a selected set of reductions against all other instructions
//! in a wider interval. The fixed subsequence supplies a time-dependent
//! capacity profile. Ordered product neighbors can be far apart in it.
mod arches;
mod assemble;
mod balance;
mod calendar;
mod chains;
pub mod cycles;
mod extract;
pub mod gates;
mod grid;
mod impact;
pub mod inner;
pub mod mix;
mod pending;
pub mod profile;
pub mod replay;
mod routes;
pub mod slab;
mod solve;
mod spill;
pub mod switches;
mod targets;
#[cfg(test)]
mod tests;
pub mod walk;
use crate::carrier::{Cache, Policy};
use crate::sweep::{Args, Rng};
use crate::trace::Trace;
use crate::{Slots, K, N};
use calendar::{Calendar, Times};
use serde_json::{json, Value};
use std::rc::Rc;
use sutro16::{Code, Program};

const JOBS: usize = 16;
const PORTS: usize = 2 * JOBS;
const PARTS: usize = 3 * JOBS;
const NONE: usize = usize::MAX;
type Mask = u16;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Key {
    todo: Mask,
    credits: u8,
    pending: u64,
    raw: [u8; PORTS],
    parts: [u8; PARTS],
}
impl Default for Key {
    fn default() -> Self {
        Self {
            todo: 0,
            credits: 0,
            pending: 0,
            raw: [0; PORTS],
            parts: [0; PARTS],
        }
    }
}
#[derive(Clone, Debug)]
struct Selection {
    start: usize,
    stop: usize,
    labels: Vec<usize>,
}
struct Index {
    aliases: Vec<Vec<usize>>,
    reads: Vec<Vec<usize>>,
    // The rank at operation i is the number of earlier multiplies.
    rank: Vec<usize>,
}
impl Index {
    fn new(t: &Trace<'_>) -> Self {
        let p = t.p;
        let mut aliases = vec![vec![]; N];
        for (v, &tag) in t.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[(tag & 511) as usize].push(v)
            }
        }
        let mut reads = vec![vec![]; p.tiers.len()];
        let mut rank = vec![0];
        let mut count = 0;
        for (i, op) in p.ops.iter().enumerate() {
            reads[op.a].push(i);
            if op.code != Code::Copy {
                reads[op.b].push(i)
            }
            count += usize::from(op.code == Code::Mul);
            rank.push(count);
        }
        Self {
            reads,
            rank,
            aliases,
        }
    }
}
struct Task {
    op: usize,
    g: usize,
    prior: Mask,
    leads: Mask,
    requires: Mask,
    copy_tier: u8,
    x: usize,
    y: usize,
    available: Times,
    guide: i32,
}
struct Group {
    end: usize,
    finish: Times,
    z: u8,
    from: Vec<usize>,
    mask: Mask,
    start: usize,
    len: usize,
    guide: i32,
}
impl Group {
    fn count(&self, k: &Key) -> usize {
        k.parts[self.start..self.start + self.len]
            .iter()
            .take_while(|&&v| v > 0)
            .count()
    }
    fn put(&self, k: &mut Key, n: usize, z: u8) {
        debug_assert!(n < self.len);
        let s = &mut k.parts[self.start..=self.start + n];
        let i = s[..n].partition_point(|&v| v <= z);
        s.copy_within(i..n, i + 1);
        s[i] = z;
    }
}
struct Input {
    origin: usize,
    exits: Vec<usize>,
    mask: Mask,
    available: Times,
    policy: Rc<Policy>,
}
struct Window {
    lo: usize,
    hi: usize,
    fixed: Vec<usize>,
    grid: grid::Grid,
    tasks: Vec<Task>,
    raw: Vec<Input>,
    groups: Vec<Group>,
    initial: Key,
    used: Slots,
    calendar: Calendar,
    future: Vec<(usize, Times)>,
    count: usize,
    old_relays: usize,
    profile: profile::Profile,
    paid: i32,
    lower: i32,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub radius: usize,
    pub active: usize,
    pub edge: usize,
    pub min_tier: usize,
    pub gap: usize,
    pub kind: String,
    pub detach: usize,
    pub symbol: usize,
    pub depth: usize,
    pub exclude: (usize, usize),
    pub shuffle: bool,
    pub guide: i32,
    pub time: i32,
    pub pairs: usize,
    pub span: usize,
    pub lock: bool,
    pub manual: Vec<usize>,
    pub carry: Option<(usize, usize)>,
    pub first: bool,
    pub profile: profile::Params,
    pub slab: slab::Params,
    pub mobile: usize,
    pub mobile_kind: usize,
    pub defer: usize,
    pub late: usize,
    pub freeze: usize,
    pub bridges: usize,
    pub crossing: usize,
    pub switches: switches::Params,
    pub inner: inner::Params,
    pub pool: switches::pool::Options,
    pub relays: usize,
    pub internal: bool,
    pub exact_relays: bool,
    pub wide: bool,
    pub parks: usize,
    pub park_mode: usize,
    pub hold: bool,
    pub debt: usize,
    pub gates: gates::Params,
    pub chains: cycles::Params,
    pub focus: Vec<usize>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            radius: 6,
            active: 7,
            edge: 16,
            min_tier: 3,
            gap: 36,
            kind: "all".into(),
            detach: 1,
            symbol: N,
            depth: 1,
            exclude: (1280, 1440),
            shuffle: false,
            guide: 90,
            time: 15,
            pairs: 0,
            span: 0,
            lock: false,
            manual: vec![],
            carry: None,
            first: false,
            profile: profile::Params::default(),
            slab: slab::Params::default(),
            mobile: 0,
            mobile_kind: 7,
            defer: 0,
            late: 0,
            freeze: 0,
            bridges: 0,
            crossing: 2,
            switches: switches::Params::default(),
            inner: inner::Params::default(),
            pool: switches::pool::Options::default(),
            relays: 0,
            internal: false,
            exact_relays: false,
            wide: false,
            parks: 0,
            park_mode: 3,
            hold: false,
            debt: 0,
            gates: gates::Params::default(),
            chains: cycles::Params::default(),
            focus: vec![],
        }
    }
}
pub struct ResultSet {
    pub q: Program,
    pub data: Value,
    pub details: Value,
    pub changed: bool,
}
fn weighted_targets(tr: &Trace<'_>, ix: &Index, args: &Args, c: &Options) -> Vec<targets::Target> {
    let mut a = args.clone();
    a.count = usize::MAX;
    let mut targets = targets::Target::all(tr, ix, &a, c);
    let mut prefix = vec![0];
    for &w in &c.focus {
        prefix.push(prefix.last().unwrap() + w)
    }
    targets.sort_by_cached_key(|t| {
        let first = t.first.saturating_sub(c.radius);
        let last = (t.last + c.radius).min(4096);
        std::cmp::Reverse((prefix[last] - prefix[first]) * 32 / (last - first).max(1))
    });
    targets.truncate(args.count);
    targets
}
pub fn search(p: &Program, args: &Args, c: &Options) -> Result<ResultSet, String> {
    if c.carry.is_some() && c.manual.is_empty() && c.kind != "k-packet"
        || c.slab.min == 0
        || c.slab.min > c.slab.max
        || c.slab.max > 8
        || c.slab.axis > 3
        || c.slab.stage > 7
        || c.slab.edge > 7
        || !(0..=5000).contains(&c.slab.weight)
        || !c.pool.valid()
        || c.relays > 8
        || c.bridges > 2048
        || c.crossing > 2
        || c.freeze > 100
        || c.defer > JOBS
        || c.late > 2
        || c.mobile > JOBS
        || c.mobile_kind > 7
        || c.profile.swap > 2
        || c.profile.step >= K
        || c.profile.mask >= 32
        || c.profile.manual.len() > 2
        || c.profile.manual.len() == 2 && c.profile.manual[0].1 == c.profile.manual[1].1
        || c.detach > 8
        || c.symbol > N
        || c.min_tier >= K
        || !(1..=JOBS).contains(&c.active)
        || c.radius > 64
        || c.gap > 128
        || !c.gates.valid()
        || !c.chains.valid()
        || c.debt > 2
        || c.depth > 16
        || c.parks > JOBS
        || c.park_mode > 7
        || ![
            "all",
            "mm",
            "mc",
            "cm",
            "edge",
            "inner",
            "copy",
            "cc",
            "release",
            "slab",
            "absolute",
            "switch",
            "sum",
            "chain",
            "gate",
            "arch",
            "inner-pair",
            "k-bound",
            "k-cell",
            "k-packet",
            "k-cross",
            "spill",
            "coupled",
            "balance",
        ]
        .contains(&c.kind.as_str())
    {
        return Err("invalid sparse options".into());
    }
    let tr = Trace::staged(p)?;
    let ix = Index::new(&tr);
    if c.kind == "chain" {
        return chains::search(&tr, &ix, args, c);
    }
    if matches!(c.kind.as_str(), "k-cell" | "k-packet" | "k-cross") {
        return inner::frontier::cell::search(&tr, &ix, args, c);
    }
    if c.kind == "k-bound" {
        return inner::frontier::search(&tr, &ix, args, c);
    }
    if c.kind == "inner-pair" {
        return inner::search(&tr, &ix, args, c);
    }
    if c.kind == "switch" {
        return switches::search(&tr, &ix, args, c);
    }
    let mut family = balance::Family::default();
    let mut gates = gates::Pool::default();
    let list = if c.kind == "gate" {
        gates.targets(&tr, &ix, args, c)
    } else if c.kind == "balance" {
        family.all(&tr, &ix, args, c)
    } else if c.manual.is_empty() {
        if c.focus.is_empty() {
            targets::Target::all(&tr, &ix, args, c)
        } else {
            weighted_targets(&tr, &ix, args, c)
        }
    } else {
        let f = &c.manual;
        if f.len() < 3 || f[0] >= f[1] || f[1] > 4096 || f[2..].iter().any(|&v| v > 255) {
            return Err("select --region start,stop,output,...".into());
        }
        vec![targets::Target {
            v: 0,
            first: f[0],
            last: f[1],
            kind: "manual",
            near: 0,
            benefit: 0,
            labels: f[2..].to_vec(),
            pattern: slab::Pattern::default(),
            gate: None,
            anchor: None,
        }]
    };
    let mut cache = Cache::default();
    let mut worker = solve::Engine::default();
    let mut proposals = vec![];
    let mut valid = 0;
    let mut attempted = 0;
    let mut feasible = 0;
    let mut offered_profiles = 0;
    let mut profile_gains = 0;
    let mut aliases = [0usize; 3];
    let mut router = crate::outside::Router::new(args.reroute, true);
    let mut routed = 0;
    let mut pool = switches::pool::Pool::new(&tr, &c.pool);
    let mut windows = 0;
    let mut strict = 0;
    let mut jobs = 0;
    let mut seen = std::collections::BTreeSet::new();
    'outer: for target in &list {
        let mut r = Rng(args.cfg.seed ^ ((target.first as u64 + 1) * 13703941));
        for attempt in 0..args.tries {
            let s = if c.manual.is_empty() {
                let Some(s) = target.choose(&tr, attempt, c, &mut r) else {
                    continue;
                };
                s
            } else {
                Selection {
                    start: target.first,
                    stop: target.last,
                    labels: target.labels.clone(),
                }
            };
            let seed = if c.manual.is_empty() {
                r.next()
            } else {
                args.cfg.seed.wrapping_add(attempt as u64)
            };
            let mode = if c.detach == 8 {
                1 + ((seed >> 35) % 7) as usize
            } else {
                c.detach
            };
            let focus = if c.symbol < N {
                c.symbol
            } else if c.manual.is_empty() {
                tr.tags[target.v] as usize & 511
            } else {
                N
            };
            if !seen.insert((
                mode,
                focus,
                s.start,
                s.stop,
                s.labels.clone(),
                target.anchor,
                target.gate,
                if args.cfg.jitter != 0
                    || c.freeze > 0
                    || c.mobile > 0
                    || c.profile.count > 0
                    || c.profile.aliases > 0
                {
                    seed
                } else {
                    0
                },
            )) {
                continue;
            }
            windows += 1;
            let detach = extract::Detach {
                mode,
                wide: c.wide,
                parks: c.parks,
                park_mode: c.park_mode,
                hold: c.hold,
                focus,
                seed,
                mobile: c.mobile,
                defer: c.defer,
                late: c.late,
                freeze: c.freeze,
                kind: c.mobile_kind,
            };
            if target.gate.is_some() && !c.gates.plain {
                attempted += 1
            }
            let Some(base) = Window::take(
                &tr,
                &ix,
                &s,
                &mut cache,
                detach,
                gates.profile(target.gate, c.gates.plain),
            ) else {
                continue;
            };
            valid += 1;
            jobs += base.tasks.len();
            let cfg = solve::Config {
                cfg: crate::solve::Settings { seed, ..args.cfg },
                guide: c.guide,
                time: c.time,
                pairs: c.pairs,
                span: c.span,
                lock: c.lock,
                donor: c.slab.weight,
                internal: c.internal,
                credits: 0,
            };
            let mut variants = base.variants(&tr, &c.profile, seed)?;
            let rx = base.rebind(&tr, &ix, &c.profile, seed);
            aliases[0] += rx.len();
            variants.extend(rx);
            let rx = base.routes(&tr, c, seed, &mut router);
            routed += rx.len();
            variants.extend(rx);
            variants.extend(pool.variants(&base, &tr, c, seed, target.anchor));
            if target.gate.is_some() {
                variants.clear()
            }
            let baseline = !c.profile.only && c.profile.manual.is_empty();
            for mut w in
                baseline
                    .then_some(base)
                    .into_iter()
                    .chain(variants.into_iter().filter_map(|profile| {
                        attempted += 1;
                        Window::take(&tr, &ix, &s, &mut cache, detach, profile)
                    }))
            {
                if let Some((gap, owner)) = c.carry {
                    if !w.pin(&tr, gap, owner) {
                        continue;
                    }
                }
                if c.slab.weight != 0 {
                    target.pattern.bind(&mut w, &tr)
                }
                let alias = usize::from(!w.profile.aliases.is_empty());
                aliases[1] += alias;
                let modified = usize::from(!w.profile.moves.is_empty()) + alias;
                feasible += modified;
                let first = if c.exact_relays { c.relays } else { 0 };
                let last = if c.exact_relays {
                    c.relays
                } else {
                    w.old_relays.max(c.relays)
                };
                for n in first..=last {
                    let Some(plan) = worker.solve(
                        &w,
                        solve::Config {
                            credits: n as u8,
                            ..cfg
                        },
                    ) else {
                        continue;
                    };
                    offered_profiles += modified;
                    aliases[2] += alias;
                    let mut edit = w.build(&tr, &s, &plan)?;
                    if edit.gain > 0 {
                        profile_gains += modified;
                        strict += 1
                    }
                    let weight = 3 * modified
                        + n * 3
                        + plan.inversions
                        + edit.details["shifts"].as_u64().unwrap() as usize;
                    edit.details["target"] = json!({"first":target.first,"stop":target.last,"kind":target.kind,
            "distance":target.near,"source":target.v,"prior":target.benefit,"anchor":target.anchor,"gap":target.gate,"attempt":attempt,"seed":seed,"detach":mode,"symbol":focus});
                    if !target.pattern.order.is_empty() {
                        let donor = &target.pattern;
                        let (common, before) = donor.distance(&tr, w.tasks.iter().map(|j| j.op));
                        let (_, after) = donor.distance(
                            &tr,
                            edit.details["order"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|x| x.as_u64().unwrap() as usize),
                        );
                        if c.slab.weight > 0 && plan.discord != after {
                            return Err("template order mismatch".into());
                        }
                        edit.details["donor"] = json!({"at":donor.from,"order":donor.order,"old":donor.old,"template":donor.template,"discord":after,"previous":before,"matched":common})
                    }
                    proposals.push((edit, weight));
                    if c.first && plan.gain > 0 {
                        break 'outer;
                    }
                }
            }
        }
    }
    let offered = proposals.len();
    let trial = if c.debt > 0 && strict == 0 {
        let mut r = Rng(args.cfg.seed ^ 0xda85f753b2b48a13);
        proposals
            .iter()
            .enumerate()
            .filter(|(_, (e, _))| e.gain < 0 && e.gain >= -(c.debt as i32))
            .max_by_key(|(_, (e, w))| (e.gain, w.min(&28) + r.draw(25)))
            .map(|(i, _)| i)
    } else {
        None
    };
    let edits = if let Some(i) = trial {
        vec![proposals.swap_remove(i).0]
    } else {
        crate::sweep::select(proposals)
    };
    let q = if edits.is_empty() {
        p.clone()
    } else {
        crate::emit::apply(p, &edits)?
    };
    let mut data = json!({"gates":gates.data(&tr,&ix,c),"pool":pool.data(),"router":router.data(),"routed":routed,"aliases":aliases,"profiles":{"tried":attempted,"feasible":feasible,"offers":offered_profiles,"gains":profile_gains},"sites":list.len(),"windows":windows,"eligible":valid,"jobs":jobs,
        "offers":offered,"accepted":edits.len(),"strict":strict,"search":worker.stats.json()});
    if c.kind == "balance" {
        data["balance"] = family.data()
    }
    let changed = !edits.is_empty();
    let details = Value::Array(edits.into_iter().map(|e| e.details).collect());
    Ok(ResultSet {
        q,
        data,
        details,
        changed,
    })
}
