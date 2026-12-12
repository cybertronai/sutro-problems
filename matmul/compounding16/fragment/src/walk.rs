//! Compound several neutral changes before testing another local solve.
//! The follow-up chooses starts by the exact read budget attributable to
//! each product. A changed order or capacity can open a different solution
//! even when the previous optimal local bill is unchanged.
mod allocate;
mod audit;
mod chain;
mod exchange;
mod margin;
mod outgoing;
mod partition;
mod routes;
pub mod study;
pub use chain::{CHAIN, TRIM};
mod regions;
use crate::{apply, pair, ring, seam, solve, transfer, Config, Patch, Trace, N};
pub use regions::{band, sample};
pub(crate) use regions::{enabled, interval};
/// Add a neutral two-region mutation to the walk mask.
pub const FROZEN: usize = 64;
/// Sample separated arms for two thirds of focused follow-ups.
pub const MIXED_GAPS: usize = 128;
/// Use separated arms on every focused follow-up.
pub const ONLY_GAPS: usize = 256;
/// Search exterior assignments in the mutation walk.
pub const PORTS: usize = 512;
/// Target cheaper storage becoming available after an arithmetic write.
pub const RELEASE: usize = 1024;
/// Reassign outgoing arithmetic tiers in the focused follow-up beam.
pub const PRICE_PORTS: usize = 2048;
/// Include distant storage tiers when drawing neutral circulation pairs.
pub const WIDE_FLOW: usize = 4096;
/// After each mutation, settle every adjacent or nearby tier pair.
pub const SETTLE: usize = 8192;
/// Also reprice matrix operands and partials already live at entry.
pub const BOTH_SIDES: usize = 16384;
/// Sample altered exterior tier assignments as a mutation.
pub const ROUTES: usize = 32768;
/// Evaluate the same class of assignments during focused follow-ups.
pub const ROUTE_PROBES: usize = 65536;
/// Retier a profitable cycle, repairing one or two separated deficits.
pub const UNLOCK: usize = 131072;
/// Settle adjacent price tiers again after carrying over neutral edits.
pub const FINAL_FLOW: usize = 262144;
/// Move arithmetic groups or selected terms in opposite directions.
pub const EXCHANGE: usize = 524288;
/// Probe with simultaneous moves across two product windows.
pub const EXCHANGE_PROBES: usize = 1048576;
/// Redistribute products and incoming partial sums of one output.
pub const PARTITION: usize = 2097152;
/// Probe alternative partitions during focused follow-ups.
pub const PARTITION_PROBES: usize = 4194304;
/// Move an overdraw to a third tier and repair the affected windows.
pub const DISPLACE: usize = 8388608;
/// Reroute raw reads and repair the resulting excess capacity.
pub const REROUTE: usize = 16777216;
/// Coordinate swaps between two lines by their product-incidence parity.
pub const PARITY: usize = 33554432;
/// Include individual live branches in a parity mutation.
pub const BRANCHED: usize = 67108864;
/// Solve pairs globally for maximum reassignment at minimum read cost.
pub const REASSIGN: usize = 134217728;
/// Give the pair solver signed occupancy and partial-sum preferences.
pub const VACANCIES: usize = 268435456;
/// Probe several line pairs for a strict saving before a neutral draw.
pub const HUNT: usize = 536870912;
/// Lift a sample of binary dependencies to three-line permutations.
pub const ROTATE_LINES: usize = 1073741824;
/// Link two partials per affected line in a parity mutation.
pub const FORESTS: usize = 2147483648;
/// Reprice persistent operands during routes mutations or probes.
pub const CARRIERS: usize = 4294967296;
/// Match selected non-suffix raw read sets in parity mutations.
pub const PICKS: usize = 8589934592;
/// Pay a local increase with a compulsory partially overlapping solve.
pub const SADDLE: usize = 17179869184;
/// Draw adjacent provisional increases and try a common repayment.
pub const TWINS: usize = 34359738368;
/// Test short two-cycle transitions across three tiers just before repair.
pub const TRIPLE: usize = 68719476736;
/// Allow temporary local cost increases repaid by global tier changes.
pub const REPRICE: usize = 137438953472;
/// Share one price pass over many repriced schedules and restore losses.
pub const BATCH: usize = 274877906944;
/// Select parity proposals that make two nearby products share a value.
pub const LINKS: usize = 549755813888;
/// Solve projected parity equations to create several such links.
pub const PROJECT: usize = 1099511627776;
/// Reassign same-output arithmetic inputs jointly with tier prices.
pub const DOTS: usize = 2199023255552;
/// Also reassign raw readers and retirements during a paired flow.
pub const ALIASES: usize = 4398046511104;
/// Schedule against marginal cut prices with provisional slot borrowing.
pub const MARGINAL: usize = 8796093022208;
/// Reprice several complete paths in a padded region before picking one.
pub const SHORTLIST: usize = 17592186044416;
/// Assign matching raw read sequences during parity proposals.
pub const STRANDS: usize = 35184372088832;
/// Require a raw mask outside the free suffix span.
pub const UNSEEN: usize = 70368744177664;
/// Test parity paths with a cross-tier retirement exchange.
pub const RETIRE: usize = 140737488355328;
/// Solve finite row and column mask domains by equality propagation.
pub const MATRIX: usize = 281474976710656;
/// Pack focused windows after a parity proposal's capacity repairs.
pub const PACK: usize = 1 << 53;
/// Assign all small-tier lifetimes and overlapping proposals jointly.
pub const FRONTIER: usize = 1 << 54;
/// Generate frontier alternatives on merged tiers as well.
pub const FRONTIER_POOL: usize = 1 << 55;
/// Include flexible users in the schedule selection step itself.
pub const FRONTIER_READS: usize = 1 << 56;
/// Insert transfers at cuts and elide terminal copies during selection.
pub const FRONTIER_RELAY: usize = 1 << 57;
/// Rebuild paired copies including raw forks on the chosen schedule.
pub const FRONTIER_FORK: usize = 1 << 58;
/// Assign schedules and raw forks jointly on compatible windows.
pub const FRONTIER_JOINT: usize = 1 << 59;
/// Bound the adjacent marginal price differences by the tier gap.
pub const SMOOTH: usize = 1 << 60;
/// Test several initial height ramps, using SMOOTH_MIN alone is enough.
pub const SMOOTH_MIN: usize = 1 << 61;
/// Minimize total variation by circulation on a bounded complementary dual.
pub const CIRCULATION: usize = 1 << 62;
const INPUT_SHIFT: usize = 49;
const INPUTS: usize = 15 << INPUT_SHIFT;
/// Encode up to 15 assignments of products across equivalent live inputs.
pub fn alias_slots(limit: usize) -> usize {
    limit.min(15) << INPUT_SHIFT
}
fn slots(c: Options) -> usize {
    (c.mask & INPUTS) >> INPUT_SHIFT
}
use serde_json::{json, Value};
use sutro16::{
    attribution::{analyze, Attribution, UNIT},
    Code, Program,
};

#[derive(Clone, Copy)]
pub struct Options {
    pub steps: usize,
    pub targets: usize,
    pub focus: usize,
    pub mask: usize,
    pub cfg: Config,
    pub late: bool,
    pub forks: bool,
    pub delay: u8,
    pub through: bool,
    pub width: usize,
    pub polish: usize,
    pub rotate: usize,
    pub flow: usize,
    pub audit: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            steps: 1,
            targets: 92,
            focus: 7,
            mask: 15,
            cfg: Config {
                width: 256,
                span: 6,
                pressure: 30,
                ..Config::default()
            },
            late: false,
            forks: false,
            delay: 0,
            through: false,
            width: 6,
            polish: 0,
            rotate: 60,
            flow: 0,
            audit: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Draw(u64);
pub(crate) fn pack_repair(hits: Vec<Patch>, seed: u64) -> Vec<Patch> {
    chain::select(hits, false, &mut Draw(seed))
}
impl Draw {
    fn number(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let y = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (y ^ (y >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) as usize) % n
    }
    fn choose<T: Copy>(&mut self, list: &[T]) -> T {
        list[self.number(list.len())]
    }
}

fn separated(
    t: &Trace<'_>,
    at: usize,
    count: usize,
    cfg: Config,
    r: &mut Draw,
) -> Option<crate::Fragment> {
    let width = count.clamp(4, 32);
    let left = 2 + r.number(width - 3);
    let gap = r.choose(&[1, 2, 2, 3, 3, 4, 4, 5, 6, 6, 7, 8, 10, 12, 16, 20, 24, 32]);
    let boundary = r.choose(&[0, 1, 2, 3, 3, 3, 5, 10, 12]);
    t.disjoint(at, left, gap, width - left, boundary, cfg.mode)
}

fn setup(c: Options, r: &mut Draw) -> (usize, usize, Config) {
    let w = c.width.saturating_sub(r.number(3)).max(3);
    let offset = r.number(w);
    let cfg = Config {
        seed: r.0,
        width: c.cfg.width,
        extra: 0,
        jitter: r.choose(&[19, 80, 170, 280]),
        pressure: r.choose(&[20, 55, 90]),
        mode: r.number(2)
            | (c.cfg.mode
                & (crate::reserve::MODES
                    | crate::VARIED
                    | crate::timing::MODES
                    | transfer::ALL
                    | regions::MODES
                    | crate::disjoint::MODES)),
        ..c.cfg
    };
    (w, offset, cfg)
}

fn perturb(
    t: &Trace<'_>,
    c: Options,
    r: &mut Draw,
    kind: usize,
    direct: &mut Vec<(Value, Program)>,
) -> Result<Option<Program>, String> {
    let (w, offset, cfg) = setup(c, r);
    match kind {
        0 => {
            let low = r.choose(&[1, 2, 2, 3, 3, 4, 5, 6]);
            let opts = ring::Options {
                low,
                high: low + 1,
                slack: 3,
                feasible: 1,
                retries: 4,
                through: c.through,
                rotate: c.rotate,
                flow: 0,
                polish: 0,
                cfg,
            };
            let layout = ring::Layout::new(t, w, offset);
            Ok(ring::search(t, &layout, opts)?.0.map(|x| x.0))
        }
        1 => {
            let mask = r.choose(&[28, 63, 127, 284, 796, 799]);
            let opts = seam::Options {
                width: w,
                offset,
                mask,
                cap: r.choose(&[3, 4]),
                max_gap: 2,
                states: r.choose(&[7, 12, 16]),
                slack: 3,
                ties: true,
                cfg,
            };
            Ok(seam::measure(t, opts, Some(direct))?.0.map(|x| x.0))
        }
        2 => {
            let transport = c.mask & 32 != 0;
            let mask = if transport {
                48
            } else {
                r.choose(&[15, 48, 63])
            };
            let opts = pair::Options {
                width: w,
                right: w,
                mask,
                cap: 7,
                steps: if transport { 3 } else { 2 },
                gap: 1,
                ..pair::Options::default()
            };
            let mut counts = pair::Counts::default();
            let mut hits = vec![];
            let count: usize = if transport { 288 } else { 96 };
            for _ in 0..count.div_ceil(regions::divisor(cfg)) {
                let i = regions::draw(cfg, r, t.mul.len() - w);
                let choices = pair::search_one(t, i, opts, cfg, &mut counts)?;
                if choices.is_empty() {
                    continue;
                }
                let choice = choices
                    .into_iter()
                    .max_by_key(|x| (x.gain(), r.number(65536)))
                    .unwrap();
                if hits
                    .iter()
                    .all(|v: &pair::Win| v.l.lo >= choice.r.hi || v.r.hi <= choice.l.lo)
                {
                    hits.push(choice)
                }
            }
            if hits.is_empty() {
                return Ok(None);
            }
            // Record the positive edit in isolation. Keep all other
            // neutral edits out of this comparison and reuse the exact
            // same cuts for the two fixed-boundary controls.
            for hit in hits.iter().filter(|h| h.gain() > 0) {
                direct.push(crate::isolate::check(
                    t,
                    vec![&hit.l, &hit.r],
                    cfg,
                    w,
                    mask,
                    hit.details.clone(),
                )?);
            }
            apply(t.p, hits.iter().flat_map(|x| [&x.l, &x.r]).collect()).map(Some)
        }
        4 => {
            let stride = r.choose(&[2, 3, 5, 6, 8]);
            let opts = transfer::Options {
                width: w,
                gap: r.choose(&[0, 1, 3, 6]),
                alternatives: r.choose(&[1, 2, 3]),
                cfg,
                ..Default::default()
            };
            let (lo, hi) = regions::interval(cfg).unwrap_or((0, t.mul.len()));
            let stride = if hi - lo < 512 { 1 } else { stride };
            let starts = (lo + r.number(stride)..=(t.mul.len() - w).min(hi - 1))
                .step_by(stride)
                .collect::<Vec<_>>();
            let (hits, _) = transfer::sweep(t, opts, &starts, 1)?;
            for h in hits.iter().filter(|h| h.gain > 0) {
                direct.push(h.isolate(t, cfg)?);
            }
            Ok(transfer::pack(t.p, hits)?.map(|x| x.0))
        }
        6 | 7 => outgoing::perturb(t, c, cfg, w, r, kind, direct),
        8 => routes::perturb(t, c, cfg, w, r, direct),
        9 => routes::unlock(t, c, cfg, w, r, direct),
        10 => exchange::perturb(t, c, cfg, w, r, direct),
        11 => partition::perturb(t, cfg, w, r, direct),
        12 => routes::displace(t, c, cfg, w, r, direct),
        13 => routes::reroute(t, c, cfg, w, r, direct),
        14 => routes::parity(t, c, cfg, w, r, direct),
        15 => {
            let mut opt = crate::saddle::Options {
                width: w.clamp(3, 8),
                right: r.choose(&[5, 6, 6, 7, 8, 9]),
                gap: r.choose(&[3, 5, 7, 10]),
                steps: r.choose(&[2, 3, 4, 6]),
                debt: r.choose(&[1, 1, 1, 1, 2]),
                cfg,
            };
            let count = 20 + 140 / regions::divisor(cfg);
            let mut mask = 0;
            let starts = if c.mask & TWINS != 0 {
                opt.gap = r.choose(&[0, 0, 1, 1, 2, 3]);
                opt.right = (2 + opt.gap + r.number(2 * opt.width - 3)).min(11);
                mask = r.choose(&[2, 2, 3, 3, 3]);
                (0..count / 2)
                    .flat_map(|_| {
                        let a = regions::draw(cfg, r, t.mul.len() - 2 * opt.width - opt.gap);
                        [a, a + opt.width + opt.gap]
                    })
                    .collect::<Vec<_>>()
            } else {
                (0..count)
                    .map(|_| regions::draw(cfg, r, t.mul.len() - opt.width))
                    .collect::<Vec<_>>()
            };
            let Some(h) = crate::saddle::pack(t, opt, &starts, mask)?.0 else {
                return Ok(None);
            };
            direct.extend(h.isolated);
            Ok(Some(h.program))
        }
        16 => {
            use crate::{saddle::reprice, triple};
            let width = w.clamp(3, 10);
            let batch = c.mask & BATCH != 0;
            let count = if batch {
                65 + 330 / regions::divisor(cfg)
            } else {
                5
            };
            let picks = (0..count)
                .map(|_| regions::draw(cfg, r, t.mul.len() - width))
                .collect::<Vec<_>>();
            let groups = if c.mask & TRIPLE != 0 {
                let a = 1 + r.number(8);
                triple::triples(a, a + 3, 2, 7)
            } else {
                vec![]
            };
            let settings = reprice::Options {
                width,
                debt: r.choose(&[1, 1, 1, 2]),
                distance: r.choose(&[1, 1, 2, 2, 3]),
                groups: &groups,
                triple: triple::Options {
                    seed: cfg.seed,
                    budget: 64,
                    cap: 80,
                    slack: 0,
                },
                cfg,
                first: true,
            };
            let trial = if batch {
                reprice::batch(t, settings, &picks, r.choose(&[0, 0, 1, 2, 4]))?
            } else {
                reprice::sweep(t, settings, &picks)?
            };
            let Some(h) = trial.0 else {
                return Ok(None);
            };
            direct.extend(h.isolated);
            Ok(Some(h.program))
        }
        17 => {
            let batch = margin::Batch::draw(t, c, cfg, w, r)?;
            let Some(h) = batch.run(t)?.0 else {
                return Ok(None);
            };
            direct.extend(h.isolated);
            Ok(Some(h.program))
        }
        18 => {
            let Some(h) = margin::frontier(t, c, cfg, w, r)? else {
                return Ok(None);
            };
            if h.program.score() < t.p.score() {
                let info = json!({"edit":h.details,"before":sutro16::sha256(&t.p.emit()?),
                    "isolated":sutro16::sha256(&h.program.emit()?),"score":h.program.score(),
                    "mask":FRONTIER,"width":w,"seed":cfg.seed,"jitter":cfg.jitter,
                    "mode":cfg.mode,"pressure":cfg.pressure});
                direct.push((info, h.program.clone()));
            }
            Ok(Some(h.program))
        }
        5 => {
            let mut edits = vec![];
            let mut gaps = std::collections::BTreeMap::new();
            let attempts = 200 + 500 / regions::divisor(cfg);
            for _ in 0..attempts {
                let at = regions::draw(cfg, r, t.mul.len() - w);
                let width = (w + r.number(4)).clamp(5, 12);
                let Some(f) = separated(t, at, width, cfg, r) else {
                    continue;
                };
                let Some((b, c)) = f.fixed_region() else {
                    continue;
                };
                if let Some(q) = solve(&f, cfg)?.0 {
                    if q.gain > 0 {
                        gaps.insert((q.lo, q.hi, q.order.clone()), (b, c));
                    }
                    edits.push(q);
                }
            }
            let keep = chain::select(edits, c.cfg.mode & TRIM != 0, r);
            if keep.is_empty() {
                return Ok(None);
            }
            for p in keep.iter().filter(|p| p.gain > 0) {
                let (b, c) = gaps[&(p.lo, p.hi, p.order.clone())];
                let d = json!({"frozen":[b,c],"window":[p.lo,p.hi],"order":p.order,"gain":p.gain});
                direct.push(crate::isolate::check(t, vec![p], cfg, w, FROZEN, d)?);
            }
            apply(t.p, keep.iter().collect()).map(Some)
        }
        _ => {
            let mut edits = vec![];
            for _ in 0..190 {
                let a = regions::draw(cfg, r, t.mul.len() - w);
                let Some(f) = t.extract_with(a, a + w, cfg.mode) else {
                    continue;
                };
                if !edits.iter().all(|p: &Patch| p.hi <= f.lo || p.lo >= f.hi) {
                    continue;
                }
                if let Some(q) = solve(&f, cfg)?.0 {
                    edits.push(q)
                }
            }
            if edits.is_empty() {
                return Ok(None);
            }
            apply(t.p, edits.iter().collect()).map(Some)
        }
    }
}

#[derive(Clone)]
struct Plan {
    starts: Vec<usize>,
    width: usize,
    cfg: Config,
}

/// Each arithmetic result is read exactly once. Attribute its charge
/// to the most recently scheduled product in that expression tree.
/// This keeps the total intact while concentrating a delayed addition
/// on the product whose arrival unlocked it.
fn charges(p: &Program, a: &Attribution, focus: usize) -> Vec<i64> {
    let mut latest = vec![0i64; a.ticks.len()];
    if focus & 64 != 0 {
        let mut owner = vec![(0usize, 0usize); p.tiers.len()];
        for (k, &time) in a.ticks.iter().enumerate() {
            owner[time + N - 1] = (time, k);
        }
        for (i, op) in p.ops.iter().enumerate() {
            let v = N + i;
            match op.code {
                Code::Copy if owner[op.a].0 != 0 => owner[v] = owner[op.a],
                Code::Copy => continue,
                Code::Mul => {}
                Code::Add => owner[v] = owner[op.a].max(owner[op.b]),
            }
            latest[owner[v].1] += (p.tiers[v] as i64) * (UNIT as i64);
        }
    }
    a.terms
        .iter()
        .enumerate()
        .map(|(k, x)| {
            if focus & 128 != 0 {
                return x[..2].iter().sum::<u64>() as i64;
            }
            let input = x[..4].iter().sum::<u64>() as i64;
            let arithmetic = if focus & 64 != 0 {
                latest[k]
            } else {
                x[4..].iter().sum::<u64>() as i64
            };
            match focus & 48 {
                16 => input,
                32 => arithmetic,
                _ => input + arithmetic,
            }
        })
        .collect()
}

fn targets(old: &Program, t: &Trace<'_>, c: Options, r: &mut Draw) -> Result<Plan, String> {
    let a = analyze(old)?;
    let b = analyze(t.p)?;
    let old_cost = charges(old, &a, c.focus);
    let new_cost = charges(t.p, &b, c.focus);
    let w = if c.polish == 0 {
        r.choose(&[8, 9, 10, 11, 12])
    } else {
        c.polish
    };
    let mut scores = vec![];
    for (j, m) in t.mul.iter().enumerate() {
        let segment = 3 * j / t.mul.len();
        if c.focus & (1 << segment) == 0
            || regions::interval(c.cfg).is_some_and(|(lo, hi)| j < lo || j >= hi)
        {
            continue;
        }
        let tag = t.tags[m.at + N];
        let k = ((tag >> 16) * 16 + tag.trailing_zeros()) as usize;
        let delta = new_cost[k] - old_cost[k];
        let rise = (delta.max(0) * 100 / UNIT as i64) as usize;
        let changed = delta != 0 || a.terms[k] != b.terms[k] || a.ticks[k] != b.ticks[k];
        if !changed {
            continue;
        }
        let score = (1 + rise) * (1 + r.number(3));
        scores.push((std::cmp::Reverse(score), r.number(1 << 24), j));
    }
    scores.sort_unstable();
    let mut starts = std::collections::BTreeSet::new();
    for pass in 0..2 {
        for &(_, _, j) in &scores {
            if starts.len() >= c.targets {
                break;
            }
            let reach = if c.mask & (MIXED_GAPS | ONLY_GAPS) != 0 {
                w.div_ceil(2)
            } else {
                w
            };
            let start = j.saturating_sub(r.number(reach));
            if c.focus & 256 != 0
                && pass == 0
                && starts
                    .range(start.saturating_sub(w / 3)..=start + w / 3)
                    .next()
                    .is_some()
            {
                continue;
            }
            starts.insert(start);
        }
    }
    let cfg = Config {
        extra: -1,
        pressure: r.choose(&[30, 60, 90, 120]),
        jitter: 19,
        seed: r.0,
        ..c.cfg
    };
    Ok(Plan {
        starts: starts.into_iter().collect(),
        width: w,
        cfg,
    })
}
fn probe(
    t: &Trace<'_>,
    c: Options,
    r: &mut Draw,
    plan: &Plan,
) -> Result<(Vec<Patch>, usize), String> {
    let mut edits = vec![];
    let mut tried = 0;
    let cfg = plan.cfg;
    let w = plan.width;
    let follow = cfg.mode & chain::MODES != 0;
    if c.mask & PARTITION_PROBES != 0
        && (c.mask & (EXCHANGE_PROBES | ROUTE_PROBES | PRICE_PORTS) == 0 || r.number(2) == 0)
    {
        return partition::probe(t, r, plan);
    }
    if c.mask & EXCHANGE_PROBES != 0
        && (c.mask & (ROUTE_PROBES | PRICE_PORTS) == 0 || r.number(2) == 0)
    {
        return exchange::probe(t, c, r, plan);
    }
    if c.mask & ROUTE_PROBES != 0 && (c.mask & PRICE_PORTS == 0 || r.number(2) == 0) {
        return routes::probe(t, c, r, plan);
    }
    if c.mask & PRICE_PORTS != 0 {
        return outgoing::probe(t, c, r, plan);
    }
    for &start in &plan.starts {
        let split = c.mask & ONLY_GAPS != 0 || c.mask & MIXED_GAPS != 0 && r.number(3) != 0;
        let f = if split {
            separated(t, start, w, cfg, r)
        } else {
            t.extract_with(start, start + w, cfg.mode)
        };
        let Some(f) = f else {
            continue;
        };
        if !follow && edits.last().is_some_and(|p: &Patch| p.hi > f.lo) {
            continue;
        }
        tried += 1;
        if c.mask & 16 != 0 && r.number(6 * regions::divisor(cfg)) == 0 {
            let width = c.width.min(7);
            let opts = pair::Options {
                width,
                right: width,
                mask: 63,
                gap: 1,
                cap: 7,
                steps: 2,
                ..pair::Options::default()
            };
            let mut stats = pair::Counts::default();
            let candidates = pair::search_one(t, start, opts, cfg, &mut stats)?;
            if let Some(win) = candidates.into_iter().max_by_key(|x| x.gain()) {
                if follow {
                    return Ok((vec![win.l, win.r], tried));
                }
                edits.extend([win.l, win.r]);
                break;
            }
        }
        let local = if follow {
            Config { extra: 0, ..cfg }
        } else {
            cfg
        };
        if let Some(p) = solve(&f, local)?.0 {
            edits.push(p)
        }
    }
    if follow {
        edits = chain::select(edits, cfg.mode & TRIM != 0, r);
    }
    Ok((edits, tried))
}

fn exchange(next: &mut Program, c: Options, r: &mut Draw) -> Result<usize, String> {
    exchange_profile(next, c, r, false, None)
}
type PriceTrace<'a> = dyn FnMut(usize, usize, &Program) + 'a;
fn exchange_profile(
    next: &mut Program,
    c: Options,
    r: &mut Draw,
    omit_ranked: bool,
    mut witness: Option<&mut PriceTrace<'_>>,
) -> Result<usize, String> {
    // Combine changed local read counts with a fresh allocation of
    // some persistent values, including ones crossing the whole move.
    let mut flips = 0;
    if c.flow > 0 {
        let mut pairs = Vec::new();
        for _ in 0..=r.number(c.flow.min(30)) {
            if c.mask & WIDE_FLOW != 0 {
                let lo = match r.number(6) {
                    0 | 1 => 1 + r.number(5),
                    2 => 5 + r.number(5),
                    3 | 4 => 9 + r.number(7),
                    _ => 16 + r.number(9),
                };
                pairs.push((lo, lo + r.choose(&[1, 1, 1, 2, 2, 3])));
            } else {
                let lo = r.choose(&[1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10]);
                pairs.push((lo, lo + 1 + r.number(2)));
            }
        }
        let stats = sutro16::flow::walk(next, &pairs, 1 + r.number(16), |n| r.number(n))?;
        flips += stats.iter().map(|x| x.2).sum::<usize>();
        if let Some(record) = witness.as_deref_mut() {
            record(0, 0, next)
        }
    }
    if c.mask & (REASSIGN | VACANCIES | DOTS | ALIASES) != 0 {
        if omit_ranked {
            // Consume exactly the same random choices before settling.
            allocate::exchange(&mut next.clone(), c, r, &mut None)?;
        } else {
            flips += allocate::exchange(next, c, r, &mut witness)?;
        }
    }
    if c.mask & SETTLE != 0 {
        let stats = sutro16::flow::improve(next, 1, 31, 1 + r.number(2))?;
        flips += stats.edits.iter().map(|x| x.2).sum::<usize>();
        if let Some(record) = witness.as_deref_mut() {
            record(0, 1, next)
        }
    }
    if c.mask & TRIPLE != 0 {
        // This extra stream leaves all ordinary draws reproducible.
        use crate::triple;
        let mut pick = Draw(r.0 ^ 0x3c79ac492ba7b653);
        let mut groups = vec![];
        for _ in 0..3 {
            let a = match pick.number(5) {
                0 => 1 + pick.number(4),
                1 | 2 => 3 + pick.number(6),
                3 => 8 + pick.number(8),
                _ => 16 + pick.number(7),
            };
            groups.push(pick.choose(&[
                [a, a + 1, a + 2],
                [a, a + 1, a + 2],
                [a + 1, a, a + 2],
                [a, a + 2, a + 1],
            ]))
        }
        let opt = triple::Options {
            seed: pick.0,
            budget: 64,
            cap: 80,
            slack: pick.choose(&[0, 0, 1]),
        };
        if let Some(h) = triple::sweep(&Trace::new(next)?, opt, &groups)?.0 {
            flips += h.details["changes"].as_array().map_or(0, Vec::len);
            *next = h.program;
            if let Some(record) = witness {
                record(0, 2, next)
            }
        }
    }
    Ok(flips)
}

pub fn search(p: &Program, c: Options) -> Result<(Program, Value), String> {
    let (q, report, _) = search_with_isolated(p, c)?;
    Ok((q, report))
}

/// Keep the independently applicable parts of a winning paired or inventory sweep
/// so that the archive checker can price each whole resulting program.
pub fn search_with_isolated(
    p: &Program,
    c: Options,
) -> Result<(Program, Value, Vec<Program>), String> {
    run(p, c, None, None)
}
fn run(
    p: &Program,
    c: Options,
    mut record: Option<&mut study::Record>,
    mut visit: Option<&mut study::Visitor<'_>>,
) -> Result<(Program, Value, Vec<Program>), String> {
    let mut choices = (0..4)
        .filter(|k| c.mask & (1 << k) != 0)
        .collect::<Vec<_>>();
    // Keep the four existing operator indices and counters unchanged
    // when the extra summand-transfer operator has not been enabled.
    let operators = if c.cfg.mode & transfer::ALL != 0 {
        choices.push(4);
        5
    } else {
        4
    };
    let operators = if c.mask & FROZEN != 0 {
        choices.push(5);
        6
    } else {
        operators
    };
    let mut operators = operators;
    for (flag, k) in [
        (PORTS, 6),
        (RELEASE, 7),
        (ROUTES, 8),
        (UNLOCK, 9),
        (EXCHANGE, 10),
        (PARTITION, 11),
        (DISPLACE, 12),
        (REROUTE, 13),
        (PARITY, 14),
        (SADDLE, 15),
        (REPRICE, 16),
        (MARGINAL, 17),
        (FRONTIER, 18),
    ] {
        if c.mask & flag != 0 {
            choices.push(k);
            operators = k + 1;
        }
    }
    if choices.is_empty() || c.focus & 7 == 0 || c.width == 0 || c.width > 32 || c.polish > 32 {
        return Err("invalid walk settings".into());
    }
    let mut r = Draw(c.cfg.seed);
    let mut q = p.clone();
    let mut audit = (c.audit > 0).then(|| audit::Audit::new(p, c.audit));
    let mut trials = [0usize; 19];
    let mut accepted = [0usize; 19];
    let mut focused = 0;
    let mut exchanges = 0;
    let mut steps = 0;
    let mut improvements = vec![];
    let mut carried = 0usize;
    let mut direct = vec![];
    let mut savings = Value::Null;
    let initial_cost = p.score() as i32;
    for _ in 0..c.steps {
        steps += 1;
        let t = Trace::new(&q)?
            .with_delay(c.delay)
            .with_forks(c.forks)
            .with_late_exports(c.late)
            .with_alias_slots(slots(c));
        let k = r.choose(&choices);
        trials[k] += 1;
        let proposal_draw = r;
        let Some(mut next) = perturb(&t, c, &mut r, k, &mut direct)? else {
            continue;
        };
        let mutation_cost = next.score() as i32;
        let before_flow = if audit.is_some() || record.is_some() {
            Some(next.clone())
        } else {
            None
        };
        let exchange_draw = r;
        exchanges += exchange(&mut next, c, &mut r)?;
        let flow_cost = next.score() as i32;
        if mutation_cost > initial_cost || flow_cost > mutation_cost {
            return Err("positive walk charge".into());
        }
        if next == q {
            continue;
        }
        accepted[k] += 1;
        if let Some(callback) = visit.as_deref_mut() {
            callback(steps, &next)?;
        }
        let mut final_flow = 0;
        if flow_cost == initial_cost && c.targets != 0 {
            let trace = Trace::new(&next)?
                .with_delay(c.delay)
                .with_forks(c.forks)
                .with_late_exports(c.late)
                .with_alias_slots(slots(c));
            let previous = if c.focus & 8 != 0 { p } else { &q };
            let plan = targets(previous, &trace, c, &mut r)?;
            let probe_draw = r;
            let (edits, count) = probe(&trace, c, &mut r, &plan)?;
            let step = audit::Step {
                proposal_draw,
                exchange_draw,
                probe_draw,
                kind: k,
                number: steps,
                c,
                plan: &plan,
                count,
            };
            if let Some(v) = record.as_deref_mut() {
                v.observe(step, &q, before_flow.as_ref().unwrap(), &next, &edits)
            }
            if let Some(a) = audit.as_mut() {
                a.observe(step, &trace, before_flow.as_ref().unwrap())?;
            }
            focused += count;
            if !edits.is_empty() {
                if c.cfg.mode & chain::MODES != 0 && edits.iter().map(|e| e.gain).sum::<i32>() == 0
                {
                    carried += edits.len();
                } else {
                    improvements = edits.iter().map(|e| (e.lo, e.hi, e.gain)).collect();
                }
                next = apply(&next, edits.iter().collect())?;
                if c.mask & FINAL_FLOW != 0 {
                    let stats = sutro16::flow::improve(&mut next, 1, 31, 2)?;
                    exchanges += stats.edits.iter().map(|x| x.2).sum::<usize>();
                    final_flow = stats.savings as i32;
                }
            }
        } else if let Some(v) = record.as_deref_mut() {
            // Direct improvements, and target-free walks, have no
            // follow-up to replay. Still capture the accepted mutation.
            let plan = Plan {
                starts: vec![],
                width: 0,
                cfg: c.cfg,
            };
            let step = audit::Step {
                proposal_draw,
                exchange_draw,
                probe_draw: r,
                kind: k,
                number: steps,
                c,
                plan: &plan,
                count: 0,
            };
            v.observe(step, &q, before_flow.as_ref().unwrap(), &next, &[]);
        }
        q = next;
        let end_cost = q.score() as i32;
        if end_cost < initial_cost {
            let operator = [
                "cycle",
                "inventory",
                "pair",
                "single",
                "transfer",
                "disjoint",
                "ports",
                "release",
                "routes",
                "unlock",
                "exchange",
                "partition",
                "displace",
                "reroute",
                "parity",
                "saddle",
                "reprice",
                "marginal",
                "frontier",
            ][k];
            savings = json!({"operator":operator,
               "mutation":initial_cost-mutation_cost,"exchange":mutation_cost-flow_cost,"follow_up":flow_cost-end_cost-final_flow});
            if c.mask & FINAL_FLOW != 0 {
                savings["final_exchange"] = json!(final_flow)
            }
            break;
        }
    }
    let score = q.verify()?;
    let (direct, isolated): (Vec<_>, Vec<_>) = direct.into_iter().unzip();
    let mut report = json!({"seed":c.cfg.seed,"score":score,"steps":steps,"proposals":&trials[..operators],
        "accepted":&accepted[..operators],"focused":focused,"exchanges":exchanges,"repairs":improvements,"savings":savings,"direct":direct,"audit":audit.map(|a|a.report())});
    if c.cfg.mode & chain::MODES != 0 {
        report["carried"] = json!(carried);
    }
    Ok((q, report, isolated))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn latest_product_preserves_total_charge() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let data = analyze(&p).unwrap();
        let reference = charges(&p, &data, 7);
        let alt = charges(&p, &data, 71);
        assert_ne!(reference, alt);
        let bill = p.score() as i64 * UNIT as i64;
        assert_eq!(reference.iter().sum::<i64>(), bill);
        assert_eq!(alt.iter().sum::<i64>(), bill);
    }
}
