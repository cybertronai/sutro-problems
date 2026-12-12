//! Coordinate a family of row or column exchanges at different cuts.
//! Each raw suffix and each pair of arithmetic subtrees contributes a
//! 256-bit vector of flipped product identities. An even total preserves
//! all output polynomials. Choose the free exchanges by binary elimination
//! and search for small combinations of the remaining priced exchanges.
pub mod dots;
pub use dots::aliases;
mod forest;
pub mod marginal;
pub use marginal::{marginal, marginal_ramp, marginal_smooth, smooth_circulation, smooth_span};
mod fuse;
mod orbit;
mod pack;
mod pick;
mod projection;
mod restore;
pub use restore::{ranked, Fix as Assignment};
mod search;
pub use search::charge;
mod strands;
mod switches;
mod system;
use crate::{
    apply,
    routes::{displace, unlock},
    solve, Config, Fragment, Patch, Stats, Trace, N,
};
use serde_json::{json, Value};
use sutro16::Program;
use system::Bits;

pub const ROWS: usize = 1;
pub const COLUMNS: usize = 2;
/// Retain the prices of the original definitions.
pub const AFTER: usize = 4;
/// Swap the prices of both definitions along with their future readers.
pub const BEFORE: usize = 8;
pub const PAIRS: usize = 16;
pub const TRIPLES: usize = 32;
pub const ADAPTIVE: usize = 64;
/// Probe windows overlapping products whose identity changed.
pub const FOCUS: usize = 128;
pub const SETTLE: usize = 256;
/// Also test dependencies containing only free switches.
pub const NEUTRAL: usize = 512;
/// Require a capacity repair even when the switches are already feasible.
pub const DEFICIT: usize = 1024;
/// Exchange two contracted indices by matching left and right input trees.
pub const INNER: usize = 2048;
/// Combine two independent line exchanges when one releases a slot
/// needed by the other. The budget limits partners per plan.
pub const FUSE: usize = 4096;
/// Pivot one input branch while other aliases of that name remain live.
pub const BRANCH: usize = 8192;
/// Require at least one such branch in every proposed line exchange.
pub const BRANCH_ONLY: usize = 16384;
/// Lift a parity dependency to both orientations of a three-cycle.
pub const ORBIT: usize = 32768;
/// Require a strict saving in the exchange itself, resolving pressure
/// through reassignment only. No local schedules are solved.
pub const DIRECT: usize = 65536;
/// Exchange two partials per output with equal aggregate masks.
pub const FOREST: usize = 131072;
/// Require a nonhomologous partial exchange.
pub const FOREST_ONLY: usize = 262144;
/// Exchange selected direct reads, including partial copy trees.
pub const PICK: usize = 524288;
/// Require a non-suffix set of direct reads.
pub const PICK_ONLY: usize = 1048576;
/// Require a newly shared input or output within a short product window.
pub const LINKS: usize = 2097152;
/// Combine free dependencies to create multiple links simultaneously.
pub const PROJECT: usize = 4194304;
/// Permit reassignment of same-output arithmetic uses during tier repair.
pub const DOTS: usize = 8388608;
/// Also reassign equivalent raw aliases at fixed retirement times.
pub const ALIASES: usize = 16777216;
/// Assign all direct raw users and equal-tier retirements in temporal order.
pub const STRANDS: usize = 33554432;
/// Require a mask outside the span of the ordinary uncharged suffixes.
pub const UNSEEN: usize = 67108864;
/// Require a chronological assignment changing retirement tiers.
pub const RETIRE: usize = 134217728;
/// Search the finite 16 by 16 incidence table by equality propagation.
pub const MATRIX: usize = 268435456;
/// Pack overlapping windows on the graph after restoring capacity.
pub const PACK: usize = 536870912;
const ROUTING: usize = STRANDS | UNSEEN | RETIRE | MATRIX;
const PROJECTION: usize = LINKS | PROJECT;
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    pub mask: usize,
    pub cap: usize,
    pub length: usize,
    pub steps: usize,
    pub slack: i32,
    pub budget: usize,
    pub bases: usize,
    /// Number of deficient tier pairs to reassign before local repairs.
    pub reassign: usize,
    pub delta: usize,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 5,
            mask: ROWS | COLUMNS | AFTER | BEFORE | PAIRS,
            cap: 8,
            length: 32,
            steps: 2,
            slack: 1,
            budget: 16,
            bases: 0,
            reassign: 0,
            delta: 1,
            cfg: Config::default(),
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub pairs: usize,
    pub switches: usize,
    pub branches: usize,
    pub dependencies: usize,
    pub combinations: usize,
    pub circuits: usize,
    pub mask_nodes: usize,
    pub mask_limits: usize,
    pub joins: usize,
    pub fused: usize,
    pub triples: usize,
    pub rotations: usize,
    pub forests: usize,
    pub picks: usize,
    pub flows: usize,
    pub restored: usize,
    pub matches: usize,
    pub tried: usize,
    pub positive: usize,
    pub balanced: usize,
    pub solved: usize,
    pub focused: usize,
    pub work: Stats,
    pub hits: [usize; 4],
}
impl Counts {
    pub fn json(&self) -> Value {
        let mut row = json!({"pairs":self.pairs,"switches":self.switches,"dependencies":self.dependencies,"combinations":self.combinations,"circuits":self.circuits,
        "matched":self.matches,"tried":self.tried,"positive":self.positive,"balanced":self.balanced,"solves":self.solved,"focused":self.focused,"pair_flows":self.flows,"repriced":self.restored,"branches":self.branches,
        "expanded":self.work.expanded,"generated":self.work.generated,"limited_layers":self.work.limited,"hits":self.hits,"joins":self.joins,"fused":self.fused,
        "triples":self.triples,"rotations":self.rotations,"forests":self.forests,"picks":self.picks});
        if self.mask_nodes > 0 {
            row["mask_nodes"] = json!(self.mask_nodes);
            row["mask_limits"] = json!(self.mask_limits);
        }
        row
    }
}
#[derive(Clone, Copy, Default, Debug)]
struct Switch {
    x: usize,
    y: usize,
    cut: usize,
    first: bool,
    branch: bool,
    forest: bool,
    pick: pick::Pick,
    reverse: bool,
    bits: Bits,
    gain: i32,
    impact: Option<(usize, usize, usize, usize)>,
}
struct Plan {
    id: usize,
    partner: Option<usize>,
    switches: Vec<Switch>,
    changed: u32,
    bad: Vec<(usize, usize, usize)>,
    gain: i32,
    key: u64,
}
pub struct ResultProgram {
    pub program: Program,
    pub details: Value,
    pub gain: i32,
    key: u64,
}
struct Full<'a, 'p>(&'a Trace<'p>);
impl displace::Schedule for Full<'_, '_> {
    fn rank(&self, cut: usize) -> usize {
        self.0.mul.partition_point(|p| p.at < cut)
    }
    fn position(&self, rank: usize) -> usize {
        self.0.mul[rank].at
    }
    fn end(&self) -> usize {
        self.0.p.ops.len()
    }
    fn slice(&mut self, lo: usize, hi: usize, c: unlock::Options) -> Option<Fragment> {
        if self.0.free[lo].iter().any(|&v| v < 0) {
            return None;
        }
        self.0.slice_with(lo, hi, c.cfg.mode)
    }
    fn extract(&mut self, start: usize, c: unlock::Options) -> Option<Fragment> {
        self.0.extract_with(start, start + c.width, c.cfg.mode)
    }
}
impl Plan {
    fn focus(
        &self,
        t: &Trace<'_>,
        new: &Trace<'_>,
        c: Options,
        n: &mut Counts,
    ) -> Result<Vec<Patch>, String> {
        let mut starts = vec![];
        if c.mask & PROJECTION != 0 {
            let mask = projection::mask(&self.switches);
            for link in projection::Targets::new(t, self.id, c).0 {
                if link.crosses(mask) {
                    let a = link.start(c.width, self.key, t.mul.len());
                    let noise = search::mix(self.key ^ a as u64);
                    let priority = ((65535 - link.weight as u64) << 48) | (noise >> 16);
                    starts.push((priority, a));
                }
            }
        } else {
            for (i, u) in new.mul.iter().enumerate() {
                let v = u.at + N;
                if t.tags[v] == new.tags[v] && t.p.ops[u.at] == new.p.ops[u.at] {
                    continue;
                }
                let key = search::mix(self.key ^ i as u64);
                let start = i
                    .saturating_sub(key as usize % c.width)
                    .min(t.mul.len() - c.width);
                starts.push((key, start));
            }
        }
        starts.sort_unstable();
        let mut keep: Vec<Patch> = vec![];
        let mut tried = std::collections::BTreeSet::new();
        for (_, a) in starts {
            if !tried.insert(a) || tried.len() > c.budget {
                continue;
            }
            let Some(f) = new.extract_with(a, a + c.width, c.cfg.mode) else {
                continue;
            };
            if keep.iter().any(|e| e.lo < f.hi && e.hi > f.lo) {
                continue;
            }
            n.focused += 1;
            let extra = if c.mask & PROJECTION != 0 {
                c.cfg.extra.min(0)
            } else {
                -1
            };
            let (edit, stats) = solve(&f, Config { extra, ..c.cfg })?;
            n.work.add(stats);
            if let Some(e) = edit {
                keep.push(e)
            }
        }
        Ok(keep)
    }
    fn test(
        &self,
        t: &Trace<'_>,
        c: Options,
        required: i32,
        n: &mut Counts,
        tables: Option<&strands::Tables>,
    ) -> Result<Option<ResultProgram>, String> {
        if c.mask & DIRECT != 0 && self.gain <= 0 {
            return Ok(None);
        }
        n.tried += 1;
        n.positive += usize::from(self.gain > 0);
        let mut q = t.p.clone();
        let paths = if let Some(rows) = tables {
            rows.edit(self, &mut q)?
        } else {
            vec![]
        };
        for &s in &self.switches {
            if tables.is_some() && s.x < N {
                continue;
            }
            s.change(&mut q)
        }
        let mut bad = self.bad.clone();
        let mut fixes = vec![];
        let mut rewired = 0usize;
        let mut raw = 0usize;
        let mut saved = 0;
        if q.score() as i32 + self.gain != t.p.score() as i32 {
            return Err(format!("switch cost mismatch in pair {}", self.id));
        }
        for _ in 0..c.reassign {
            if bad.is_empty() {
                break;
            }
            let provisional = Trace::build(&q, false)?;
            let Some(v) = restore::best(
                &provisional,
                &bad,
                c.delta,
                &self.switches,
                &mut n.flows,
                c.mask,
            ) else {
                break;
            };
            let (a, b) = v.pair;
            n.restored += 1;
            rewired += v.reads.len();
            raw += v.operands.len();
            v.apply(&mut q);
            saved += v.savings;
            fixes.push((a, b, v.edits.len(), v.savings));
            bad.retain(|v| v.2 != a && v.2 != b);
        }
        if c.mask & DIRECT != 0 && (!bad.is_empty() || self.gain + saved <= 0) {
            return Ok(None);
        }
        let trace = Trace::build(&q, bad.is_empty())?
            .with_delay(t.delay)
            .with_forks(t.forks)
            .with_late_exports(t.late)
            .with_alias_slots(t.alias_slots);
        let moved = trace
            .mul
            .iter()
            .filter(|v| t.tags[v.at + N] != trace.tags[v.at + N])
            .count();
        if q.score() as i32 + self.gain + saved != t.p.score() as i32
            || moved != self.changed as usize
        {
            return Err(format!("switch accounting mismatch in pair {}", self.id));
        }
        let mut repairs = Value::Null;
        let mut arms = 0;
        let packed = c.mask & PACK != 0 && c.mask & DIRECT == 0;
        if !bad.is_empty() {
            let extra = self.gain + saved + c.cfg.extra;
            let settings = unlock::Options {
                width: c.width,
                steps: c.steps,
                mask: if c.mask & ADAPTIVE != 0 {
                    displace::ADAPTIVE
                } else {
                    0
                },
                cfg: Config { extra, ..c.cfg },
                ..Default::default()
            };
            let mut work = displace::Counts::default();
            let hit = displace::reschedule(
                &trace,
                &mut Full(&trace),
                bad,
                settings,
                self.key,
                &mut work,
            )?;
            n.work.add(work.work);
            n.solved += work.solves;
            let Some(h) = hit else { return Ok(None) };
            repairs = h.details;
            arms = h.edits.len();
            q = apply(&q, h.edits.iter().collect())?;
        } else {
            n.balanced += 1;
            if !packed && c.mask & FOCUS != 0 && c.mask & DIRECT == 0 {
                let edits = self.focus(t, &trace, c, n)?;
                if !edits.is_empty() {
                    repairs = json!(edits
                        .iter()
                        .map(|e| (e.lo, e.hi, e.gain))
                        .collect::<Vec<_>>());
                    q = apply(&q, edits.iter().collect())?;
                }
            }
        }
        let mut packing = None;
        if packed {
            let current = Trace::new(&q)?
                .with_delay(t.delay)
                .with_forks(t.forks)
                .with_late_exports(t.late)
                .with_alias_slots(t.alias_slots);
            let (edits, report) = pack::schedule(self, t, &current, c, n)?;
            if !edits.is_empty() {
                q = apply(&q, edits.iter().collect())?
            }
            packing = Some(report);
        }
        let mut exchange = 0;
        if c.mask & SETTLE != 0 {
            exchange = sutro16::flow::improve(&mut q, 1, 31, 2)?.savings;
        }
        let gain = t.p.score() as i32 - q.score() as i32;
        if gain + required < 0 {
            return Ok(None);
        }
        n.hits[arms.min(3)] += 1;
        let mut details = json!({"pair":self.id,"changed":self.changed,"gain":gain,"initial":self.gain,
            "switches":self.switches.iter().map(|s|(s.x,s.y,s.cut,s.reverse,s.gain)).collect::<Vec<_>>(),
            "flow":exchange,"repair":repairs,"restored":fixes});
        if let Some(report) = packing {
            details["packed"] = report
        }
        if tables.is_some() {
            details["strands"] = json!(paths);
            details["switches"] = json!(self
                .switches
                .iter()
                .filter(|s| s.x >= N)
                .map(|s| (s.x, s.y, s.cut, s.reverse, s.gain))
                .collect::<Vec<_>>());
        }
        if c.mask & (DOTS | ALIASES) != 0 {
            details["reduction_reads"] = json!(rewired);
        }
        if c.mask & ALIASES != 0 {
            details["raw_reads"] = json!(raw);
        }
        if c.mask & PROJECTION != 0 {
            let mask = projection::mask(&self.switches);
            let mut active = projection::Targets::new(t, self.id, c).0;
            active.retain(|l| l.crosses(mask));
            active.sort_unstable_by_key(|l| std::cmp::Reverse(l.weight));
            details["links"] = json!({"weight":self.key>>32,"count":active.len(),
               "strongest":active.iter().take(6).map(|l|(l.kind,l.rank,l.weight)).collect::<Vec<_>>()});
        }
        if let Some(other) = self.partner {
            details[if c.mask & ORBIT != 0 {
                "third"
            } else {
                "partner"
            }] = json!(other)
        }
        if tables.is_none() && self.switches.iter().any(|s| s.branch) {
            details["branches"] = json!(self
                .switches
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.branch.then_some(i))
                .collect::<Vec<_>>())
        }
        if self.switches.iter().any(|s| s.forest) {
            details["forests"] = json!(self
                .switches
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.forest.then_some(i))
                .collect::<Vec<_>>())
        }
        if self.switches.iter().any(|s| s.pick.active()) {
            details["picks"] = json!(self
                .switches
                .iter()
                .enumerate()
                .filter(|(_, s)| s.pick.active())
                .map(|(i, s)| (i, s.pick.masks))
                .collect::<Vec<_>>())
        }
        Ok(Some(ResultProgram {
            program: q,
            details,
            gain,
            key: self.key,
        }))
    }
}
pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    filter: Option<usize>,
    skip: usize,
    limit: usize,
) -> Result<(Option<ResultProgram>, Counts), String> {
    selected(t, c, |v| filter.is_none_or(|a| a == v), skip, limit)
}
/// Test an arbitrary subset of pair IDs in one pass over the schedule.
pub fn subset(
    t: &Trace<'_>,
    c: Options,
    pairs: &[usize],
) -> Result<(Option<ResultProgram>, Counts), String> {
    selected(t, c, |v| pairs.contains(&v), 0, usize::MAX)
}
fn selected(
    t: &Trace<'_>,
    c: Options,
    include: impl Fn(usize) -> bool,
    skip: usize,
    limit: usize,
) -> Result<(Option<ResultProgram>, Counts), String> {
    if c.mask & (ROWS | COLUMNS | INNER) == 0
        || c.mask & ORBIT != 0 && c.mask & (FOREST | FOREST_ONLY | PICK | PICK_ONLY) != 0
        || c.mask & (FUSE | ORBIT) == FUSE | ORBIT
        || c.mask & PROJECTION != 0 && c.mask & (FUSE | ORBIT) != 0
        || c.mask & ROUTING != 0 && c.mask & (FUSE | ORBIT | PICK_ONLY) != 0
        || c.mask & MATRIX != 0 && c.mask & FOREST_ONLY != 0
        || c.cap == 0
        || !(1..=32).contains(&c.width)
        || !(0..=32).contains(&c.slack)
        || !(1..=32).contains(&c.steps)
    {
        return Err("invalid parity settings".into());
    }
    let c = if c.mask & ROUTING != 0 {
        Options {
            mask: (c.mask | BRANCH) & !PICK,
            ..c
        }
    } else {
        c
    };
    // Let neutral parity proposals reach the follow-up solver. Keep
    // the original cost requirement on the final, replayed result.
    let required = c.cfg.extra;
    let c = if c.mask & PACK != 0 && c.mask & DIRECT == 0 {
        Options {
            mask: c.mask | FOCUS,
            cfg: Config {
                extra: c.cfg.extra.max(0),
                ..c.cfg
            },
            ..c
        }
    } else {
        c
    };
    let labels = switches::Labels::new(t, c.mask);
    let mut best: Option<ResultProgram> = None;
    let mut n = Counts::default();
    let pairs =
        (0..768).filter(|&v| v / 16 % 16 < v % 16 && c.mask & [ROWS, COLUMNS, INNER][v / 256] != 0);
    let anchors = pairs
        .clone()
        .filter(|&v| include(v))
        .skip(skip)
        .take(limit)
        .collect::<std::collections::BTreeSet<_>>();
    let mut pool = vec![];
    let fused = c.mask & FUSE != 0;
    let cyclic = c.mask & ORBIT != 0;
    let mut peers = orbit::Partners::default();
    let mut visit =
        |mut p: Plan, n: &mut Counts, tables: Option<&strands::Tables>| -> Result<(), String> {
            if tables.is_some_and(|r| !r.compatible(t, &mut p, c)) {
                return Ok(());
            }
            if let Some(h) = p.test(t, c, required, n, tables)? {
                if best
                    .as_ref()
                    .is_none_or(|v| (h.gain, h.key) > (v.gain, v.key))
                {
                    best = Some(h)
                }
            }
            Ok(())
        };
    for id in pairs {
        if cyclic
            && !anchors.iter().any(|&a| {
                let i = a / 16 % 16;
                a / 256 == id / 256 && (id / 16 % 16 == i || id % 16 == i)
            })
        {
            continue;
        }
        if !anchors.contains(&id)
            && (!(fused || cyclic) || !anchors.iter().any(|a| a / 256 == id / 256))
        {
            continue;
        }
        let mut list = labels.choices(t, c, id);
        let tables = if c.mask & ROUTING != 0 {
            let Some(rows) = strands::Tables::new(t, &labels, id, c, &mut list) else {
                continue;
            };
            Some(rows)
        } else {
            None
        };
        if cyclic {
            peers.insert(id, &list);
            if !anchors.contains(&id) {
                continue;
            }
        }
        n.pairs += 1;
        if c.mask & MATRIX != 0 {
            let rows = tables.as_ref().unwrap();
            for p in rows.match_masks(t, id, c, &list, &mut n) {
                visit(p, &mut n, Some(rows))?;
            }
            continue;
        }
        let forests = labels.forests(t, c, id);
        for p in search::collect(t, id, c, list, &forests, &mut n) {
            if fused || cyclic {
                pool.push(p)
            } else {
                visit(p, &mut n, tables.as_ref())?
            }
        }
    }
    if fused {
        for p in fuse::compose(t, c, &anchors, &pool, &mut n) {
            visit(p, &mut n, None)?
        }
    }
    if cyclic {
        for p in orbit::expand(t, c, &peers, &pool, &mut n) {
            visit(p, &mut n, None)?
        }
    }
    if let Some(ref h) = best {
        let ir = h.program.emit()?;
        if Program::parse(&ir)?.verify()? != h.program.score() {
            return Err("parity replay failed".into());
        }
    }
    Ok((best, n))
}
