//! Exact placement across a finite set of alternative schedules.
//! At a cut, live values on two tiers have canonical SSA names. One
//! bit per value indicates the cheaper tier. Ordinary instructions
//! and schedule alternatives are arcs between these cuts. We pay
//! every read at its actual tier, including final output reads.
use super::{Options, Prices};
use crate::{
    replay::{self, START},
    saddle::Hit,
    Patch, Stats, Trace, N,
};
use serde_json::{json, Value};
use sutro16::{flow, Code, Op};
pub mod forks;
mod pools;
mod readers;
pub mod relay;
use readers::{Readers, Tick};

const SLOTS: usize = 10;
const NONE: usize = usize::MAX;
const INF: i32 = i32::MAX / 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Line {
    cost: i32,
    bonus: u32,
    history: usize,
}
const EMPTY: Line = Line {
    cost: INF,
    bonus: 0,
    history: NONE,
};
impl Line {
    fn better(self, old: Self) -> bool {
        self.cost < old.cost || self.cost == old.cost && self.bonus > old.bonus
    }
}
/// All feasible colorings of n simultaneous values, compressed to
/// consecutive indices. There are at most 120 for the supported pairs.
struct Patterns {
    masks: Vec<usize>,
    ids: Vec<usize>,
}
impl Patterns {
    fn new(n: usize, low: usize, high: usize) -> Self {
        let mut ids = vec![NONE; 1 << n];
        let mut masks = vec![];
        for (m, x) in ids.iter_mut().enumerate() {
            let k = m.count_ones() as usize;
            if k <= low && n - k <= high {
                *x = masks.len();
                masks.push(m)
            }
        }
        Self { masks, ids }
    }
}
struct Machine {
    tier: [usize; 2],
    sets: Vec<Patterns>,
    temp: Vec<Line>,
    visits: usize,
    readers: Readers,
    moves: Vec<relay::Moves>,
    record: bool,
}
impl Machine {
    fn new([a, b]: [usize; 2]) -> Result<Self, String> {
        if a == 0 || a >= b || b > SLOTS / 2 || 2 * (a + b) - 2 > SLOTS {
            return Err("frontier needs a tier pair with at most ten total places".into());
        }
        let count = 2 * (a + b) - 2;
        let sets = (0..=count)
            .map(|k| Patterns::new(k, 2 * a - 1, 2 * b - 1))
            .collect();
        Ok(Self {
            tier: [a, b],
            sets,
            temp: vec![],
            visits: 0,
            readers: Readers::default(),
            moves: vec![],
            record: false,
        })
    }
}
#[derive(Clone)]
struct Layer {
    live: Vec<usize>,
    lines: Vec<Line>,
}
fn remove(x: usize, bit: usize) -> usize {
    let low = (1 << bit) - 1;
    (x & low) | ((x >> 1) & !low)
}
#[derive(Default)]
struct Read {
    fixed: usize,
    mask: usize,
    retire: usize,
    n: usize,
    extra: [(usize, i32); 2],
    copy: bool,
}
impl Read {
    fn fee(&self, mask: usize, fixed: i32, difference: i32) -> i32 {
        let mut cost = fixed - difference * (mask & self.mask).count_ones() as i32;
        for &(group, saving) in &self.extra[..self.n] {
            if mask & group != 0 {
                cost -= saving
            }
        }
        cost
    }
}
impl Layer {
    fn initial(m: &Machine, t: &Trace<'_>) -> Result<Self, String> {
        let live = (0..N)
            .filter(|&v| m.tier.contains(&t.p.tiers[v]))
            .collect::<Vec<_>>();
        let patterns = m.sets.get(live.len()).ok_or("too many initial values")?;
        let lines = vec![Line { cost: 0, ..EMPTY }; patterns.masks.len()];
        Ok(Self { live, lines })
    }
    fn price(
        &self,
        m: &Machine,
        read: &mut Read,
        v: usize,
        z: usize,
        retire: bool,
    ) -> Result<(), String> {
        if m.tier.contains(&z) {
            let bit = self
                .live
                .iter()
                .position(|&x| x == v)
                .ok_or("missing frontier source")?;
            if read.mask & (1 << bit) != 0 {
                return Err("repeated frontier source".into());
            }
            read.mask |= 1 << bit;
            if retire {
                read.retire |= 1 << bit
            }
        } else {
            read.fixed += z
        }
        Ok(())
    }
    fn advance(&mut self, m: &mut Machine, read: Read, v: usize, z: usize) -> Result<(), String> {
        let n = self.live.len();
        let birth = m.tier.contains(&z);
        let mut deaths = read.retire;
        while deaths != 0 {
            let i = deaths.ilog2() as usize;
            deaths ^= 1 << i;
            self.live.remove(i);
        }
        let n_new = self.live.len();
        if birth {
            self.live.push(v)
        }
        let old = &m.sets[n];
        let new = m
            .sets
            .get(self.live.len())
            .ok_or("frontier combined overdraw")?;
        let [a, b] = m.tier;
        let fixed = (read.fixed + read.mask.count_ones() as usize * b) as i32;
        m.visits += self.lines.len();
        if read.retire == 0 && !birth {
            for (&mask, line) in old.masks.iter().zip(&mut self.lines) {
                if line.cost == INF {
                    continue;
                }
                line.cost += read.fee(mask, fixed, (b - a) as i32);
                if m.record {
                    relay::record(line, mask, mask, false);
                }
            }
            if read.mask != 0 || read.n != 0 {
                self.close(m);
            }
            return Ok(());
        }
        let terminal = read.copy && !m.moves.is_empty() && birth && read.retire != 0;
        m.temp.clear();
        m.temp.resize(new.masks.len(), EMPTY);
        for (&mask, &entry) in old.masks.iter().zip(&self.lines) {
            if entry.cost == INF {
                continue;
            }
            let mut line = entry;
            line.cost += read.fee(mask, fixed, (b - a) as i32);
            let mut next = mask;
            let mut deaths = read.retire;
            while deaths != 0 {
                let i = deaths.ilog2() as usize;
                deaths ^= 1 << i;
                next = remove(next, i);
            }
            for cheap in 0..=usize::from(birth) {
                let result = next | (cheap << n_new);
                let j = new.ids[result];
                let skip = terminal && (mask & read.retire != 0) == (cheap != 0);
                let mut candidate = if skip { entry } else { line };
                if j != NONE && candidate.better(m.temp[j]) {
                    if m.record {
                        relay::record(&mut candidate, mask, result, skip);
                    }
                    m.temp[j] = candidate
                }
            }
        }
        std::mem::swap(&mut self.lines, &mut m.temp);
        self.close(m);
        Ok(())
    }
    fn ordinary(&mut self, m: &mut Machine, t: &Trace<'_>, i: usize) -> Result<(), String> {
        let mut read = Read {
            copy: t.p.ops[i].code == Code::Copy,
            ..Default::default()
        };
        for v in sources(t.p.ops[i]) {
            self.access(
                m,
                &mut read,
                Tick {
                    t,
                    at: i + 1,
                    local: None,
                },
                v,
                t.p.tiers[v],
                t.live[v].1 == i + 1,
            )?;
        }
        self.advance(m, read, N + i, t.p.tiers[N + i])
    }
    fn settle(&mut self, m: &mut Machine, t: &Trace<'_>) -> Result<Line, String> {
        let mut read = Read::default();
        for &v in &t.p.outputs {
            self.price(m, &mut read, v, t.p.tiers[v], true)?
        }
        self.advance(m, read, NONE, 0)?;
        if !self.live.is_empty() || self.lines[0].cost == INF {
            return Err("unfinished frontier".into());
        }
        Ok(self.lines[0])
    }
    fn normalize(&mut self, m: &mut Machine) -> Result<(), String> {
        if self.live.windows(2).all(|s| s[0] < s[1]) {
            return Ok(());
        }
        let mut names = self.live.clone();
        names.sort_unstable();
        let ranks = self
            .live
            .iter()
            .map(|x| names.binary_search(x).unwrap())
            .collect::<Vec<_>>();
        let set = &m.sets[names.len()];
        m.temp.clear();
        m.temp.resize(self.lines.len(), EMPTY);
        for (&mask, &line) in set.masks.iter().zip(&self.lines) {
            let mut new = 0;
            let mut bits = mask;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                new |= 1 << ranks[i];
            }
            let j = set.ids[new];
            if j == NONE {
                return Err("duplicate frontier export".into());
            }
            m.temp[j] = line;
        }
        self.live = names;
        std::mem::swap(&mut self.lines, &mut m.temp);
        Ok(())
    }
    fn merge(&mut self, other: &Self) -> Result<(), String> {
        if self.live != other.live {
            return Err("incompatible frontier names".into());
        }
        for (old, &new) in self.lines.iter_mut().zip(&other.lines) {
            if new.better(*old) {
                *old = new
            }
        }
        Ok(())
    }
}
fn sources(op: Op) -> impl Iterator<Item = usize> {
    [op.a, op.b]
        .into_iter()
        .take(if op.code == Code::Copy { 1 } else { 2 })
}
fn bindings(t: &Trace<'_>, p: &Patch) -> Result<(Vec<usize>, Vec<usize>), String> {
    if p.lo >= p.hi || p.hi > t.p.ops.len() || !p.incoming.is_empty() {
        return Err("expected ordinary frontier schedules".into());
    }
    let mut remap = vec![NONE; p.hi - p.lo];
    let mut exits = vec![NONE; p.ops.len()];
    let mut terminals = vec![];
    for &(id, y) in &p.exports {
        if !(N + p.lo..N + p.hi).contains(&id) || y < START || y - START >= p.ops.len() {
            return Err("expected frontier local exports".into());
        }
        let z = y - START;
        remap[id - (N + p.lo)] = y;
        if t.live[id].1 > p.hi {
            if t.p.tiers[id] == p.ops[z].1 {
                exits[z] = id
            } else if t.live[id].1 == t.p.ops.len() + 1 {
                terminals.push((id, z));
            } else {
                return Err("frontier export changes tier".into());
            }
        }
    }
    // A terminal result has exactly one future read, shared by
    // all outputs. Match the names of equal-tier output slots for
    // the DP only. Replay retains each original polynomial name.
    let mut names = terminals.iter().map(|&(id, _)| id).collect::<Vec<_>>();
    for (_, z) in terminals {
        let i = names
            .iter()
            .position(|&id| t.p.tiers[id] == p.ops[z].1)
            .ok_or("frontier terminal tier mismatch")?;
        exits[z] = names.swap_remove(i)
    }

    Ok((remap, exits))
}
impl Layer {
    fn branch(&self, m: &mut Machine, t: &Trace<'_>, p: &Patch) -> Result<Self, String> {
        let (remap, exits) = bindings(t, p)?;
        let alias = |v: usize| {
            if (N + p.lo..N + p.hi).contains(&v) {
                remap[v - (N + p.lo)]
            } else {
                v
            }
        };
        let mut last = vec![0; p.ops.len()];
        let mut ends = vec![0; self.live.len()];
        for (i, (op, _)) in p.ops.iter().enumerate() {
            for v in sources(*op).map(alias) {
                if v >= START {
                    if v - START >= i {
                        return Err("invalid frontier dependency".into());
                    }
                    last[v - START] = i + 1
                } else if v >= N + p.lo {
                    return Err("late frontier source".into());
                } else if t.live[v].1 <= p.hi && m.tier.contains(&t.p.tiers[v]) {
                    let j = self
                        .live
                        .iter()
                        .position(|&x| x == v)
                        .ok_or("retired frontier source")?;
                    ends[j] = i + 1;
                }
            }
        }
        let labels = m.readers.local(t, p, alias, &last, &exits, m.tier);
        let mut row = self.clone();
        for (i, &(op, z)) in p.ops.iter().enumerate() {
            let mut read = Read {
                copy: op.code == Code::Copy,
                ..Default::default()
            };
            for v in sources(op).map(alias) {
                let (tier, retire) = if v < START {
                    (
                        t.p.tiers[v],
                        self.live
                            .iter()
                            .position(|&x| x == v)
                            .is_some_and(|j| ends[j] == i + 1),
                    )
                } else {
                    let j = v - START;
                    (p.ops[j].1, last[j] == i + 1 && exits[j] == NONE)
                };
                row.access(
                    m,
                    &mut read,
                    Tick {
                        t,
                        at: i + 1,
                        local: Some(&labels),
                    },
                    v,
                    tier,
                    retire,
                )?;
            }
            row.advance(m, read, START + i, z)?;
        }
        for v in &mut row.live {
            if *v < START {
                if t.live[*v].1 <= p.hi {
                    return Err("unretired frontier source".into());
                }
            } else {
                *v = exits[*v - START];
                if *v == NONE {
                    return Err("unconsumed frontier output".into());
                }
            }
        }
        row.normalize(m)?;
        Ok(row)
    }
}

/// A path chooses nonoverlapping replacement windows by input index.
/// Cost is the exact read total after assigning the pair of tiers
/// with these source operands fixed. The tie score rewards more edits.
#[derive(Debug)]
pub struct Allocation {
    pub edits: Vec<usize>,
    pub cost: usize,
    pub visits: usize,
}
/// Choose the schedule alternatives and the assignments of all values
/// on a pair of small tiers in one solve. All patches must be ordinary
/// alternatives from the same trace and preserve boundary tiers.
/// Terminal outputs may permute their tier multiset.
/// The original schedule remains available at every cut.
pub fn select(
    t: &Trace<'_>,
    tiers: [usize; 2],
    patches: &[&Patch],
    seed: u64,
) -> Result<Allocation, String> {
    select_readers(t, tiers, patches, seed, 0)
}
/// As in select, allow flexible arithmetic users (mask 4) and raw
/// aliases (mask 8). Both modes preserve the original retirement ticks
/// of the chosen schedules. The result reports the flexible minimum.
pub fn select_readers(
    t: &Trace<'_>,
    tiers: [usize; 2],
    patches: &[&Patch],
    seed: u64,
    mask: usize,
) -> Result<Allocation, String> {
    execute(t, tiers, patches, seed, mask, false)
}
/// Also allow optional transfers between the two tiers at every cut.
/// A copy that retires its source can disappear when both values
/// belong to the pair. Use relay::assign to materialize the moves.
pub fn select_relays(
    t: &Trace<'_>,
    tiers: [usize; 2],
    patches: &[&Patch],
    seed: u64,
    mask: usize,
) -> Result<Allocation, String> {
    execute(t, tiers, patches, seed, mask, true)
}
fn execute(
    t: &Trace<'_>,
    tiers: [usize; 2],
    patches: &[&Patch],
    seed: u64,
    mask: usize,
    relays: bool,
) -> Result<Allocation, String> {
    let mut m = Machine::new(tiers)?;
    m.readers = Readers::new(t, tiers, mask);
    if relays {
        m.transfers();
    }
    let mut row = Layer::initial(&m, t)?;
    let n = t.p.ops.len();
    let mut pending = (0..=n).map(|_| None::<Layer>).collect::<Vec<_>>();
    let mut order = (0..patches.len()).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&i| (patches[i].lo, i));
    let mut history = vec![];
    let mut cursor = 0;
    let mut i = 0;
    loop {
        if let Some(q) = pending[i].take() {
            row.merge(&q)?
        }
        if i == n {
            break;
        }
        while cursor < order.len() && patches[order[cursor]].lo == i {
            let index = order[cursor];
            cursor += 1;
            let p = patches[index];
            let mut branch = row.branch(&mut m, t, p)?;
            let noise = super::super::search::mix(seed ^ index as u64);
            for line in &mut branch.lines {
                if line.cost == INF {
                    continue;
                }
                line.bonus += 1 + (noise as u32 & 15);
                history.push((index, line.history));
                line.history = history.len() - 1;
            }
            if let Some(q) = pending[p.hi].as_mut() {
                q.merge(&branch)?
            } else {
                pending[p.hi] = Some(branch)
            }
        }
        row.ordinary(&mut m, t, i)?;
        i += 1;
    }
    if cursor != order.len() {
        return Err("invalid frontier window".into());
    }
    let best = row.settle(&mut m, t)?;
    let mut link = best.history;
    let mut edits = vec![];
    while link != NONE {
        let (index, prior) = history[link];
        edits.push(index);
        link = prior;
    }
    edits.reverse();
    Ok(Allocation {
        edits,
        cost: best.cost as usize,
        visits: m.visits,
    })
}

#[derive(Default)]
pub struct Counts {
    pub anchors: usize,
    pub alternatives: usize,
    pub retained: usize,
    pub visits: usize,
    pub rank_changes: usize,
    pub cost: usize,
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"anchors":self.anchors,"alternatives":self.alternatives,"retained":self.retained,
            "state_visits":self.visits,"rank_changes":self.rank_changes,"frontier_cost":self.cost,
            "expanded":self.work.expanded,"generated":self.work.generated,
            "limited_layers":self.work.limited})
    }
}
impl Prices {
    /// Compose independent windows and their global assignments. Compare
    /// the fixed-reader DP's result to the complete pooled min-cost flow.
    /// Optional raw and arithmetic reassignment follows this comparison.
    pub fn frontier(
        &self,
        t: &Trace<'_>,
        c: Options,
        starts: &[usize],
        ties: bool,
    ) -> Result<(Option<Hit>, Counts), String> {
        self.frontier_with(t, c, starts, ties, 1)
    }
    /// Include ordinary price-guided alternatives (1), cheap merged
    /// tiers (2), and/or dear merged tiers (4) in the same assignment.
    /// Also set bit 8 to account for the configured reader flexibility
    /// within the dynamic program, before selecting the alternatives.
    /// Bit 16 adds transfers and last-use copy elision between tiers.
    /// Bit 32 rebuilds all paired copies after selecting a schedule.
    /// Bit 64 replaces the base assignment with a joint solve for
    /// paired copies, forks and competing schedules. It is separate
    /// from bits 8, 16 and 32. Reader reassignment can still follow.
    /// Bit 128 does the same on tiers 1, 2 and max(3, upper tier).
    pub fn frontier_with(
        &self,
        t: &Trace<'_>,
        c: Options,
        starts: &[usize],
        ties: bool,
        bases: usize,
    ) -> Result<(Option<Hit>, Counts), String> {
        let triple = bases & 128 != 0;
        let last = self.tier[1].max(3);
        let composed = bases & 192 != 0;
        if composed {
            if bases & 56 != 0 || bases & 192 == 192 {
                return Err("joint forks use bases 65..71 or 129..135".into());
            }
            if triple && (self.tier[0] > 2 || last > 4) {
                return Err("triple forks require a proposal pair inside 1/2/3 or 1/2/4".into());
            }
        } else {
            Machine::new(self.tier)?;
        }
        let mut starts = starts.to_vec();
        starts.sort_unstable();
        starts.dedup();
        let flexible = bases & 8 != 0;
        let relays = bases & 16 != 0;
        let (patches, index, stats) = pools::candidates(self, t, c, &starts, bases & !248)?;
        let mut work = Counts {
            anchors: starts.len(),
            work: stats,
            ..Default::default()
        };
        let policy = if flexible { c.mask } else { 0 };
        let candidates = patches.iter().collect::<Vec<_>>();
        let (plan, rejected) = if triple {
            forks::triple::select(t, last, &candidates, c.cfg.seed)?
        } else if composed {
            forks::select(t, self.tier, &candidates, c.cfg.seed)?
        } else {
            (
                execute(t, self.tier, &candidates, c.cfg.seed, policy, relays)?,
                0,
            )
        };
        work.alternatives = patches.len();
        work.visits = plan.visits;
        work.cost = plan.cost;
        work.retained = plan.edits.len();
        work.rank_changes = plan.edits.iter().filter(|&&i| index[i][1] > 0).count();
        let chosen = plan.edits.iter().map(|&i| &patches[i]).collect::<Vec<_>>();
        let mut q = replay::assemble_verified_graph(t.p, chosen)?;
        let [a, b] = self.tier;
        let nominal = q.score();
        let switched = flow::pooled::assign(&mut q, a, b, c.cfg.seed, c.mask & 3)?;
        let bill = q.verify()?;
        if !flexible && !relays && !composed && bill != plan.cost || bill < plan.cost {
            return Err(format!("frontier cost mismatch {} vs {}", plan.cost, bill));
        }
        let mut moves = [0usize; 2];
        let mut rebuilt = Value::Null;
        if composed {
            let copies = if triple {
                forks::triple::assign(&Trace::new(&q)?, last, true)?
            } else {
                forks::assign(&Trace::new(&q)?, self.tier, true)?
            };
            rebuilt = copies.json();
            rebuilt["incompatible"] = json!(rejected);
            if triple {
                rebuilt["tiers"] = json!([1, 2, last]);
            }
            q = copies.program;
            if q.score() != plan.cost {
                return Err(format!(
                    "composed fork price mismatch {} vs {}",
                    plan.cost,
                    q.score()
                ));
            }
        } else if relays && bill > plan.cost {
            let result = relay::assign(&Trace::new(&q)?, self.tier, policy)?;
            moves = [result.inserted, result.omitted];
            q = result.program;
            if q.score() != plan.cost {
                return Err(format!(
                    "relay assignment mismatch {} vs {}",
                    plan.cost,
                    q.score()
                ));
            }
        }
        if c.mask & 12 != 0 {
            let previous = q.score();
            self.assign(&mut q, c)?;
            if q.verify()? > previous {
                return Err("frontier reassignment increased the bill".into());
            }
        }
        if flexible && !relays && q.score() != plan.cost {
            return Err(format!(
                "flexible frontier cost mismatch {} vs {}",
                plan.cost,
                q.score()
            ));
        }
        if bases & 32 != 0 {
            let copies = forks::assign(&Trace::new(&q)?, self.tier, true)?;
            rebuilt = copies.json();
            q = copies.program;
        }
        if q == *t.p || q.score() + usize::from(!ties) > t.p.score() {
            return Ok((None, work));
        }
        let selected = plan
            .edits
            .iter()
            .map(|&i| {
                let [at, rank, kind] = index[i];
                let p = &patches[i];
                (at, rank, p.lo, p.hi, p.gain, kind)
            })
            .collect::<Vec<_>>();
        let mut details = json!({"windows":selected,"pair":self.tier,"nominal":nominal,
            "fixed_cost":bill,"switched":switched,"score":q.score()});
        if bases & 32 != 0 || composed {
            details["forks"] = rebuilt;
        }
        if relays {
            details["transfers"] = json!({"inserted":moves[0],"omitted":moves[1],"cost":plan.cost});
        }
        Ok((
            Some(Hit {
                program: q,
                details,
                isolated: vec![],
            }),
            work,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{reserve::JOINT_BOUND, timing, Config, VARIED};
    pub(super) fn program() -> sutro16::Program {
        sutro16::Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap()
    }

    #[test]
    fn joint_forks_match_rebuilt_schedules_and_exhaustive_subsets() {
        let p = program();
        let t = Trace::new(&p)
            .unwrap()
            .with_delay(1)
            .with_forks(true)
            .with_late_exports(true);
        for pair in (2..crate::T).map(|b| [1, b]).chain([[2, 3], [2, 4]]) {
            let (plan, rejected) = forks::select(&t, pair, &[], 17).unwrap();
            let rebuilt = forks::assign(&t, pair, true).unwrap();
            assert_eq!(rejected, 0);
            assert_eq!(plan.cost, rebuilt.program.verify().unwrap());
        }
        assert!(forks::select(&t, [3, 4], &[], 17).is_err());
        let c = Options {
            width: 6,
            scale: 15,
            slack: 1,
            completions: 8,
            mask: 0,
            radius: 0,
            cfg: Config {
                seed: 1635401,
                width: 180,
                span: 0,
                extra: 2,
                mode: VARIED
                    | timing::POOL_OUTPUTS
                    | timing::BOUNDARY_COPIES
                    | JOINT_BOUND
                    | timing::sum_relays(1),
                ..Default::default()
            },
        };
        for ([a, b], at) in [([1, 2], 1243), ([1, 3], 2800), ([2, 3], 715)] {
            let prices = Prices::new(&p, a, b).unwrap();
            let mut candidates = vec![];
            for start in [at, at + 1, at + 7, at + 10, at + 16] {
                let (alternatives, _) = prices.alternatives(&t, start, c).unwrap();
                for patch in alternatives {
                    if forks::select(&t, [a, b], &[&patch], 17).unwrap().1 == 0 {
                        candidates.push(patch);
                        break;
                    }
                }
            }
            let patches = candidates.iter().collect::<Vec<_>>();
            assert!(patches.len() >= 3);
            let (plan, rejected) = forks::select(&t, [a, b], &patches, 17).unwrap();
            assert_eq!(rejected, 0);
            let solve = |subset| {
                let q = prices.recover(&p, subset, c).unwrap();
                let trace = Trace::new(&q).unwrap();
                forks::assign(&trace, [a, b], true)
                    .unwrap()
                    .program
                    .verify()
                    .unwrap()
            };
            let mut min = usize::MAX;
            let mut tested = 0;
            for bits in 0..1 << patches.len() {
                let subset = patches
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &patch)| (bits & (1usize << i) != 0).then_some(patch))
                    .collect::<Vec<_>>();
                if subset.windows(2).any(|s| s[0].hi > s[1].lo) {
                    continue;
                }
                min = min.min(solve(subset));
                tested += 1;
            }
            assert!(tested > patches.len() + 1);
            assert_eq!(plan.cost, min);
            assert_eq!(solve(plan.edits.iter().map(|&i| patches[i]).collect()), min);
        }
    }
    #[test]
    fn unchanged_frontiers_match_independent_global_flows() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        for [a, b] in [[1, 2], [1, 3], [1, 4], [1, 5], [2, 3], [2, 4]] {
            let result = select(&t, [a, b], &[], 20).unwrap();
            let mut q = p.clone();
            flow::pooled::assign(&mut q, a, b, 20, 0).unwrap();
            assert!(result.edits.is_empty());
            assert_eq!(result.cost, q.verify().unwrap());
        }
        assert!(select(&t, [0, 3], &[], 1).is_err());
        assert!(select(&t, [5, 6], &[], 1).is_err());
    }
    #[test]
    fn compare_every_disjoint_subset_of_competing_schedules() {
        let p = program();
        let t = Trace::new(&p)
            .unwrap()
            .with_delay(1)
            .with_forks(true)
            .with_late_exports(true);
        let c = Options {
            width: 5,
            scale: 0,
            slack: 1,
            completions: 4,
            mask: 0,
            radius: 0,
            cfg: Config {
                seed: 1635401,
                width: 180,
                span: 0,
                extra: 3,
                mode: VARIED
                    | timing::POOL_OUTPUTS
                    | timing::BOUNDARY_COPIES
                    | JOINT_BOUND
                    | timing::sum_relays(1),
                ..Default::default()
            },
        };
        for ([a, b], start) in [
            ([1, 2], 485),
            ([1, 3], 2800),
            ([2, 3], 3941),
            ([2, 4], 4032),
        ] {
            let prices = Prices::new(&p, a, b).unwrap();
            let mut patches = vec![];
            for step in 0..16 {
                let at = start + (step / 2) * 6 + step % 2;
                let (alternatives, _) = prices.alternatives(&t, at, c).unwrap();
                patches.extend(alternatives.into_iter().take(1));
                if patches.len() == 6 {
                    break;
                }
            }
            assert!(patches.len() >= 3);
            let patches = patches.iter().collect::<Vec<_>>();
            for mask in [0, 4, 8] {
                let c = Options { mask, ..c };
                let result = select_readers(&t, [a, b], &patches, 17, mask).unwrap();
                let mut minimum = usize::MAX;
                let mut tested = 0;
                for set in 0..1 << patches.len() {
                    let subset = patches
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &q)| (set & (1usize << i) != 0).then_some(q))
                        .collect::<Vec<_>>();
                    if subset.windows(2).any(|s| s[0].hi > s[1].lo) {
                        continue;
                    }
                    let candidate = prices.recover(&p, subset, c).unwrap();
                    minimum = minimum.min(candidate.score());
                    tested += 1
                }
                assert!(tested > patches.len() + 1);
                assert_eq!(result.cost, minimum);
                let selected = result.edits.iter().map(|&i| patches[i]).collect::<Vec<_>>();
                assert_eq!(prices.recover(&p, selected, c).unwrap().score(), minimum);
            }
        }
    }
}
