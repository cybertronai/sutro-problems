//! Schedule a prescribed local increase, then reassign prices on the
//! resulting lifetimes. The two-tier pass reaches a pairwise fixed point.
//! Optional coupled cycles consider some transitions that it cannot see.
//! Each trial starts from the original schedule. No unpaid trial leaves here.
use super::Hit;
use crate::{apply, solve_at, triple, Config, Patch, Stats, Trace};
use serde_json::{json, Value};
use sutro16::{flow, sha256, Program};

#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub width: usize,
    pub debt: i32,
    pub cfg: Config,
    /// Reconsider all tier pairs separated by at most this many tiers.
    pub distance: usize,
    pub groups: &'a [[usize; 3]],
    pub triple: triple::Options,
    /// Return the first changed graph satisfying the acceptance threshold.
    pub first: bool,
}
impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            width: 5,
            debt: 1,
            cfg: Config::default(),
            distance: 2,
            groups: &[],
            triple: triple::Options::default(),
            first: false,
        }
    }
}

#[derive(Default)]
pub struct Counts {
    pub anchors: usize,
    pub installed: usize,
    pub pairs: usize,
    pub cycles: usize,
    pub tests: usize,
    pub triples: usize,
    pub undone: usize,
    pub ties: usize,
    pub strict: usize,
    pub groups: usize,
    pub retained: usize,
    pub local: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"anchors":self.anchors,"installed":self.installed,
           "pairs":self.pairs,"cycles":self.cycles,"triple_tests":self.tests,
           "coupled":self.triples,"undone":self.undone,"ties":self.ties,"strict":self.strict,
           "groups":self.groups,"retained":self.retained,
           "expanded":self.local.expanded,"generated":self.local.generated,
           "limited_layers":self.local.limited})
    }
}

fn validate(c: Options<'_>) -> Result<(), String> {
    if !(2..=32).contains(&c.width)
        || !(0..=4).contains(&c.debt)
        || !(-4..=0).contains(&c.cfg.extra)
        || !(1..=30).contains(&c.distance)
    {
        return Err("invalid schedule repricing settings".into());
    }
    Ok(())
}
fn propose(
    t: &Trace<'_>,
    c: Options<'_>,
    n: &mut Counts,
    a: usize,
    floor: usize,
) -> Result<Option<Patch>, String> {
    if a > t.mul.len() - c.width {
        return Ok(None);
    }
    let Some(f) = t.extract_with(a, a + c.width, c.cfg.mode) else {
        return Ok(None);
    };
    if f.lo < floor {
        return Ok(None);
    }
    n.anchors += 1;
    let (patch, stats) = solve_at(
        &f,
        Config {
            extra: c.debt,
            ..c.cfg
        },
    )?;
    n.local.add(stats);
    if let Some(p) = &patch {
        if p.gain != -c.debt {
            return Err("scheduled increase mismatch".into());
        }
        n.installed += 1;
    }
    Ok(patch)
}
struct Settlement {
    pairs: flow::FlowStats,
    coupled: Value,
    flips: usize,
}
fn settle(q: &mut Program, c: Options<'_>, n: &mut Counts) -> Result<Settlement, String> {
    let pairs = flow::improve(q, 1, 31, c.distance)?;
    n.pairs += pairs.pairs;
    n.cycles += pairs.cycles;
    let mut coupled = Value::Null;
    let mut flips = pairs.edits.iter().map(|v| v.2).sum::<usize>();
    if !c.groups.is_empty() {
        let (hit, seen) = triple::sweep(&Trace::new(q)?, c.triple, c.groups)?;
        n.tests += seen.triples;
        if let Some(h) = hit {
            n.triples += 1;
            coupled = h.details;
            flips += coupled["changes"].as_array().map_or(0, Vec::len);
            *q = h.program;
        }
    }
    Ok(Settlement {
        pairs,
        coupled,
        flips,
    })
}
pub fn sweep(
    t: &Trace<'_>,
    c: Options<'_>,
    starts: &[usize],
) -> Result<(Option<Hit>, Counts), String> {
    validate(c)?;
    let mut n = Counts::default();
    let mut winner = None;
    let mut best = (-c.cfg.extra, 0usize);
    let initial = t.p.score();
    for &a in starts {
        let Some(patch) = propose(t, c, &mut n, a, 0)? else {
            continue;
        };
        let mut q = apply(t.p, vec![&patch])?;
        let Settlement {
            pairs: ordinary,
            coupled,
            flips,
        } = settle(&mut q, c, &mut n)?;
        let gain = initial as i32 - q.score() as i32;
        if gain < 0 {
            continue;
        }
        if q == *t.p {
            n.undone += 1;
            continue;
        }
        n.ties += usize::from(gain == 0);
        n.strict += usize::from(gain > 0);
        let inversions = patch.order.windows(2).filter(|s| s[1] < s[0]).count();
        let rank = (gain, 1 + flips + 4 * inversions);
        if rank <= best {
            continue;
        }
        best = rank;
        let details = json!({"start":a,"first":[patch.lo,patch.hi],"debt":c.debt,
           "gain":gain,"pairs":ordinary.edits,"coupled":coupled,"order":patch.order});
        let mut isolated = vec![];
        if gain > 0 {
            let mut item = details.clone();
            item["isolated"] = json!(sha256(&q.emit()?));
            item["score"] = json!(q.score());
            isolated.push((item, q.clone()));
        }
        winner = Some(Hit {
            program: q,
            details,
            isolated,
        });
        if c.first {
            break;
        }
    }
    n.retained = usize::from(winner.is_some());
    Ok((winner, n))
}

#[derive(Default)]
struct Group {
    anchors: Vec<usize>,
    variables: Vec<usize>,
    instructions: Vec<usize>,
    end: usize,
    gain: i32,
}
impl Group {
    fn detail(&self, positions: &[usize], before: &Program, after: &Program) -> Value {
        let changes = self
            .variables
            .iter()
            .map(|&v| [v, before.tiers[v], after.tiers[v]])
            .collect::<Vec<_>>();
        let starts = self
            .anchors
            .iter()
            .map(|&a| positions[a])
            .collect::<Vec<_>>();
        let mut row = json!({"starts":starts,"gain":self.gain,"changes":changes});
        if !self.instructions.is_empty() {
            row["rebound"] = json!(self.instructions);
        }
        row
    }
}
/// Build interval components on the intermediate clock. A group's
/// changed assignments cannot affect another group's lifetimes. Include
/// inputs read only by a reverse patch and all live-through variables.
fn components(before: &Program, after: &Program, reverse: &[Patch]) -> Vec<Group> {
    let mut life = before.lives();
    let mut intervals = vec![];
    for (i, p) in reverse.iter().enumerate() {
        for v in p.outer_sources() {
            life[v].1 = life[v].1.max(p.hi);
        }
        intervals.push((p.lo + 1, p.hi, i));
    }
    for (v, &(a, b, _)) in life.iter().enumerate() {
        if before.tiers[v] != after.tiers[v] {
            intervals.push((a, b, reverse.len() + v));
        }
    }
    let ops = reverse.len() + life.len();
    if before.ops != after.ops {
        let after_life = after.lives();
        for (i, (a, b)) in before.ops.iter().zip(&after.ops).enumerate() {
            if a == b {
                continue;
            }
            let mut start = i + 1;
            let mut end = i + 1;
            for (x, y) in [(a.a, b.a), (a.b, b.b)] {
                if x == y {
                    continue;
                }
                for v in [x, y] {
                    start = start.min(life[v].0);
                    end = end.max(life[v].1).max(after_life[v].1);
                }
            }
            intervals.push((start, end, ops + i));
        }
    }
    intervals.sort_unstable();
    let mut out: Vec<Group> = vec![];
    for (a, b, i) in intervals {
        if out.last().is_none_or(|g| g.end < a) {
            out.push(Group::default());
        }
        let g = out.last_mut().unwrap();
        g.end = g.end.max(b);
        if i < reverse.len() {
            g.anchors.push(i);
            g.gain -= reverse[i].gain;
        } else if i >= ops {
            let at = i - ops;
            g.instructions.push(at);
            let bill = |u: sutro16::Op| {
                after.tiers[u.a] as i32
                    + if u.code == sutro16::Code::Copy {
                        0
                    } else {
                        after.tiers[u.b] as i32
                    }
            };
            g.gain += bill(before.ops[at]) - bill(after.ops[at]);
        } else {
            let v = i - reverse.len();
            g.variables.push(v);
            g.gain += (before.tiers[v] as i32 - after.tiers[v] as i32) * life[v].2 as i32;
        }
    }
    out
}
fn commit(
    before: &Program,
    after: &Program,
    reverse: &[Patch],
    kept: &[&Group],
    source: usize,
) -> Result<Program, String> {
    let mut q = before.clone();
    let mut undo = reverse.iter().map(Some).collect::<Vec<_>>();
    let mut gain = 0;
    for g in kept {
        for &v in &g.variables {
            q.tiers[v] = after.tiers[v];
        }
        for &i in &g.instructions {
            q.ops[i] = after.ops[i]
        }
        for &i in &g.anchors {
            undo[i] = None;
        }
        gain += g.gain;
    }
    let result = apply(&q, undo.into_iter().flatten().collect())?;
    if result.score() as i32 + gain != source as i32 {
        return Err("retained component cost mismatch".into());
    }
    Ok(result)
}
/// Batch disjoint schedules into one pairwise fixed point and one
/// optional triple. Retain all independent groups that repay their
/// charges. The first-hit setting of the sequential sweep is ignored.
pub fn batch(
    t: &Trace<'_>,
    c: Options<'_>,
    starts: &[usize],
    gap: usize,
) -> Result<(Option<Hit>, Counts), String> {
    validate(c)?;
    let mut starts = starts.to_vec();
    starts.sort_unstable();
    starts.dedup();
    let mut n = Counts::default();
    let mut positions = vec![];
    let mut edits = vec![];
    let (mut begin, mut floor) = (0, 0);
    for a in starts {
        if a < begin {
            continue;
        }
        let Some(patch) = propose(t, c, &mut n, a, floor)? else {
            continue;
        };
        floor = patch.hi;
        begin = (a + c.width).saturating_add(gap);
        edits.push(patch);
        positions.push(a);
    }
    if edits.is_empty() {
        return Ok((None, n));
    }
    let middle = apply(t.p, edits.iter().collect())?;
    let reverse = crate::replay::inverses(t.p, &edits)?;
    let mut settled = middle.clone();
    settle(&mut settled, c, &mut n)?;
    select(t, -c.cfg.extra, &positions, &middle, &settled, &reverse, n)
}
/// Separate independently reversible groups after a single whole-graph
/// price pass. Reassigned reads join both the old and new lifetimes.
pub(crate) fn select(
    t: &Trace<'_>,
    threshold: i32,
    positions: &[usize],
    middle: &Program,
    settled: &Program,
    reverse: &[Patch],
    mut n: Counts,
) -> Result<(Option<Hit>, Counts), String> {
    if settled.outputs != middle.outputs || settled.ops.len() != middle.ops.len() {
        return Err("unsupported change to a component's exterior".into());
    }
    let groups = components(middle, settled, reverse);
    n.groups = groups.len();
    let source = t.p.score();
    let computed = groups.iter().map(|g| g.gain).sum::<i32>();
    if computed + settled.score() as i32 != source as i32 {
        return Err("component cost mismatch".into());
    }
    let kept = groups
        .iter()
        .filter(|g| !g.anchors.is_empty() && g.gain >= threshold)
        .collect::<Vec<_>>();
    if kept.is_empty() {
        return Ok((None, n));
    }
    let program = commit(middle, settled, reverse, &kept, source)?;
    if program == *t.p {
        n.undone += 1;
        return Ok((None, n));
    }
    let mut isolated = vec![];
    let mut rows = vec![];
    for g in kept {
        n.retained += g.anchors.len();
        let mut item = g.detail(positions, middle, settled);
        if g.gain > 0 {
            n.strict += 1;
            let single = commit(middle, settled, reverse, &[g], source)?;
            item["isolated"] = json!(sha256(&single.emit()?));
            item["score"] = json!(single.score());
            isolated.push((item.clone(), single));
        } else {
            n.ties += 1;
        }
        rows.push(item);
    }
    Ok((
        Some(Hit {
            program,
            isolated,
            details: Value::Array(rows),
        }),
        n,
    ))
}
