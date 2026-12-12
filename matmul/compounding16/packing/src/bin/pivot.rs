//! Change which of two inner indices each output uses at each product slot.
//! Keep all 256 reduction trees and the other 14 products per output fixed.
//! For every affected row and column, the original copy times are optional
//! sites. A site can keep either label and choose any offered tier. Compress
//! a replica's life into the gaps between potential reads. Its occupied
//! gaps form a prefix ending with an actual use, so every realized copy
//! pays both its creation read and every downstream consumer.
use highs::{Col, HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Op, Program};
use sutro_copy_search::{Cell, Mt, Room};

const N: usize = 512;
const NONE: usize = usize::MAX;
const SCALE: i64 = 100_000;
// All true read costs are integral. The small secondary objective orders
// ties. A power of two rescales both terms without rounding binary floats.
const DIVISOR: f64 = 256.;

#[derive(Clone, Debug)]
struct Config {
    pair: [usize; 2],
    active: u32,
    radius: usize,
    root: usize,
    min: usize,
    max: usize,
    seed: u64,
    seconds: f64,
    strict: bool,
    neutral: bool,
    locked: bool,
    horizon: usize,
    slack: usize,
    budget: i64,
    add: usize,
    cheap: usize,
    timing: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            pair: [0, 1],
            active: u32::MAX,
            radius: 0,
            root: 0,
            min: 0,
            max: 128,
            seed: 847,
            seconds: 2.,
            strict: false,
            neutral: false,
            locked: false,
            horizon: usize::MAX,
            slack: 31,
            budget: 0,
            add: 0,
            cheap: 5,
            timing: 0,
        }
    }
}
#[derive(Default)]
struct Axis {
    sites: Vec<usize>,
    events: Vec<Event>,
}
#[derive(Clone, Copy, Debug)]
struct Event {
    tick: usize,
    port: usize,
    consumer: usize,
    k: usize,
    output: usize,
}
#[derive(Clone, Copy, Debug)]
struct Read {
    source: usize,
    z: usize,
    edge: Col,
    weight: i64,
    event: Event,
}
/// Check the exact parent witness and every returned assignment against
/// the original, unpresolved inequalities. No floating bound is accepted.
#[derive(Default)]
struct CheckedRows {
    problem: RowProblem,
    parent: Vec<bool>,
    checks: Vec<(i64, i64, usize)>,
    terms: Vec<(usize, i64)>,
}
impl CheckedRows {
    fn add_var(&mut self, cost: i64, original: bool) -> Col {
        let c = self
            .problem
            .add_integer_column(cost as f64 / DIVISOR, 0..=1);
        assert_eq!(self.parent.len(), c.index());
        self.parent.push(original);
        c
    }
    fn add_row(
        &mut self,
        bounds: impl std::ops::RangeBounds<i32>,
        factors: impl IntoIterator<Item = (Col, f64)>,
    ) {
        use std::ops::Bound;
        let low = match bounds.start_bound() {
            Bound::Included(x) => *x as i64,
            Bound::Excluded(x) => *x as i64 + 1,
            Bound::Unbounded => i64::MIN,
        };
        let high = match bounds.end_bound() {
            Bound::Included(x) => *x as i64,
            Bound::Excluded(x) => *x as i64 - 1,
            Bound::Unbounded => i64::MAX,
        };
        self.problem.add_row(
            bounds,
            factors.into_iter().inspect(|(x, w)| {
                assert_eq!(w.fract(), 0.);
                self.terms.push((x.index(), *w as i64));
            }),
        );
        self.checks.push((low, high, self.terms.len()));
    }
    fn check(&self, choice: &[bool]) -> Result<(), String> {
        let mut start = 0;
        for (i, &(l, r, stop)) in self.checks.iter().enumerate() {
            let value = self.terms[start..stop]
                .iter()
                .map(|&(x, w)| if choice[x] { w } else { 0 })
                .sum::<i64>();
            if value < l || value > r {
                return Err(format!("invalid original row {i}: {l} <= {value} <= {r}"));
            }
            start = stop;
        }
        Ok(())
    }
}
#[derive(Default)]
struct Model {
    pb: CheckedRows,
    reads: Vec<Read>,
    flags: Vec<(usize, Col, i64)>,
    life: Vec<Vec<(usize, Col, bool)>>,
    cuts: usize,
}
fn address(r: usize) -> (usize, usize) {
    if r < 256 {
        (r / 16, r % 16)
    } else {
        (16 + r % 16, (r - 256) / 16)
    }
}
fn decode(r: usize, pair: &[usize; 2]) -> Option<(usize, usize)> {
    let (a, k) = address(r);
    pair.iter().position(|&s| s == k).map(|pos| (a, pos))
}
fn active(cfg: &Config, axis: usize) -> bool {
    cfg.active & (1 << axis) != 0
}

struct Scope {
    room: Room,
    axes: [Axis; 32],
    old: i64,
    tags: Vec<u32>,
    lives: Vec<(usize, usize, usize)>,
    axes_by_site: Vec<usize>,
    scale: usize,
}
impl Scope {
    fn new(p: &Program, cfg: &Config) -> Result<Self, String> {
        let mut tags = p.tags()?;
        let raw = |v: usize| (tags[v] >> 31 != 0).then_some((tags[v] & 511) as usize);
        let scale = if cfg.add == 0 { 1 } else { 2 };
        let mut lives = p.lives();
        for (a, b, _) in &mut lives {
            *a *= scale;
            *b *= scale;
        }
        let k = p.tiers.iter().copied().max().ok_or("no tiers")?;
        if k >= 31 {
            return Err("unexpected number of tiers".into());
        }
        let mut room = Room::new(k, (p.ops.len() + 1) * scale);
        let mut axes: [Axis; 32] = std::array::from_fn(|_| Axis::default());
        let mut axes_by_site = vec![NONE; tags.len()];
        let mut old = 0;
        for (v, &(a, b, w)) in lives.iter().enumerate() {
            let z = p.tiers[v];
            if w == 0 {
                return Err("unused operation".into());
            }
            if let Some((axis, _)) = raw(v)
                .and_then(|r| decode(r, &cfg.pair))
                .filter(|&(ax, _)| active(cfg, ax))
            {
                axes[axis].sites.push(v);
                axes_by_site[v] = axis;
                old += (z * w) as i64;
            } else {
                room.change(Cell { a, b, z }, false);
            }
            if v < N {
                continue;
            }
            let op = p.ops[v - N];
            if op.code == Code::Add {
                continue;
            }
            for (port, source) in [op.a, op.b]
                .into_iter()
                .enumerate()
                .take(if op.code == Code::Copy { 1 } else { 2 })
            {
                if let Some((axis, k)) = raw(source)
                    .and_then(|r| decode(r, &cfg.pair))
                    .filter(|&(ax, _)| active(cfg, ax))
                {
                    let output = if op.code == Code::Mul {
                        (tags[v] >> 16) as usize
                    } else {
                        NONE
                    };
                    axes[axis].events.push(Event {
                        tick: a,
                        port,
                        consumer: v,
                        k,
                        output,
                    });
                }
            }
        }
        if cfg.add != 0 {
            // Reserve at most one optional transfer in any gap. Everything
            // else stays on even ticks, so the parent is always representable.
            let mut rng = Mt::native((cfg.seed as u32) ^ 0x4fee2696);
            let mut taken = vec![false; room.n];
            let mut order = (0..32).collect::<Vec<_>>();
            rng.shuffle(&mut order);
            for ax in order {
                let row = &mut axes[ax];
                let mut options = vec![];
                for &e in &row.events {
                    let op = p.ops[e.consumer - N];
                    let v = if e.port == 0 { op.a } else { op.b };
                    let base = p.tiers[v];
                    let mut gaps = vec![];
                    match cfg.timing {
                        0 => gaps.push(e.tick - 1),
                        1 => gaps.push(e.tick + 1),
                        2 => {
                            gaps.push(e.tick - 1);
                            gaps.push(e.tick + 1);
                        }
                        _ => gaps.push(e.tick.saturating_sub(2 * rng.below(9) + 1).max(1)),
                    }
                    for t in gaps {
                        let dest = row.events.iter().find(|r| r.tick > t);
                        if let Some(first) = dest {
                            if let Some(best) =
                                (1..=cfg.cheap.min(room.k)).find(|&z| room.end(z, t) >= first.tick)
                            {
                                let weight = (base as i32 - best as i32).max(0);
                                options.push((
                                    weight + rng.below(12) as i32,
                                    rng.next(),
                                    t,
                                    e.k,
                                    tags[v],
                                ));
                            }
                        }
                    }
                }
                options.sort_unstable_by(|a, b| b.cmp(a));
                let mut used = 0;
                for (_, _, t, label, tag) in options {
                    if used >= cfg.add {
                        break;
                    }
                    if std::mem::replace(&mut taken[t], true) {
                        continue;
                    }
                    let v = tags.len();
                    tags.push(tag);
                    lives.push((t, t + scale * 16, 0));
                    axes_by_site.push(ax);
                    row.sites.push(v);
                    row.events.push(Event {
                        tick: t,
                        port: 0,
                        consumer: v,
                        k: label,
                        output: NONE,
                    });
                    used += 1;
                }
                row.events.sort_unstable_by_key(|e| e.tick)
            }
        }
        Ok(Self {
            room,
            axes,
            old,
            tags,
            lives,
            axes_by_site,
            scale,
        })
    }
}
impl Model {
    fn add_flags(&mut self, cfg: &Config, rng: &mut Mt) -> [Option<Col>; 256] {
        let mut bits = [None; 256];
        for (g, x) in bits.iter_mut().enumerate() {
            if cfg.locked || !active(cfg, g / 16) || !active(cfg, 16 + g % 16) {
                continue;
            }
            let jitter = if cfg.neutral {
                rng.below(31) as i64 - 15
            } else {
                0
            };
            let v = self.pb.add_var(jitter, false);
            *x = Some(v);
            self.flags.push((g, v, jitter));
        }
        if !self.flags.is_empty() {
            self.pb.add_row(
                cfg.min as i32..=cfg.max as i32,
                self.flags.iter().map(|&(_, v, _)| (v, 1.)),
            );
        }
        bits
    }
    fn axis(
        &mut self,
        cfg: &Config,
        s: &Scope,
        p: &Program,
        row: &Axis,
        bits: &[Option<Col>; 256],
        rng: &mut Mt,
    ) -> Result<(), String> {
        if row.sites.is_empty() {
            return Ok(());
        }
        let mut by_event = vec![[Vec::<Col>::new(), Vec::new()]; row.events.len()];
        let mut birth = BTreeMap::<usize, [Vec<Col>; 2]>::new();
        for &v in &row.sites {
            let z0 = p.tiers.get(v).copied().unwrap_or(0);
            let born = s.lives[v].0;
            let label = decode((s.tags[v] & 511) as usize, &cfg.pair).unwrap().1;
            let radius = if v < N { cfg.root } else { cfg.radius };
            let mut sites = (z0.saturating_sub(radius).max(1)..=(z0 + radius).min(s.room.k))
                .collect::<Vec<_>>();
            if z0 == 0 {
                sites = (1..=cfg.cheap.min(s.room.k)).collect();
            } else if v < N && !cfg.locked {
                sites.push(p.tiers[row.sites[0]]);
                sites.push(p.tiers[row.sites[1]]);
                sites.sort_unstable();
                sites.dedup()
            }
            let start = row.events.partition_point(|e| e.tick <= born);
            let labels = birth.entry(v).or_default();
            for z in sites {
                let until = s.room.end(z, born).min(
                    s.lives[v]
                        .1
                        .saturating_add(cfg.horizon.saturating_mul(s.scale)),
                );
                let stop = row.events.partition_point(|e| e.tick <= until);
                if stop <= start {
                    continue;
                }
                for (k, options) in labels.iter_mut().enumerate() {
                    if (v < N || cfg.locked) && k != label {
                        continue;
                    }
                    let mut after = None;
                    for i in (start..stop).rev() {
                        let event = row.events[i];
                        let source = p.ops.get(event.consumer - N).map_or(NONE, |op| {
                            if event.port == 0 {
                                op.a
                            } else {
                                op.b
                            }
                        });
                        let base = p.tiers.get(source).copied().unwrap_or(31);
                        if z > base + cfg.slack {
                            continue;
                        }
                        if k != event.k
                            && (cfg.locked || event.output != NONE && bits[event.output].is_none())
                        {
                            continue;
                        }
                        let noise = if cfg.neutral {
                            rng.below(17) as i64 - 8
                        } else {
                            0
                        };
                        let weight = z as i64 * SCALE + noise;
                        let edge = self
                            .pb
                            .add_var(weight, source == v && k == event.k && z == z0);
                        by_event[i][k].push(edge);
                        self.reads.push(Read {
                            source: v,
                            z,
                            edge,
                            weight,
                            event,
                        });
                        // Store the occupancy of [previous tick, read). For the
                        // last possible read this equals the use indicator.
                        let used = if let Some((live_next, t)) = after {
                            self.life[z].push((event.tick, live_next, true));
                            self.life[z].push((t, live_next, false));
                            let live = self
                                .pb
                                .add_var(0, k == label && z == z0 && event.tick <= s.lives[v].1);
                            self.pb.add_row(0.., [(live, 1.), (edge, -1.)]);
                            self.pb.add_row(0.., [(live, 1.), (live_next, -1.)]);
                            self.pb
                                .add_row(..=0, [(live, 1.), (edge, -1.), (live_next, -1.)]);
                            live
                        } else {
                            edge
                        };
                        after = Some((used, event.tick));
                    }
                    if let Some((live, t)) = after {
                        self.life[z].push((born, live, true));
                        self.life[z].push((t, live, false));
                        options.push(live)
                    }
                }
            }
            if v < N {
                self.pb
                    .add_row(1..=1, labels.iter().flatten().map(|&c| (c, 1.)));
            } else {
                self.pb
                    .add_row(..=1, labels.iter().flatten().map(|&c| (c, 1.)));
            }
        }
        for (&event, choices) in row.events.iter().zip(by_event) {
            for (k, list) in choices.into_iter().enumerate() {
                let mut terms = list.into_iter().map(|x| (x, 1.)).collect::<Vec<_>>();
                let want = if event.output == NONE {
                    terms.extend(birth[&event.consumer][k].iter().map(|&x| (x, -1.)));
                    0
                } else {
                    if let Some(x) = bits[event.output] {
                        terms.push((x, if event.k == k { 1. } else { -1. }))
                    }
                    i32::from(event.k == k)
                };
                if !terms.is_empty() || want != 0 {
                    self.pb.add_row(want..=want, terms);
                }
            }
        }
        Ok(())
    }
    fn capacity(&mut self, room: &Room) {
        for (z, events) in self.life.iter_mut().enumerate().skip(1) {
            events.sort_unstable_by_key(|&(t, c, b)| (t, b, c.index()));
            let mut active = BTreeMap::new();
            let mut prev = 0;
            for &(t, c, add) in events.iter() {
                if t > prev && !active.is_empty() {
                    let n = active.len();
                    let cap = room.minimum(z, prev, t, n.min(63));
                    if cap < n {
                        self.cuts += 1;
                        self.pb
                            .add_row(..=cap as i32, active.values().map(|&v| (v, 1.)));
                    }
                }
                if add {
                    assert!(active.insert(c.index(), c).is_none())
                } else {
                    assert!(active.remove(&c.index()).is_some())
                }
                prev = t;
            }
            assert!(active.is_empty())
        }
    }
    fn new(p: &Program, cfg: &Config, s: &Scope) -> Result<Self, String> {
        let mut m = Model {
            life: vec![vec![]; s.room.k + 1],
            ..Default::default()
        };
        let mut rng = Mt::native(cfg.seed as u32);
        let bits = m.add_flags(cfg, &mut rng);
        for row in &s.axes {
            m.axis(cfg, s, p, row, &bits, &mut rng)?;
        }
        m.capacity(&s.room);
        let target = s.old + if cfg.strict { -1 } else { cfg.budget };
        m.pb.add_row(
            ..=target as i32,
            m.reads.iter().map(|r| (r.edge, r.z as f64)),
        );
        if !cfg.strict && cfg.min == 0 {
            m.pb.check(&m.pb.parent)
                .map_err(|e| format!("parent {e}"))?;
        }
        Ok(m)
    }
}
fn rebuild(p: &Program, s: &Scope, chosen: &[Read]) -> Result<Program, String> {
    let mut ops = p.ops.clone();
    ops.resize(
        s.tags.len() - N,
        Op {
            code: Code::Copy,
            a: NONE,
            b: NONE,
        },
    );
    let mut index = vec![NONE; s.tags.len()];
    let mut z = p.tiers.clone();
    z.resize(s.tags.len(), 0);
    for (v, k) in s.axes_by_site.iter().enumerate() {
        if *k != NONE {
            z[v] = 0;
        }
    }
    let mut fresh = 0;
    for r in chosen {
        if z[r.source] != 0 && z[r.source] != r.z {
            return Err("ambiguous storage".into());
        }
        z[r.source] = r.z;
        let op = &mut ops[r.event.consumer - N];
        if r.event.port == 0 {
            op.a = r.source;
            if op.code == Code::Copy {
                op.b = r.source
            }
        } else {
            op.b = r.source
        }
        fresh += r.z;
    }
    let mut q = Program {
        ops: vec![],
        outputs: vec![],
        tiers: z[..N].to_vec(),
    };
    if q.tiers.contains(&0) {
        return Err("dropped input".into());
    }
    for (i, v) in index[..N].iter_mut().enumerate() {
        *v = i
    }
    let mut seq = (N..s.tags.len()).collect::<Vec<_>>();
    if s.scale > 1 {
        seq.sort_unstable_by_key(|&v| s.lives[v].0)
    }
    for v in seq {
        let op = ops[v - N];
        if z[v] == 0 {
            assert_eq!(op.code, Code::Copy);
            continue;
        }
        let a = index[op.a];
        let b = index[op.b];
        if a == NONE || b == NONE {
            return Err("missing source".into());
        }
        index[v] = q.tiers.len();
        q.tiers.push(z[v]);
        q.ops.push(Op {
            a,
            b,
            code: op.code,
        })
    }
    for &v in &p.outputs {
        q.outputs.push(index[v]);
    }
    if q.verify()? != p.score() - s.old as usize + fresh {
        return Err("reconstructed score mismatch".into());
    }
    q.addresses()?;
    Ok(q)
}

fn trial(p: &Program, cfg: &Config) -> Result<(Program, Value), String> {
    let presolve = std::env::var_os("SUTRO16_PIVOT_NO_PRESOLVE").is_none();
    match resolve(p, cfg, presolve) {
        Err(e) if presolve => {
            // HiGHS may fail to untransform a solution during presolve.
            // Discard the result and retry the identical unshortened model.
            let (q, mut data) = resolve(p, cfg, false)?;
            data["retry"] = json!(e);
            Ok((q, data))
        }
        v => v,
    }
}
fn resolve(p: &Program, cfg: &Config, presolve: bool) -> Result<(Program, Value), String> {
    let begin = Instant::now();
    let s = Scope::new(p, cfg)?;
    let mut m = Model::new(p, cfg, &s)?;
    let vars = m.pb.problem.num_cols();
    let rows = m.pb.problem.num_rows();
    let mut model = std::mem::take(&mut m.pb.problem).optimise(Sense::Minimise);
    if std::env::var_os("SUTRO16_PIVOT_DEBUG").is_none() {
        model.make_quiet();
    } else {
        model.set_option("output_flag", true);
        model.set_option("log_to_console", true);
    }
    if !presolve {
        model.set_option("presolve", "off");
    }
    model.set_option("threads", 1);
    model.set_option("mip_rel_gap", 0.);
    model.set_option("random_seed", (cfg.seed % 1_000_000) as i32);
    model.set_option("time_limit", cfg.seconds);
    let elapsed = begin.elapsed().as_secs_f64();
    let solved = model.try_solve().map_err(|e| format!("{e:?}"))?;
    if !cfg.strict && cfg.min == 0 && solved.status() == highs::HighsModelStatus::Infeasible {
        return Err("solver rejected a verified feasible witness".into());
    }
    let feasible = solved.primal_solution_status() == HighsSolutionStatus::Feasible;
    let mut stats = json!({"status":format!("{:?}",solved.status()),"feasible":feasible,"setup":elapsed,"presolve":presolve,
           "columns":vars,"rows":rows,"cuts":m.cuts,"old":s.old,"flags":m.flags.len(),"edges":m.reads.len()});
    if !feasible {
        return Ok((p.clone(), stats));
    }
    let sol = solved.get_solution();
    let choice = sol.columns().iter().map(|&v| v > 0.5).collect::<Vec<_>>();
    m.pb.check(&choice)?;
    let picked = m
        .reads
        .iter()
        .copied()
        .filter(|r| sol[r.edge] > 0.5)
        .collect::<Vec<_>>();
    let exchange = m
        .flags
        .iter()
        .filter(|(_, v, _)| sol[*v] > 0.5)
        .copied()
        .collect::<Vec<_>>();
    let objective =
        picked.iter().map(|r| r.weight).sum::<i64>() + exchange.iter().map(|r| r.2).sum::<i64>();
    if (solved.objective_value() * DIVISOR - objective as f64).abs() > 1e-3 {
        return Err(format!(
            "invalid objective {} vs {objective}",
            solved.objective_value() * DIVISOR
        ));
    }
    let actual = picked.iter().map(|r| r.z as i64).sum::<i64>();
    if (actual * SCALE - objective).abs() * 2 >= SCALE {
        return Err("secondary objective overflow".into());
    }
    let q = rebuild(p, &s, &picked)?;
    let tags = q.tags()?;
    let a = s.tags[N..]
        .iter()
        .zip(&p.ops)
        .filter(|(_, op)| op.code == Code::Mul);
    let b = tags[N..]
        .iter()
        .zip(&q.ops)
        .filter(|(_, op)| op.code == Code::Mul);
    let mut flips = [0; 256];
    for ((x, _), (y, _)) in a.zip(b) {
        if x != y {
            assert_eq!(x >> 16, y >> 16);
            flips[(x >> 16) as usize] += 1;
        }
    }
    assert_eq!(exchange.len() * 2, flips.iter().sum::<usize>());
    for &(g, _, _) in &exchange {
        assert_eq!(flips[g], 2)
    }
    stats["swapped"] = json!(exchange.iter().map(|x| x.0).collect::<Vec<_>>());
    stats["new"] = json!(actual);
    let inserted = picked
        .iter()
        .filter(|r| r.event.consumer >= p.tiers.len())
        .count();
    stats["inserted"] = json!(inserted);
    stats["removed"] = json!(p.ops.len() + inserted - q.ops.len());
    stats["moved"] = json!(picked
        .iter()
        .filter(|r| p.tiers.get(r.source).is_some_and(|&z| z != r.z))
        .count());
    Ok((q, stats))
}
fn main() -> Result<(), String> {
    let mut cfg = Config::default();
    let mut args = std::env::args().skip(1);
    let (mut rounds, mut parent, mut fixed, mut submit, mut follow, mut subset, mut skip) =
        (1usize, None, false, false, false, 16usize, 0usize);
    let mut lane = "rust_pivot".to_string();
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--seed" => cfg.seed = read!(),
            "--seconds" => cfg.seconds = read!(),
            "--radius" => cfg.radius = read!(),
            "--root" => cfg.root = read!(),
            "--pair" => {
                cfg.pair = [read!(), read!()];
                fixed = true;
            }
            "--min" => cfg.min = read!(),
            "--max" => cfg.max = read!(),
            "--mask" => cfg.active = read!(),
            "--strict" => cfg.strict = true,
            "--locked" => cfg.locked = true,
            "--neutral" => cfg.neutral = true,
            "--submit" => submit = true,
            "--follow" => follow = true,
            "--rounds" => rounds = read!(),
            "--skip" => skip = read!(),
            "--subset" => subset = read!(),
            "--horizon" => cfg.horizon = read!(),
            "--slack" => cfg.slack = read!(),
            "--budget" => cfg.budget = read!(),
            "--add" => cfg.add = read!(),
            "--cheap" => cfg.cheap = read!(),
            "--timing" => cfg.timing = read!(),
            "--lane" => lane = args.next().ok_or("missing lane")?,
            "--parent" => parent = Some(args.next().ok_or("missing parent")?),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if cfg.pair[0] >= 16
        || cfg.pair[1] >= 16
        || cfg.pair[0] == cfg.pair[1]
        || rounds == 0
        || !(0.001..=600.).contains(&cfg.seconds)
        || cfg.radius > 30
        || cfg.root > 30
        || cfg.add > 60
        || cfg.timing > 3
        || !(1..=30).contains(&cfg.cheap)
        || cfg.slack > 31
        || !(0..=5000).contains(&cfg.budget)
        || cfg.min > cfg.max
        || cfg.max > 256
        || !(1..=16).contains(&subset)
        || !lane.starts_with("rust_")
        || cfg.active == 0
        || (cfg.locked && cfg.min > 0)
    {
        return Err("invalid experiment parameters".into());
    }
    let mut db = Archive::open()?;
    let mut key = if let Some(h) = parent {
        db.identify(&h)?
    } else {
        db.best()?
    };
    let mut body = db.fetch(&key)?;
    let mut p = Program::parse(&body)?;
    let seed = cfg.seed;
    let mut pairs = (0..16)
        .flat_map(|i| (i + 1..16).map(move |j| [i, j]))
        .collect::<Vec<_>>();
    pairs.sort_by_key(|&[a, b]| (a ^ b, a));
    let (mut wins, mut ties, mut unknown) = (0, 0, 0);
    for j in 0..rounds {
        let i = j + skip;
        cfg.seed = seed.wrapping_add(i as u64);
        if !fixed {
            cfg.pair = pairs[i % 120]
        }
        if subset < 16 {
            let mut rng = Mt::native(cfg.seed as u32);
            cfg.active = 0;
            for k in [0, 16] {
                let mut ids = (0..16).collect::<Vec<_>>();
                rng.shuffle(&mut ids);
                for a in &ids[..subset] {
                    cfg.active |= 1 << (k + *a)
                }
            }
        }
        if submit && j % 16 == 0 {
            db.brief(&lane,"active",&format!("Reassign products and optional copies for two inner indices. Tested {j} of {rounds} pairs."),Some(&key))?
        }
        let begin = Instant::now();
        let (q, stats) = trial(&p, &cfg)?;
        let score = q.score();
        let old = p.score();
        let ir = if q == p { body.clone() } else { q.emit()? };
        let sha = sha256(&ir);
        let seconds = begin.elapsed().as_secs_f64();
        let solved = stats["feasible"] == true;
        let modified = q != p;
        if !solved {
            unknown += 1
        } else if score < old {
            wins += 1
        } else if modified && score == old {
            ties += 1
        }
        let mut row = json!({"parent":key,"before":old,"score":score,"sha":sha,"stats":stats,"pair":cfg.pair,
            "mask":cfg.active,"radius":cfg.radius,"root":cfg.root,"min":cfg.min,"max":cfg.max,"horizon":cfg.horizon,
            "slack":cfg.slack,"budget":cfg.budget,"add":cfg.add,"timing":cfg.timing,"cheap":cfg.cheap,"locked":cfg.locked,"strict":cfg.strict,"neutral":cfg.neutral,"seed":cfg.seed,"limit":cfg.seconds,"seconds":seconds});
        if solved {
            if submit {
                let changed = stats["swapped"].as_array().unwrap().len();
                let note=format!("Replan input copies for k={} and {}. Swapped {changed} output pairs, removed {} copies and added {}. Seed {}.",cfg.pair[0],cfg.pair[1],stats["removed"],stats["inserted"],cfg.seed);
                let r = db.submit(&ir, &key, &lane, &note, seconds)?;
                row["seq"] = json!(r.seq);
                row["status"] = json!(r.status);
            } else if db.official(&ir)?["score"] != score {
                return Err("official mismatch".into());
            }
            if follow && score <= old && modified {
                if !submit {
                    return Err("--follow requires --submit".into());
                }
                key = sha;
                body = ir;
                p = q;
            }
        }
        println!("{row}");
    }
    if submit {
        db.brief(&lane,"complete",&format!("Tested {rounds} pairs. {wins} improved, {ties} changed at equal cost and {unknown} returned no solution."),Some(&key))?
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_assignment_survives_extension() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        for (pair, mask, timing) in [
            ([0, 1], u32::MAX, 0),
            ([2, 10], 0x04800801, 1),
            ([8, 15], 0x80432006, 2),
        ] {
            let cfg = Config {
                pair,
                active: mask,
                radius: 1,
                root: 1,
                add: 4,
                horizon: 30,
                slack: 2,
                timing,
                ..Default::default()
            };
            let s = Scope::new(&p, &cfg).unwrap();
            let m = Model::new(&p, &cfg, &s).unwrap();
            m.pb.check(&m.pb.parent).unwrap();
            let chosen = m
                .reads
                .iter()
                .filter(|r| m.pb.parent[r.edge.index()])
                .copied()
                .collect::<Vec<_>>();
            assert_eq!(rebuild(&p, &s, &chosen).unwrap(), p);
            let mut corrupted = m.pb.parent.clone();
            corrupted[chosen[0].edge.index()] = false;
            assert!(m.pb.check(&corrupted).is_err());
        }
    }
    #[test]
    fn restricted_trial_rebuilds_both_objectives() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        for locked in [true, false] {
            let cfg = Config {
                active: 0x40028080,
                radius: 1,
                root: 1,
                horizon: 24,
                slack: 1,
                locked,
                neutral: true,
                seconds: 5.,
                ..Default::default()
            };
            let (q, s) = trial(&p, &cfg).unwrap();
            assert_eq!(s["status"], "Optimal");
            assert!(q.verify().unwrap() <= p.score());
            assert_eq!(
                q.score() as i64 - p.score() as i64,
                s["new"].as_i64().unwrap() - s["old"].as_i64().unwrap()
            );
            if locked {
                assert!(s["swapped"].as_array().unwrap().is_empty())
            }
        }
    }
}
