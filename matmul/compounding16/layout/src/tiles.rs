//! Simultaneous contraction-index permutations across six complete tiles.
//! A given k may use a different physical burst in each rectangle. Three
//! pair matchings for the left operand, and two triple matchings for the
//! right operand, must agree on every rectangle. Reassigning each crossing
//! read and tier also changes the capacity constraints over the full trace.
use crate::prices::{Life, Prices, SCALE};
use highs::{Col, HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use sutro16::{Code, Program};
use sutro_copy_search::{Cell, Room};
const N: usize = 512;
const EMPTY: usize = usize::MAX;
const PARTS: [&[usize]; 5] = [&[0, 5], &[1, 4], &[2, 3], &[0, 1, 2], &[3, 4, 5]];
const ROLES: [std::ops::Range<usize>; 5] = [0..5, 5..10, 10..16, 16..24, 24..32];
fn address(role: usize, k: usize) -> usize {
    if role < 16 {
        16 * role + k
    } else {
        256 + 16 * k + role - 16
    }
}
fn tile(g: usize) -> usize {
    let b = (g / 16 / 5).min(2);
    if g % 16 < 8 {
        b
    } else {
        5 - b
    }
}
#[derive(Clone, Debug)]
pub struct Settings {
    pub seed: usize,
    pub min_tier: usize,
    pub age: usize,
    pub choices: usize,
    pub support: usize,
    pub slack: i32,
    pub routes: usize,
    pub cutoff: i32,
    pub seconds: f64,
    pub strict: bool,
    pub lp: bool,
    pub neutral: bool,
    pub extra: usize,
    pub control: bool,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Port {
    dst: usize,
    source: usize,
}
#[derive(Default)]
struct Segment {
    donors: Vec<usize>,
    ports: Vec<Port>,
    spare: Vec<usize>,
}
pub struct Trace {
    pub p: Program,
    lives: Vec<Life>,
    local: Vec<Life>,
    pieces: Vec<[Segment; 6]>,
    pub prices: Prices,
    room: Room,
}
impl Trace {
    pub fn new(p: Program, prices: Prices, horizon: usize) -> Result<Self, String> {
        let tags = p.tags()?;
        let n = tags.len();
        let mut first = vec![EMPTY; n];
        let lives = p.lives();
        let mut local = lives.clone();
        let mut pieces = (0..N)
            .map(|_| std::array::from_fn(|_| Segment::default()))
            .collect::<Vec<_>>();
        let mut uses = vec![Vec::new(); n];
        for (i, op) in p.ops.iter().enumerate().rev() {
            let v = i + N;
            if op.code == Code::Add {
                continue;
            }
            if op.code == Code::Mul {
                first[v] = tile((tags[v] >> 16) as usize)
            }
            for u in [op.a, op.b] {
                first[u] = first[u].min(first[v]);
                uses[u].push(v);
                if op.code == Code::Copy {
                    break;
                }
            }
        }
        if horizon > 0 {
            // A capture placed far in advance of its first arithmetic use
            // can remain with the earlier rectangle. Redirect its outgoing
            // edge instead of the read that created it.
            let mut start = [[EMPTY; 6]; N];
            for v in 0..n {
                if tags[v] >> 31 == 0 {
                    continue;
                }
                let r = tags[v] as usize & 511;
                for &w in &uses[v] {
                    if p.ops[w - N].code == Code::Mul {
                        start[r][first[w]] = start[r][first[w]].min(w)
                    }
                }
            }
            for v in N..n {
                if tags[v] >> 31 == 0 {
                    continue;
                }
                let r = tags[v] as usize & 511;
                let here = (0..6)
                    .rfind(|&t| start[r][t] <= v + horizon)
                    .unwrap_or(first[r]);
                first[v] = first[v].min(here)
            }
        }
        let mut room = Room::new(prices.table.len() - 1, p.ops.len() + 1);
        for (v, &(a, b, w)) in lives.iter().enumerate() {
            room.change(
                Cell {
                    a,
                    b,
                    z: p.tiers[v],
                },
                false,
            );
            if tags[v] >> 31 == 0 {
                continue;
            }
            let raw = tags[v] as usize & 511;
            let t = first[v];
            if t == EMPTY {
                return Err("no tile uses an input alias".into());
            }
            let mut end = 0;
            let mut fee = 0;
            for &u in &uses[v] {
                if first[u] < t {
                    return Err("capture precedes its provider rectangle".into());
                }
                if first[u] == t {
                    end = end.max(u - N + 1);
                    fee += 1
                } else {
                    pieces[raw][first[u]].ports.push(Port { dst: u, source: v })
                }
            }

            local[v] = (a, end, fee);
            if fee < w {
                pieces[raw][t].donors.push(v)
            } else {
                pieces[raw][t].spare.push(v)
            }
        }
        for g in 0..5 {
            for role in ROLES[g].clone() {
                for k in 0..16 {
                    let v = address(role, k);
                    if first[v] != PARTS[g][0] {
                        return Err("inconsistent input partitions".into());
                    }
                }
            }
        }
        Ok(Self {
            p,
            lives,
            local,
            pieces,
            prices,
            room,
        })
    }
    fn choices(&self, role: usize, ks: &[usize], g: usize, cfg: &Settings) -> Vec<Route> {
        let mut donors = Vec::new();
        let mut stage = Vec::new();
        let mut seen = BTreeSet::new();
        for (j, &k) in ks.iter().enumerate() {
            let segment = &self.pieces[address(role, k)][PARTS[g][j]];
            if !segment.ports.is_empty() {
                let mut options = vec![];
                if segment.ports.iter().all(|p| seen.contains(&p.source)) {
                    options.push(segment.ports.clone())
                }
                for &v in &donors {
                    if segment.ports.iter().any(|p| p.dst <= v) {
                        continue;
                    }
                    let ports = segment
                        .ports
                        .iter()
                        .map(|p| Port {
                            source: v,
                            dst: p.dst,
                        })
                        .collect::<Vec<_>>();
                    if !options.contains(&ports) {
                        options.push(ports)
                    }
                }
                if options.is_empty() {
                    return vec![];
                }
                stage.push((&segment.ports, options))
            }
            donors.extend_from_slice(&segment.donors);
            if cfg.extra > 0 && j + 1 < ks.len() {
                let mut spare = segment.spare.clone();
                spare.sort_unstable_by_key(|&v| {
                    (self.p.tiers[v], std::cmp::Reverse(self.lives[v].1))
                });
                donors.extend(spare.into_iter().take(cfg.extra));
                let v = address(role, k);
                if j == 0 && !donors.contains(&v) {
                    donors.push(v)
                }
            }
            seen.extend(donors.iter().copied());
        }
        if stage.len() > 2 {
            return vec![];
        }
        let mut plans = Vec::new();
        for i in 0..stage.first().map_or(1, |s| s.1.len()) {
            for j in 0..stage.get(1).map_or(1, |s| s.1.len()) {
                let mut life = donors
                    .iter()
                    .map(|&v| (v, self.local[v]))
                    .collect::<Vec<_>>();
                let mut edits = vec![];
                for ((old, options), index) in stage.iter().zip([i, j]) {
                    for (before, after) in old.iter().zip(&options[index]) {
                        let shape = &mut life.iter_mut().find(|q| q.0 == after.source).unwrap().1;
                        shape.1 = shape.1.max(after.dst - N + 1);
                        shape.2 += 1;
                        if before.source != after.source {
                            edits.push((*before, after.source))
                        }
                    }
                }
                if life.iter().any(|a| a.1 .2 == 0) {
                    continue;
                }
                let mut delta = 0;
                life.retain(|&(v, l)| l != self.lives[v]);
                for &(v, l) in &life {
                    delta += self.prices.cheapest(l) - self.prices.cheapest(self.lives[v]);
                }
                let warm = edits.is_empty() && ks.iter().all(|&k| k == ks[0]);
                plans.push(Route {
                    edits,
                    life,
                    delta,
                    warm,
                });
            }
        }
        plans.sort_unstable_by_key(|a| (a.delta, !a.warm, a.edits.len()));
        let mut rank = 0;
        plans.retain(|a| {
            rank += 1;
            a.warm || rank <= cfg.routes
        });
        plans
    }
}
#[derive(Debug)]
struct Route {
    edits: Vec<(Port, usize)>,
    life: Vec<(usize, Life)>,
    delta: i32,
    warm: bool,
}
struct Linear {
    pb: RowProblem,
    cols: Vec<Col>,
    warm: Vec<f64>,
    lp: bool,
    routes: Vec<(usize, Route)>,
    tiers: Vec<(usize, usize, usize, i32)>,
}
impl Linear {
    fn new(lp: bool) -> Self {
        Self {
            pb: RowProblem::new(),
            cols: Vec::new(),
            warm: Vec::new(),
            lp,
            routes: vec![],
            tiers: vec![],
        }
    }
    fn var(&mut self, cost: f64, warm: bool) -> usize {
        let id = self.cols.len();
        self.cols
            .push(self.pb.add_column_with_integrality(cost, 0..=1, !self.lp));
        self.warm.push(f64::from(warm));
        id
    }
    fn equal(&mut self, list: &[usize], target: Option<usize>) {
        let terms = list
            .iter()
            .map(|&i| (self.cols[i], 1.))
            .chain(target.map(|i| (self.cols[i], -1.)));
        let bound = i32::from(target.is_none());
        self.pb.add_row(bound..=bound, terms)
    }
}
type ShapeTable = BTreeMap<usize, BTreeMap<Life, Vec<usize>>>;
struct Board {
    // Permutation matrix from physical slot at t to logical label, fixing
    // the first rectangle to the identity to avoid a 16! global symmetry.
    colors: Vec<Vec<Vec<usize>>>,
    shapes: ShapeTable,
    faces: usize,
    best: [i32; 5],
    negative: usize,
}
impl Board {
    fn new(linear: &mut Linear, n: usize, cfg: &Settings) -> Self {
        let mut colors = vec![vec![vec![EMPTY; n]; n]; 6];
        for group in colors.iter_mut().skip(1) {
            for (i, row) in group.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    let cost = if i == j {
                        0.
                    } else if cfg.neutral {
                        -0.0001
                    } else {
                        0.0001
                    };
                    *x = linear.var(cost, i == j)
                }
                linear.equal(row, None)
            }
            for j in 0..n {
                linear.equal(&group.iter().map(|s| s[j]).collect::<Vec<_>>(), None)
            }
        }
        Self {
            colors,
            shapes: BTreeMap::new(),
            faces: 0,
            best: [0; 5],
            negative: 0,
        }
    }
    fn face(&mut self, f: &Trace, linear: &mut Linear, g: usize, labels: &[usize], cfg: &Settings) {
        let tiles = PARTS[g];
        let n = labels.len();
        let mut positions = vec![vec![vec![]; n]; tiles.len()];
        let mut pairs = BTreeMap::<(usize, usize, usize, usize), Vec<usize>>::new();
        for code in 0..n.pow(tiles.len() as u32) {
            let mut m = code;
            let xs = tiles
                .iter()
                .map(|_| {
                    let x = m % n;
                    m /= n;
                    x
                })
                .collect::<Vec<_>>();
            let warm = xs.iter().all(|&x| x == xs[0]);
            if cfg.control && !warm {
                continue;
            }
            let ks = xs.iter().map(|&x| labels[x]).collect::<Vec<_>>();
            let mut menu = Vec::new();
            let mut delta = 0;
            for role in ROLES[g].clone() {
                let q = f.choices(role, &ks, g, cfg);
                if q.is_empty() {
                    break;
                }
                delta += q[0].delta;
                menu.push(q);
            }
            if menu.len() != ROLES[g].len() || (!warm && delta > cfg.cutoff) {
                continue;
            }
            self.best[g] = self.best[g].min(delta);
            self.negative += usize::from(delta < 0);
            let id = linear.var(0., warm);
            self.faces += 1;
            for (i, &x) in xs.iter().enumerate() {
                positions[i][x].push(id);
                for (j, &y) in xs.iter().enumerate().skip(i + 1) {
                    pairs
                        .entry((tiles[i], tiles[j], x, y))
                        .or_default()
                        .push(id);
                }
            }
            for plans in menu {
                let multiple = plans.len() > 1;
                let mut assigned = Vec::new();
                for q in plans {
                    let active = if multiple { linear.var(0., q.warm) } else { id };
                    for &(v, l) in &q.life {
                        self.shapes
                            .entry(v)
                            .or_default()
                            .entry(l)
                            .or_default()
                            .push(active)
                    }
                    if !q.edits.is_empty() {
                        linear.routes.push((active, q))
                    }
                    assigned.push(active)
                }
                if multiple {
                    linear.equal(&assigned, Some(id))
                }
            }
        }
        for axis in positions {
            for ids in axis {
                linear.equal(&ids, None)
            }
        }
        for (i, &a) in tiles.iter().enumerate() {
            for &b in &tiles[i + 1..] {
                for x in 0..n {
                    for y in 0..n {
                        let pair = pairs.remove(&(a, b, x, y)).unwrap_or_default();
                        if a == 0 {
                            linear.equal(&pair, Some(self.colors[b][y][x]));
                            continue;
                        }
                        // Pair endpoint consistency follows from the three
                        // triangle inequalities on equality indicators.
                        for h in 0..n {
                            let l = linear.cols[self.colors[a][x][h]];
                            let r = linear.cols[self.colors[b][y][h]];
                            for (u, v, w) in [(1., 1., -1.), (-1., 1., 1.), (1., -1., 1.)] {
                                linear.pb.add_row(
                                    ..=1,
                                    [(l, u), (r, v)]
                                        .into_iter()
                                        .chain(pair.iter().map(|&q| (linear.cols[q], w))),
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}
fn tier_choices(f: &Trace, v: usize, l: Life, cap: usize, slack: i32) -> Vec<usize> {
    let baseline = f.lives[v] == l;
    let old = f.p.tiers[v];
    let mut list = (1..f.prices.table.len())
        .map(|z| (f.prices.fee(l, z), z))
        .collect::<Vec<_>>();
    list.sort_unstable();
    let limit = list[0].0 + slack;
    let mut out = list
        .iter()
        .take(cap)
        .take_while(|x| x.0 <= limit)
        .map(|x| x.1)
        .collect::<Vec<_>>();
    if baseline && !out.contains(&old) {
        out.push(old)
    }
    out
}
fn add_tiers(f: &Trace, q: &mut Linear, shapes: &mut ShapeTable, cfg: &Settings) -> (usize, usize) {
    let pre = shapes.len();
    let mut room = f.room.clone();
    if cfg.support > 0 {
        for (v, &l) in f.lives.iter().enumerate() {
            if shapes.contains_key(&v) || f.p.tiers[v] < cfg.min_tier || l.1 - l.0 < cfg.age {
                continue;
            }
            let alternatives = tier_choices(f, v, l, cfg.support, cfg.slack);
            if alternatives.len() > 1 {
                shapes.insert(v, BTreeMap::new());
            }
        }
    }
    let mut changes = vec![Vec::new(); room.k + 1];
    let mut fees = Vec::new();
    for (&v, options) in shapes.iter_mut() {
        let old = f.lives[v];
        let org = f.p.tiers[v];
        room.change(
            Cell {
                a: old.0,
                b: old.1,
                z: org,
            },
            true,
        );
        let width = if options.is_empty() {
            cfg.support
        } else {
            cfg.choices
        };
        options.insert(old, vec![]);
        let mut all = Vec::new();
        for (&l, ids) in options {
            let (a, b, w) = l;
            let mut local = Vec::new();
            for z in tier_choices(f, v, l, width, cfg.slack) {
                let fee = (w * z) as i32 - (org * old.2) as i32;
                let warm = old == l && org == z;
                let id = q.var(fee as f64 + if warm { 0. } else { 0.000001 }, warm);
                q.tiers.push((id, v, z, fee));
                if fee != 0 {
                    fees.push((id, fee))
                }
                changes[z].push((a, id, true));
                changes[z].push((b, id, false));
                all.push(id);
                local.push(id)
            }
            if l != old {
                q.pb.add_row(
                    0..=0,
                    local
                        .iter()
                        .map(|&i| (q.cols[i], 1.))
                        .chain(ids.iter().map(|&i| (q.cols[i], -1.))),
                )
            }
        }
        q.equal(&all, None)
    }
    for (z, events) in changes.iter_mut().enumerate().skip(1) {
        events.sort_unstable();
        let mut active = BTreeSet::new();
        for (i, &(t, id, incoming)) in events.iter().enumerate() {
            if incoming {
                active.insert(id);
            } else {
                active.remove(&id);
            }
            let Some(&(next, _, _)) = events.get(i + 1) else {
                break;
            };
            if next == t || active.is_empty() {
                continue;
            }
            let cap = room.minimum(z, t, next, active.len().min(63));
            if cap < active.len() {
                q.pb.add_row(..=cap as i32, active.iter().map(|&j| (q.cols[j], 1.)))
            }
        }
    }
    if cfg.strict {
        q.pb.add_row(..=-1, fees.iter().map(|&(i, d)| (q.cols[i], d as f64)))
    }
    (pre, shapes.len() - pre)
}
pub fn search(
    f: &Trace,
    labels: &[usize],
    cfg: &Settings,
) -> Result<(Option<Program>, Value), String> {
    let start = Instant::now();
    if labels.len() < 2
        || labels.len() > 16
        || labels.iter().any(|&v| v > 15)
        || labels.iter().collect::<BTreeSet<_>>().len() != labels.len()
    {
        return Err("expected 2..16 distinct contraction labels".into());
    }
    let mut model = Linear::new(cfg.lp);
    let mut board = Board::new(&mut model, labels.len(), cfg);
    for g in 0..5 {
        board.face(f, &mut model, g, labels, cfg)
    }
    let (active, support) = add_tiers(f, &mut model, &mut board.shapes, cfg);
    let rows = model.pb.num_rows();
    let mut h = model
        .pb
        .try_optimise(Sense::Minimise)
        .map_err(|e| format!("HiGHS model {e:?}"))?;
    h.make_quiet();
    h.set_option("threads", 1);
    h.set_option("random_seed", (cfg.seed % 1_000_000) as i32);
    h.set_option("mip_rel_gap", 0.);
    h.set_option("time_limit", cfg.seconds);
    if !cfg.lp && !cfg.strict {
        h.set_solution(Some(&model.warm), None, None, None)
    }
    let packed = start.elapsed().as_secs_f64();
    let solved = h.try_solve().map_err(|e| format!("HiGHS solve {e:?}"))?;
    let mut info = json!({"labels":labels,"rows":rows,"active":active,"support":support,"faces":board.faces,"negative":board.negative,
        "best_rents":board.best.map(|v|v as f64/SCALE as f64),"variables":model.cols.len(),"routes":model.routes.len(),
        "setup":packed,"elapsed":start.elapsed().as_secs_f64(),"status":format!("{:?}",solved.status())});
    if solved.primal_solution_status() != HighsSolutionStatus::Feasible {
        return Ok((None, info));
    }
    let sol = solved.get_solution();
    let x = sol.columns();
    let frac = x.iter().filter(|&&v| (v - v.round()).abs() > 1e-6).count();
    let delta = model
        .tiers
        .iter()
        .map(|&(i, _, _, fee)| x[i] * fee as f64)
        .sum::<f64>();
    info["delta"] = json!(delta);
    info["fractional"] = json!(frac);
    if frac > 0 || delta > 0.1 {
        return Ok((None, info));
    }
    let mut p = f.p.clone();
    let mut mapping = [[0usize; 16]; 6];
    for (t, row) in mapping.iter_mut().enumerate() {
        for (k, v) in row.iter_mut().enumerate() {
            *v = k
        }
        if t == 0 {
            continue;
        }
        for (i, &k) in labels.iter().enumerate() {
            let j = board.colors[t][i]
                .iter()
                .position(|&id| x[id] > 0.5)
                .ok_or("missing tile label")?;
            row[k] = labels[j];
        }
    }
    for &(id, v, z, _) in &model.tiers {
        if x[id] > 0.5 {
            p.tiers[v] = z
        }
    }
    let mut redirects = 0;
    for (id, q) in &model.routes {
        if x[*id] < 0.5 {
            continue;
        }
        for &(port, v) in &q.edits {
            let o = &mut p.ops[port.dst - N];
            if o.a == port.source {
                o.a = v;
                if o.code == Code::Copy {
                    o.b = v;
                }
            } else if o.b == port.source {
                o.b = v
            } else {
                return Err("missing tile source".into());
            }
            redirects += 1;
        }
    }
    let mut raw = std::array::from_fn::<_, 512, _>(|i| i);
    for g in 0..5 {
        for role in ROLES[g].clone() {
            for &k in labels {
                let old = address(role, k);
                raw[old] = address(role, mapping[PARTS[g][0]][k]);
            }
        }
    }
    let before = p.tiers[..N].to_vec();
    for v in 0..N {
        p.tiers[raw[v]] = before[v]
    }
    for op in &mut p.ops {
        if op.a < N {
            op.a = raw[op.a]
        }
        if op.b < N {
            op.b = raw[op.b]
        }
    }
    let score = p.verify()?;
    if score as i32 != f.p.score() as i32 + delta.round() as i32 {
        return Err("tile objective mismatch".into());
    }
    p.addresses()?;
    info["redirects"] = json!(redirects);
    info["score"] = json!(score);
    info["permutation"] =
        json!(mapping.map(|row| labels.iter().map(|&k| row[k]).collect::<Vec<_>>()));
    let changes =
        f.p.tags()?
            .iter()
            .zip(p.tags()?)
            .enumerate()
            .filter(|&(v, (&a, b))| v >= N && p.ops[v - N].code == Code::Mul && a != b)
            .count();
    info["products"] = json!(changes);
    Ok((Some(p), info))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn six_tiles_cover_each_input_group_exactly_once_per_neighbor() {
        for g in 0..5 {
            for role in ROLES[g].clone() {
                let visited = (0..16)
                    .map(|other| {
                        tile(if role < 16 {
                            16 * role + other
                        } else {
                            16 * other + role - 16
                        })
                    })
                    .collect::<BTreeSet<_>>();
                assert_eq!(visited.into_iter().collect::<Vec<_>>(), PARTS[g]);
            }
        }
    }

    #[test]
    fn two_label_integer_model_reproduces_feasible_placement() {
        let ir = include_str!("../../seeds/best_62036.ir");
        let p = Program::parse(ir).unwrap();
        let prices = Prices::from_file(
            &sutro16::home().join("seeds/best_62036.certificate.json"),
            &sutro16::sha256(ir),
            &p,
        )
        .unwrap();
        let trace = Trace::new(p, prices, 16).unwrap();
        let cfg = Settings {
            seed: 123,
            min_tier: 1,
            age: 0,
            choices: 3,
            support: 0,
            slack: SCALE / 2,
            routes: 2,
            cutoff: 500 * SCALE,
            seconds: 10.,
            strict: false,
            lp: false,
            neutral: true,
            extra: 0,
            control: false,
        };
        let (candidate, report) = search(&trace, &[4, 5], &cfg).unwrap();
        assert_eq!(report["fractional"], 0);
        let q = candidate.unwrap();
        assert!(q.verify().unwrap() <= 62036);
        q.addresses().unwrap();
    }
}
