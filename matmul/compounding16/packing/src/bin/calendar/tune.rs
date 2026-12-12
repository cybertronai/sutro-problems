//! Optimize nonnegative capacity prices around a hypothetical order.
//! A plan for one input or one output is an affine upper bound on its
//! cheapest fee as a function of the selected prices. Refine the upper
//! envelope with paths returned by exact integer subproblems. Only
//! their sum minus the capacity charges is a lower bound. The floating
//! master never establishes a bound, feasibility or a program score.
use super::*;
use highs::{HighsModelStatus, RowProblem, Sense};
#[path = "refine.rs"]
pub(super) mod refine;
#[path = "reuse.rs"]
mod reuse;
#[path = "window_audit.rs"]
pub(super) mod window_audit;

struct Region {
    dates: Vec<usize>,
    before: Vec<usize>,
    tiers: usize,
}
impl Region {
    fn new(horizon: usize, dates: BTreeSet<usize>, tiers: usize) -> Result<Self, String> {
        if dates.is_empty()
            || tiers == 0
            || dates.len() > 2_000_000 / tiers
            || *dates.last().unwrap() >= horizon
        {
            return Err("invalid price region".into());
        }
        let mut before = vec![0usize; horizon + 1];
        for &t in &dates {
            before[t + 1] = 1;
        }
        for t in 0..horizon {
            before[t + 1] += before[t];
        }
        Ok(Self {
            dates: dates.into_iter().collect(),
            before,
            tiers,
        })
    }
    fn width(&self) -> usize {
        self.dates.len()
    }
    fn len(&self) -> usize {
        self.width() * self.tiers
    }
    fn coord(&self, i: usize) -> (usize, usize) {
        (i / self.width() + 1, self.dates[i % self.width()])
    }
    fn index(&self, z: usize, t: usize) -> Option<usize> {
        if z > 0
            && z <= self.tiers
            && t < self.before.len() - 1
            && self.before[t + 1] != self.before[t]
        {
            Some((z - 1) * self.width() + self.before[t])
        } else {
            None
        }
    }
    fn cost(&self, delta: &[i64]) -> i64 {
        delta
            .iter()
            .enumerate()
            .map(|(i, &d)| (2 * self.coord(i).0 - 1) as i64 * d)
            .sum()
    }
    fn update(&self, book: &Book, delta: &[i64]) -> Result<Book, String> {
        let mut prefix = book.price.prefix.clone();
        let unit = book.price.unit;
        if delta.len() != self.len() {
            return Err("price dimension".into());
        }
        for (z, row) in prefix.iter_mut().enumerate().take(self.tiers + 1).skip(1) {
            let mut add = 0;
            for (t, v) in row.iter_mut().enumerate().skip(self.dates[0] + 1) {
                if let Some(i) = self.index(z, t - 1) {
                    let d = delta[i];
                    if d.unsigned_abs() > unit as u64 * 24
                        || book.price.prefix[z][t] - book.price.prefix[z][t - 1] + d < 0
                    {
                        return Err("invalid rent change".into());
                    }
                    add += d;
                }
                *v += add;
            }
        }
        Ok(Book {
            times: book.times.clone(),
            zero: book.zero.clone(),
            line: relay::Rents::new(&prefix, unit),
            any: unlimited::Rents::new(&prefix, unit),
            price: Prices {
                k: book.price.k,
                unit,
                prefix,
                deduction: book.price.deduction + self.cost(delta),
            },
        })
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Plane {
    base: i64,
    usage: Vec<(usize, usize)>,
    spans: Vec<(usize, usize, usize)>,
}
impl Plane {
    /// Restrict one unchanged schedule to the active prices. No information
    /// about the optimal fee or the first cut is lost by doing this.
    fn project(&self, r: &Region) -> Self {
        let mut counts = vec![0; r.len()];
        for &(z, a, b) in &self.spans {
            if z <= r.tiers {
                let offset = (z - 1) * r.width();
                for n in &mut counts[offset + r.before[a]..offset + r.before[b]] {
                    *n += 1;
                }
            }
        }
        Self {
            base: self.base,
            usage: counts
                .into_iter()
                .enumerate()
                .filter(|&(_, n)| n > 0)
                .collect(),
            spans: vec![],
        }
    }
    fn value(&self, delta: &[i64]) -> i64 {
        self.base
            + self
                .usage
                .iter()
                .map(|&(i, n)| delta[i] * n as i64)
                .sum::<i64>()
    }
}

enum Owner {
    Input(Vec<usize>),
    Output(Dot),
}
impl Owner {
    fn new(book: &Book, pattern: &[i16]) -> Result<Self, String> {
        let at = |t: i16| book.times[t.unsigned_abs() as usize];
        if pattern.len() == 16 {
            Ok(Self::Input(pattern.iter().map(|&t| at(t)).collect()))
        } else {
            if !scan::valid(pattern) {
                return Err("invalid reduction".into());
            }
            let events = pattern
                .iter()
                .map(|&t| Event {
                    time: at(t),
                    product: t > 0,
                    choices: vec![at(t)],
                    paired: false,
                })
                .collect();
            Ok(Self::Output(Dot::spaced(events, book.zero.len() - 1, 2)?))
        }
    }

    fn price(
        &self,
        book: &Book,
        r: &Region,
        delta: &[i64],
        ceiling: Option<i64>,
    ) -> Result<Option<Plane>, String> {
        let mut usage = vec![0usize; r.len()];
        let mut charge = 0i64;
        let mut spans = vec![];
        let mut interval = |a: usize, b: usize, z: usize, count: usize| {
            let p = &book.price.prefix[z];
            if ceiling.is_none() {
                spans.push((z, a, b));
            }
            charge += book.price.unit * (z * count) as i64 + p[b] - p[a];
            if z <= r.tiers {
                let offset = (z - 1) * r.width();
                for n in &mut usage[offset + r.before[a]..offset + r.before[b]] {
                    *n += 1;
                }
            }
        };
        let fee = match self {
            Self::Input(reads) => {
                let upper = ceiling.unwrap_or_else(|| book.line.private(0, reads).fee + 1);
                let best = book.any.price(reads, upper, 1_000_000);
                if best.clipped {
                    return Err("input frontier too large".into());
                }
                if best.cost == upper {
                    if ceiling.is_some() {
                        return Ok(None);
                    }
                    return Err("failed to retrieve first tree".into());
                }
                let mut live = [None; 32];
                live[best.actions[0].source] = Some((0, 0));
                for op in best.actions {
                    let (a, uses) = live[op.source].ok_or("lost tree value")?;
                    if op.last {
                        interval(a, op.time, op.source, uses + 1);
                        live[op.source] = None;
                    } else {
                        live[op.source] = Some((a, uses + 1));
                    }
                    if op.dest > 0 && live[op.dest].replace((op.time, 0)).is_some() {
                        return Err("overlapping tier".into());
                    }
                }
                if live.iter().any(Option::is_some) {
                    return Err("unclosed tree".into());
                }
                best.cost
            }
            Self::Output(dot) => {
                let prices = dot
                    .intervals
                    .iter()
                    .map(|arc| {
                        let p = book.line.private(arc.from, &[arc.until]);
                        (p.fee, p.legs[0].tier)
                    })
                    .collect::<Vec<_>>();
                let best = dot.choose(&prices, &book.zero);
                if ceiling.is_some_and(|c| best.price >= c) {
                    if ceiling != Some(best.price) {
                        return Err("a valid schedule undercut the minimum".into());
                    }
                    return Ok(None);
                }
                for &(arc, _) in &best.intervals {
                    let path = book.line.private(arc.from, &[arc.until]);
                    let mut a = arc.from;
                    for leg in path.legs {
                        let b = leg.through.div_ceil(2);
                        interval(a, b, leg.tier, 1);
                        a = b;
                    }
                    if a != arc.until {
                        return Err("bad partial endpoint".into());
                    }
                }
                best.price
            }
        };
        if charge != fee {
            return Err(format!("cost mismatch {charge} and {fee}"));
        }
        let mut plane = Plane {
            base: fee,
            spans,
            usage: usage
                .into_iter()
                .enumerate()
                .filter(|&(_, n)| n > 0)
                .collect(),
        };
        plane.base -= plane.value(delta) - fee;
        Ok(Some(plane))
    }
}
fn master(
    book: &Book,
    region: &Region,
    planes: &[Vec<Plane>],
    target: i64,
    penalty: f64,
) -> Result<(Vec<i64>, f64), String> {
    let unit = book.price.unit as f64;
    let mut model = RowProblem::default();
    let mut shifts = vec![];
    let mut terms = vec![];
    let baseline = planes.iter().map(|rows| rows[0].base).sum::<i64>() - book.price.deduction;
    let marker = model.add_column(1., ..=((target - baseline) as f64 / unit));
    terms.push((marker, 1.));
    for i in 0..region.len() {
        let (z, t) = region.coord(i);
        let row = &book.price.prefix[z];
        let before = (row[t + 1] - row[t]) as f64 / unit;
        let col = model.add_column(0., -before.min(6.)..=6.);
        let abs = model.add_column(-penalty, 0..);
        model.add_row(..=0, [(col, 1.), (abs, -1.)]);
        model.add_row(..=0, [(col, -1.), (abs, -1.)]);
        terms.push((col, (2 * z - 1) as f64));
        shifts.push(col);
    }
    for rows in planes {
        let col = model.add_column::<f64, _>(0., ..);
        terms.push((col, -1.));
        for row in rows {
            let rhs = (row.base - rows[0].base) as f64 / unit;
            model.add_row(
                ..=rhs,
                std::iter::once((col, 1.))
                    .chain(row.usage.iter().map(|&(i, n)| (shifts[i], -(n as f64)))),
            );
        }
    }
    model.add_row(..=0, terms);
    let mut lp = model.optimise(Sense::Maximise);
    lp.make_quiet();
    lp.set_option("threads", 1);
    lp.set_option("solver", "simplex");
    lp.set_option("dual_feasibility_tolerance", 1e-9);
    let result = lp.try_solve().map_err(|e| format!("master error {e:?}"))?;
    if result.status() != HighsModelStatus::Optimal {
        return Err("master stopped".into());
    }
    let x = result.get_solution();
    let delta = shifts
        .into_iter()
        .enumerate()
        .map(|(i, col)| {
            let (z, t) = region.coord(i);
            let row = &book.price.prefix[z];
            ((x.columns()[col.index()] * unit).round() as i64).max(row[t] - row[t + 1])
        })
        .collect();
    Ok((delta, x.columns()[marker.index()] + baseline as f64 / unit))
}

fn separate(
    ctx: &Book,
    r: &Region,
    owners: &[Owner],
    planes: &mut [Vec<Plane>],
    delta: &[i64],
    floors: &[i64],
    jobs: usize,
) -> Result<(i64, usize), String> {
    let prices = r.update(ctx, delta)?;
    let table = &*planes;
    let cuts = std::thread::scope(|s| {
        let workers = (0..jobs)
            .map(|w| {
                let prices = &prices;
                s.spawn(move || -> Result<Vec<(usize, Plane)>, String> {
                    let mut out = vec![];
                    for id in (w..owners.len()).step_by(jobs) {
                        let ceiling = table[id].iter().map(|p| p.value(delta)).min();
                        // A feasible plan attaining the minimum with every adjustable
                        // price at its floor is still optimal whenever its fee is unchanged.
                        if ceiling.is_some_and(|c| floors.get(id) == Some(&c)) {
                            continue;
                        }
                        if let Some(p) = owners[id].price(prices, r, delta, ceiling)? {
                            out.push((id, p));
                        }
                    }
                    Ok(out)
                })
            })
            .collect::<Vec<_>>();
        let mut out = vec![];
        for h in workers {
            out.append(&mut h.join().map_err(|_| "worker stopped")??);
        }
        Ok::<_, String>(out)
    })?;
    let n = cuts.len();
    for (j, p) in cuts {
        planes[j].push(p);
    }
    let lower = planes
        .iter()
        .map(|rows| rows.iter().map(|p| p.value(delta)).min().unwrap())
        .sum::<i64>()
        - prices.price.deduction;
    Ok((lower, n))
}

fn embed(base: &Book, spec: &Value) -> Result<Option<Book>, String> {
    if spec.get("embedding").is_none() {
        return Ok(None);
    }
    let dates: Vec<[usize; 2]> =
        serde_json::from_value(spec["embedding"].clone()).map_err(|e| e.to_string())?;
    if dates.is_empty() || dates.len() > 128 {
        return Err("bad date count".into());
    }
    let mut extended = align::stretch(base)?;
    extended.times = base.times.iter().map(|t| t * 2).collect();
    let mut seen = BTreeSet::new();
    for [rank, at] in dates {
        if rank == 0
            || rank >= extended.times.len()
            || !seen.insert(rank)
            || at > (extended.zero.len() - 2) / 2
        {
            return Err("invalid or repeated arithmetic rank or date".into());
        }
        extended.times[rank] = at * 2;
    }
    if extended.times.windows(2).any(|p| p[0] >= p[1]) {
        return Err("nonmonotone alignment".into());
    }
    Ok(Some(extended))
}

fn parse_delta(spec: &Value, r: &Region) -> Result<Vec<i64>, String> {
    let rows: Vec<(usize, usize, i64)> =
        serde_json::from_value(spec.clone()).map_err(|e| e.to_string())?;
    let mut parsed = vec![0; r.len()];
    for (z, t, d) in rows {
        let i = r.index(z, t).ok_or("rent outside region")?;
        if d == 0 || parsed[i] != 0 {
            return Err("empty or duplicated change".into());
        }
        parsed[i] = d;
    }
    Ok(parsed)
}

pub(super) fn run(
    base: &Book,
    order: &[u16],
    score: usize,
    doc: Value,
    hash: String,
    jobs: usize,
    iterations: usize,
) -> Result<Value, String> {
    optimize(base, order, score, doc, hash, jobs, iterations, None)
}

struct Shared<'a> {
    patterns: &'a [Vec<i16>],
    roots: &'a [Plane],
    floor: Vec<i64>,
    dates: Region,
}

/// Listed ranks form a directed cycle from first to second and so on.
/// A swap is the two-element special case. Begin at the least rank.
fn extent(order: &[u16], ranks: &[usize]) -> Result<(usize, usize), String> {
    let &first = ranks.first().ok_or("missing ranks")?;
    let &last = ranks.iter().max().unwrap();
    if !(2..=16).contains(&ranks.len())
        || first == 0
        || last > order.len()
        || last - first > 16
        || ranks[1..].iter().any(|&v| v <= first)
        || ranks.iter().collect::<BTreeSet<_>>().len() != ranks.len()
        || ranks.iter().all(|&v| order[v - 1] == order[first - 1])
    {
        return Err("invalid rotation or swap".into());
    }
    Ok((first, last))
}

/// Accept exactly one representation. A cycle lists the directed moves.
/// A permutation lists the original positions in the new order. Keeping
/// the keys distinct prevents applying a cycle proof to another order.
fn apply_move(order: &[u16], spec: &Value) -> Result<(Vec<usize>, usize, usize, Order), String> {
    let (ranks, permutation) = match (spec.get("ranks"), spec.get("sources")) {
        (Some(cycle), None) => (cycle, false),
        (None, Some(positions)) => (positions, true),
        _ => return Err("expected exactly one cycle or permutation".into()),
    };
    let ranks: Vec<usize> = serde_json::from_value(ranks.clone()).map_err(|e| e.to_string())?;
    let (first, last) = if permutation {
        windows::range(order, &ranks)?
    } else {
        extent(order, &ranks)?
    };
    let mut alt = order.to_vec();
    for (n, &id) in ranks.iter().enumerate() {
        let to = if permutation {
            first + n
        } else {
            ranks[(n + 1) % ranks.len()]
        };
        alt[to - 1] = order[id - 1];
    }
    Ok((ranks, first, last, alt))
}

fn active_prices(
    book: &Book,
    order: &[u16],
    ranks: &[usize],
    patterns: &[Vec<i16>],
    spec: &Value,
) -> Result<Region, String> {
    let i = *ranks.iter().min().ok_or("missing ranks")?;
    let j = *ranks.iter().max().unwrap();
    let radius = spec["radius"].as_u64().ok_or("expected radius")? as usize;
    let tiers = spec["tiers"].as_u64().ok_or("expected tier count")? as usize;
    if radius > 32 || tiers == 0 || tiers > book.price.k {
        return Err("invalid local price range".into());
    }
    let horizon = book.zero.len() - 1;
    let mut dates = (book.times[i].saturating_sub(1 + radius * 2)
        ..=(book.times[j] + radius * 2).min(horizon - 1))
        .collect::<BTreeSet<_>>();
    if let Some(scope) = spec.get("scope") {
        let pad = spec["pad"].as_u64().ok_or("missing date padding")? as usize;
        if pad > 16 || !matches!(scope.as_str(), Some("inputs" | "sums" | "both")) {
            return Err("invalid date selection".into());
        }
        let ids = ranks
            .iter()
            .flat_map(|&t| scan::affected(order[t - 1]))
            .collect::<BTreeSet<_>>();
        for id in ids {
            if (id < 512 && scope == "sums") || (id >= 512 && scope == "inputs") {
                continue;
            }
            for &at in &patterns[id] {
                let t = book.times[at.unsigned_abs() as usize];
                dates.extend(t.saturating_sub(1 + pad * 2)..=(t + pad * 2).min(horizon - 1));
            }
        }
    }
    if let Some(extra) = spec.get("extra") {
        let list: Vec<usize> = serde_json::from_value(extra.clone()).map_err(|e| e.to_string())?;
        dates.extend(list);
    }
    Region::new(horizon, dates, tiers)
}
#[allow(clippy::too_many_arguments)]
fn optimize(
    base: &Book,
    order: &[u16],
    score: usize,
    doc: Value,
    hash: String,
    jobs: usize,
    iterations: usize,
    shared: Option<&Shared<'_>>,
) -> Result<Value, String> {
    let clock = Instant::now();
    if iterations == 0 && doc["prices"] != hash {
        return Err("base price hash".into());
    }
    let spec = if iterations == 0 { &doc["case"] } else { &doc };
    let (ranks, i, j, alt) = apply_move(order, spec)?;
    let other = embed(base, spec)?;
    let book = other.as_ref().unwrap_or(base);
    let patterns = schedules(&alt)?;
    let owners = patterns
        .iter()
        .map(|p| Owner::new(book, p))
        .collect::<Result<Vec<_>, _>>()?;
    let r = active_prices(book, order, &ranks, &patterns, spec)?;
    if iterations > 0 && r.len() > 10000 {
        return Err("too many active prices for the master".into());
    }
    let unit = book.price.unit;
    let goal = (score as i64 - 1) * unit;
    let ceil = |v: i64| -(-v).div_euclid(unit);
    if iterations == 0 {
        let delta = parse_delta(&doc["delta"], &r)?;
        let revised = r.update(book, &delta)?;
        let mut reg = Registry::new();
        reg.remember(hash, score, alt, 0)?;
        let fees = reg.price(&revised, jobs)?;
        let lo = reg.base.iter().map(|&j| fees[j]).sum::<i64>() - revised.price.deduction;
        if doc["best"] != lo
            || doc["unit"] != unit
            || doc["ceiling"] != ceil(lo)
            || doc["solved"] != (lo > goal)
        {
            return Err("witness did not reproduce".into());
        }
        return Ok(
            json!({"ranks":ranks,"lower":lo,"unit":unit,"ceiling":ceil(lo),"solved":lo>goal}),
        );
    }
    let mut delta = vec![0; r.len()];
    let mut planes = (0..owners.len())
        .map(|_| vec![])
        .collect::<Vec<Vec<Plane>>>();
    let mut group_floor = vec![];
    let lower = if let Some(cache) = shared {
        if other.is_some()
            || r.tiers > cache.dates.tiers
            || r.dates.iter().any(|&t| cache.dates.index(1, t).is_none())
        {
            return Err("uncovered prices in batch".into());
        }
        for (id, rows) in planes.iter_mut().enumerate() {
            if cache.patterns[id] == patterns[id] {
                rows.push(cache.roots[id].project(&r));
                group_floor.push(cache.floor[id]);
            } else {
                rows.push(
                    owners[id]
                        .price(book, &r, &delta, None)?
                        .ok_or("missing first plane")?,
                );
                group_floor.push(0);
            }
        }
        planes.iter().map(|rows| rows[0].base).sum::<i64>() - book.price.deduction
    } else {
        separate(book, &r, &owners, &mut planes, &delta, &[], jobs)?.0
    };
    let cheapest = (0..r.len())
        .map(|i| {
            let (z, t) = r.coord(i);
            let row = &book.price.prefix[z];
            (row[t] - row[t + 1]).max(-6 * unit)
        })
        .collect::<Vec<_>>();
    separate(
        book,
        &r,
        &owners,
        &mut planes,
        &cheapest,
        &group_floor,
        jobs,
    )?;
    let floors = planes
        .iter()
        .map(|rows| rows.iter().map(|p| p.value(&cheapest)).min().unwrap())
        .collect::<Vec<_>>();
    let mut best = lower;
    let mut witness = delta.clone();
    let mut rounds = vec![];
    eprintln!(
        "{:.3}s ranks {i},{j}, {} prices, start {:.8}",
        clock.elapsed().as_secs_f64(),
        r.len(),
        best as f64 / unit as f64
    );
    for pass in 1..=iterations {
        if best > goal {
            break;
        }
        let (next, upper) = master(book, &r, &planes, goal + unit / 8, 0.0001)?;
        if next == delta {
            break;
        }
        delta = next;
        if delta.iter().zip(&cheapest).any(|(x, y)| x < y) {
            return Err("price below active floor".into());
        }
        let (lb, cuts) = separate(book, &r, &owners, &mut planes, &delta, &floors, jobs)?;
        if lb > best {
            best = lb;
            witness.clone_from(&delta);
        }
        eprintln!(
            "{:.3}s {pass} lower {:.8}, master {:.8}, {cuts} new paths",
            clock.elapsed().as_secs_f64(),
            lb as f64 / unit as f64,
            upper
        );
        rounds.push(json!([lb, cuts]));
        if cuts == 0 {
            break;
        }
    }
    let changes = witness
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0)
        .map(|(i, &d)| {
            let (z, t) = r.coord(i);
            (z, t, d)
        })
        .collect::<Vec<_>>();
    Ok(
        json!({"prices":hash,"case":spec,"base":lower,"best":best,"unit":unit,"ceiling":ceil(best),
         "solved":best>goal,"rounds":rounds,"delta":changes,"seconds":clock.elapsed().as_secs_f64()}),
    )
}

/// Reprice a whole class of exchanges from the verified order. The only
/// external inputs are the original capacity prices and integer changes
/// for pairs that remain unresolved after increasing the date window.
/// No master or heuristic stopping rule runs during this check.
pub(super) fn audit(
    book: &Book,
    order: &[u16],
    key: &str,
    score: usize,
    doc: Value,
    hash: String,
    jobs: usize,
) -> Result<Value, String> {
    let same = doc["same"].as_bool().ok_or("pair class")?;
    let radius = doc["radius"].as_u64().ok_or("date radius")? as usize;
    let unit = book.price.unit;
    let target = (score as i64 - 1) * unit;
    if doc["prices"] != hash || doc["sha"] != key || doc["score"] != score || doc["unit"] != unit {
        return Err("wrong base program or prices".into());
    }
    let [start, end] = if let Some(value) = doc.get("distance") {
        let range: [usize; 2] = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        if range[0] < 2 || range[0] > range[1] || range[1] > 16 || radius != 0 {
            return Err("invalid wider span".into());
        }
        range
    } else {
        [1, 1]
    };
    let scan = scan::range(book, key, order.to_vec(), start, end, jobs, same)?;
    let lo = scan["base"].as_i64().ok_or("base price")?;
    if lo <= target || lo > score as i64 * unit {
        return Err("need a tight base proof".into());
    }
    let legal = scan["tested"].as_u64().ok_or("swaps")? as usize;
    let rejected = scan["rejected"].as_u64().ok_or("invalid swaps")? as usize;
    let mut neighbors = 0usize;
    let mut equal = 0usize;
    for gap in start..=end {
        for (&a, &b) in order.iter().zip(order.iter().skip(gap)) {
            if (a / 17 == b / 17) == same {
                neighbors += 1;
                equal += usize::from(a == b);
            }
        }
    }
    if legal + rejected + equal != neighbors {
        return Err("incomplete adjacent partition".into());
    }
    let moved = align::scan(book, key, order, &scan, jobs, score)?;
    let expanded = if start == 1 {
        align::extend(book, key, order, &moved, jobs, score, radius)?
    } else {
        json!({"residue":moved["residue"],"remaining":moved["remaining"],"placements":0,"details":[]})
    };
    let to_price: Vec<(i64, [usize; 2])> =
        serde_json::from_value(expanded["residue"].clone()).map_err(|e| e.to_string())?;
    let mut remaining = to_price.iter().map(|p| p.1).collect::<BTreeSet<_>>();
    let mut floor = lo;
    let mut changes = BTreeMap::<[usize; 2], [i64; 4]>::new();
    for row in moved["details"].as_array().unwrap() {
        let r: [usize; 2] = serde_json::from_value(row[0].clone()).map_err(|e| e.to_string())?;
        let old = row[1].as_i64().unwrap();
        let best = row[2].as_i64().unwrap();
        changes.insert(r, [old, best, best, best]);
    }
    for row in expanded["details"].as_array().unwrap() {
        let r: [usize; 2] = serde_json::from_value(row[0].clone()).map_err(|e| e.to_string())?;
        let entry = changes.get_mut(&r).ok_or("alignment without swap")?;
        entry[2] = lo + row[4].as_i64().unwrap();
        entry[3] = entry[2];
    }
    let witnesses = doc["witnesses"].as_array().ok_or("witnesses")?;
    for w in witnesses {
        let ranks: [usize; 2] =
            serde_json::from_value(w["case"]["ranks"].clone()).map_err(|e| e.to_string())?;
        if !remaining.remove(&ranks) {
            return Err("duplicate or unnecessary witness".into());
        }
    }
    let open: Vec<[usize; 2]> =
        serde_json::from_value(doc["open"].clone()).map_err(|e| e.to_string())?;
    if remaining.into_iter().collect::<Vec<_>>() != open {
        return Err("unreported unresolved swaps".into());
    }
    eprintln!(
        "{} legal, {} after date alignment, {} distinct price changes to verify",
        legal,
        to_price.len(),
        witnesses.len()
    );
    let values = verify_changes(book, order, score, &hash, jobs, witnesses)?;
    for (r, value) in values {
        let id: [usize; 2] = r.try_into().map_err(|_| "not a pair")?;
        changes.get_mut(&id).ok_or("no original swap")?[3] = value;
    }
    let mut unresolved = vec![];
    for (&r, vals) in &changes {
        if vals.windows(2).any(|p| p[0] > p[1]) {
            return Err("weaker replacement bound".into());
        }
        if vals[3] <= target {
            unresolved.push(r);
        } else {
            floor = floor.min(vals[3]);
        }
    }
    if unresolved != open {
        return Err("missing bounds".into());
    }
    let bounds = if start == 1 {
        json!(changes.iter().map(|(r, v)| (r[0], v)).collect::<Vec<_>>())
    } else {
        json!(changes.iter().collect::<Vec<_>>())
    };
    let mut report = json!({"sha":key,"prices":hash,"unit":unit,"score":score,"same":same,"neighbors":neighbors,"unchanged":equal,
        "illegal":rejected,"legal":legal,"base":lo,"cheaper":changes.len(),"tied":scan["tied"],"eligible":moved["eligible"],
        "placed":moved["remaining"],"placements":moved["placements"],"radius":radius,"expanded":expanded["remaining"],
        "windows":expanded["placements"],"revised":witnesses.len(),"floor":floor,"open":open,"closed":legal-open.len(),
        "bounds":bounds});
    if start != 1 {
        report["distance"] = json!([start, end]);
    }
    Ok(report)
}

/// Reuse one exact minimum and a trace for each of the 768 original
/// schedules across all swaps. One more relaxed solve per time block
/// bounds the cost of every unchanged input or reduction in that block.
/// Unknown schedules still use full pricing and every final witness can
/// be replayed independently through the ordinary calendar lookup.
#[allow(clippy::too_many_arguments)]
pub(super) fn batch(
    key: &str,
    book: &Book,
    order: &[u16],
    score: usize,
    spec: Value,
    hash: String,
    jobs: usize,
    iterations: usize,
) -> Result<(), String> {
    let clock = Instant::now();
    let (input, position_key) = match (spec.get("pairs"), spec.get("permutations")) {
        (Some(cycles), None) => (cycles, "ranks"),
        (None, Some(orders)) => (orders, "sources"),
        _ => return Err("expected directed moves or permutations".into()),
    };
    let pairs: Vec<Vec<usize>> =
        serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
    let reuse = spec["reuse"] == true;
    if reuse && position_key != "sources" {
        return Err("price sharing requires permutations".into());
    }
    let progress = sutro_pack::progress::Report::series(key, "pricing", pairs.len());
    let radius = spec["radius"].as_u64().ok_or("radius")? as usize;
    let tiers = spec["tiers"].as_u64().ok_or("tiers")? as usize;
    let span = spec["span"].as_u64().unwrap_or(192) as usize;
    if !(1..=512).contains(&span)
        || radius > 32
        || tiers == 0
        || tiers > book.price.k
        || pairs.is_empty()
        || iterations == 0
    {
        return Err("unsupported batch".into());
    }
    let mut groups = BTreeMap::<usize, Vec<(&Vec<usize>, usize, usize)>>::new();
    let mut seen = BTreeSet::new();
    for ranks in &pairs {
        let (i, j) = if position_key == "sources" {
            windows::range(order, ranks)?
        } else {
            extent(order, ranks)?
        };
        if !seen.insert(ranks) {
            return Err("duplicate move".into());
        }
        groups
            .entry(book.times[i] / span)
            .or_default()
            .push((ranks, i, j));
    }
    let horizon = book.zero.len() - 1;
    let patterns = schedules(order)?;
    let owners = patterns
        .iter()
        .map(|p| Owner::new(book, p))
        .collect::<Result<Vec<_>, _>>()?;
    let trivial = Region::new(horizon, BTreeSet::from([0]), 1)?;
    let mut list = vec![vec![]; patterns.len()];
    let (price, _) = separate(book, &trivial, &owners, &mut list, &[0], &[], jobs)?;
    let roots = list
        .into_iter()
        .map(|mut p| p.remove(0))
        .collect::<Vec<_>>();
    eprintln!(
        "{} proposals over {} blocks, parent {price}",
        pairs.len(),
        groups.len()
    );
    let blocks = groups.into_values().collect::<Vec<_>>();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let count = std::sync::atomic::AtomicUsize::new(0);
    let solved = std::sync::atomic::AtomicUsize::new(0);
    use std::sync::atomic::Ordering::Relaxed;
    std::thread::scope(|s| {
        let workers = (0..jobs)
            .map(|_| {
                s.spawn(|| -> Result<(), String> {
                    while let Some(group) = blocks.get(next.fetch_add(1, Relaxed)) {
                        let dates = group
                            .iter()
                            .flat_map(|&(_, i, j)| {
                                book.times[i].saturating_sub(1 + radius * 2)
                                    ..=(book.times[j] + radius * 2).min(horizon - 1)
                            })
                            .collect::<BTreeSet<_>>();
                        let region = Region::new(horizon, dates, tiers)?;
                        let reductions = (0..region.len())
                            .map(|i| {
                                let (z, t) = region.coord(i);
                                let row = &book.price.prefix[z];
                                (row[t] - row[t + 1]).max(-6 * book.price.unit)
                            })
                            .collect::<Vec<_>>();
                        let relaxed = region.update(book, &reductions)?;
                        let floor = patterns
                            .iter()
                            .map(|p| relaxed.lookup(p))
                            .collect::<Result<Vec<_>, _>>()?;
                        let cache = Shared {
                            patterns: &patterns,
                            roots: &roots,
                            floor,
                            dates: region,
                        };
                        let mut pool = reuse::Pool::default();
                        for (idx, &(ranks, _, _)) in group.iter().enumerate() {
                            let report = if let Some(row) = pool.take(ranks) {
                                row
                            } else {
                                let trial =
                                    json!({(position_key):ranks,"tiers":tiers,"radius":radius});
                                let row = optimize(
                                    book,
                                    order,
                                    score,
                                    trial,
                                    hash.clone(),
                                    1,
                                    iterations,
                                    Some(&cache),
                                )?;
                                if reuse && row["solved"] == true {
                                    pool.share(
                                        book,
                                        order,
                                        &cache,
                                        score,
                                        &row,
                                        &group[idx + 1..],
                                    )?;
                                }
                                row
                            };
                            if report["solved"] == true {
                                solved.fetch_add(1, Relaxed);
                            }
                            println!("{report}");
                            progress.finish_input();
                            let n = count.fetch_add(1, Relaxed) + 1;
                            if n.is_multiple_of(25) || n == pairs.len() {
                                eprintln!(
                                    "{:.3}s {n}/{} attempted, {} closed",
                                    clock.elapsed().as_secs_f64(),
                                    pairs.len(),
                                    solved.load(Relaxed)
                                )
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for h in workers {
            h.join().map_err(|_| "batch worker")??;
        }
        Ok::<(), String>(())
    })
}

/// Use only integer prices from a different optimization. Its scope and
/// objective are irrelevant. Recompute the full cost for the specified
/// exchange on the original timeline (or a strictly increasing embedding).
pub(super) fn import(
    base: &Book,
    order: &[u16],
    score: usize,
    proposal: &Book,
    spec: Value,
    hash: String,
    jobs: usize,
) -> Result<Value, String> {
    let (ranks, i, j, alt) = apply_move(order, &spec)?;
    if base.zero.len() != proposal.zero.len() || base.price.k != proposal.price.k {
        return Err("different dimensions".into());
    }
    let embedding = base
        .times
        .iter()
        .zip(&proposal.times)
        .enumerate()
        .filter_map(|(idx, (&a, &b))| (a != b).then_some((idx, b)))
        .collect::<Vec<_>>();
    let mut case = json!({"radius":0});
    case[if spec.get("sources").is_some() {
        "sources"
    } else {
        "ranks"
    }] = json!(ranks);
    let stretch = !embedding.is_empty() && spec["fixed"] != true;
    if stretch {
        case["embedding"] = json!(embedding);
    }
    let before = embed(base, &case)?;
    let table = before.as_ref().unwrap_or(base);
    let after = if stretch {
        Some(align::stretch(proposal)?)
    } else {
        None
    };
    let other = after.as_ref().unwrap_or(proposal);
    let unit = table.price.unit;
    let mut changes = vec![];
    let mut dates = BTreeSet::from([table.times[i] - 1]);
    let mut tiers = 1;
    for z in 1..=base.price.k {
        for (t, (left, right)) in table.price.prefix[z]
            .windows(2)
            .zip(other.price.prefix[z].windows(2))
            .enumerate()
        {
            let v = (right[1] - right[0]) as i128 * unit as i128;
            let tick = other.price.unit as i128;
            let d = i64::try_from((v + tick / 2) / tick).map_err(|_| "price too large")?
                - (left[1] - left[0]);
            if d != 0 {
                dates.insert(t);
                tiers = z;
                changes.push((z, t, d));
            }
        }
    }
    dates.extend(table.times[i] - 1..=table.times[j]);
    case["tiers"] = json!(tiers);
    case["extra"] = json!(dates
        .iter()
        .copied()
        .filter(|&t| t < table.times[i] - 1 || t > table.times[j])
        .collect::<Vec<_>>());
    let r = Region::new(table.zero.len() - 1, dates, tiers)?;
    let delta = parse_delta(&json!(changes), &r)?;
    let revised = r.update(table, &delta)?;
    let mut reg = Registry::new();
    if schedules(&alt)?[512..].iter().any(|p| !scan::valid(p)) {
        return Err("impossible addition date".into());
    }
    reg.remember(hash.clone(), score, alt, 0)?;
    let fees = reg.price(&revised, jobs)?;
    let best = reg.base.iter().map(|&j| fees[j]).sum::<i64>() - revised.price.deduction;
    let ceiling = -(-best).div_euclid(unit);
    Ok(
        json!({"case":case,"prices":hash,"unit":unit,"delta":changes,"best":best,"ceiling":ceiling,"solved":ceiling>=score as i64}),
    )
}

fn verify_changes(
    book: &Book,
    order: &[u16],
    score: usize,
    hash: &str,
    jobs: usize,
    witnesses: &[Value],
) -> Result<Vec<(Vec<usize>, i64)>, String> {
    let unit = book.price.unit;
    let target = (score as i64 - 1) * unit;
    let count = std::sync::atomic::AtomicUsize::new(0);
    let values = std::thread::scope(|s| {
        let workers = (0..jobs)
            .map(|w| {
                let count = &count;
                s.spawn(move || -> Result<Vec<(Vec<usize>, i64)>, String> {
                    let mut out = vec![];
                    for item in witnesses.iter().skip(w).step_by(jobs) {
                        let best = item["best"].as_i64().ok_or("witness bound")?;
                        if best <= target {
                            return Err("bound too weak".into());
                        }
                        let spec = json!({
                            "prices":hash, "unit":unit, "best":best,
                            "ceiling":-(-best).div_euclid(unit), "solved":true,
                            "case":item["case"], "delta":item["delta"]
                        });
                        let checked = run(book, order, score, spec, hash.to_string(), 1, 0)?;
                        let ranks = serde_json::from_value(checked["ranks"].clone())
                            .map_err(|e| e.to_string())?;
                        out.push((ranks, best));
                        let n = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if n.is_multiple_of(10) || n == witnesses.len() {
                            eprintln!("{n}/{} price changes verified", witnesses.len());
                        }
                    }
                    Ok(out)
                })
            })
            .collect::<Vec<_>>();
        let mut out = vec![];
        for h in workers {
            out.append(&mut h.join().map_err(|_| "stopped witness check")??);
        }
        Ok::<_, String>(out)
    })?;
    Ok(values)
}

fn check_rotation_set(
    mut remaining: BTreeSet<Vec<usize>>,
    doc: &Value,
) -> Result<Vec<Vec<usize>>, String> {
    let witnesses = doc["witnesses"].as_array().ok_or("witnesses")?;
    for w in witnesses {
        let ranks: Vec<usize> =
            serde_json::from_value(w["case"]["ranks"].clone()).map_err(|e| e.to_string())?;
        if !remaining.remove(&ranks) {
            return Err("duplicate or unnecessary rotation witness".into());
        }
    }
    let open: Vec<Vec<usize>> =
        serde_json::from_value(doc["open"].clone()).map_err(|e| e.to_string())?;
    if remaining.into_iter().collect::<Vec<_>>() != open {
        return Err("unreported unresolved rotations".into());
    }
    Ok(open)
}

/// Check both cyclic orientations of every run of three distinct labels.
/// Equal labels reduce to a single swap or the original order, both of
/// which have separate receipts. The starting table also bounds all
/// orders whose raw estimate is greater than the integer target.
pub(super) fn triples(
    book: &Book,
    order: &[u16],
    key: &str,
    score: usize,
    doc: Value,
    hash: String,
    jobs: usize,
) -> Result<Value, String> {
    let unit = book.price.unit;
    let target = (score as i64 - 1) * unit;
    if doc["prices"] != hash
        || doc["sha"] != key
        || doc["score"] != score
        || doc["unit"] != unit
        || doc["width"] != 2
    {
        return Err("wrong base program or prices".into());
    }
    let scan = rotations::scan(book, key, order.to_vec(), 2, jobs)?;
    let lo = scan["base"].as_i64().ok_or("base price")?;
    if lo <= target || lo > score as i64 * unit {
        return Err("need a tight base proof".into());
    }
    let legal = scan["tested"].as_u64().ok_or("cycles")? as usize;
    let rejected = scan["rejected"].as_u64().ok_or("invalid cycles")? as usize;
    let equal = 2 * order
        .windows(3)
        .filter(|p| p[0] == p[1] || p[1] == p[2] || p[0] == p[2])
        .count();
    if legal + rejected + equal != 2 * (order.len() - 2) {
        return Err("incomplete rotation partition".into());
    }
    let mut changes = BTreeMap::<Vec<usize>, [i64; 2]>::new();
    for row in scan["negative"].as_array().unwrap() {
        let ranks = serde_json::from_value(row[4].clone()).map_err(|e| e.to_string())?;
        let initial = lo + row[0].as_i64().unwrap();
        if changes.insert(ranks, [initial, initial]).is_some() {
            return Err("duplicate cycle".into());
        }
    }
    let remaining = changes
        .iter()
        .filter(|(_, r)| r[0] <= target)
        .map(|(r, _)| r.clone())
        .collect::<BTreeSet<_>>();
    let eligible = remaining.len();
    let witnesses = doc["witnesses"].as_array().ok_or("witnesses")?;
    let open = check_rotation_set(remaining, &doc)?;
    let verified = verify_changes(book, order, score, &hash, jobs, witnesses)?;
    for (r, value) in verified {
        changes.get_mut(&r).ok_or("missing rotation")?[1] = value;
    }
    let floor = changes
        .values()
        .map(|row| row[1])
        .filter(|&v| v > target)
        .fold(lo, i64::min);
    Ok(
        json!({"sha":key,"prices":hash,"unit":unit,"score":score,"neighbors":2*(order.len()-2),"repeated":equal,
        "illegal":rejected,"legal":legal,"base":lo,"cheaper":changes.len(),"tied":scan["tied"],"eligible":eligible,
        "revised":witnesses.len(),"floor":floor,"open":open,"closed":legal-open.len(),
        "bounds":changes.into_iter().collect::<Vec<_>>()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tiny() -> Book {
        let prefix = vec![
            vec![0; 10],
            vec![0, 0, 8, 8, 8, 8, 12, 12, 12, 12],
            vec![0; 10],
        ];
        Book {
            times: vec![0, 2, 6, 8],
            zero: vec![0; 10],
            line: relay::Rents::new(&prefix, 100),
            any: unlimited::Rents::new(&prefix, 100),
            price: Prices {
                k: 2,
                unit: 100,
                prefix,
                deduction: 12,
            },
        }
    }
    #[test]
    fn sparse_deltas_respect_capacity_and_unchanged_dates() {
        let r = Region::new(9, BTreeSet::from([1, 4, 8]), 2).unwrap();
        assert_eq!(r.len(), 6);
        for i in 0..r.len() {
            let (z, t) = r.coord(i);
            assert_eq!(r.index(z, t), Some(i));
        }
        assert_eq!(r.index(1, 2), None);
        let x = parse_delta(&json!([[1, 1, -7], [2, 4, 11], [1, 8, 2]]), &r).unwrap();
        let b = tiny();
        let q = r.update(&b, &x).unwrap();
        assert_eq!(q.price.deduction, 12 - 7 + 33 + 2);
        assert_eq!(q.price.prefix[1], vec![0, 0, 1, 1, 1, 1, 5, 5, 5, 7]);
        assert_eq!(q.price.prefix[2], vec![0, 0, 0, 0, 0, 11, 11, 11, 11, 11]);
        for bad in [
            json!([[1, 1, 0]]),
            json!([[1, 1, -3], [1, 1, -1]]),
            json!([[1, 3, 7]]),
            json!([[3, 4, 2]]),
        ] {
            assert!(parse_delta(&bad, &r).is_err());
        }
        assert!(r.update(&b, &[-9, 0, 0, 0, 0, 0]).is_err());
        assert!(r.update(&b, &[0, 0, 0, 0, 0, i64::MIN]).is_err());
    }
    #[test]
    fn directed_cycles_require_a_unique_least_rank_and_actual_change() {
        let labels = [5, 6, 6, 9];
        assert_eq!(extent(&labels, &[1, 3, 2]), Ok((1, 3)));
        assert_eq!(extent(&labels, &[1, 2, 4, 3]), Ok((1, 4)));
        assert_eq!(extent(&labels, &[2, 4]), Ok((2, 4)));
        for bad in [
            &[][..],
            &[1],
            &[0, 2],
            &[2, 1, 3],
            &[1, 3, 3],
            &[2, 3],
            &[1, 5],
        ] {
            assert!(extent(&labels, bad).is_err());
        }
        let order = (0..32_u16).collect::<Vec<_>>();
        assert_eq!(extent(&order, &[1, 17]), Ok((1, 17)));
        assert!(extent(&order, &[1, 18]).is_err());
    }

    #[test]
    fn directed_cycles_and_source_positions_have_distinct_meanings() {
        let order = [10, 11, 12, 13, 14, 15];
        let a = apply_move(&order, &json!({"ranks":[2,4,3]})).unwrap();
        let b = apply_move(&order, &json!({"sources":[3,4,2]})).unwrap();
        assert_eq!(a.3, [10, 12, 13, 11, 14, 15]);
        assert_eq!(a.3, b.3);
        assert!(apply_move(&order, &json!({"ranks":[2,4,3],"sources":[3,2,4]})).is_err());
        let dual = apply_move(&order, &json!({"sources":[3,2,5,4]})).unwrap();
        assert_eq!(dual.3, [10, 12, 11, 14, 13, 15]);
    }

    #[test]
    fn rotations_in_both_directions_need_distinct_witnesses() {
        let need = BTreeSet::from([vec![17, 18, 19], vec![17, 19, 18]]);
        let a = json!({"case":{"ranks":[17,18,19]}});
        let b = json!({"case":{"ranks":[17,19,18]}});
        let mut d = json!({"open":[],"witnesses":[a,b]});
        assert!(check_rotation_set(need.clone(), &d).unwrap().is_empty());
        d["witnesses"] = json!([a, a]);
        assert!(check_rotation_set(need.clone(), &d).is_err());
        d["witnesses"] = json!([b]);
        assert!(check_rotation_set(need.clone(), &d).is_err());
        d["open"] = json!([[17, 18, 19]]);
        assert_eq!(
            check_rotation_set(need.clone(), &d).unwrap(),
            [vec![17, 18, 19]]
        );
        d["open"] = json!([[17, 19, 18]]);
        assert!(check_rotation_set(need, &d).is_err());
    }

    #[test]
    fn project_counts_every_live_carrier() {
        let r = Region::new(9, BTreeSet::from([1, 3, 6]), 2).unwrap();
        let p = Plane {
            base: 31,
            spans: vec![(1, 0, 4), (1, 3, 6), (2, 3, 7), (3, 0, 8)],
            usage: vec![],
        };
        let q = p.project(&r);
        assert_eq!(q.usage, [(0, 1), (1, 2), (4, 1), (5, 1)]);
        assert_eq!(q.value(&[1, 2, 3, 4, 5, 6]), 47);
    }
    #[test]
    fn embeddings_must_retain_strict_arithmetic_order() {
        let b = tiny();
        let q = embed(&b, &json!({"embedding":[[1,1],[2,5]]}))
            .unwrap()
            .unwrap();
        assert_eq!(q.times, [0, 2, 10, 16]);
        for bad in [
            json!([[1, 0]]),
            json!([[0, 1]]),
            json!([[1, 6]]),
            json!([[1, 2], [1, 3]]),
            json!([[2, 8]]),
            json!([[3, 9]]),
        ] {
            assert!(embed(&b, &json!({"embedding":bad})).is_err());
        }
    }
}
