//! Admit an intermediate with at most a specified number of extra reads.
//! Rebuild neighborhoods on either side of the edit, then price the
//! resulting tier assignment. Only verified winning paths are archived.
use super::super::solve::Solution;
use super::{
    json, scramble, sha256, walk, Archive, Config, Index, Instant, Log, Problem, Program, Stats,
    Value, LANE,
};
use std::cmp::Reverse;
use sutro_fragment::{apply, reserve, solve, timing, Patch, Trace, VARIED};

#[derive(Default)]
pub(crate) struct Counts {
    proposed: usize,
    debt: usize,
    still: usize,
    trials: usize,
    expanded: usize,
    hit: usize,
    repaired: usize,
    repaid: usize,
    shifted: usize,
    priced: usize,
    carried: usize,
    abandoned: usize,
    steps: usize,
}
impl Counts {
    pub(crate) fn report(&self) -> Value {
        json!({"steps":self.steps,"proposed":self.proposed,"debt":self.debt,"identical":self.still,"trials":self.trials,
       "expanded":self.expanded,"hits":self.hit,"repaired":self.repaired,"repaid":self.repaid,
       "priced":self.priced,"shifted":self.shifted,"carried":self.carried,"abandoned":self.abandoned})
    }
}
struct Candidate {
    m: Problem,
    x: Solution,
    s: Stats,
    salt: u64,
}
impl Candidate {
    fn priority(&self, c: &Config) -> (bool, i32, u64) {
        let debt = -self.x.gain;
        let fit = if self.x.gain > 0 {
            self.x.gain
        } else {
            -(debt - c.risk as i32).abs()
        };
        let variety = if c.mode & 4096 != 0 {
            self.salt
        } else {
            (self.salt >> 4).saturating_add((self.x.moved.min(96) as u64) << 54)
        };
        (self.x.gain > 0, fit, variety)
    }
}
fn proposals(
    t: &Index<'_>,
    c: &Config,
    seed: u64,
    log: &mut Log,
    excess: usize,
) -> Result<Vec<Candidate>, String> {
    let mut pool = vec![];
    walk(t, c, seed, log, |m, x, s| {
        if excess as i32 - x.gain > c.debt as i32 {
            return Ok(());
        }
        let salt = scramble(seed ^ ((m.lo as u64) << 32) ^ m.hi as u64);
        pool.push(Candidate { m, x, s, salt });
        if pool.len() > c.escape * 2 {
            pool.select_nth_unstable_by_key(c.escape, |v| Reverse(v.priority(c)));
            pool.truncate(c.escape);
        }
        Ok(())
    })?;
    pool.sort_unstable_by_key(|v| Reverse(v.priority(c)));
    pool.truncate(c.escape);
    Ok(pool)
}
fn windows(a: usize, b: usize, n: usize, seed: u64) -> Vec<(usize, usize, u64)> {
    let mut all = vec![];
    for width in [6usize, 8, 10, 12, 14, 16] {
        for left in a.saturating_sub(width - 1)..b.min(4096 - width + 1) {
            let right = left + width;
            let overlap = right.min(b).saturating_sub(left.max(a));
            if overlap == 0 {
                continue;
            }
            let rng = scramble(seed ^ ((left as u64) << 32) ^ right as u64);
            let points = overlap * 24 / width.min((b - a).max(1))
                + ((rng & 63) as usize)
                + usize::from(left < a || right > b) * 10;
            all.push((points, left, right, rng));
        }
    }
    all.sort_unstable_by_key(|v| Reverse(*v));
    all.into_iter()
        .take(n)
        .map(|(_, a, b, s)| (a, b, s))
        .collect()
}
fn local(
    p: &Program,
    c: &Config,
    ranks: [usize; 2],
    seam: Option<[usize; 2]>,
    seed: u64,
    counts: &mut Counts,
) -> Result<Option<(Program, Value)>, String> {
    if c.repair == 0 {
        return Ok(None);
    }
    let windows = if let Some([a, b]) = seam {
        let mut left = windows(ranks[0], a, c.repair.div_ceil(2), seed);
        let right = windows(b, ranks[1], c.repair / 2, !seed);
        left.extend(right);
        left
    } else {
        windows(ranks[0], ranks[1], c.repair, seed)
    };
    batch(p, c, windows, counts)
}
pub(crate) fn batch(
    p: &Program,
    c: &Config,
    windows: Vec<(usize, usize, u64)>,
    counts: &mut Counts,
) -> Result<Option<(Program, Value)>, String> {
    let trace = Trace::new(p)?
        .with_late_exports(true)
        .with_forks(true)
        .with_delay(1);
    let mut hits = Vec::<(Patch, [usize; 2], u64)>::new();
    for (a, b, rng) in windows {
        let mode = VARIED
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | reserve::JOINT_BOUND
            | timing::sum_relays(1)
            | timing::relays(usize::from(c.mode & 8192 != 0));
        let cfg = sutro_fragment::Config {
            seed: rng,
            width: c.beam,
            span: 0,
            extra: 0,
            jitter: 19,
            pressure: 60,
            mode,
            ..Default::default()
        };
        let Some(f) = trace.extract_with(a, b, cfg.mode) else {
            continue;
        };
        let (patch, stats) = solve(&f, cfg)?;
        counts.trials += 1;
        counts.expanded += stats.expanded;
        let Some(h) = patch else { continue };
        if h.gain > 0 {
            counts.hit += 1
        }
        if h.gain > 0 || h.gain == 0 && c.mode & 2048 == 0 {
            hits.push((h, [a, b], rng));
        }
    }
    hits.sort_unstable_by_key(|(h, _, salt)| {
        Reverse((h.gain, (h.hi - h.lo) as i32 - h.operations() as i32, *salt))
    });
    let mut chosen = vec![];
    let mut sites = vec![];
    for (h, rank, salt) in &hits {
        if chosen.iter().any(|q: &&Patch| q.lo < h.hi && h.lo < q.hi) {
            continue;
        }
        sites.push(json!([rank, h.lo, h.hi, h.gain, salt]));
        chosen.push(h);
    }
    if chosen.is_empty() {
        return Ok(None);
    }
    let next = apply(p, chosen)?;
    if next == *p {
        return Ok(None);
    }
    counts.repaired += 1;
    Ok(Some((next, json!(sites))))
}
pub(crate) fn price(p: &mut Program, c: &Config, counts: &mut Counts) -> Result<usize, String> {
    if c.settle == 0 {
        return Ok(0);
    }
    counts.priced += 1;
    let gain = sutro16::flow::improve(p, 1, 31, c.settle)?.savings;
    counts.shifted += usize::from(gain > 0);
    Ok(gain)
}
struct Attempt {
    frames: Vec<(Program, &'static str)>,
    report: Value,
}
impl Attempt {
    fn new(q: Program, report: Value) -> Self {
        Self {
            frames: vec![(q, "prefetch")],
            report,
        }
    }
    fn current(&self) -> &Program {
        &self.frames.last().unwrap().0
    }
    fn price(
        &mut self,
        c: &Config,
        counts: &mut Counts,
        label: &'static str,
    ) -> Result<(), String> {
        if c.settle == 0 {
            return Ok(());
        }
        let mut q = self.current().clone();
        let gain = price(&mut q, c, counts)?;
        if gain > 0 {
            self.report[label] = json!(gain);
            self.frames.push((q, label));
        }
        Ok(())
    }
}
fn evaluate(
    t: &Index<'_>,
    v: Candidate,
    c: &Config,
    initial: usize,
    counts: &mut Counts,
) -> Result<Option<Attempt>, String> {
    let Candidate { m, x, s, salt } = v;
    let mut next = x
        .apply(t.p, &m)
        .map_err(|e| format!("{e} {}", x.report(&m)))?;
    if next == *t.p {
        counts.still += 1;
        return Ok(None);
    }
    let ranks = (if c.mode & 512 != 0 {
        [m.lo, m.hi]
    } else {
        m.core
    })
    .map(|i| t.products.partition_point(|&at| at < i));
    let seam = m
        .seam
        .map(|g| g.map(|i| t.products.partition_point(|&at| at < i)));
    counts.proposed += 1;
    if c.shadow {
        next = t.p.clone()
    }
    let entry = next.score();
    counts.debt += usize::from(entry > initial);
    let mut report = x.report(&m);
    report["seed"] = json!(salt);
    report["stats"] = s.json();
    report["ranks"] = json!(ranks);
    report["proposal"] = json!(entry);
    let mut attempt = Attempt::new(next, report);
    if c.mode & 256 != 0 && entry >= initial {
        attempt.price(c, counts, "early")?
    }
    if attempt.current().score() >= initial {
        if let Some((q, sites)) = local(attempt.current(), c, ranks, seam, salt, counts)? {
            attempt.report["patches"] = sites;
            attempt.frames.push((q, "repair"));
        }
    }
    if c.mode & 256 == 0 || attempt.frames.len() > 1 {
        attempt.price(c, counts, "late")?
    }
    let score = attempt.current().verify()?;
    if score > entry {
        return Err("repair increased cost".into());
    }
    counts.repaid += usize::from(entry > initial && score <= initial);
    attempt.report["score"] = json!(score);
    Ok(Some(attempt))
}
pub(crate) fn capture(
    db: &mut Archive,
    parent: &str,
    p: &Program,
    note: &str,
    start: Instant,
    submit: bool,
) -> Result<(String, Value), String> {
    let text = p.emit()?;
    let key = sha256(&text);
    let score = p.verify()?;
    if db.official(&text)?["score"] != score || Program::parse(&text)?.verify()? != score {
        return Err("invalid stage".into());
    }
    let mut row = json!({"sha":key,"score":score,"copies":p.ops.len()-7936});
    if submit && key != parent {
        let r = db.submit(&text, parent, LANE, note, start.elapsed().as_secs_f64())?;
        if r.score != score || r.sha != key {
            return Err("prefetch receipt mismatch".into());
        }
        row["receipt"] = json!([r.seq, r.status]);
    }
    Ok((key, row))
}
pub(super) fn run(
    p: &Program,
    parent: &str,
    c: &Config,
    db: &mut Archive,
    start: Instant,
) -> Result<Value, String> {
    let initial = p.score();
    let mut home = p.clone();
    let mut current = p.clone();
    let mut age = 0;
    let mut log = Log::default();
    let mut counts = Counts::default();
    let mut stages = vec![];
    let mut winner = None;
    let mut path = Vec::new();
    for round in 0..c.rounds {
        counts.steps += 1;
        let t = Index::new(&current)?;
        let seed = c.seed.wrapping_add(round as u64 * 23);
        let pool = proposals(&t, c, seed, &mut log, current.score() - initial)?;
        let mut selected = None;
        let mut best = None;
        for candidate in pool {
            let salt = candidate.salt;
            let Some(a) = evaluate(&t, candidate, c, initial, &mut counts)? else {
                continue;
            };
            let q = a.current();
            let score = q.score();
            if score > initial && age >= c.age || *q == current {
                continue;
            }
            let rank = (Reverse(score), Reverse(q.ops.len()), salt);
            if best.is_none_or(|old| rank > old) {
                best = Some(rank);
                selected = Some(a)
            }
            if score < initial {
                break;
            }
        }
        let Some(mut a) = selected else {
            if age > 0 {
                counts.abandoned += 1;
                current = home.clone();
                age = 0;
            }
            continue;
        };
        a.report["round"] = json!(round);
        if a.current().score() < initial {
            if current != *p {
                path.push((current, "lead"))
            }
            winner = Some(a.report);
            path.extend(a.frames);
            break;
        }
        if !c.detail {
            a.report.as_object_mut().unwrap().remove("steps");
        }
        stages.push(a.report);
        current = a.frames.pop().unwrap().0;
        counts.carried += 1;
        if current.score() == initial {
            home = current.clone();
            age = 0
        } else {
            age += 1
        }
    }
    let mut row = log.json();
    row["parent"] = json!(parent);
    row["initial"] = json!(initial);
    row["escape"] = counts.report();
    if c.detail {
        row["history"] = json!(stages);
    }
    if winner.is_none() {
        path.push((home, "endpoint"))
    }
    let mut key = parent.to_owned();
    let mut receipts = vec![];
    let publish = c.submit && (winner.is_some() || c.keep);
    for (q, label) in &path {
        let note = format!(
            "Rebuild raw capture times and product packets at seed {}. Record the {} stage.",
            c.seed, label
        );
        let (next, mut detail) = capture(db, &key, q, &note, start, publish)?;
        key = next;
        detail["stage"] = json!(label);
        receipts.push(detail);
    }
    let endpoint = &path.last().unwrap().0;
    if !c.expected.is_empty() && key != c.expected {
        return Err(format!("wrong endpoint {key}"));
    }
    if !c.output.is_empty() {
        std::fs::write(&c.output, endpoint.emit()?).map_err(|e| e.to_string())?
    }
    row["sha"] = json!(key);
    row["copies"] = json!(endpoint.ops.len() - 7936);
    row["score"] = json!(endpoint.score());
    row["winner"] = json!(winner);
    row["path"] = json!(receipts);
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(row)
}
