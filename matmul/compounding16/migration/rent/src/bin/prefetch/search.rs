use super::model::{Index, Problem};
use super::solve::{solve, Stats};
use super::{json, scramble, sha256, Archive, Code, Config, Instant, Program, Value, LANE, N};

#[path = "bands.rs"]
mod bands;
#[path = "branch.rs"]
mod branch;
#[path = "inverse.rs"]
mod inverse;
#[derive(Clone, Debug)]
struct Task {
    lo: usize,
    hi: usize,
    names: Vec<usize>,
    goal: Option<[usize; 3]>,
    seam: Option<[usize; 2]>,
    outputs: Vec<usize>,
}
fn names(t: &Index<'_>, c: &Config, lo: usize, hi: usize, seed: u64) -> Vec<usize> {
    if !c.symbols.is_empty() {
        return c.symbols.clone();
    }
    let mut weight = [0usize; N];
    let mut copies = [0usize; N];
    let mut count = [0usize; N];
    for i in lo..hi {
        let o = t.p.ops[i];
        if o.code == Code::Add || t.tags[o.a] >> 31 == 0 {
            continue;
        }
        for v in std::iter::once(o.a).chain((o.code == Code::Mul).then_some(o.b)) {
            let id = t.tags[v] as usize % N;
            if o.code == Code::Copy {
                copies[id] += 1
            } else {
                count[id] += 1
            }
            weight[id] += t.p.tiers[v].min(6);
        }
    }
    let mut choices = vec![];
    for id in 0..N {
        if weight[id] == 0 {
            continue;
        }
        let value = count[id] * 3 + copies[id] * 10 + weight[id];
        let salt = (scramble(seed ^ id as u64) % 24) as usize;
        choices.push((value + salt, id));
    }
    choices.sort_unstable_by(|a, b| b.cmp(a));
    let mut selected = vec![];
    for &(_, v) in &choices {
        if selected.len() == c.movers {
            break;
        }
        if c.mode & 2 != 0
            && selected.len() == 1
            && choices.iter().any(|&(_, u)| u / 256 != selected[0] / 256)
            && v / 256 == selected[0] / 256
        {
            continue;
        }
        selected.push(v)
    }
    if selected.len() < c.movers {
        for &(_, v) in &choices {
            if selected.len() < c.movers && !selected.contains(&v) {
                selected.push(v)
            }
        }
    }
    selected.sort_unstable();
    selected
}
fn tasks(t: &Index<'_>, c: &Config, seed: u64) -> Result<Vec<Task>, String> {
    let insert = |mut names: Vec<usize>, choice: Option<[usize; 3]>| {
        if let Some([_, id, _]) = choice {
            if !names.contains(&id) {
                if names.len() >= c.movers {
                    names.pop();
                }
                names.push(id);
                names.sort_unstable();
            }
        }
        names
    };
    if c.branch > 0 {
        return Ok(branch::tasks(t, c, seed));
    }
    if c.roots {
        // Center the movable packet on one demand. With no displacement
        // and default reach the whole raw trajectory is reconstructed.
        let mut roots = vec![];
        for id in (c.start..c.stop.min(N)).step_by(c.stride) {
            if c.symbols.contains(&id) {
                continue;
            }
            let mut selected = c.symbols.clone();
            selected.push(id);
            selected.sort_unstable();
            roots.push(Task {
                lo: 0,
                hi: 1,
                names: selected,
                goal: None,
                seam: None,
                outputs: vec![],
            });
        }
        if c.trials > 0 {
            roots
                .sort_unstable_by_key(|x| scramble(seed ^ x.names.last().copied().unwrap() as u64));
            roots.truncate(c.trials);
        }
        return Ok(roots);
    }
    if c.hi > 0 {
        return Ok(vec![Task {
            lo: c.lo,
            hi: c.hi,
            names: insert(names(t, c, c.lo, c.hi, seed), c.plant),
            goal: c.plant,
            seam: c.seam,
            outputs: vec![],
        }]);
    }
    let cut = |i: usize| {
        if i == t.products.len() {
            return t.p.ops.len();
        }
        let mut at = t.products[i];
        while at > 0 && t.p.ops[at - 1].code == Code::Copy && t.tags[N + at - 1] >> 31 != 0 {
            at -= 1
        }
        at
    };
    if c.apart > 0 {
        return Ok(bands::tasks(t, c, seed, cut));
    }
    let mut list = vec![];
    // A site scan provides (old cut, logical input, price, read delta,
    // old tier, requested tier, last use). The cut is converted to the
    // number of preceding products to stay meaningful after permutation.
    if !c.sites.is_empty() || c.plant.is_some() {
        let mut goals = vec![];
        if let Some(x) = c.plant {
            goals.push(x)
        } else {
            let text = std::fs::read_to_string(&c.sites).map_err(|e| e.to_string())?;
            let rows: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
            let sites: Vec<[usize; 2]> =
                serde_json::from_value(rows["sites"].clone()).map_err(|e| e.to_string())?;
            let chosen = sites.into_iter().collect::<std::collections::BTreeSet<_>>();
            let mut candidates: Vec<[i64; 7]> =
                serde_json::from_value(rows["proposals"].clone()).map_err(|e| e.to_string())?;
            candidates.sort_unstable_by_key(|&[at, id, gain, physical, _, _, _]| {
                std::cmp::Reverse((
                    gain,
                    physical,
                    scramble(seed ^ ((at as u64) << 16) ^ id as u64),
                ))
            });
            for [at, id, _, _, _, tier, _] in candidates {
                let key = [at as usize, id as usize];
                if (c.mode & 8 != 0 || chosen.contains(&key))
                    && key[0] <= t.p.ops.len()
                    && key[1] < N
                    && tier > 0
                    && tier < 32
                {
                    goals.push([key[0], key[1], tier as usize]);
                }
            }
        }
        for goal in goals
            .into_iter()
            .skip(c.start)
            .take(c.stop - c.start)
            .step_by(c.stride)
        {
            let middle = t.products.partition_point(|&x| x < goal[0]);
            let a = middle
                .saturating_sub(c.span / 3)
                .min(t.products.len() - c.span);
            let lo = cut(a).min(goal[0]);
            let hi = cut(a + c.span).max(goal[0]);
            if hi > t.p.ops.len() || hi <= lo {
                continue;
            }
            let set = insert(
                names(t, c, lo, hi, scramble(seed ^ goal[0] as u64)),
                Some(goal),
            );
            list.push(Task {
                lo,
                hi,
                names: set,
                goal: (c.mode & 128 == 0).then_some(goal),
                seam: None,
                outputs: vec![],
            });
            if c.trials > 0 && list.len() == c.trials {
                break;
            }
        }
        return Ok(list);
    }
    for i in (c.start..c.stop).step_by(c.stride) {
        let lo = cut(i);
        let hi = cut((i + c.span).min(c.stop));
        let names = names(t, c, lo, hi, scramble(seed ^ lo as u64));
        list.push(Task {
            lo,
            hi,
            names,
            goal: None,
            seam: None,
            outputs: vec![],
        })
    }
    if c.trials > 0 {
        list.sort_unstable_by_key(|x| scramble(seed ^ x.hi as u64));
        list.truncate(c.trials)
    }
    Ok(list)
}
#[derive(Default)]
struct Log {
    stats: Stats,
    windows: usize,
    omitted: usize,
    complete: usize,
    exact: usize,
    changed: usize,
    shifted: usize,
    shifted_ties: usize,
    shifted_products: usize,
    ties: usize,
    short: usize,
    positive: usize,
}
impl Log {
    fn json(&self) -> Value {
        json!({"windows":self.windows,"states":self.stats.states,"stats":self.stats.json(),"omitted":self.omitted,
    "complete":self.complete,"untrimmed":self.exact,"moved":self.changed,"crossed":self.shifted,"cross_ties":self.shifted_ties,"cross_products":self.shifted_products,"ties":self.ties,"short":self.short,"positive":self.positive})
    }
}
#[path = "escape.rs"]
pub(crate) mod escape;
fn walk(
    t: &Index<'_>,
    c: &Config,
    seed: u64,
    log: &mut Log,
    visit: impl FnMut(Problem, super::solve::Solution, Stats) -> Result<(), String>,
) -> Result<(), String> {
    walk_tasks(t, c, tasks(t, c, seed)?, log, visit)
}
fn walk_tasks(
    t: &Index<'_>,
    c: &Config,
    tasks: Vec<Task>,
    log: &mut Log,
    mut visit: impl FnMut(Problem, super::solve::Solution, Stats) -> Result<(), String>,
) -> Result<(), String> {
    for mut a in tasks {
        if c.roots {
            let id = a
                .names
                .iter()
                .find(|i| !c.symbols.contains(i))
                .copied()
                .unwrap();
            let mut ranks = t.aliases[id]
                .iter()
                .map(|&v| t.lives[v].1 - 1)
                .collect::<Vec<_>>();
            ranks.sort_unstable();
            let center = ranks[scramble(c.seed ^ id as u64) as usize % ranks.len()];
            let middle = t.products.partition_point(|&x| x < center);
            let first = middle
                .saturating_sub(c.span / 2)
                .min(t.products.len() - c.span);
            a.lo = t.products[first].min(center);
            a.hi = if first + c.span < t.products.len() {
                t.products[first + c.span]
            } else {
                t.p.ops.len()
            };
        }
        log.windows += 1;
        let paired;
        let c = if c.apart > 0 || c.branch > 0 {
            paired = Config {
                seam: a.seam,
                outputs: if !a.outputs.is_empty() {
                    a.outputs
                } else {
                    c.outputs.clone()
                },
                ..c.clone()
            };
            &paired
        } else {
            c
        };
        let Some(m) = Problem::build(t, c, a.lo, a.hi, &a.names, a.goal) else {
            log.omitted += 1;
            continue;
        };
        let mut stats = Stats::default();
        let solution = solve(&m, c, &mut stats);
        log.stats.add(&stats);
        log.exact += usize::from(stats.skipped + stats.clipped + stats.limited == 0);
        let Some(x) = solution else { continue };
        log.complete += 1;
        log.changed += usize::from(x.moved > 0);
        log.shifted += usize::from(x.crossed > 0);
        log.shifted_ties += usize::from(x.crossed > 0 && x.gain == 0);
        log.shifted_products += x.crossed as usize;
        log.ties += usize::from(x.gain == 0);
        log.short += usize::from(x.gain == 0 && x.saved > 0);
        log.positive += usize::from(x.gain > 0);
        visit(m, x, stats)?;
    }
    Ok(())
}
fn scan(
    t: &Index<'_>,
    c: &Config,
    seed: u64,
    log: &mut Log,
) -> Result<Option<(Program, Value)>, String> {
    let mut best = None;
    let mut grade = None;
    walk(t, c, seed, log, |m, x, stats| {
        let rank = (x.gain, x.saved, x.moved, scramble(seed ^ m.lo as u64));
        if c.mode & 16 == 0 && grade.is_some_and(|r| r >= rank) {
            return Ok(());
        }
        let q = x
            .apply(t.p, &m)
            .map_err(|e| format!("{e} {}", x.report(&m)))?;
        if grade.is_none_or(|r| r < rank) {
            grade = Some(rank);
            let mut row = x.report(&m);
            row["stats"] = stats.json();
            best = Some((q, row));
        }
        Ok(())
    })?;
    Ok(best)
}
pub fn run(
    p: &Program,
    parent: &str,
    c: &Config,
    db: &mut Archive,
    start: Instant,
) -> Result<Value, String> {
    if c.hi > p.ops.len() {
        return Err("instruction cuts outside parent".into());
    }
    if !c.inverse.is_empty() {
        return inverse::run(p, parent, c, db, start);
    }
    if c.escape > 0 {
        return escape::run(p, parent, c, db, start);
    }
    let initial = p.score();
    let mut log = Log::default();
    let mut current = p.clone();
    let mut results = vec![];
    for r in 0..c.rounds {
        let t = Index::new(&current)?;
        if c.chain {
            let proposals = tasks(&t, c, c.seed.wrapping_add(23 * r as u64))?;
            let count = results.len();
            for a in proposals {
                let t = Index::new(&current)?;
                let mut next = None;
                walk_tasks(&t, c, vec![a], &mut log, |m, x, stats| {
                    if x.gain > 0
                        || x.gain == 0 && (x.saved > 0 || c.mode & 32768 != 0 && x.saved == 0)
                    {
                        let q = x.apply(t.p, &m)?;
                        if q != *t.p {
                            let mut report = x.report(&m);
                            if !c.detail {
                                report.as_object_mut().unwrap().remove("steps");
                            }
                            report["stats"] = stats.json();
                            report["score"] = json!(q.score());
                            results.push(report);
                            next = Some(q);
                        }
                    }
                    Ok(())
                })?;
                if let Some(q) = next {
                    current = q;
                }
            }
            if results.len() == count || current.score() < initial {
                break;
            }
            continue;
        }
        let Some((q, mut report)) = scan(&t, c, c.seed.wrapping_add(23 * r as u64), &mut log)?
        else {
            break;
        };
        if q.score() > initial + c.debt {
            break;
        }
        if !c.detail {
            report.as_object_mut().unwrap().remove("steps");
        }
        report["score"] = json!(q.score());
        results.push(report);
        if q == current {
            break;
        }
        current = q;
        if current.score() < initial || c.hi > current.ops.len() {
            break;
        }
    }
    let score = current.verify()?;
    let text = current.emit()?;
    let sha = sha256(&text);
    if !c.expected.is_empty() && sha != c.expected {
        return Err(format!("wrong endpoint {sha}"));
    }
    if db.official(&text)?["score"] != score || Program::parse(&text)?.verify()? != score {
        return Err("endpoint failed verification".into());
    }
    let mut row = log.json();
    row["parent"] = json!(parent);
    row["initial"] = json!(initial);
    row["score"] = json!(score);
    row["sha"] = json!(sha);
    row["copies"] = json!(current.ops.len() - 7936);
    row["edits"] = json!(results);
    if c.submit && (score < initial || c.keep && score == initial && sha != parent) {
        let note=format!("Schedule raw copies at new times across {} packet neighborhoods with displacement up to {} and {} active names.",log.windows,c.drift,c.movers);
        let rec = db.submit(&text, parent, LANE, &note, start.elapsed().as_secs_f64())?;
        if rec.sha != sha || rec.score != score {
            return Err("submission mismatch".into());
        }
        row["receipt"] = json!([rec.seq, rec.status]);
    }
    if !c.output.is_empty() {
        std::fs::write(&c.output, text).map_err(|e| e.to_string())?
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(row)
}
