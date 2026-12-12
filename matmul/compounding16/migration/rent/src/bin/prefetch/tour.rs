//! Carry exact capacity repairs along a path. Probe reductions at the
//! other ends of changed intervals as well as near the original conflict.
use super::{json, loan, scramble, Config, Index, Program, Proposal, Reverse, Stats, Value};
use crate::{
    search::escape::{batch, capture, price, Counts},
    Archive, Instant,
};
use std::collections::BTreeSet;

fn probes(t: &Index<'_>, h: &Proposal, c: &Config) -> Vec<(usize, usize, u64)> {
    let mut anchors = BTreeSet::new();
    let mut add = |at: usize| {
        if at == 0 || at > t.p.ops.len() {
            return;
        }
        let rank = t.products.partition_point(|&i| i + 1 < at).min(4095);
        anchors.insert(rank);
    };
    add(h.anchor.start);
    add(h.anchor.stop);
    for &(i, _) in &h.changes {
        let (a, b, _) = t.lives[i];
        add(a);
        add(b);
    }
    let mut probes = BTreeSet::new();
    for at in anchors {
        for width in [6usize, 8, 10, 12, 14, 16] {
            for a in at.saturating_sub(width - 1)..=at.min(4096 - width) {
                let b = a + width;
                let seed = scramble(h.salt ^ ((a as u64) << 32) ^ (b as u64));
                probes.insert((seed, a, b));
            }
        }
    }
    probes
        .into_iter()
        .take(c.repair)
        .map(|(seed, a, b)| (a, b, seed))
        .collect()
}

fn step_config(c: &Config, step: usize, excess: usize) -> Config {
    let seed = scramble(c.seed.wrapping_add(step as u64 * 23));
    let mut cfg = Config {
        seed,
        debt: c.debt - excess,
        ..c.clone()
    };
    if c.mix {
        let choices = [
            (3, 4),
            (5, 6),
            (2, 3),
            (4, 5),
            (5, 6),
            (6, 7),
            (3, 4),
            (7, 8),
            (4, 6),
            (3, 4),
            (8, 9),
            (17, 18),
            (5, 6),
            (6, 7),
            (2, 3),
            (c.floor, c.project),
        ];
        (cfg.floor, cfg.project) = choices[seed as usize % choices.len()];
    }
    cfg
}

#[derive(Default)]
struct Log {
    steps: usize,
    windows: usize,
    complete: usize,
    seen: usize,
    considered: usize,
    accepted: usize,
    edited: usize,
    carried: usize,
    restored: usize,
    debt: usize,
    repaid: usize,
    stats: Stats,
    post: Counts,
}
impl Log {
    fn report(&self) -> Value {
        json!({"steps":self.steps,"windows":self.windows,"complete":self.complete,"states":self.stats.states,
            "stats":self.stats.json(),"post":self.post.report(),"tour":{"seen":self.seen,"considered":self.considered,
            "accepted":self.accepted,"edited":self.edited,"carried":self.carried,"restored":self.restored,
            "debt":self.debt,"repaid":self.repaid}})
    }
}
#[derive(Default)]
struct Turn {
    report: Value,
    path: Vec<(Program, &'static str)>,
}
impl Turn {
    fn latest(&self) -> &Program {
        &self.path.last().unwrap().0
    }
    fn price(&mut self, c: &Config, label: &'static str, log: &mut Log) -> Result<(), String> {
        if c.settle == 0 {
            return Ok(());
        }
        let mut q = self.latest().clone();
        let delta = price(&mut q, c, &mut log.post)?;
        if delta > 0 {
            self.report[label] = json!(delta);
            self.path.push((q, label))
        }
        Ok(())
    }
}
fn attempt(
    t: &Index<'_>,
    h: &Proposal,
    c: &Config,
    initial: usize,
    log: &mut Log,
) -> Result<Option<Turn>, String> {
    let (q, search, _) = h.repair(t, c)?;
    log.windows += search.windows;
    log.complete += search.complete;
    log.stats.add(&search.stats);
    if q.addresses().is_err() {
        return Ok(None);
    }
    log.accepted += 1;
    if q == *t.p {
        return Ok(None);
    }
    log.edited += 1;
    let mut report = h.describe(t);
    report["repair"] = json!(search.history);
    report["candidate"] = json!(q.score());
    report["salt"] = json!(h.salt);
    let next = if c.shadow { t.p.clone() } else { q };
    let entry = next.score();
    log.debt += usize::from(entry > initial);
    let mut a = Turn {
        report,
        path: vec![(next, "loan")],
    };
    if c.mode & 256 != 0 && entry >= initial {
        a.price(c, "early", log)?
    }
    if c.repair > 0 && a.latest().score() >= initial {
        if let Some((q, patches)) = batch(a.latest(), c, probes(t, h, c), &mut log.post)? {
            a.report["patches"] = patches;
            a.path.push((q, "ends"));
        }
    }
    if c.mode & 256 == 0 || a.path.len() > 1 {
        a.price(c, "late", log)?
    }
    let score = a.latest().verify()?;
    if score > entry {
        return Err("endpoint repair raised score".into());
    }
    log.repaid += usize::from(entry > initial && score <= initial);
    a.report["score"] = json!(score);
    Ok(Some(a))
}
fn step(
    p: &Program,
    c: &Config,
    initial: usize,
    age: usize,
    log: &mut Log,
) -> Result<Option<Turn>, String> {
    let mut base = p.clone();
    sutro16::flow::pooled::assign(&mut base, c.floor, c.project, c.seed, 0)?;
    if base.score() < p.score() {
        let value = base.score();
        return Ok(Some(Turn {
            report: json!({"paired":p.score()-value,"score":value}),
            path: vec![(base, "paired")],
        }));
    }
    let t = Index::new(p)?;
    let prices = loan::collect(&t, c)?;
    log.seen += prices.proposals.len();
    let mut selected = None;
    let mut best = None;
    let limit = log.edited + c.escape;
    for (i, h) in prices.proposals.iter().take(c.trials).enumerate() {
        log.considered += 1;
        let Some(mut a) = attempt(&t, h, c, initial, log)? else {
            continue;
        };
        a.report["index"] = json!(i);
        let q = a.latest();
        let score = q.score();
        if (score <= initial || age < c.age) && q != p {
            let rank = (
                score >= initial,
                score.abs_diff(initial + c.risk),
                q.ops.len(),
                Reverse(h.salt),
            );
            if best.is_none_or(|old| rank < old) {
                best = Some(rank);
                selected = Some(a)
            }
            if score < initial {
                break;
            }
        }
        if log.edited >= limit {
            break;
        }
    }
    Ok(selected)
}
pub(crate) fn run(
    p: &Program,
    parent: &str,
    c: &Config,
    db: &mut Archive,
    start: Instant,
) -> Result<Value, String> {
    let initial = p.score();
    let mut home = p.clone();
    let mut current = p.clone();
    let mut log = Log::default();
    let mut age = 0;
    let mut winner = None;
    let mut stages = vec![];
    let mut path = vec![];
    for round in 0..c.tour {
        log.steps += 1;
        let cfg = step_config(c, round, current.score() - initial);
        let Some(mut a) = step(&current, &cfg, initial, age, &mut log)? else {
            if age > 0 {
                current = home.clone();
                age = 0;
                log.restored += 1
            }
            continue;
        };
        a.report["round"] = json!(round);
        a.report["seed"] = json!(cfg.seed);
        a.report["pair"] = json!([cfg.floor, cfg.project]);
        if a.latest().score() < initial {
            if current != *p {
                path.push((current, "lead"))
            }
            winner = Some(a.report);
            path.extend(a.path);
            break;
        }
        if c.detail {
            stages.push(a.report)
        }
        log.carried += 1;
        current = a.path.pop().unwrap().0;
        if current.score() == initial {
            home = current.clone();
            age = 0
        } else {
            age += 1
        }
    }
    if winner.is_none() {
        path.push((home, "endpoint"))
    }
    let mut rows = vec![];
    let mut key = parent.to_owned();
    for (q, stage) in &path {
        let publish = c.submit && (winner.is_some() || c.keep);
        let note=format!("Reassign storage on a residual path and move raw copies to repay the temporary slot at seed {}, stage {}.",c.seed,stage);
        let (next, mut row) = capture(db, &key, q, &note, start, publish)?;
        row["stage"] = json!(stage);
        rows.push(row);
        key = next;
    }
    let endpoint = &path.last().unwrap().0;
    if !c.expected.is_empty() && key != c.expected {
        return Err(format!("wrong tour endpoint {key}"));
    }
    if !c.output.is_empty() {
        std::fs::write(&c.output, endpoint.emit()?).map_err(|e| e.to_string())?
    }
    let mut row = log.report();
    row["parent"] = json!(parent);
    row["initial"] = json!(initial);
    row["score"] = json!(endpoint.score());
    row["copies"] = json!(endpoint.ops.len() - 7936);
    row["sha"] = json!(key);
    row["path"] = json!(rows);
    row["winner"] = json!(winner);
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    if c.detail {
        row["history"] = json!(stages)
    }
    Ok(row)
}
