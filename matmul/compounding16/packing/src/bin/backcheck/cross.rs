//! Joint prices for a swap across *different* output labels. The
//! baseline program stays available in every search. The price of a
//! change here is only a relaxed lower bound, never a program score.
use super::{Data, Event, Reverse};
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::Program;
use sutro_pack::{
    clock::{
        exact::{strip, Prices},
        Dot,
    },
    cross::{Catalog, Term},
    expanded::{interleave, Timeline},
    relay::Rents,
};

pub(super) struct Options {
    pub width: usize,
    pub mask: usize,
    pub limit: usize,
    pub slack: i64,
}

struct Fees {
    // At each even time reserve a newly computed partial. Between
    // adjacent real events one transfer may be inserted before the
    // second charge. One table row holds every possible later read.
    table: Vec<Vec<i64>>,
}
impl Fees {
    fn new(p: &Prices, exit: usize, jobs: usize) -> Self {
        let n = exit / 2;
        let mut charges = vec![vec![]; exit];
        for (z, row) in p.prefix.iter().enumerate().skip(1) {
            for t in 0..exit {
                if row[t + 1] != row[t] {
                    charges[t].push((z, row[t + 1] - row[t]));
                }
            }
        }
        let eval = |t: usize| {
            let mut dp = [0i64; 32];
            let mut result = Vec::with_capacity(n + 1 - t);
            let mut best = p.unit;
            for step in (2 * t)..exit {
                if !charges[step].is_empty() {
                    for &(z, cost) in &charges[step] {
                        dp[z] += cost;
                    }
                    best = (1..p.prefix.len())
                        .map(|z| dp[z] + p.unit * z as i64)
                        .min()
                        .unwrap();
                }
                if step & 1 == 0 && step + 1 < exit {
                    for slot in &mut dp[1..p.prefix.len()] {
                        *slot = (*slot).min(best)
                    }
                } else {
                    result.push(best);
                }
            }
            result
        };
        let mut table = vec![vec![]; n + 1];
        std::thread::scope(|s| {
            let workers = (0..jobs)
                .map(|id| {
                    s.spawn(move || {
                        (id..=n)
                            .step_by(jobs)
                            .map(|i| (i, eval(i)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            for h in workers {
                for (i, v) in h.join().unwrap() {
                    table[i] = v;
                }
            }
        });
        Self { table }
    }
    fn value(&self, from: usize, until: usize) -> i64 {
        assert!(from % 2 == 0 && until > from);
        self.table[from / 2][(until + 1) / 2 - from / 2 - 1]
    }
    fn cost(&self, dot: &Dot, credits: &[i64]) -> i64 {
        let fees = dot
            .intervals
            .iter()
            .map(|iv| (self.value(iv.from, iv.until), 1))
            .collect::<Vec<_>>();
        dot.choose(&fees, credits).price
    }
}
fn inputs(
    a: Term,
    b: Term,
    price: &[Vec<i64>],
    unit: i64,
    events: &[Vec<Event>],
    all: &[Data],
    solver: &mut Reverse,
) -> i64 {
    let mut total = 0;
    for side in 0..2 {
        // A shared operand still serves both time slots.
        if a.raw(side) == b.raw(side) {
            continue;
        }
        for (from, to) in [(a, b), (b, a)] {
            let r = from.raw(side);
            let mut group = events[r].clone();
            let shift = group
                .iter_mut()
                .find(|e| **e == (from.time / 2, false))
                .expect("product time");
            shift.0 = to.time / 2;
            group.sort_unstable();
            while group.last().unwrap().1 {
                group.pop();
            }
            let upper = 16 * unit * (price.len() - 1) as i64;
            total += solver.cost(&group, price, unit, upper) - all[r].base;
        }
    }
    total
}

pub(super) fn scan(
    parent: &Program,
    center: &Value,
    opt: &Options,
    price: &[Vec<i64>],
    unit: i64,
    events: &[Vec<Event>],
    all: &[Data],
    jobs: usize,
) -> Result<Value, String> {
    let start = Instant::now();
    if opt.width == 0 || opt.width > 4095 || !(1..=3).contains(&opt.mask) {
        return Err("Use a distance in 1..4095 and mask in 1..3".into());
    }
    let (stripped, _) = strip(parent)?;
    let (slots, _) = interleave(stripped.ops.len(), &[], &[], 2)?;
    let timeline = Timeline::new(&stripped, &slots)?;
    let prices = Prices::from_relay(center, &timeline)?;
    let cat = Catalog::new(&timeline.program, &timeline.lives)?;
    let terms = &cat.terms;
    if prices.unit != unit || prices.prefix.len() != price.len() {
        return Err("raw price unit mismatch".into());
    }
    let fees = Fees::new(&prices, cat.exit, jobs);
    let credit = vec![0; cat.exit + 1];
    let direct = Rents::new(&prices.prefix, unit);
    let mut base = vec![];
    for group in &cat.groups {
        let graph = Dot::spaced(group.clone(), cat.exit, 2)?;
        for iv in &graph.intervals {
            if direct.private(iv.from, &[iv.until]).fee != fees.value(iv.from, iv.until) {
                return Err(format!("transfer price mismatch {} {}", iv.from, iv.until));
            }
        }
        base.push(fees.cost(&graph, &credit))
    }
    let baseline =
        base.iter().sum::<i64>() + all.iter().map(|d| d.base).sum::<i64>() - prices.deduction;
    let score = parent.verify()?;
    if baseline != score as i64 * unit {
        return Err("crossings require tight base prices".into());
    }
    eprintln!(
        "Verified {} base in {:.2}s",
        score,
        start.elapsed().as_secs_f64()
    );
    let queue = std::sync::atomic::AtomicUsize::new(0);
    let worker = || {
        let mut totals = [[0usize; 4]; 2];
        let mut proposals = vec![];
        let mut solver = Reverse::default();
        loop {
            let begin = queue.fetch_add(8, std::sync::atomic::Ordering::Relaxed);
            if begin >= terms.len() {
                break;
            }
            if begin % 512 == 0 {
                eprintln!(
                    "Crossings {begin}/4096 at {:.2}s",
                    start.elapsed().as_secs_f64()
                );
            }
            for i in begin..(begin + 8).min(terms.len()) {
                let a = terms[i];
                for &b in &terms[(i + 1)..(i + opt.width + 1).min(terms.len())] {
                    if a.output == b.output {
                        continue;
                    }
                    let mut raw_cost = None;
                    for k in 0..2 {
                        if opt.mask & (1 << k) == 0 || (k == 1 && (a.add == 0 || b.add == 0)) {
                            continue;
                        }
                        let counter = &mut totals[k];
                        counter[0] += 1;
                        let Ok(before) = cat.shifted(a, b, k == 1) else {
                            continue;
                        };
                        let Ok(after) = cat.shifted(b, a, k == 1) else {
                            continue;
                        };
                        let inputs = *raw_cost.get_or_insert_with(|| {
                            inputs(a, b, price, unit, events, all, &mut solver)
                        });
                        let da = fees.cost(&before, &credit) - base[a.output];
                        let db = fees.cost(&after, &credit) - base[b.output];
                        let delta = inputs + da + db;
                        counter[1] += 1;
                        counter[2] += usize::from(delta < 0);
                        counter[3] += usize::from(delta == 0);
                        if delta <= opt.slack {
                            proposals.push((
                                delta,
                                [a.time / 2, b.time / 2, k * a.add / 2, k * b.add / 2],
                                inputs,
                                [da, db],
                                [i, b.output, a.output],
                            ));
                        }
                    }
                }
            }
        }
        (totals, proposals, solver.count)
    };
    let mut totals = [[0usize; 4]; 2];
    let mut edits = vec![];
    let mut states = 0;
    std::thread::scope(|s| {
        let workers = (0..jobs).map(|_| s.spawn(worker)).collect::<Vec<_>>();
        for h in workers {
            let (counts, mut list, n) = h.join().unwrap();
            for i in 0..2 {
                for j in 0..4 {
                    totals[i][j] += counts[i][j];
                }
            }
            edits.append(&mut list);
            states += n;
        }
    });
    edits.sort_unstable();
    edits.truncate(opt.limit);
    let crossings = edits.iter().map(|x| x.1).collect::<Vec<_>>();
    Ok(
        json!({"sha":center["ir_sha256"],"score":score,"unit":unit,"base":baseline,"width":opt.width,
         "mask":opt.mask,"limit":opt.limit,"slack":opt.slack,"tested":totals,"states":states,
         "proposals":edits,"crossings":crossings,"seconds":start.elapsed().as_secs_f64()}),
    )
}
