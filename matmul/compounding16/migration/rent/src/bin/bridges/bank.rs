//! Combine endpoint-preserving schedules on disjoint intervals.
//! The bank retains one proposal per operation bin, using stable seeded
//! priorities. Optionally settle the entire set's pooled-tier capacity
//! and score simultaneously, dropping groups that lose score.
use super::{json, search_with, Config, Patch, Program, Value, N};
use sutro16::Op;

#[derive(Clone, Copy)]
pub struct Params {
    pub passes: usize,
    pub bulk: usize,
    pub prune: usize,
    pub dots: bool,
    pub aliases: bool,
    pub rescue: usize,
    pub sweep: usize,
    pub choice: super::pieces::Choice,
    pub ties: usize,
    pub bin: usize,
    pub take: usize,
    pub favor: usize,
    pub shorter: bool,
    pub price: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            passes: 0,
            bulk: 0,
            prune: 0,
            dots: false,
            aliases: false,
            rescue: 0,
            sweep: 0,
            choice: super::pieces::Choice::default(),
            ties: 0,
            bin: 12,
            take: 256,
            favor: 0,
            shorter: false,
            price: 0,
        }
    }
}
#[derive(Default)]
pub struct Bank {
    bins: Vec<Option<(u64, Patch)>>,
    state: u64,
    cfg: Params,
    seen: usize,
}
impl Bank {
    pub fn deferred(&self) -> bool {
        self.enabled() && self.cfg.bulk > 0
    }
    pub fn enabled(&self) -> bool {
        !self.bins.is_empty()
    }
    fn new(cfg: Params, seed: u64, n: usize) -> Self {
        Self {
            bins: vec![None; n.div_ceil(cfg.bin) + 1],
            state: seed,
            cfg,
            seen: 0,
        }
    }
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut a = self.state;
        a = (a ^ (a >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        a = (a ^ (a >> 27)).wrapping_mul(0x94D049BB133111EB);
        a ^ (a >> 31)
    }
    pub fn insert(&mut self, p: &Program, q: Patch) {
        if !self.enabled()
            || q.saving != 0 && !self.deferred()
            || !q.flips.is_empty()
            || !q.balanced.is_empty()
        {
            return;
        }
        if q.plan.plain
            && q.order.iter().enumerate().all(|(k, &i)| {
                i == q.lo + k && q.ops[k] == p.ops[i] && q.tiers[k] == p.tiers[N + i]
            })
        {
            return;
        }
        self.seen += 1;
        let mut priority = self.next() >> 2;
        let class = if !q.plan.plain {
            1
        } else if q.plan.rotate {
            2
        } else if q.plan.closed {
            3
        } else {
            4
        };
        if class == self.cfg.favor {
            priority |= 1u64 << 63;
        }
        if self.deferred() && q.remote > 0 {
            priority |= 1u64 << 62;
        }
        if self.cfg.shorter {
            priority >>= 3;
            if self.deferred() && q.remote > 0 {
                priority |= 1u64 << 63;
            } else if q.hi - q.lo > q.order.len() {
                priority |= 1u64 << 62;
            } else if q.hi - q.lo == q.order.len() {
                priority |= 1u64 << 61;
            } else {
                return;
            }
        }
        let bin = (q.lo + q.hi) / 2 / self.cfg.bin;
        if self.bins[bin].as_ref().is_none_or(|(v, _)| priority > *v) {
            self.bins[bin] = Some((priority, q));
        }
    }
    fn choose(self, n: usize) -> Vec<Patch> {
        let mut list = self.bins.into_iter().flatten().collect::<Vec<_>>();
        list.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
        let mut used = vec![false; n];
        let mut chosen = vec![];
        for (_, q) in list {
            let range = &mut used[q.lo..q.hi];
            if range.contains(&true) {
                continue;
            }
            range.fill(true);
            chosen.push(q);
            if chosen.len() >= self.cfg.take {
                break;
            }
        }
        chosen.sort_unstable_by_key(|q| q.lo);
        chosen
    }
}
/// Renumber once from left to right. Endpoints of every retained
/// lifetime lie in their original bins or cross a bin unchanged.
pub(super) fn compose(p: &Program, plans: &[&Patch]) -> Result<Program, String> {
    let mut ids = (0..p.tiers.len()).collect::<Vec<_>>();
    let mut q = Program {
        ops: Vec::with_capacity(p.ops.len() + plans.len()),
        tiers: p.tiers[..N].to_vec(),
        outputs: vec![],
    };
    let copy = |i: usize, ids: &mut [usize], q: &mut Program| {
        let old = p.ops[i];
        q.ops.push(Op {
            code: old.code,
            a: ids[old.a],
            b: ids[old.b],
        });
        ids[N + i] = q.tiers.len();
        q.tiers.push(p.tiers[N + i]);
    };
    let mut next = 0;
    for patch in plans {
        for i in next..patch.lo {
            copy(i, &mut ids, &mut q);
        }
        let mut extra = [usize::MAX; 2];
        for ((&i, &tier), op) in patch.order.iter().zip(&patch.tiers).zip(&patch.ops) {
            let read = |v: usize| {
                if v >= N + patch.hi {
                    extra[v - N - patch.hi]
                } else {
                    ids[v]
                }
            };
            q.ops.push(Op {
                code: op.code,
                a: read(op.a),
                b: read(op.b),
            });
            if i >= patch.hi {
                extra[i - patch.hi] = q.tiers.len();
            } else {
                ids[N + i] = q.tiers.len();
            }
            q.tiers.push(tier);
        }
        next = patch.hi;
    }
    for i in next..p.ops.len() {
        copy(i, &mut ids, &mut q);
    }
    q.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
    let estimate = p.score() as i32 - plans.iter().map(|plan| plan.saving).sum::<i32>();
    if q.verify()? as i32 != estimate {
        return Err("joint charge differs from the sum of provisional charges".into());
    }
    Ok(q)
}

/// Starting with every selected block, retain a block when the exact
/// joint flow can restore it at no loss. Otherwise split it into smaller
/// pieces and retry until the pass budget is spent.
fn joint(p: &Program, plans: &[Patch], c: &Config, seed: u64) -> Result<(Program, Value), String> {
    if c.bank.prune > 0 {
        return super::prune::joint(p, plans, c, seed);
    }
    let stored = (c.loan.reflow > 0)
        .then(|| super::pricing::Prices::select(p, c.loan.tier, c.loan.partner, c.loan.smooth));
    let mut stack = vec![(0, plans.len())];
    let mut checks = 0;
    let mut accepted = vec![];
    let mut best = None;
    let mut swaps = 0;
    let mut provisional = 0;
    let mut first = None;
    while let Some((a, b)) = stack.pop() {
        let n = accepted.len();
        accepted.extend(plans[a..b].iter());
        let mut candidate = compose(p, &accepted)?;
        let raw = candidate.score();
        let changes = if let Some(r) = &stored {
            r.recover(&mut candidate, &accepted, seed, c.bank.ties, false)?
                .0
        } else {
            super::assign::assign(
                &mut candidate,
                c.loan.tier,
                c.loan.partner,
                seed,
                c.bank.ties,
            )?
        };
        checks += 1;
        let price = candidate.score();
        first.get_or_insert(price);
        if price <= p.score() {
            best = Some(candidate);
            swaps = changes;
            provisional = raw;
            if price < p.score() {
                break;
            }
        } else {
            accepted.truncate(n);
            if b > a + 1 {
                let m = (a + b) / 2;
                stack.push((m, b));
                stack.push((a, m));
            }
        }
        if checks >= c.bank.bulk {
            break;
        }
    }
    let schedule = best.unwrap_or_else(|| p.clone());
    schedule.addresses()?;
    Ok((
        schedule,
        json!({"retained":accepted.len(),"tested":checks,"recolored":swaps,"provisional":provisional,"first":first}),
    ))
}

pub fn prepare(p: &Program, c: &Config, seed: u64) -> Result<(Program, Value), String> {
    let mut schedule = p.clone();
    let mut trace = c
        .bank
        .choice
        .enabled()
        .then(|| super::pieces::Trace::new(p));
    let mut passes = vec![];
    let mut run = c.clone();
    run.neutral = false;
    run.exchange = 0;
    if c.bank.bulk == 0 {
        run.loan.tier = 0;
        run.loan.pool = false;
        run.loan.debt = 0;
        run.loan.exact = false;
        run.loan.reflow = 0;
    }
    let original = p.score();
    for pass in 0..c.bank.passes {
        if c.gather.width > 0 || c.chunks.count > 0 {
            run.stream.seed = (seed as usize).wrapping_add(pass.wrapping_mul(65537));
        }
        if c.bank.sweep > 0 {
            let step = pass % (c.bank.sweep.abs_diff(c.loan.tier) + 1);
            let z = if c.bank.sweep > c.loan.tier {
                c.loan.tier + step
            } else {
                c.loan.tier - step
            };
            run.loan.tier = z;
            run.loan.partner = z + c.loan.partner - c.loan.tier;
        }
        let mut bank = Bank::new(
            c.bank,
            seed.wrapping_add((pass as u64) << 32),
            schedule.ops.len(),
        );
        let (direct, stats) = search_with(&schedule, &run, &mut bank)?;
        if let Some(q) = direct {
            schedule = q.apply(&schedule)?;
            passes.push(json!({"direct":stats["move"],"tried":stats["tried"]}));
            break;
        }
        let count = bank.seen;
        let chosen = bank.choose(schedule.ops.len());
        if let Some(t) = trace.as_mut() {
            t.step(&chosen);
        }
        let mut tally = [0; 4];
        for q in &chosen {
            let class = if !q.plan.plain {
                0
            } else if q.plan.rotate {
                1
            } else if q.plan.closed {
                2
            } else {
                3
            };
            tally[class] += 1;
        }
        passes.push(
            json!({"neutral":count,"selected":chosen.len(),"kinds":tally,"tried":stats["tried"]}),
        );
        if c.chunks.count > 0 {
            passes.last_mut().unwrap()["chunks"] = stats["chunks"].clone();
        }
        if c.gather.width > 0 || c.chunks.count > 0 {
            passes.last_mut().unwrap()["gather"] = stats["gather"].clone();
        }
        if c.bank.bulk > 0 {
            let (mut prev, settled) =
                joint(&schedule, &chosen, &run, seed.wrapping_add(pass as u64))?;
            let entry = passes.last_mut().unwrap();
            entry["offers"] = entry["neutral"].take();
            entry.as_object_mut().unwrap().remove("neutral");
            entry["joint"] = settled;
            entry["screen"] = stats["pool"].clone();
            if run.loan.chase > 0 {
                entry["chase"] = stats["chase"].clone();
                entry["loans"] = stats["loans"].clone();
            }
            if run.bank.shorter {
                entry["copies"] = json!([schedule.ops.len() - 7936, prev.ops.len() - 7936]);
            }
            if run.loan.feedback > 0 {
                entry["feedback"] = stats["feedback"].clone();
            }
            if run.loan.tighten > 0 {
                entry["tighten"] = stats["tighten"].clone();
            }
            if run.loan.multi() {
                entry["levels"] = stats["levels"].clone();
            }
            if c.bank.sweep > 0 {
                entry["pair"] = json!([run.loan.tier, run.loan.partner]);
            }
            if c.bank.dots || c.bank.aliases {
                let score = prev.score();
                let solve = if c.bank.aliases {
                    sutro_fragment::parity::aliases::assign
                } else {
                    sutro_fragment::parity::dots::assign
                };
                let changed = solve(
                    &mut prev,
                    run.loan.tier,
                    run.loan.partner,
                    seed.wrapping_add(pass as u64),
                    c.bank.ties,
                )?;
                if prev.verify()? > score {
                    return Err("dot reassignment lost score".into());
                }
                prev.addresses()?;
                entry[if c.bank.aliases { "aliases" } else { "dots" }] =
                    json!([changed, score - prev.score()]);
            }
            let done = prev == schedule && c.bank.sweep == 0 || prev.score() < original;
            schedule = prev;
            if done {
                break;
            }
        } else {
            if chosen.is_empty() {
                break;
            }
            let prior = schedule.ops.len();
            schedule = compose(&schedule, &chosen.iter().collect::<Vec<_>>())?;
            if c.gather.width > 0 || c.chunks.count > 0 {
                passes.last_mut().unwrap()["copies"] =
                    json!([prior - 7936, schedule.ops.len() - 7936]);
            }
            schedule.addresses()?;
        }
    }
    if let Some(t) = trace.filter(|_| schedule.score() == original) {
        let (picked, stats) = t.select(p, &schedule, c.bank.choice, seed)?;
        passes.last_mut().unwrap()["components"] = stats;
        schedule = picked;
    }
    if schedule.verify()? > original {
        return Err("packed schedule lost score".into());
    }
    Ok((schedule, Value::Array(passes)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interior_penalties_bound_independent_full_assignments() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let c = Config {
            lift: 28,
            settle: 16,
            retire: 1,
            min: 4,
            max: 4,
            mate_tier: 2,
            enter: true,
            costed: true,
            bank: Params {
                passes: 1,
                bin: 9,
                take: 84,
                bulk: 12,
                prune: 1,
                ..Params::default()
            },
            loan: super::super::balance::Options {
                pool: true,
                tier: 1,
                partner: 2,
                debt: 8,
                tighten: 3,
                levels: [[3, 4], [5, 6], [0, 0], [0, 0]],
                smooth: 12,
                ..Config::default().loan
            },
            ..Config::default()
        };
        let mut batch = Bank::new(c.bank, 739415, p.ops.len());
        search_with(&p, &c, &mut batch).unwrap();
        let chosen = batch.choose(p.ops.len());
        assert!(chosen.len() > 10);
        for patch in chosen.iter().take(32) {
            let mut q = patch.draft(&p);
            for (z, w) in c.loan.pairs() {
                super::super::assign::assign(&mut q, z, w, 0, 0).unwrap();
            }
            assert!(patch.remote >= p.score() as i32 - q.verify().unwrap() as i32);
            q.addresses().unwrap();
        }
    }
    #[test]
    fn disjoint_pack_replays_the_same_charge() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let c = Config {
            lift: 22,
            settle: 16,
            retire: 1,
            min: 4,
            max: 4,
            mate_tier: 2,
            enter: true,
            bank: Params {
                passes: 2,
                bin: 9,
                take: 84,
                ..Params::default()
            },
            ..Config::default()
        };
        let (a, steps) = prepare(&p, &c, 17).unwrap();
        let (b, other) = prepare(&p, &c, 17).unwrap();
        assert_eq!(steps, other);
        assert!(a.verify().unwrap() <= p.score());
        assert_eq!(a.emit().unwrap(), b.emit().unwrap());
        assert_ne!(a.emit().unwrap(), p.emit().unwrap());
        let mut later = c;
        later.loan.pool = true;
        later.loan.tier = 1;
        later.loan.partner = 2;
        later.loan.reflow = 1;
        // Without bulk, a choice for later exact assignments must not alter packing.
        let (unchanged, logs) = prepare(&p, &later, 17).unwrap();
        assert_eq!(logs, steps);
        assert_eq!(a.emit().unwrap(), unchanged.emit().unwrap());
    }
}
