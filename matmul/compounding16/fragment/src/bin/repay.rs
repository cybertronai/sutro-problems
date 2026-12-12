//! Spend a bounded number of points on a projected line exchange.
//! Search repeatedly for independent repayments, optionally delaying
//! settlement even after a return to the initial price is available.
#[path = "repay/cli.rs"]
mod cli;
#[path = "repay/close.rs"]
mod close;
#[path = "repay/joint.rs"]
mod joint;
#[path = "repay/lifts.rs"]
mod lifts;
#[path = "repay/repairs.rs"]
mod repairs;
#[path = "repay/retouch.rs"]
mod retouch;
#[path = "repay/sites.rs"]
mod sites;
use repairs::Batch;
use serde_json::{json, Value};
use sites::{Layout, Targets};
use std::path::{Path, PathBuf};
use std::time::Instant;
use sutro16::{flow, sha256, Archive, Program};
use sutro_fragment::{
    parity::{self, charge},
    reserve, timing, Config, Stats, Trace, VARIED,
};

fn mix(seed: u64) -> u64 {
    let y = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let z = (y ^ (y >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
#[derive(Clone, Copy)]
struct Options {
    seed: u64,
    request: charge::Request,
    recovery: Option<charge::repair::Settings>,
    lift: Option<charge::lift::Settings>,
    parity: parity::Options,
    lines: usize,
    limit: usize,
    pair: Option<usize>,
    variant: Option<usize>,
    pre: usize,
    flow: usize,
    joint: joint::Settings,
    chain: bool,
    reserve: bool,
    retouch: usize,
    close: usize,
    credit: usize,
    mode: usize,
    rounds: usize,
    hold: usize,
    carry: usize,
    probes: usize,
    support: usize,
    reach: usize,
    sites: usize,
    min: usize,
    max: usize,
    stride: usize,
    beam: usize,
    alias: usize,
    delay: u8,
    drop: usize,
    detail: bool,
    check_all: bool,
}
impl Options {
    fn trace(self, p: &Program) -> Result<Trace<'_>, String> {
        Ok(Trace::new(p)?
            .with_delay(self.delay)
            .with_alias_slots(self.alias)
            .with_late_exports(true)
            .with_forks(true))
    }
    fn config(self, seed: u64) -> Config {
        Config {
            width: self.beam,
            span: 0,
            jitter: [0, 19, 35, 80, 170][(seed as usize >> 4) % 5],
            seed,
            pressure: [20, 30, 60, 90, 120][(seed as usize >> 9) % 5],
            mode: self.mode,
            ..Default::default()
        }
    }
}
#[derive(Default)]
struct Totals {
    recovery: charge::repair::Counts,
    lifts: charge::lift::Counts,
    lines: usize,
    eligible: usize,
    choices: usize,
    steps: usize,
    paid: usize,
    equal: usize,
    links: usize,
    raw: usize,
    repaid: usize,
    by_windows: usize,
    postponed: usize,
    carried: usize,
    probes: usize,
    support_probes: usize,
    support_hits: usize,
    strict: usize,
    work: Stats,
    cycles: usize,
    official: usize,
    joints: usize,
    offers: usize,
    expensive: usize,
    edge: usize,
    accepted: usize,
    secondary: usize,
    second_hits: usize,
    second_paid: usize,
    closures: usize,
    reversions: usize,
    offsets: usize,
}
impl Totals {
    fn json(&self) -> Value {
        let r = &self.recovery;
        let mut report = json!({"lines":self.lines,"eligible":self.eligible,"choices":self.choices,"steps":self.steps,
            "overdrawn":r.proposed,"deficit_cuts":r.overdraw,"order_solves":r.solves,
            "feasible":r.possible,"within_budget":r.affordable,"feasible_orders":r.states,"feasible_visits":r.visits,
            "charged":self.paid,"equal":self.equal,"contacts":self.links,"raw_contacts":self.raw,
            "repaid":self.repaid,"windows":self.by_windows,"postponed":self.postponed,
            "carried":self.carried,"probes":self.probes,"strict":self.strict,
            "support_probes":self.support_probes,"support_hits":self.support_hits,
            "closure_pairs":self.closures,"closure_trials":self.reversions,"closure_gain":self.offsets,
            "expanded":self.work.expanded,"limited":self.work.limited,"tier_changes":self.cycles,
            "joint_calls":self.joints,"joint_paid_offers":self.offers,"joint_paid_chosen":self.expensive,"joint_edge":self.edge,"official":self.official,"accepted":self.accepted,"retouch_trials":self.secondary,"retouched":self.second_hits,"recharged":self.second_paid});
        for (k, v) in [
            ("side_lines", r.side_lines),
            ("side_candidates", r.side_candidates),
            ("side_steps", r.side_steps),
            ("slots_released", r.released),
            ("slots_added", r.relocated),
            ("composed", r.composed),
        ] {
            report[k] = json!(v);
        }
        let u = &self.lifts;
        for (k, v) in [
            ("lifted", u.staged),
            ("lift_ops", u.moves),
            ("lift_pruned", u.removed),
            ("lift_overdraw", u.missing),
            ("lift_feasible", u.feasible),
            ("lift_states", u.states),
            ("lift_visits", u.visits),
        ] {
            report[k] = json!(v)
        }
        report
    }
}
fn check(db: &mut Archive, p: &Program) -> Result<(), String> {
    let ir = p.emit()?;
    let probe = db.official(&ir)?;
    if probe["score"] != p.score() || probe["sha256"] != sha256(&ir) {
        return Err("price or digest rejected by the independent checker".into());
    }
    Ok(())
}
fn reprice(p: &mut Program, n: usize, seed: u64, t: &mut Totals) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let mut r = seed;
    let mut pick = |m: usize| {
        r = mix(r.wrapping_add(0x9e3779b97f4a7c15));
        r as usize % m
    };
    let mut pairs = Vec::new();
    for _ in 0..n {
        let z = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 7, 9, 10, 12, 16][pick(18)];
        pairs.push((z, z + 1 + pick(3)));
    }
    let old = p.score();
    let changes = flow::walk(p, &pairs, 10, &mut pick)?;
    t.cycles += changes.iter().map(|x| x.2).sum::<usize>();
    let (a, b) = pairs[pick(n)];
    t.cycles += parity::aliases::assign(p, a, b, seed, 1 + pick(2))?;
    if p.score() > old {
        return Err("tier assignment increased the price".into());
    }
    Ok(())
}
fn save(folder: Option<&Path>, p: &Program, name: &str) -> Result<(), String> {
    if let Some(dir) = folder {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        std::fs::write(dir.join(format!("{name}.ir")), p.emit()?).map_err(|e| e.to_string())?;
    }
    Ok(())
}

struct Search<'a> {
    db: &'a mut Archive,
    tally: Totals,
    before: usize,
    base: Layout,
    c: Options,
    path: Option<PathBuf>,
    log: Vec<Value>,
}
impl Search<'_> {
    fn attempt(
        &mut self,
        entry: charge::Variant,
        id: usize,
        index: usize,
        seed: u64,
    ) -> Result<Program, String> {
        let c = self.c;
        let mut p = entry.change.program;
        let start = p.score();
        let initial = Layout::new(&p)?;
        let mut targets = Targets::new(&initial, &entry.contacts);
        let mut lines = close::Lines::new(id);
        let folder = self
            .path
            .as_ref()
            .map(|d| d.join(format!("{id:03}-{index:02}")));
        let dir = folder.as_deref();
        save(dir, &p, "000-paid")?;
        self.tally.paid += usize::from(start > self.before);
        self.tally.equal += usize::from(start == self.before);
        self.tally.links += entry.contacts.len();
        self.tally.raw += entry.contacts.iter().filter(|x| x.kind != 2).count();
        if c.check_all {
            check(self.db, &p)?;
            self.tally.official += 1;
        }
        let mut trail = vec![];
        let mut bank = None;
        let mut settled = false;
        for i in 1..=c.rounds {
            if p.score() < self.before {
                break;
            }
            if i == c.drop {
                continue;
            }
            self.tally.steps += 1;
            let tick = mix(seed ^ (i as u64).wrapping_mul(0x517cc1b727220a95));
            let layout = Layout::new(&p)?;
            let mut sites = if c.support > 0 {
                targets.support(&p, &self.base, &layout, c, tick)?
            } else {
                vec![]
            };
            if c.probes > 0 {
                sites.extend(targets.offers(&self.base, &layout, c, tick));
            }
            let trace = c.trace(&p)?;
            let result = Batch::explore(&trace, &sites, c, mix(tick), &mut self.tally)?;
            let old = p.score();
            let ordinary = old
                .checked_sub(result.gain)
                .ok_or("excessive repair gain")?;
            let combo = if c.joint.enabled(i, c.rounds) && ordinary >= self.before {
                joint::select(
                    &p,
                    &trace,
                    &result,
                    &sites,
                    c,
                    mix(tick ^ 0xe7785c),
                    &mut self.tally,
                )?
            } else {
                None
            };
            let price = combo.as_ref().map_or(ordinary, |s| s.program.score());
            let mut combo_detail = Value::Null;
            let strict = price < self.before;
            let redeem = strict || i > c.hold || i == c.rounds || old == self.before;
            if old > self.before && price <= self.before {
                settled = true;
            }
            if price < old {
                let winners = result
                    .strict
                    .iter()
                    .map(|&j| result.edits[j].site)
                    .collect::<Vec<_>>();
                let marks = combo
                    .as_ref()
                    .filter(|s| !s.sites.is_empty())
                    .map_or(&winners[..], |s| &s.sites[..]);
                targets.mark(&layout, marks);
                if !redeem {
                    self.tally.postponed += 1;
                    if price <= self.before && bank.is_none() {
                        let tied = if let Some(v) = &combo {
                            v.program.clone()
                        } else {
                            result.apply(&p, true, false, &mut self.tally)?
                        };
                        save(dir, &tied, &format!("{i:03}-bank"))?;
                        if c.check_all {
                            check(self.db, &tied)?;
                            self.tally.official += 1;
                        }
                        bank = Some(tied);
                    }
                }
            }
            if let Some(v) = combo.filter(|_| redeem || price == old) {
                combo_detail = v.detail;
                p = v.program;
                save(dir, &p, &format!("{i:03}-joint"))?;
            } else if result.changed(redeem) {
                p = result.apply(&p, redeem, !strict, &mut self.tally)?;
                save(dir, &p, &format!("{i:03}-edit"))?;
            }
            let edited = p.score();
            if c.check_all {
                check(self.db, &p)?;
                self.tally.official += 1;
            }
            if edited >= self.before {
                reprice(&mut p, c.flow, mix(tick ^ 0xe78002), &mut self.tally)?;
            }
            let flow_price = p.score();
            let closed = if c.close > 0 && flow_price >= self.before {
                let result = lines.close(
                    &mut p,
                    &mut targets,
                    c,
                    mix(tick ^ 0x84a119),
                    &mut self.tally,
                )?;
                if !result.is_null() {
                    if c.check_all {
                        check(self.db, &p)?;
                        self.tally.official += 1
                    }
                    save(dir, &p, &format!("{i:03}-closed"))?;
                }
                result
            } else {
                Value::Null
            };
            let priced = p.score();
            if c.check_all && c.flow > 0 {
                check(self.db, &p)?;
                self.tally.official += 1;
            }
            if c.reserve && priced == self.before && i < c.rounds && c.retouch > 0 {
                save(dir, &p, &format!("{i:03}-bank"))?;
                bank = Some(p.clone());
            }
            let next = if i < c.rounds && c.retouch > 0 && priced >= self.before {
                let moved = retouch::next(
                    &mut p,
                    &mut targets,
                    c,
                    id,
                    self.before,
                    mix(tick ^ 0xe4563),
                    &mut self.tally,
                )?;
                if c.check_all && !moved.is_null() {
                    check(self.db, &p)?;
                    self.tally.official += 1;
                }
                lines.mark(&moved);
                moved
            } else {
                Value::Null
            };
            let end = p.verify()?;
            if priced > edited || edited != if redeem { price } else { old } {
                return Err("repayment accounting mismatch".into());
            }
            save(dir, &p, &format!("{i:03}-priced"))?;
            trail.push(
                json!({"step":i,"seed":tick,"before":old,"edited":edited,"score":end,
                 "redeem":redeem,"batch":result.details(),"priced":priced,"flow":flow_price,
                 "closed":closed,"retouch":next,"joint":combo_detail}),
            );
        }
        let banked = p.score() > self.before && bank.is_some();
        if banked {
            p = bank.ok_or("lost repayment")?;
        }
        let score = p.verify()?;
        self.tally.repaid += usize::from(start > self.before && score <= self.before);
        self.tally.by_windows += usize::from(settled);
        if c.check_all && c.rounds > 0 {
            check(self.db, &p)?;
            self.tally.official += 1;
        }
        if c.detail || score < self.before {
            self.log.push(
                json!({"pair":id,"variant":index,"seed":seed,"start":start,"end":score,
               "initial":entry.nominal,"defects":entry.defects,"projected":entry.change.details,
               "banked":banked,"digest":sha256(&p.emit()?),"rounds":trail}),
            );
        }
        Ok(p)
    }
    fn run(&mut self, base: &Program) -> Result<Program, String> {
        let c = self.c;
        let mut p = base.clone();
        reprice(&mut p, c.pre, mix(c.seed ^ 0x9bc1), &mut self.tally)?;
        if p.score() < self.before {
            return Ok(p);
        }
        if let Some(cfg) = c.lift {
            return self.products(p, cfg);
        }
        let mut best = p.clone();
        let mut t = c.trace(&p)?;
        let mut ids = if let Some(id) = c.pair {
            vec![id]
        } else {
            (0..768)
                .filter(|v| {
                    v / 16 % 16 < v % 16 && c.parity.mask & [1, 2, parity::INNER][v / 256] != 0
                })
                .collect::<Vec<_>>()
        };
        ids.sort_unstable_by_key(|&id| mix(c.seed ^ (id as u64).wrapping_mul(0x681b95fb72fdf231)));
        for id in ids.into_iter().take(c.lines) {
            let seed = mix(c.seed ^ (id as u64).wrapping_mul(0x9e3779b97f4a7c15));
            let opts = parity::Options {
                cfg: c.config(seed),
                ..c.parity
            };
            let (entries, observed) = if let Some(settings) = c.recovery {
                charge::overdraw(&t, id, opts, c.request, settings)?
            } else {
                charge::menu(&t, id, opts, c.request)?
            };
            let total = &mut self.tally.recovery;
            let part = observed.recovery;
            total.proposed += part.proposed;
            total.overdraw += part.overdraw;
            total.solves += part.solves;
            total.possible += part.possible;
            total.affordable += part.affordable;
            total.states += part.states;
            total.visits += part.visits;
            total.side_lines += part.side_lines;
            total.side_candidates += part.side_candidates;
            total.side_steps += part.side_steps;
            total.released += part.released;
            total.relocated += part.relocated;
            total.composed += part.composed;
            self.tally.lines += 1;
            self.tally.eligible += observed.eligible;
            self.tally.choices += observed.projected;
            let mut seen = std::collections::BTreeSet::new();
            for (j, entry) in entries.into_iter().enumerate() {
                if c.variant.is_some_and(|k| k != j) {
                    continue;
                }
                if !seen.insert(sha256(&entry.change.program.emit()?)) {
                    continue;
                }
                let child = self.attempt(entry, id, j, mix(seed ^ j as u64))?;
                let advance = c.chain && child.score() == self.before && child != p;
                if child.score() <= best.score() {
                    best = child;
                }
                if best.score() < self.before
                    || c.limit != 0 && self.tally.paid + self.tally.equal >= c.limit
                {
                    return Ok(best);
                }
                if advance {
                    self.tally.accepted += 1;
                    drop(t);
                    p = best.clone();
                    self.base = Layout::new(&p)?;
                    t = c.trace(&p)?;
                    break;
                }
            }
        }
        Ok(best)
    }
}
fn main() -> Result<(), String> {
    let Some(cmd) = cli::read()? else {
        return Ok(());
    };
    let mut db = Archive::open()?;
    for j in 0..cmd.repeat {
        let now = Instant::now();
        let seed = cmd.c.seed.wrapping_add((j as u64).wrapping_mul(cmd.stride));
        let c = Options { seed, ..cmd.c };
        let raw = if let Some(path) = &cmd.file {
            std::fs::read_to_string(path).map_err(|e| e.to_string())?
        } else if cmd.parent == "seed" {
            include_str!("../../../seeds/best_62036.ir").to_owned()
        } else {
            let k = if cmd.parent == "best" {
                db.best()?
            } else {
                db.identify(&cmd.parent)?
            };
            db.fetch(&k)?
        };
        let parent = sha256(&raw);
        let p = Program::parse(&raw)?;
        let before = p.verify()?;
        let mut search = Search {
            db: &mut db,
            tally: Totals::default(),
            before,
            base: Layout::new(&p)?,
            c,
            path: cmd.save.as_ref().map(|dir| dir.join(seed.to_string())),
            log: vec![],
        };
        let q = search.run(&p)?;
        let score = q.verify()?;
        let ir = q.emit()?;
        let child = sha256(&ir);
        let seconds = now.elapsed().as_secs_f64();
        let mut report = json!({"args":cmd.args,"parent":parent,"before":before,"seed":seed,"score":score,
               "child":child,"totals":search.tally.json(),"history":search.log,"seconds":seconds});
        if cmd.check || c.check_all {
            check(&mut db, &q)?;
            report["verified"] = json!(true);
        }
        if score < before && cmd.submit {
            let note = format!(
                "Repaid a projected line exchange, seed {seed}, settings {}",
                cmd.args.join(" ")
            );
            let receipt = db.submit(&ir, &parent, "rust_fragment", &note, seconds)?;
            report["receipt"] = json!({"status":receipt.status,"seq":receipt.seq,"score":receipt.score,"sha":receipt.sha});
        }
        if let Some(pattern) = &cmd.out {
            if cmd.repeat == 1 || score < before {
                std::fs::write(pattern.replace("%seed", &seed.to_string()), &ir)
                    .map_err(|e| e.to_string())?;
            }
        }
        println!("{report}");
    }
    Ok(())
}
