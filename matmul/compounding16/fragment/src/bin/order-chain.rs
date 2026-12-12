//! Compose exact bounded-order solves and zero-cost tier cycles.
//! The default arm has no repair beam. --follow adds optional probes
//! selected at the changed contacts of mathematical products.
//! Every round has its own random stream for matched omissions.
#[path = "order-chain/follow.rs"]
mod follow;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Instant;
use sutro16::{flow, sha256, Archive, Program};
use sutro_fragment::{
    parity::{
        aliases,
        marginal::frontier::forks::{
            order,
            triple::{
                self,
                loans::{self, Loans},
                shared::{self, Shared},
                slots::{self, Slots},
            },
        },
    },
    Trace,
};

#[derive(Clone, Copy)]
struct Draw(u64);
impl Draw {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn choose<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.next() as usize % v.len()]
    }
    fn index(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
}

#[derive(Clone, Copy)]
struct Options {
    tiers: u32,
    first: usize,
    loan_mask: Option<usize>,
    loan_age: Option<usize>,
    seed: u64,
    steps: usize,
    width: usize,
    flow: usize,
    initial: usize,
    mask: usize,
    drop: usize,
    skip_flow: usize,
    hold: bool,
    detail: bool,
    targets: usize,
    shift: usize,
    sites: usize,
    group_gap: usize,
    group_limit: usize,
    sum_groups: order::SumGroups,
    redirect_gap: usize,
    redirect_size: usize,
    tie_mask: usize,
    paid_mask: usize,
    settle: usize,
    exterior: order::Exterior,
    copy: Option<order::CopyBands>,
    follow: follow::Settings,
    local_terms: bool,
    order_slack: usize,
    paid_round: usize,
    paid_interval: usize,
    raw_hold_gap: usize,
    handoff_gap: usize,
    share_gap: usize,
    cover: order::Cover,
    fold_reloads: bool,
    max_tier: usize,
    jumps: order::jumps::Policy,
}

fn price(
    q: &mut Program,
    seed: u64,
    n: usize,
    alias: bool,
) -> Result<Vec<(usize, usize, usize)>, String> {
    let mut r = Draw(seed);
    let mut pairs = Vec::with_capacity(n);
    for _ in 0..n {
        let a = r.choose(&[
            1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19, 21,
        ]);
        let b = a + r.choose(&[1, 1, 1, 1, 2, 2, 3, 4]);
        pairs.push((a, b));
    }
    if n == 0 {
        return Ok(vec![]);
    }
    let mut changes = flow::walk(q, &pairs, 10, |limit| r.index(limit))?;
    if alias {
        let (a, b) = r.choose(&pairs);
        let n = aliases::assign(q, a, b, r.next(), r.choose(&[1, 1, 2]))?;
        if n > 0 {
            changes.push((a, b, n));
        }
    }
    Ok(changes)
}

struct Plan {
    tiers: u32,
    first: usize,
    kind: &'static str,
    pair: [usize; 2],
    slots: Slots,
    loans: Loans,
    sweep: Option<loans::Sweep>,
    copy: Option<order::CopyBands>,
    cfg: order::Options,
    flex: order::Flexibility,
    jumps: order::jumps::Policy,
    price_seed: u64,
}
impl Plan {
    fn new(c: Options, step: usize) -> Self {
        let mut r = Draw(c.seed ^ ((step as u64) << 32));
        let arm = r.index(12);
        let low = r.choose(&[3, 3, 3, 4]);
        let high = if low == 3 && r.index(4) != 0 {
            4
        } else {
            r.choose(&[5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 22])
        };
        let slots = Slots {
            tiers: [low, high],
            start: [r.index(2 * low - 1), r.index(2 * high - 1)],
            width: 1,
        };
        let wide = r.choose(&[
            [2, 3],
            [2, 4],
            [1, 6],
            [1, 7],
            [1, 10],
            [1, 11],
            [1, 12],
            [1, 14],
        ]);
        let common = r.choose(&[
            [1, 2],
            [1, 2],
            [1, 2],
            [1, 3],
            [1, 3],
            [1, 4],
            [1, 4],
            [1, 5],
        ]);
        let pair = if arm == 0 && c.mask & 4 != 0 {
            wide
        } else {
            common
        };
        let kind = if (2..=4).contains(&arm) && c.mask & 8192 != 0 {
            "loans"
        } else if arm == 1 && c.mask & 64 != 0 {
            "triple"
        } else if matches!(arm, 2 | 3) && c.mask & 2 != 0 {
            "slots"
        } else {
            "pair"
        };
        let cap = match kind {
            "slots" | "loans" => c.width.min(4),
            "triple" => c.width.min(2),
            _ if pair[0] == 2 => c.width.min(3),
            _ if pair[1] > 5 => c.width.min(4),
            _ => c.width,
        };
        let depth = cap.saturating_sub(r.index(3)).max(1);
        let cfg = order::Options {
            seed: r.next(),
            lead: depth,
            lag: (depth + r.index(2)).min(cap),
            ..Default::default()
        };
        let extra = kind == "pair" && pair[0] == 1 && pair[1] <= 5 && depth <= 5;
        let gap = r.choose(&[6, 8, 12, 16, 24]);
        let flex = order::Flexibility {
            group_gap: 0,
            group_limit: 0,
            sum_groups: c.sum_groups,
            redirect_gap: 0,
            redirect_size: 0,
            tie_mask: 0,
            order_slack: 0,
            exterior: order::Exterior::default(),
            raw_hold_gap: 0,
            handoff_gap: c.handoff_gap,
            share_gap: c.share_gap,
            cover: c.cover,
            fold_reloads: c.fold_reloads,
            terms: c.mask & 1 != 0,
            alias_reads: c.mask & 8 != 0,
            bridges: c.mask & 256 != 0 && extra,
            bypass: c.mask & 512 != 0 && extra,
            hold_gap: if c.mask & 1024 != 0 && extra { gap } else { 0 },
            max_tier: if c.mask & 2048 != 0 && extra { 5 } else { 0 },
            pivot_gap: if c.mask & 4096 != 0 && extra { gap } else { 0 },
            term_swaps: if c.mask & 16 != 0 && extra { gap } else { 0 },
            raw_swaps: if c.mask & 128 != 0 && extra { gap } else { 0 },
            local_terms: false,
        };
        let price_seed = r.next();
        let loans = Loans {
            first: low,
            last: if c.mask & 16384 != 0 && arm == 4 {
                high
            } else {
                0
            },
            width: 1,
            age: r.choose(&[2, 4, 8, 16, 24, 64, 0]),
            mask: r.choose(&[1, 3, 7, 13, 16 + 1, 16 + 3, 16 + 7, 16 + 15]),
            seed: cfg.seed,
        };
        let mut plan = Self {
            tiers: c.tiers,
            first: c.first,
            kind,
            pair,
            slots,
            loans,
            sweep: None,
            copy: None,
            cfg,
            flex,
            jumps: c.jumps,
            price_seed,
        };
        if c.mask & 65536 != 0 || c.mask & 32768 != 0 && arm >= 7 {
            plan.kind = "focused";
            let sites = if c.sites == 0 {
                r.choose(&[1, 1, 1, 2, 2, 4, 4, 8, 16])
            } else {
                c.sites
            };
            let first = match sites {
                1 => r.choose(&[4, 4, 4, 3]),
                2 => 3,
                _ => r.choose(&[3, 3, 4, 4, 5]),
            };
            plan.loans = Loans {
                first,
                last: 0,
                width: 1,
                mask: r.choose(&[0, 1, 1, 3, 3, 7, 23]),
                age: r.choose(&[1, 4, 4, 8, 16]),
                seed: cfg.seed,
            };
            let shift = c.shift.saturating_sub(r.index(4)).max(1);
            plan.cfg.lead = shift;
            plan.cfg.lag = (shift + r.index(2)).min(c.shift);
            let radius = r.choose(&[12, 16, 16, 20, 24]);
            plan.flex = order::Flexibility {
                terms: c.mask & 1 != 0,
                pivot_gap: if c.mask & 4096 != 0 { radius } else { 0 },
                alias_reads: c.mask & 8 != 0,
                ..Default::default()
            };
            plan.sweep = Some(loans::Sweep {
                sites,
                pad: if sites == 1 {
                    r.choose(&[0, 1, 1, 2, 3])
                } else {
                    r.choose(&[0, 1, 2, 4, 6, 8])
                },
                width: r.choose(&[24, 26, 28, 30, 31, 33, 35]),
                limit: c.targets,
                gap: radius,
                seed: cfg.seed,
            });
        }
        if let Some(age) = c.loan_age {
            plan.loans.age = age;
        }
        if let Some(mask) = c.loan_mask {
            plan.loans.mask = mask;
        }
        if c.first != 0 && c.tiers == 0 {
            plan.loans.first = c.first;
            if plan.loans.last <= c.first {
                plan.loans.last = 0;
            }
        }
        if c.exterior.width != 0 && plan.kind != "triple" {
            if plan.kind == "pair" && plan.pair.iter().any(|z| c.exterior.tiers.contains(z)) {
                plan.pair = [1, 2];
            }
            plan.flex.exterior = c.exterior;
        }
        if plan.kind == "pair" && c.copy.is_some() {
            plan.copy = c.copy;
            plan.pair = [1, 2];
            if c.mask & 131072 != 0 {
                plan.flex.exterior.tiers = r.choose(&[
                    [3, 4],
                    [3, 5],
                    [4, 5],
                    [4, 6],
                    [5, 6],
                    [5, 6],
                    [5, 7],
                    [6, 7],
                    [6, 8],
                    [7, 8],
                    [8, 9],
                ]);
            }
        }
        plan.flex.local_terms = c.local_terms;
        plan.flex.group_gap = c.group_gap;
        plan.flex.group_limit = c.group_limit;
        plan.flex.sum_groups = c.sum_groups;
        plan.flex.redirect_gap = c.redirect_gap;
        plan.flex.redirect_size = c.redirect_size;
        plan.flex.tie_mask = c.tie_mask;
        plan.flex.raw_hold_gap = c.raw_hold_gap;
        plan.flex.handoff_gap = c.handoff_gap;
        plan.flex.share_gap = c.share_gap;
        plan.flex.cover = c.cover;
        plan.flex.fold_reloads = c.fold_reloads;
        if c.max_tier > 0 {
            plan.flex.max_tier = c.max_tier;
        }
        plan
    }
    fn run(&self, q: &Program, bands: &mut Vec<[usize; 2]>) -> Result<order::Outcome, String> {
        let t = Trace::new(q)?;
        let links = order::jumps::Links {
            extra: &[],
            policy: self.jumps,
        };
        let all = [[self.cfg.lo, self.cfg.hi]];
        if self.tiers != 0 && matches!(self.kind, "loans" | "focused") {
            let tiers: Vec<_> = (3..32).filter(|z| self.tiers & (1u32 << z) != 0).collect();
            let shared = Shared {
                tiers: &tiers,
                first: self.first,
                age: self.loans.age,
                mask: self.loans.mask,
                seed: self.cfg.seed,
            };
            let ranges = if let Some(sweep) = self.sweep {
                *bands = shared.bands(&t, sweep)?;
                &bands[..]
            } else {
                &all[..]
            };
            return shared::reorder_linked(&t, shared, self.cfg, self.flex, ranges, links);
        }
        if let Some(copy) = self.copy {
            *bands = self
                .flex
                .exterior
                .copy_bands(&t, self.pair, self.cfg, copy)?;
            return order::reorder_linked(&t, self.pair, self.cfg, self.flex, bands, links);
        }
        match self.kind {
            "focused" => {
                *bands = self
                    .loans
                    .bands(&t, self.sweep.ok_or("missing site policy")?)?;
                loans::reorder_linked(&t, self.loans, self.cfg, self.flex, bands, links)
            }
            "slots" => slots::reorder_linked(&t, self.slots, self.cfg, self.flex, &all, links),
            "loans" => loans::reorder_linked(&t, self.loans, self.cfg, self.flex, &all, links),
            "triple" => triple::reorder_linked(&t, 3, self.cfg, self.flex, &all, links),
            _ => order::reorder_linked(&t, self.pair, self.cfg, self.flex, &all, links),
        }
    }
}

fn save(folder: &Option<PathBuf>, p: &Program, step: usize, phase: &str) -> Result<(), String> {
    if let Some(dir) = folder {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        std::fs::write(dir.join(format!("{step:03}-{phase}.ir")), p.emit()?)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
fn chain(start: &Program, c: Options, folder: Option<PathBuf>) -> Result<(Program, Value), String> {
    let before = start.verify()?;
    let mut q = start.clone();
    let mut rounds = vec![];
    let mut result = None;
    let mut totals = [0usize; 14];
    let mut detours = vec![];
    let mut extra_recovery = 0;
    let mut reassigned = 0;
    let mut follow = follow::Report::default();
    price(&mut q, c.seed, c.initial, c.mask & 32 != 0)?;
    save(&folder, &q, 0, "start")?;
    if q.score() < before {
        result = Some((0, "initial", q.score()));
    }
    let mut steps = 0;
    for step in 1..=c.steps {
        if result.is_some() && !c.hold {
            break;
        }
        let mut plan = Plan::new(c, step);
        let old = q.score();
        let contact = if c.follow.count > 0 && c.drop != step {
            Some(follow::Contact::new(&q)?)
        } else {
            None
        };
        let hits = follow.wins.len();
        let paid = step == c.paid_round
            || (step > c.paid_round
                && c.paid_interval != 0
                && (step - c.paid_round).is_multiple_of(c.paid_interval));
        if paid && old == before && c.order_slack > 0 {
            plan.flex.order_slack = c.order_slack;
            if c.paid_mask != 0 {
                plan.flex.tie_mask = c.paid_mask;
            }
        }
        let mut details = Value::Null;
        if c.drop != step {
            let mut bands = vec![];
            let mut trial = plan.run(&q, &mut bands)?;
            if trial.counts.minimum < before && trial.counts.score > trial.counts.minimum {
                plan.flex.order_slack = 0;
                trial = plan.run(&q, &mut bands)?;
            }
            if plan.flex.order_slack > 0 {
                detours.push([
                    step,
                    old,
                    trial.counts.minimum,
                    trial.counts.score,
                    trial.counts.reward,
                ]);
            }
            let index = match plan.kind {
                "pair" => 0,
                "slots" | "loans" | "focused" => 1,
                _ => 2,
            };
            totals[index] += 1;
            totals[3] += trial.changes.len();
            totals[4] += trial.counts.transitions;
            totals[5] += trial.counts.visits;
            totals[7] += trial.counts.jumps;
            totals[8] += trial.counts.handoffs;
            totals[9] += trial.counts.pivots;
            totals[10] += trial.counts.export_drops;
            totals[11] += usize::from(plan.tiers != 0 && matches!(plan.kind, "loans" | "focused"));
            totals[12] = totals[12].max(trial.counts.max_shift);
            totals[13] += trial.counts.reward;
            reassigned += trial.counts.reassigned;
            let planned = trial.assignment.program.score();
            if c.detail || planned < before {
                details = json!({"kind":plan.kind,"pair":plan.pair,"slots":[plan.slots.tiers,plan.slots.start],
                    "loan":[plan.loans.first,plan.loans.last,plan.loans.age,plan.loans.mask],
                    "bands":bands,"pivot":plan.flex.pivot_gap,"tiers":plan.tiers,"first":plan.first,
                    "lead":plan.cfg.lead,"lag":plan.cfg.lag,"seed":plan.cfg.seed,
                    "changed":trial.changes.len(),"score":planned,"counts":trial.counts.json()});
            }
            q = trial.assignment.program;
        }
        let ordered = q.score();
        save(&folder, &q, step, "ordered")?;
        if let Some(prior) = contact
            .as_ref()
            .filter(|_| c.follow.phase & 1 != 0 && ordered >= before)
        {
            follow.probe(prior, &mut q, c.follow, plan.price_seed, step, "ordered")?;
        }
        let n = if step != c.skip_flow && (q.score() >= before || c.hold) {
            c.flow
        } else {
            0
        };
        let priced = price(&mut q, plan.price_seed, n, c.mask & 32 != 0)?;
        if c.settle > 1 && step != c.skip_flow && q.score() > before {
            extra_recovery += flow::improve(&mut q, 1, c.settle, c.settle - 1)?.savings;
        }
        totals[6] += priced.iter().map(|x| x.2).sum::<usize>();
        if let Some(prior) = contact
            .as_ref()
            .filter(|_| c.follow.phase & 2 != 0 && q.score() >= before)
        {
            save(&folder, &q, step, "preprobe")?;
            follow.probe(
                prior,
                &mut q,
                c.follow,
                plan.price_seed ^ 0xD05B,
                step,
                "priced",
            )?;
        }
        let bill = q.verify()?;
        q.addresses()?;
        if bill > ordered || ordered > old.saturating_add(plan.flex.order_slack) {
            return Err("order chain exceeded its price allowance".into());
        }
        save(&folder, &q, step, "priced")?;
        if c.detail || bill < before {
            rounds.push(json!({"step":step,"ordering":details,"flow":priced,"score":bill,"child":sha256(&q.emit()?)}));
        }
        if bill < before && result.is_none() {
            result = Some((
                step,
                if follow.wins.len() > hits {
                    "probe"
                } else if ordered < before {
                    "order"
                } else {
                    "flow"
                },
                bill,
            ));
        }
        steps = step;
    }
    Ok((
        q,
        json!({"before":before,"seed":c.seed,"steps":steps,"mask":c.mask,"savings":result,
        "follow":{"carried":follow.carried,"probes":follow.probes,"expanded":follow.work.expanded,"limited":follow.work.limited,"wins":follow.wins},
        "pair_steps":totals[0],"slot_steps":totals[1],"triple_steps":totals[2],"changes":totals[3],
        "transitions":totals[4],"visits":totals[5],"tier_changes":totals[6],"rounds":rounds,
        "jumps":totals[7],"handoffs":totals[8],"pivots":totals[9],"export_drops":totals[10],
        "exterior":reassigned,"extra_recovery":extra_recovery,"detours":detours,"shared_steps":totals[11],"max_shift":totals[12],"reward":totals[13]}),
    ))
}

fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let has = |k: &str| args.iter().any(|a| a == k);
    if has("--help") {
        println!("order-chain --parent best|seed|HASH --seed 1 --steps 16 --width 4 --flow 6 --pre-flow 0");
        println!(
            "            --mask 43 --repeat 1 --stride 7 [--detail] [--check] [--submit] [--hold]"
        );
        println!("            [--drop ROUND] [--drop-flow ROUND] [--save DIR] [--out FILE]");
        println!(
            "Mask        1 mobile terms, 2 partial slots, 4 more pairs, 8 alternate raw reads"
        );
        println!("            16 arithmetic swaps, 32 price aliases, 64 triples, 128 raw swaps, 256 bridges");
        println!("            512 bypass, 1024 relocate terms, 2048 include exterior targets");
        println!("            4096 retarget a raw load and its corresponding products");
        println!("            8192 shared slots, 16384 share a second tier on selected rounds");
        println!(
            "            32768 focused rounds, 65536 only focused --targets 6 --shift 13 --sites 0"
        );
        println!("            131072 vary exterior tiers on --copy-radius rounds");
        println!("            --copy-radius N [--copy-sites M --copy-trail K] pair rounds on 1,2");
        println!("            --local-terms only interchange terms with both endpoints in bands");
        println!("            --follow-bases M selects a joint frontier. --carry N keeps ties");
        println!("Optional    --follow N [--follow-mask 31 --follow-phase 1 --follow-width 9 --follow-beam 196]");
        println!("            --group-gap 0 --group-limit 0 --redirect-gap 0 --redirect-size 0");
        println!(
            "            --sum-min 1 --sum-gap 0 --sum-size 2 --sum-width 2 sparse sum groups"
        );
        println!("            --tie-mask 0 for a secondary objective on optimal order choices");
        println!("            --order-slack D --paid-round 1 --paid-mask K --paid-interval 0");
        println!("            --raw-hold-gap 0 --max-tier 0 enable temporary raw alias placement");
        println!("            --fold-reloads also merge downstream mobile copies");
        println!("            --handoff-gap N transfer a raw read across alias retirements");
        println!("            --share-gap N pool two raw aliases until their live sets agree");
        println!("            --cover-gap N --cover-width K --cover-mask M for grouped raw reads");
        println!(
            "            --exterior 3,4 --exterior-width 2 --exterior-mask 1 --exterior-sample 1"
        );
        println!("            --settle-through K after an increase optimize every pair through K");
        println!("            --jump-mask N --jump-min 16 --jump-max 160 --jump-limit 80");
        println!("            --jump-width 2 --jump-pad 0 for automatically selected links");
        println!(
            "            --loan-mask K --loan-age N --first T override loan and focused rounds"
        );
        println!("            --tiers 3,4,5 lends one flexible slot on loan and focused rounds");
        return Ok(());
    }
    let mut keys = args.iter();
    while let Some(k) = keys.next() {
        match k.as_str() {
            "--local-terms" | "--check" | "--submit" | "--detail" | "--hold" | "--fold-reloads" => {
            }
            "--follow-bases" | "--carry" | "--follow" | "--follow-mask" | "--follow-phase"
            | "--follow-width" | "--follow-beam" | "--copy-radius" | "--copy-sites"
            | "--copy-trail" | "--sum-min" | "--sum-gap" | "--sum-size" | "--sum-width"
            | "--handoff-gap" | "--order-slack" | "--paid-round" | "--paid-mask"
            | "--paid-interval" | "--exterior" | "--exterior-width" | "--exterior-mask"
            | "--exterior-sample" | "--settle-through" | "--cover-gap" | "--cover-width"
            | "--cover-mask" | "--share-gap" | "--tie-mask" | "--group-gap" | "--group-limit"
            | "--redirect-gap" | "--raw-hold-gap" | "--max-tier" | "--redirect-size"
            | "--targets" | "--sites" | "--shift" | "--seed" | "--steps" | "--width" | "--flow"
            | "--pre-flow" | "--mask" | "--repeat" | "--stride" | "--drop" | "--drop-flow"
            | "--save" | "--out" | "--parent" | "--jump-mask" | "--jump-min" | "--jump-max"
            | "--jump-limit" | "--jump-width" | "--jump-pad" | "--tiers" | "--loan-mask"
            | "--loan-age" | "--first" => {
                keys.next()
                    .ok_or_else(|| format!("missing value for {k}"))?;
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    let get = |k: &str, d: &str| {
        args.windows(2)
            .find(|v| v[0] == k)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| d.into())
    };
    let num = |k: &str, d: usize| -> Result<usize, String> {
        get(k, &d.to_string())
            .parse()
            .map_err(|e| format!("{k} {e}"))
    };
    let label = get("--parent", "best");
    let repeats = num("--repeat", 1)?;
    let stride = num("--stride", 7)? as u64;
    let mut tiers = 0u32;
    if has("--tiers") {
        for s in get("--tiers", "").split(',') {
            let z = s.parse::<usize>().map_err(|_| "invalid exterior tier")?;
            if !(3..32).contains(&z) || tiers & (1 << z) != 0 {
                return Err("expected distinct tiers in 3..31".into());
            }
            tiers |= 1 << z;
        }
    }
    let options = Options {
        tiers,
        first: num("--first", 0)?,
        loan_mask: has("--loan-mask")
            .then(|| num("--loan-mask", 0))
            .transpose()?,
        loan_age: has("--loan-age")
            .then(|| num("--loan-age", 0))
            .transpose()?,
        seed: num("--seed", 1)? as u64,
        steps: num("--steps", 16)?,
        width: num("--width", 4)?,
        flow: num("--flow", 6)?,
        initial: num("--pre-flow", 0)?,
        mask: num("--mask", 43)?,
        drop: num("--drop", 0)?,
        skip_flow: num("--drop-flow", 0)?,
        detail: has("--detail"),
        targets: num("--targets", 6)?,
        sites: num("--sites", 0)?,
        group_gap: num("--group-gap", 0)?,
        group_limit: num("--group-limit", 0)?,
        sum_groups: order::SumGroups {
            min_gap: num("--sum-min", 1)?,
            max_gap: num("--sum-gap", 0)?,
            size: num("--sum-size", 2)?,
            width: num("--sum-width", 2)?,
        },
        redirect_gap: num("--redirect-gap", 0)?,
        redirect_size: num("--redirect-size", 0)?,
        tie_mask: num("--tie-mask", 0)?,
        paid_mask: num("--paid-mask", 0)?,
        settle: num("--settle-through", 0)?,
        exterior: order::Exterior::parse(
            &get("--exterior", ""),
            num("--exterior-width", 2)?,
            num("--exterior-mask", 1)?,
            num("--exterior-sample", 1)?,
        )?,
        copy: if has("--copy-radius") {
            Some(order::CopyBands {
                radius: num("--copy-radius", 4)?,
                mask: num("--copy-sites", 1)?,
                trail: num("--copy-trail", 0)?,
                limit: num("--targets", 6)?,
            })
        } else {
            None
        },
        follow: follow::Settings {
            count: num("--follow", 0)?,
            carry: num("--carry", 0)?,
            bases: num("--follow-bases", 0)?,
            mask: num("--follow-mask", 31)?,
            phase: num("--follow-phase", 1)?,
            width: num("--follow-width", 9)?,
            beam: num("--follow-beam", 196)?,
        },
        local_terms: has("--local-terms"),
        order_slack: num("--order-slack", 0)?,
        paid_round: num("--paid-round", 1)?,
        paid_interval: num("--paid-interval", 0)?,
        raw_hold_gap: num("--raw-hold-gap", 0)?,
        handoff_gap: num("--handoff-gap", 0)?,
        share_gap: num("--share-gap", 0)?,
        cover: order::Cover {
            gap: num("--cover-gap", 0)?,
            width: num("--cover-width", 2)?,
            mask: num("--cover-mask", 7)?,
        },
        fold_reloads: has("--fold-reloads"),
        max_tier: num("--max-tier", 0)?,
        jumps: order::jumps::Policy {
            mask: num("--jump-mask", 0)?,
            min_gap: num("--jump-min", 16)?,
            max_gap: num("--jump-max", 160)?,
            width: num("--jump-width", 2)?,
            pad: num("--jump-pad", 0)?,
            limit: num("--jump-limit", 80)?,
        },
        shift: num("--shift", 13)?,
        hold: has("--hold"),
    };
    if !(1..=31).contains(&options.width)
        || !(1..=31).contains(&options.shift)
        || options.sites > 1023
        || options.mask > 262143
    {
        return Err("expected width and shift 1..31, sites 0..1023, mask 0..262143".into());
    }
    if options.follow.count > 0
        && (!(1..=16).contains(&options.follow.width)
            || options.follow.mask > 127
            || options.follow.beam == 0
            || !(1..=3).contains(&options.follow.phase))
    {
        return Err("invalid follow-up settings".into());
    }
    let mut db = Archive::open()?;
    for run in 0..repeats {
        let timer = Instant::now();
        let seed = options.seed.wrapping_add((run as u64).wrapping_mul(stride));
        let c = Options { seed, ..options };
        let raw = if label == "seed" {
            include_str!("../../../seeds/best_62036.ir").to_owned()
        } else {
            let parent = if label == "best" {
                db.best()?
            } else {
                db.identify(&label)?
            };
            db.fetch(&parent)?
        };
        let parent = sha256(&raw);
        let p = Program::parse(&raw)?;
        let folder = if has("--save") {
            let dir = PathBuf::from(get("--save", ""));
            Some(if repeats == 1 {
                dir
            } else {
                dir.join(seed.to_string())
            })
        } else {
            None
        };
        let (q, mut report) = chain(&p, c, folder)?;
        let score = q.verify()?;
        let ir = q.emit()?;
        let child = sha256(&ir);
        let elapsed = timer.elapsed().as_secs_f64();
        report["args"] = json!(&args);
        report["parent"] = json!(&parent);
        report["score"] = json!(score);
        report["child"] = json!(&child);
        report["seconds"] = json!(elapsed);
        if has("--check") {
            let check = db.official(&ir)?;
            if check["score"] != score || check["sha256"] != child {
                return Err("independent score differs".into());
            }
            report["verified"] = json!(true);
        }
        let win = score < p.score();
        if win && has("--submit") {
            let note = format!(
                "Reorder with internal copies, seed {seed}, settings {}",
                args.join(" ")
            );
            let receipt = db.submit(&ir, &parent, "rust_fragment", &note, elapsed)?;
            report["receipt"] = json!({"status":receipt.status,"seq":receipt.seq,"score":receipt.score,"sha":receipt.sha});
        }
        if has("--out") && (repeats == 1 || win) {
            let path = get("--out", "").replace("%seed", &seed.to_string());
            std::fs::write(path, ir).map_err(|e| e.to_string())?;
        }
        println!("{report}");
    }
    Ok(())
}
