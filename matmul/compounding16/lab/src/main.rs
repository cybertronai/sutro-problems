//! Run finite branches against a shared, exact evaluation archive.
//! Decisions read the archive again at the head of each branch. Every
//! proposed complete program is submitted before starting its repair.
use serde_json::{json, Value};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sutro16::{sha256, work, Archive, Program};
use sutro_copy_search::Mt;
use sutro_lab::arm;

#[derive(Clone, Debug)]
struct Config {
    seed: u64,
    rounds: usize,
    jobs: usize,
    starts: usize,
    moves: usize,
    band: usize,
    arm: String,
    focus: String,
    parent: Option<String>,
    cohort: Vec<String>,
    root: Option<String>,
    hold: bool,
    repair: usize,
    loss: i32,
    submit: bool,
    lane: String,
    follow: Option<String>,
    flow: usize,
}

fn parse() -> Result<Config, String> {
    let mut args = std::env::args().skip(1);
    let mut opt = Config {
        seed: 1639,
        rounds: 1,
        jobs: 1,
        starts: 80,
        moves: 400,
        band: 2,
        arm: "mixed".into(),
        focus: "mixed".into(),
        parent: None,
        cohort: vec![],
        root: None,
        hold: false,
        repair: 2,
        loss: -1,
        submit: false,
        lane: "rust_lab".into(),
        follow: None,
        flow: 0,
    };
    while let Some(k) = args.next() {
        let mut next = || args.next().ok_or_else(|| format!("missing value for {k}"));
        macro_rules! read {
            () => {
                next()?.parse().map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--seed" => opt.seed = read!(),
            "--rounds" => opt.rounds = read!(),
            "--jobs" => opt.jobs = read!(),
            "--moves" => opt.moves = read!(),
            "--starts" => opt.starts = read!(),
            "--arm" => opt.arm = next()?,
            "--follow" => opt.follow = Some(next()?),
            "--flow" => opt.flow = read!(),
            "--parent" => opt.parent = Some(next()?),
            "--cohort" => {
                let f = next()?;
                opt.cohort = std::fs::read_to_string(&f)
                    .map_err(|e| format!("{f} {e}"))?
                    .split_whitespace()
                    .map(str::to_string)
                    .collect();
                if opt.cohort.is_empty() {
                    return Err("empty cohort".into());
                }
            }
            "--root" => opt.root = Some(next()?),
            "--hold" => opt.hold = true,
            "--band" => opt.band = read!(),
            "--loss" => opt.loss = read!(),
            "--repair" => opt.repair = read!(),
            "--focus" => opt.focus = next()?,
            "--lane" => opt.lane = next()?,
            "--submit" => opt.submit = true,
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if opt.jobs < 1
        || opt.jobs > 16
        || opt.rounds == 0
        || opt.repair > 6
        || opt.moves == 0
        || opt.starts == 0
        || !(-1..=15).contains(&opt.loss)
        || opt.band > 1000
        || [
            opt.root.is_some(),
            opt.parent.is_some(),
            !opt.cohort.is_empty(),
        ]
        .into_iter()
        .filter(|x| *x)
        .count()
            > 1
        || !opt.lane.starts_with("rust_")
    {
        return Err("invalid experiment bounds".into());
    }
    Ok(opt)
}

type Omitted = std::collections::HashSet<String>;

fn ancestor(
    db: &mut Archive,
    opt: &Config,
    i: usize,
    rng: &mut Mt,
    excluded: &Omitted,
) -> Result<String, String> {
    if !opt.cohort.is_empty() {
        return db.identify(&opt.cohort[i % opt.cohort.len()]);
    }
    if let Some(key) = &opt.parent {
        if i == 0 || opt.hold {
            return db.identify(key);
        }
    }
    let mut pool = match &opt.root {
        Some(key) => db.subtree(key, 1500 + excluded.len())?,
        None => db.leaders(1500 + excluded.len())?,
    };
    pool.retain(|(key, _)| !excluded.contains(key));
    let min = pool
        .first()
        .ok_or("no compatible parents in this lineage")?
        .1;
    let rate = rng.below(10);
    if rate == 0 && opt.root.is_none() {
        let first = db.best()?;
        if !excluded.contains(&first) {
            return Ok(first);
        }
    }
    pool.retain(|(_, c)| *c <= min + opt.band);
    let worse = pool.partition_point(|p| p.1 == min);
    let n = match rate {
        0..=3 => 0,
        4..=6 => rng.below(worse),
        7 => rng.below(worse.min(16)),
        _ if worse < pool.len() => worse + rng.below(pool.len() - worse),
        _ => rng.below(pool.len()),
    };
    Ok(pool.swap_remove(n).0)
}

struct Branch<'a> {
    cfg: &'a Config,
    db: &'a mut Archive,
    key: String,
    ir: String,
    p: Program,
    rows: Vec<Value>,
}
impl Branch<'_> {
    fn record(&mut self, trial: arm::Trial, begin: Instant, metadata: Value) -> Result<(), String> {
        let score = trial.child.verify()?;
        let ir = if trial.child == self.p {
            self.ir.clone()
        } else {
            trial.child.emit()?
        };
        let cost = begin.elapsed().as_secs_f64();
        let sha = sha256(&ir);
        let seed = &metadata["seed"];
        let note = format!("{}. Seed {seed}.", trial.note);
        let mut row = json!({"sha":sha,"score":score,"seconds":cost,"params":metadata,"before":self.p.score(),
              "parent":self.key,"stats":trial.stats});
        if self.cfg.submit {
            let rec = self
                .db
                .submit(&ir, &self.key, &self.cfg.lane, &note, cost)?;
            if rec.sha != sha || rec.score != score {
                return Err("inconsistent receipt".into());
            }
            row["seq"] = json!(rec.seq);
            row["status"] = json!(rec.status);
            row["verify"] = json!(rec.verify_s);
        } else if self.db.official(&ir)?["score"] != score {
            return Err("independent score differs".into());
        }
        self.rows.push(row);
        self.key = sha;
        self.ir = ir;
        self.p = trial.child;
        Ok(())
    }
}
fn supports_partial_copies(s: &str) -> bool {
    matches!(
        s,
        "mobile"
            | "loaded"
            | "passage"
            | "permutation"
            | "outside"
            | "outside_pairs"
            | "parity"
            | "parity_long"
            | "crossings"
            | "circuit"
            | "reassign"
            | "vacancies"
            | "hunt"
            | "hunt_late"
            | "hunt_earlier"
            | "hunt_all"
            | "revisit"
            | "revisit_even"
            | "rescan"
            | "rescan_even"
            | "paired_alias"
            | "alias_lines"
            | "triple_lines"
            | "projected"
            | "paired_debt"
            | "batch_debt"
            | "mix_lines"
            | "look_projected"
            | "look_alias"
            | "look_batch"
            | "strands"
            | "retired"
            | "unseen"
            | "project_begin"
            | "look_unseen"
            | "look_priced"
            | "price_lines"
            | "plain_project"
            | "project_priced"
            | "project_rescan"
            | "strand_rescan"
            | "matrix_lines"
            | "aliases_priced"
            | "pack_core"
            | "pack_priced"
            | "pack_alias"
            | "pack_unseen"
            | "pack_strands"
            | "pack_matrix"
            | "pack_rotate"
            | "pack_jitter"
            | "pack_flow"
            | "pack_focus"
            | "turns"
            | "turns_even"
            | "turns_edits"
            | "turns_deep"
            | "turns_wide"
            | "turns_quick"
            | "turns_edges"
            | "turns_relays"
            | "similar"
            | "level"
            | "level_edges"
            | "level_joint"
            | "level_turns"
            | "level_plain"
            | "level_cross"
            | "level_frontier"
            | "level_rare"
            | "level_both"
            | "level_flow"
            | "bounded_level"
            | "bounded_sum_level"
            | "bounded_sum_loan_bands_swap"
            | "bounded_sum_loan_bands_supply"
            | "bounded_sum_loan_bands_term"
            | "bounded_sum_loan_bands_copies"
            | "bounded_sum_loan_bands_idle"
            | "bounded_sum_loan_bands_many"
            | "bounded_sum_loan_bands_edges"
            | "bounded_sum_loan_bands_short"
            | "bounded_sum_loan_bands_mix"
            | "bounded_sum_loan_bands_two"
            | "bounded_sum_loan_bands_free"
            | "bounded_sum_loan_bands_sum"
            | "bounded_sum_rank_shift"
            | "bounded_sum_rank_group"
            | "bounded_sum_rank_blend"
            | "bounded_sum_rank_reach"
            | "bounded_sum_rank_width"
            | "bounded_sum_rank_outer"
            | "bounded_sum_rank_bridge"
            | "bounded_sum_rank_hold"
            | "bounded_sum_rank_pair"
            | "bounded_sum_rank_sweep"
            | "bounded_sum_rank_bypass"
            | "bounded_sum_rank_ranks"
            | "bounded_sum_jump_raw"
            | "bounded_sum_jump_sweep"
            | "bounded_sum_jump_term"
            | "bounded_sum_jump_pair"
            | "bounded_sum_jump_match"
            | "bounded_sum_jump_retire"
            | "bounded_sum_jump_later"
            | "bounded_sum_jump_hold"
            | "bounded_sum_jump_joint"
            | "bounded_sum_jump_bridge"
            | "bounded_sum_jump_new"
            | "bounded_sum_jump_free"
            | "bounded_sum_jump_delayed"
            | "bounded_sum_jump_edges"
            | "bounded_sum_jump_alias"
            | "bounded_sum_jump_handoff"
            | "bounded_sum_jump_signals"
            | "bounded_sum_jump_sharing"
            | "bounded_sum_loan_bands_delayed"
            | "bounded_sum_loan_bands_pivot"
            | "bounded_sum_loan_bands_alias"
            | "bounded_sum_loan_bands_share"
            | "bounded_sum_loan_bands_remap"
            | "bounded_sum_loan_bands_multiple"
            | "bounded_sum_jump_park"
            | "bounded_sum_jump_tier3"
            | "bounded_sum_jump_route"
            | "bounded_sum_jump_reuse3"
            | "bounded_sum_jump_reuse4"
            | "bounded_sum_jump_span"
            | "bounded_sum_jump_last"
            | "bounded_sum_jump_extra"
            | "bounded_sum_jump_parked"
            | "bounded_sum_jump_source"
            | "bounded_sum_jump_handover"
            | "bounded_sum_jump_spare"
            | "bounded_sum_shelf_broad"
            | "bounded_sum_shelf_source"
            | "bounded_sum_shelf_sum"
            | "bounded_sum_shelf_retire"
            | "bounded_sum_shelf_out"
            | "bounded_sum_shelf_trail"
            | "bounded_sum_shelf_late"
            | "bounded_sum_shelf_cover"
            | "bounded_sum_shelf_detour"
            | "bounded_sum_shelf_repair"
            | "bounded_sum_shelf_pair"
            | "bounded_sum_shelf_term"
            | "bounded_sum_multi_free"
            | "bounded_sum_multi_sum"
            | "bounded_sum_multi_reuse"
            | "bounded_sum_multi_move"
            | "bounded_sum_multi_pair"
            | "bounded_sum_multi_edges"
            | "bounded_sum_multi_gaps"
            | "bounded_sum_multi_raw"
            | "bounded_sum_multi_select"
            | "bounded_sum_multi_skip"
            | "bounded_sum_multi_swap"
            | "bounded_sum_multi_recheck"
            | "bounded_sum_loan"
            | "bounded_sum_loan_pair"
            | "bounded_sum_loan_short"
            | "bounded_sum_loan_sum"
            | "bounded_sum_loan_raw"
            | "bounded_sum_loan_ends"
            | "bounded_sum_loan_last"
            | "bounded_sum_loan_window"
            | "bounded_sum_loan_pivot"
            | "bounded_sum_loan_spare"
            | "bounded_sum_loan_promotion"
            | "bounded_sum_loan_two"
            | "bounded_sum_loan_walk"
            | "bounded_sum_loan_frontier"
            | "bounded_sum_flex"
            | "bounded_sum_bridges"
            | "bounded_sum_bypass"
            | "bounded_sum_hold"
            | "bounded_sum_promote"
            | "bounded_sum_complete"
            | "bounded_sum_complete_edges"
            | "bounded_sum_complete_sweep"
            | "bounded_sum_complete_walk"
            | "bounded_sum_complete_recheck"
            | "bounded_sum_complete_deep"
            | "bounded_sum_complete_jump"
            | "bounded_sum_slots"
            | "ramp"
            | "ramp_edges"
            | "ramp_joint"
            | "ramp_turns"
            | "ramp_plain"
            | "ramp_cross"
            | "ramp_frontier"
            | "ramp_rare"
            | "ramp_both"
            | "ramp_flow"
            | "bounded_sum"
            | "bounded_sum_ends"
            | "bounded_sum_sweep"
            | "bounded_sum_walk"
            | "bounded_sum_deep"
            | "bounded_sum_exchange"
            | "bounded_sum_recheck"
            | "bounded_sum_mix"
            | "bounded_sum_skew"
            | "bounded_sum_fork"
            | "bounded_sum_core"
            | "bounded_sum_outer"
            | "bounded"
            | "bounded_ends"
            | "bounded_sweep"
            | "bounded_walk"
            | "bounded_deep"
            | "bounded_exchange"
            | "bounded_recheck"
            | "bounded_mix"
            | "bounded_skew"
            | "bounded_fork"
            | "bounded_core"
            | "bounded_outer"
            | "detour"
            | "detour_pairs"
            | "detour_ends"
            | "detour_large"
            | "detour_target"
            | "detour_sums"
            | "detour_neutral"
            | "detour_distant"
            | "detour_global"
            | "detour_single"
            | "detour_link"
            | "detour_link_edges"
            | "detour_link_bridges"
            | "detour_link_bypass"
            | "detour_link_paid"
            | "detour_link_pivot"
            | "detour_link_wide"
            | "detour_link_early"
            | "detour_link_sweep"
            | "detour_link_fork"
            | "smooth"
            | "smooth_turns"
            | "smooth_edges"
            | "smooth_plain"
            | "smooth_frontier"
            | "smooth_joint"
            | "joint_frontier"
            | "smooth_similar"
            | "smooth_relays"
            | "smooth_both"
            | "smooth_sets"
            | "smooth_sparse"
            | "similar_plain"
            | "similar_ends"
            | "similar_edits"
            | "similar_sparse"
            | "similar_cross"
            | "similar_frontier"
            | "similar_only"
            | "similar_rare"
            | "turns_plain"
            | "turns_pack"
            | "turns_frontier"
            | "sets_all"
            | "sets_tiers"
            | "sets_bands"
            | "sets_interleave"
            | "sets_copies"
            | "sets_cross"
            | "sets_cycle"
            | "sets_half"
            | "sets_plain"
            | "projection_priced"
            | "paired_beam"
            | "paired_long"
            | "paired_high"
            | "paired_low"
            | "paired_double"
            | "rescan_carry"
            | "rescan_first"
            | "rescan_deep"
            | "rescan_varied"
            | "rescan_far"
            | "rescan_flat"
            | "revisit_spread"
            | "revisit_wide"
            | "revisit_final"
            | "late_flow"
            | "carrier_walk"
            | "sliding"
            | "rotate_lines"
            | "forests"
            | "priorities"
            | "unlock"
            | "residual"
            | "partition"
            | "displace"
            | "reroute"
            | "contract"
            | "retier"
            | "handoff"
            | "staged"
            | "adaptive"
            | "forecast"
            | "pairedtime"
            | "clustered"
            | "rotate"
            | "hot"
            | "long"
            | "split"
            | "carry"
            | "boundary"
            | "sampled"
            | "bands"
            | "seams"
    )
}

fn run(db: &mut Archive, cfg: &Config, i: usize, excluded: &mut Omitted) -> Result<Value, String> {
    let seed = cfg.seed + 9517 * i as u64;
    let mut rng = Mt::python(seed);
    // Keep parent selection independent from the arm RNG so that a
    // branch can be replayed with just the chosen parent and the seed.
    // Some historical arms require every copy to carry a raw matrix entry.
    // Filter only automatic choices so exact source requests remain reproducible.
    let (key, body, old) = loop {
        let key = ancestor(db, cfg, i, &mut Mt::python(seed ^ 4357), excluded)?;
        let body = db.fetch(&key)?;
        let old = Program::parse(&body)?;
        let pinned = ((i == 0 || cfg.hold) && cfg.parent.is_some()) || !cfg.cohort.is_empty();
        if !pinned
            && !(supports_partial_copies(&cfg.arm)
                && cfg.follow.as_deref().is_none_or(supports_partial_copies))
        {
            let tags = old.tags()?;
            if old
                .ops
                .iter()
                .enumerate()
                .any(|(i, op)| op.code == sutro16::Code::Copy && tags[512 + i] >> 31 == 0)
            {
                excluded.insert(key);
                continue;
            }
        }
        break (key, body, old);
    };
    let armlist = [
        "trio", "trio", "joint", "joint", "short", "short", "chain", "raw", "fold", "windows",
        "shift", "pair", "tight", "stretch", "share",
    ];
    let methods = ["cost", "changed", "decrease", "uniform", "cost", "changed"];
    let arm = if cfg.arm == "mixed" {
        armlist[rng.below(armlist.len())]
    } else {
        &cfg.arm
    };
    let loss = if cfg.loss < 0 {
        [0, 0, 0, 0, 1, 1, 2][rng.below(7)]
    } else {
        cfg.loss
    };
    let mut branch = Branch {
        cfg,
        db,
        key: key.clone(),
        ir: body,
        p: old.clone(),
        rows: vec![],
    };
    let start = Instant::now();
    let trial = arm::propose(arm, &old, seed, loss, cfg.moves)?;
    branch.record(
        trial,
        start,
        json!({"arm":arm,"seed":seed,"loss":loss,"size":cfg.moves}),
    )?;
    if let Some(name) = &cfg.follow {
        let draw = rng.seed32() as u64;
        let begin = Instant::now();
        let next = arm::propose(name, &branch.p, draw, 0, cfg.moves)?;
        branch.record(
            next,
            begin,
            json!({"arm":name,"seed":draw,"loss":0,"size":cfg.moves}),
        )?;
    }
    for j in 0..cfg.repair {
        let mode = if cfg.focus == "mixed" {
            methods[rng.below(methods.len())]
        } else {
            &cfg.focus
        };
        let (width, budget) = match j {
            0 => (17 + rng.below(8), 8000),
            1 => (25 + rng.below(10), 18000),
            2 => (34 + rng.below(10), 36000),
            _ => (41 + rng.below(16), 50000),
        };
        let draw = rng.seed32() as u64;
        let begin = Instant::now();
        let trial = arm::repair(&old, &branch.p, mode, draw, width, cfg.starts, budget)?;
        branch.record(
            trial,
            begin,
            json!({"focus":mode,"seed":draw,"width":width,"starts":cfg.starts,"budget":budget}),
        )?;
    }
    if cfg.flow > 0 {
        let begin = Instant::now();
        let mut q = branch.p.clone();
        let s = sutro16::flow::improve(&mut q, 1, 26, cfg.flow)?;
        if s.savings > 0 {
            let trial = arm::Trial {
                child: q,
                note: format!("Reassign intervals along {} improving cycles", s.cycles),
                stats: json!({"pairs":s.pairs,"changes":s.edits}),
            };
            branch.record(
                trial,
                begin,
                json!({"arm":"flow","seed":seed,"width":cfg.flow}),
            )?;
        }
    }
    let report = json!({"parent":key,"arm":arm,"cost":old.score(),"seed":seed,"end":branch.p.score(),
        "child":branch.key,"rows":branch.rows,"elapsed":start.elapsed().as_secs_f64()});
    if cfg.submit {
        let path = work()
            .join("lab")
            .join(format!("{}.json", branch.rows[0]["seq"]));
        std::fs::write(&path, report.to_string()).map_err(|e| e.to_string())?;
    }
    Ok(report)
}
fn describe(c: &Config) -> &'static str {
    if !c.cohort.is_empty() {
        return "Try repairs on a fixed list of verified programs.";
    }
    if c.root.is_some() {
        return "Refine this layout using only its own descendants.";
    }
    match c.arm.as_str() {
        s if s.starts_with("level") => {
            "Minimize changes in the implied price of storage before choosing repairs."
        }
        s if s.starts_with("ramp") => {
            "Test six pricing policies and choose the one with the smallest gap and smoothest changes."
        }
        s if s.starts_with("bounded_sum") => {
            "Reorder nearby operations and regroup live terms of each output on two storage tiers."
        }
        s if s.starts_with("bounded_sum_loan") => {
            "Share a temporary slot with a higher tier while reordering products and sums."
        }
        s if s.starts_with("bounded_sum_complete") => {
            "Reorder instructions, swap operand sources and move temporary results between tiers."
        }
        s if s.starts_with("bounded") => {
            "Reorder nearby operations while choosing copy times on two storage tiers."
        }
        s if s.starts_with("detour_link") => {
            "Overlap two product windows and check which changes survive reassignment."
        }
        s if s.starts_with("detour") => {
            "Pay for a product permutation and try to recover the cost before retaining it."
        }
        s if s.starts_with("smooth") => {
            "Limit changes in storage prices between adjacent instructions."
        }
        "joint_frontier" => "Reorder a product window and plan copies on two tiers.",
        s if s.starts_with("similar") => {
            "Compare changed windows with five earlier one-point repairs."
        }
        s if s.starts_with("sets_") => {
            "Apply selected equal-cost repairs and recheck the altered windows."
        }
        s if s.starts_with("turns") => {
            "Recheck windows when successive edits change the same products."
        }
        s if s.starts_with("pack_") => {
            "Select compatible local repairs and rebalance storage tiers."
        }
        "project_priced" | "aliases_priced" | "price_lines" | "projection_priced" => {
            "Price alternative input assignments before repairing nearby products."
        }
        "projected" | "plain_project" | "project_begin" => {
            "Reassign related row and column reads with parity constraints."
        }
        "strands" | "strand_rescan" | "retired" | "unseen" => {
            "Vary which copies stay live across multiple products."
        }
        "hunt_late" => "Target changes around the last 768 products.",
        "hunt_earlier" => "Target 768 earlier products as a comparison.",
        s if s.starts_with("paired_") => {
            "Solve windows with shared space, then restore exact costs."
        }
        s if s.starts_with("rescan") => "Compare repairs around repeated input reads.",
        s if s.starts_with("revisit") => "Recheck overlapping windows after equal-cost repairs.",
        "hunt_all" => "Look for changes across all 4,096 products.",
        "carrier_walk" | "late_flow" => {
            "Reassign inputs that stay in memory across a whole repair."
        }
        "sliding" => "Vary the region and expose different memory slots.",
        "priorities" | "vacancies" => "Exchange row and column assignments to open memory slots.",
        "hunt" | "forests" | "rotate_lines" => {
            "Try multiple row or column assignments before a local repair."
        }
        "outside" | "outside_pairs" => "Move inputs outside the repair to free space inside.",
        "permutation" => "Rotate groups of operations and restore their input reads.",
        "handoff" | "staged" => "Move partial sums between tiers, then repair nearby groups.",
        "contract" => "Trim copy chains before repairing nearby products.",
        _ => "Explore verified parents and repair changed regions.",
    }
}
fn execute(opt: &Config) -> Result<(), String> {
    let start = Instant::now();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let better = AtomicUsize::new(0);
    if opt.submit {
        std::fs::create_dir_all(work().join("lab")).map_err(|e| e.to_string())?
    }
    std::thread::scope(|scope| {
        let mut handles = vec![];
        for _ in 0..opt.jobs.min(opt.rounds) {
            handles.push(scope.spawn(|| -> Result<(), String> {
                let mut db = Archive::open()?;
                let mut excluded = Omitted::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= opt.rounds {
                        break;
                    }
                    if opt.submit && (i % 10 == 0 || i + 1 == opt.rounds) {
                        db.brief(
                            &opt.lane,
                            "active",
                            &format!(
                                "{} {} of {} branches finished.",
                                describe(opt),
                                done.load(Ordering::Relaxed),
                                opt.rounds
                            ),
                            None,
                        )?;
                    }
                    let data = run(&mut db, opt, i, &mut excluded)?;
                    done.fetch_add(1, Ordering::Relaxed);
                    if data["end"].as_i64() < data["cost"].as_i64() {
                        better.fetch_add(1, Ordering::Relaxed);
                    }
                    let mut out = std::io::stdout().lock();
                    writeln!(out, "{data}").map_err(|e| e.to_string())?;
                }
                Ok(())
            }));
        }
        let mut result = Ok(());
        for handle in handles {
            if let Err(e) = handle
                .join()
                .unwrap_or_else(|_| Err("worker panicked".into()))
            {
                result = Err(e)
            }
        }
        result
    })?;
    if opt.submit {
        Archive::open()?.brief(
            &opt.lane,
            "complete",
            &format!(
                "Completed {} branches in {:.1} seconds. {} finished below their starting cost.",
                done.into_inner(),
                start.elapsed().as_secs_f64(),
                better.into_inner()
            ),
            None,
        )?;
    }
    Ok(())
}
fn main() -> Result<(), String> {
    let opt = parse()?;
    let result = execute(&opt);
    if result.is_err() && opt.submit {
        Archive::open()?.brief(&opt.lane,"paused","A search branch stopped before the planned evaluation count. Its verified ancestors remain available.",None)?;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn new_walks_select_programs_with_moving_sums() {
        for name in [
            "paired_alias",
            "alias_lines",
            "triple_lines",
            "projected",
            "paired_debt",
            "batch_debt",
            "mix_lines",
            "look_projected",
            "look_alias",
            "look_batch",
            "strands",
            "retired",
            "unseen",
            "project_begin",
            "look_unseen",
            "look_priced",
            "price_lines",
            "plain_project",
            "project_priced",
            "project_rescan",
            "strand_rescan",
            "matrix_lines",
            "aliases_priced",
            "pack_core",
            "pack_priced",
            "pack_alias",
            "pack_unseen",
            "pack_strands",
            "pack_matrix",
            "pack_rotate",
            "pack_jitter",
            "pack_flow",
            "pack_focus",
            "turns",
            "turns_even",
            "turns_edits",
            "turns_deep",
            "turns_wide",
            "turns_quick",
            "turns_edges",
            "turns_relays",
            "similar",
            "level",
            "level_edges",
            "level_joint",
            "level_turns",
            "level_plain",
            "level_cross",
            "level_frontier",
            "level_rare",
            "level_both",
            "level_flow",
            "bounded_level",
            "bounded_sum_level",
            "bounded_sum_loan_bands_swap",
            "bounded_sum_loan_bands_supply",
            "bounded_sum_loan_bands_term",
            "bounded_sum_loan_bands_copies",
            "bounded_sum_loan_bands_idle",
            "bounded_sum_loan_bands_many",
            "bounded_sum_loan_bands_edges",
            "bounded_sum_loan_bands_short",
            "bounded_sum_loan_bands_mix",
            "bounded_sum_loan_bands_two",
            "bounded_sum_loan_bands_free",
            "bounded_sum_loan_bands_sum",
            "bounded_sum_rank_shift",
            "bounded_sum_rank_group",
            "bounded_sum_rank_blend",
            "bounded_sum_rank_reach",
            "bounded_sum_rank_width",
            "bounded_sum_rank_outer",
            "bounded_sum_rank_bridge",
            "bounded_sum_rank_hold",
            "bounded_sum_rank_pair",
            "bounded_sum_rank_sweep",
            "bounded_sum_rank_bypass",
            "bounded_sum_rank_ranks",
            "bounded_sum_jump_raw",
            "bounded_sum_jump_sweep",
            "bounded_sum_jump_term",
            "bounded_sum_jump_pair",
            "bounded_sum_jump_match",
            "bounded_sum_jump_retire",
            "bounded_sum_jump_later",
            "bounded_sum_jump_hold",
            "bounded_sum_jump_joint",
            "bounded_sum_jump_bridge",
            "bounded_sum_jump_new",
            "bounded_sum_jump_free",
            "bounded_sum_jump_delayed",
            "bounded_sum_jump_edges",
            "bounded_sum_jump_alias",
            "bounded_sum_jump_handoff",
            "bounded_sum_jump_signals",
            "bounded_sum_jump_sharing",
            "bounded_sum_loan_bands_delayed",
            "bounded_sum_loan_bands_pivot",
            "bounded_sum_loan_bands_alias",
            "bounded_sum_loan_bands_share",
            "bounded_sum_loan_bands_remap",
            "bounded_sum_loan_bands_multiple",
            "bounded_sum_jump_park",
            "bounded_sum_jump_tier3",
            "bounded_sum_jump_route",
            "bounded_sum_jump_reuse3",
            "bounded_sum_jump_reuse4",
            "bounded_sum_jump_span",
            "bounded_sum_jump_last",
            "bounded_sum_jump_extra",
            "bounded_sum_jump_parked",
            "bounded_sum_jump_source",
            "bounded_sum_jump_handover",
            "bounded_sum_jump_spare",
            "bounded_sum_shelf_broad",
            "bounded_sum_shelf_source",
            "bounded_sum_shelf_sum",
            "bounded_sum_shelf_retire",
            "bounded_sum_shelf_out",
            "bounded_sum_shelf_trail",
            "bounded_sum_shelf_late",
            "bounded_sum_shelf_cover",
            "bounded_sum_shelf_detour",
            "bounded_sum_shelf_repair",
            "bounded_sum_shelf_pair",
            "bounded_sum_shelf_term",
            "bounded_sum_multi_free",
            "bounded_sum_multi_sum",
            "bounded_sum_multi_reuse",
            "bounded_sum_multi_move",
            "bounded_sum_multi_pair",
            "bounded_sum_multi_edges",
            "bounded_sum_multi_gaps",
            "bounded_sum_multi_raw",
            "bounded_sum_multi_select",
            "bounded_sum_multi_skip",
            "bounded_sum_multi_swap",
            "bounded_sum_multi_recheck",
            "bounded_sum_loan",
            "bounded_sum_loan_pair",
            "bounded_sum_loan_short",
            "bounded_sum_loan_sum",
            "bounded_sum_loan_raw",
            "bounded_sum_loan_ends",
            "bounded_sum_loan_last",
            "bounded_sum_loan_window",
            "bounded_sum_loan_pivot",
            "bounded_sum_loan_spare",
            "bounded_sum_loan_promotion",
            "bounded_sum_loan_two",
            "bounded_sum_loan_walk",
            "bounded_sum_loan_frontier",
            "bounded_sum_flex",
            "bounded_sum_bridges",
            "bounded_sum_bypass",
            "bounded_sum_hold",
            "bounded_sum_promote",
            "bounded_sum_complete",
            "bounded_sum_complete_edges",
            "bounded_sum_complete_sweep",
            "bounded_sum_complete_walk",
            "bounded_sum_complete_recheck",
            "bounded_sum_complete_deep",
            "bounded_sum_complete_jump",
            "bounded_sum_slots",
            "ramp",
            "ramp_edges",
            "ramp_joint",
            "ramp_turns",
            "ramp_plain",
            "ramp_cross",
            "ramp_frontier",
            "ramp_rare",
            "ramp_both",
            "ramp_flow",
            "bounded_sum",
            "bounded_sum_ends",
            "bounded_sum_sweep",
            "bounded_sum_walk",
            "bounded_sum_deep",
            "bounded_sum_exchange",
            "bounded_sum_recheck",
            "bounded_sum_mix",
            "bounded_sum_skew",
            "bounded_sum_fork",
            "bounded_sum_core",
            "bounded_sum_outer",
            "bounded",
            "bounded_ends",
            "bounded_sweep",
            "bounded_walk",
            "bounded_deep",
            "bounded_exchange",
            "bounded_recheck",
            "bounded_mix",
            "bounded_skew",
            "bounded_fork",
            "bounded_core",
            "bounded_outer",
            "detour",
            "detour_pairs",
            "detour_ends",
            "detour_large",
            "detour_target",
            "detour_sums",
            "detour_neutral",
            "detour_distant",
            "detour_global",
            "detour_single",
            "detour_link",
            "detour_link_edges",
            "detour_link_bridges",
            "detour_link_bypass",
            "detour_link_paid",
            "detour_link_pivot",
            "detour_link_wide",
            "detour_link_early",
            "detour_link_sweep",
            "detour_link_fork",
            "smooth",
            "smooth_turns",
            "smooth_edges",
            "smooth_plain",
            "smooth_frontier",
            "smooth_joint",
            "joint_frontier",
            "smooth_similar",
            "smooth_relays",
            "smooth_both",
            "smooth_sets",
            "smooth_sparse",
            "similar_plain",
            "similar_ends",
            "similar_edits",
            "similar_sparse",
            "similar_cross",
            "similar_frontier",
            "similar_only",
            "similar_rare",
            "turns_plain",
            "turns_pack",
            "turns_frontier",
            "sets_all",
            "sets_tiers",
            "sets_bands",
            "sets_interleave",
            "sets_copies",
            "sets_cross",
            "sets_cycle",
            "sets_half",
            "sets_plain",
            "projection_priced",
        ] {
            assert!(supports_partial_copies(name), "{name}");
        }
        // Earlier input-tree-only operators still use the filter.
        assert!(!supports_partial_copies("fold"));
        assert!(!supports_partial_copies("trio"));
    }
}
