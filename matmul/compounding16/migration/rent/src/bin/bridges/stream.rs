//! Price each accepted mutation before fragment follow-ups, without
//! consuming or altering the walk's RNG stream. Successful bridge edits
//! can then be checked separately against the exact captured precursor.
use super::{json, search, sha256, Archive, Config, Instant, Program, Value};
use sutro_fragment::{reserve, timing, walk, VARIED};
#[path = "align_follow.rs"]
mod follow;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Before,
    Edited,
    Priced,
    Endpoint,
    All,
}
impl View {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "before" => Ok(Self::Before),
            "edited" => Ok(Self::Edited),
            "priced" => Ok(Self::Priced),
            "endpoint" => Ok(Self::Endpoint),
            "all" => Ok(Self::All),
            _ => Err("expected before, edited, priced, endpoint or all".into()),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Params {
    pub steps: usize,
    pub seed: usize,
    pub rounds: usize,
    pub mask: usize,
    pub targets: usize,
    pub focus: usize,
    pub width: usize,
    pub beam: usize,
    pub flow: usize,
    pub polish: usize,
    pub delay: usize,
    pub span: usize,
    pub sample: usize,
    pub every: usize,
    pub only: usize,
    pub ablate: bool,
    pub trim: bool,
    pub view: View,
    pub band: Option<(usize, usize)>,
    pub aliases: usize,
    pub sums: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            steps: 0,
            seed: 1,
            rounds: 1,
            mask: 33845256,
            targets: 128,
            focus: 135,
            width: 6,
            beam: 160,
            flow: 9,
            polish: 10,
            delay: 1,
            span: 7,
            sample: 6,
            every: 1,
            only: 0,
            ablate: false,
            trim: false,
            view: View::Priced,
            band: None,
            aliases: 0,
            sums: 1,
        }
    }
}
impl Params {
    pub fn valid(self) -> bool {
        self.steps <= 2048
            && (1..=100_000).contains(&self.rounds)
            && self.span <= 32
            && self.every > 0
            && self.only <= self.steps
            && (1..=32).contains(&self.width)
            && self.beam > 0
            && (1..=16).contains(&self.sample)
            && self.band.is_none_or(|(a, b)| a < b && b <= 4096)
            && self.aliases <= 3
            && self.sums <= 3
            && (self.view == View::Priced || self.steps <= 128 && self.steps > 0)
            && self.flow <= 30
            && self.polish <= 32
            && self.delay <= 32
    }
    fn options(self, seed: u64) -> walk::Options {
        let mode = walk::sample(self.sample)
            | if self.trim { walk::TRIM } else { walk::CHAIN }
            | VARIED
            | self.band.map_or(0, |(a, b)| walk::band(a, b))
            | timing::sum_relays(self.sums)
            | timing::relays(self.aliases)
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | reserve::JOINT_BOUND;
        walk::Options {
            cfg: sutro_fragment::Config {
                seed,
                width: self.beam,
                pressure: 30,
                span: self.span,
                mode,
                ..Default::default()
            },
            steps: self.steps,
            targets: self.targets,
            focus: self.focus,
            width: self.width,
            late: true,
            forks: true,
            through: true,
            delay: self.delay as u8,
            rotate: 60,
            flow: self.flow,
            polish: self.polish,
            mask: self.mask,
            audit: 0,
        }
    }
}

pub(super) fn capture(
    p: &Program,
    parent: &str,
    note: &str,
    publish: bool,
    db: &mut Archive,
    start: Instant,
) -> Result<(String, Value), String> {
    let ir = p.emit()?;
    let score = p.verify()?;
    let key = sha256(&ir);
    if Program::parse(&ir)?.verify()? != score || db.official(&ir)?["score"] != score {
        return Err("failed independent verification".into());
    }
    let mut rec = Value::Null;
    if publish && key != parent {
        let r = db.submit(
            &ir,
            parent,
            "rust_migration",
            note,
            start.elapsed().as_secs_f64(),
        )?;
        if r.sha != key || r.score != score {
            return Err("archive mismatch".into());
        }
        rec = json!({"status":r.status,"seq":r.seq});
    }
    Ok((key, rec))
}

/// Distinct phases from each accepted mutation. A stored frame contains the
/// program before the walk mutates it and before and after the price exchange.
/// The next frame begins with the result of carrying the focused repairs.
fn phases<'a>(
    frames: impl Iterator<Item = (usize, &'a Program, &'a Program, &'a Program)>,
    endpoint: &'a Program,
    cfg: Params,
    mut visit: impl FnMut(usize, View, &Program) -> Result<(), String>,
) -> Result<usize, String> {
    let mut previous = None;
    let mut frames = frames.peekable();
    let mut accepted = 0;
    while let Some((step, before, edited, priced)) = frames.next() {
        accepted += 1;
        if cfg.only != 0 && step != cfg.only || !step.is_multiple_of(cfg.every) {
            continue;
        }
        let after = frames.peek().map_or(endpoint, |f| f.1);
        for (phase, q) in [
            (View::Before, before),
            (View::Edited, edited),
            (View::Priced, priced),
            (View::Endpoint, after),
        ] {
            if previous != Some(q) {
                visit(step, phase, q)?;
                previous = Some(q);
            }
        }
    }
    Ok(accepted)
}

pub fn run(c: &Config, db: &mut Archive, p: &Program, parent: &str) -> Result<(), String> {
    let mut progress = Progress::default();
    let lane = "rust_migration";
    let start = Instant::now();
    if c.brief {
        let note=format!("Run {} Rust walks with up to {} passes. Match contracted labels and price whole product chains.",c.stream.rounds,c.stream.steps);
        db.brief(lane, "active", &note, Some(parent))?;
    }
    let status = run_rounds(c, db, p, parent, &mut progress);
    if c.brief {
        let note=format!("Finished {} walks and tested {} chain layouts on {} schedules. {} improved the starting score in {:.1} seconds.",progress.rounds,progress.tried,progress.visited,progress.wins,start.elapsed().as_secs_f64());
        db.brief(
            lane,
            if status.is_ok() { "complete" } else { "paused" },
            &note,
            Some(parent),
        )?;
    }
    status
}
#[derive(Default)]
struct Progress {
    rounds: usize,
    visited: usize,
    tried: u64,
    wins: usize,
}
fn run_rounds(
    c: &Config,
    db: &mut Archive,
    p: &Program,
    parent: &str,
    progress: &mut Progress,
) -> Result<(), String> {
    let initial = p.score();
    let w = c.stream;
    for k in 0..w.rounds {
        let seed = w.seed.wrapping_add(k * 23) as u64;
        let mut local;
        let c = if (c.gather.width > 0 || c.chunks.count > 0) && k > 0 {
            local = c.clone();
            local.stream.seed = seed as usize;
            &local
        } else {
            c
        };
        let start = Instant::now();
        let follow = if c.align_probe > 0 {
            Some(follow::run(p, c, seed)?)
        } else {
            None
        };
        let p = follow
            .as_ref()
            .and_then(|f| f.frames.last().map(|x| &x.0))
            .unwrap_or(p);
        let aligned = if c.align_stage > 0 && c.align_probe == 0 {
            Some(super::align::prepare(p, c, seed)?)
        } else {
            None
        };
        let p = aligned.as_ref().map_or(p, |a| &a.0);
        let foundation = if c.bank.passes > 0
            && ((aligned.is_none() && follow.is_none()) || p.score() == initial)
        {
            Some(super::bank::prepare(p, c, seed)?)
        } else {
            None
        };
        let mut priced = foundation.as_ref().map(|(q, _)| q.clone());
        if c.bank.price > 0 && foundation.is_some() {
            let q = priced.as_mut().expect("pre-flow needs a packed schedule");
            sutro16::flow::improve(q, 1, 31, c.bank.price)?;
        }
        let p = priced.as_ref().unwrap_or(p);
        let mut pairs = 0u64;
        let mut tried = 0u64;
        let mut accepted = 0usize;
        let mut visited = 0usize;
        let mut wins = vec![];
        let mut best = None;
        let mut incumbent = initial;
        let mut last_visited = None;
        let mut visit = |step: usize, phase: View, q: &Program| -> Result<(), String> {
            accepted += 1;
            if w.view == View::Priced && w.steps > 0 {
                last_visited = Some(q.clone());
            }
            if w.ablate || w.only != 0 && w.only != step || !step.is_multiple_of(w.every) {
                return Ok(());
            }
            let (proposal, stats) = search(q, c)?;
            visited += 1;
            pairs += stats["pairs"].as_u64().unwrap();
            tried += stats["tried"].as_u64().unwrap();
            if let Some(patch) = proposal {
                let out = patch.apply(q)?;
                let score = out.score();
                let mut win = json!([step, score, stats["move"]["rank"], stats["move"]["raw"]]);
                if w.view == View::All {
                    win.as_array_mut()
                        .unwrap()
                        .push(json!(format!("{phase:?}")));
                }
                wins.push(win);
                if score <= incumbent {
                    incumbent = score;
                    best = Some((q.clone(), out, step, stats["move"].clone(), phase));
                }
            }
            Ok(())
        };
        let (endpoint, report) = if w.steps == 0 || p.score() < initial {
            visit(0, w.view, p)?;
            (p.clone(), json!({"steps":0,"focused":0,"carried":0}))
        } else {
            match w.view {
                View::Priced => {
                    walk::study::stream(p, w.options(seed), |i, q| visit(i, w.view, q))?
                }
                View::All => {
                    let study = walk::study::inspect(p, w.options(seed), 0)?;
                    accepted = phases(study.snapshots(), &study.program, w, &mut visit)?;
                    last_visited = study.snapshots().last().map(|f| f.3.clone());
                    (study.program, study.report)
                }
                View::Before | View::Edited => {
                    let study = walk::study::inspect(p, w.options(seed), 0)?;
                    for (step, before, edited, _) in study.snapshots() {
                        visit(
                            step,
                            w.view,
                            if w.view == View::Before {
                                before
                            } else {
                                edited
                            },
                        )?;
                    }
                    (study.program, study.report)
                }
                View::Endpoint => {
                    let mut count = 0;
                    let (q, report) = walk::study::stream(p, w.options(seed), |_, _| {
                        count += 1;
                        Ok(())
                    })?;
                    visit(
                        report["steps"].as_u64().unwrap_or(w.steps as u64) as usize,
                        w.view,
                        &q,
                    )?;
                    accepted = count;
                    (q, report)
                }
            }
        };
        let mut result = json!({"parent":parent,"initial":initial,"seed":seed,"steps":report["steps"],"accepted":accepted,"focused":report["focused"],"carried":report["carried"],"followup":endpoint.score(),"visited":visited,"pairs":pairs,"tried":tried,"wins":wins});
        if endpoint.score() < p.score() {
            result["savings"] = report["savings"].clone();
            result["repairs"] = report["repairs"].clone();
        }
        if w.view != View::Priced {
            result["observe"] = json!(format!("{:?}", w.view));
        }
        let publish = c.submit && (c.keep || incumbent.min(endpoint.score()) < initial);
        let mut follow_parent = None;
        if let Some(f) = &follow {
            result["alignment_probes"] = f.summary.clone();
            if publish {
                let mut key = parent.to_string();
                for (frame, note) in &f.frames {
                    key = capture(frame, &key, note, true, db, start)?.0;
                }
                follow_parent = Some(key);
            }
        }
        let parent = follow_parent.as_deref().unwrap_or(parent);
        let aligned_parent = if let Some((q, plans)) = &aligned {
            result["alignment"] = json!(plans);
            if plans.is_empty() {
                None
            } else {
                let note = if c.align_sweep > 0 {
                    format!("Combine {} complete line schedules with supplier and copy changes at seed {seed}.",plans.len())
                } else if c.align_lines > 0 {
                    format!(
                        "Pack {} multi-read k transpositions at seed {seed}.",
                        plans.len()
                    )
                } else {
                    format!(
                        "Permute {} equal-support groups of contracted indices at seed {seed}.",
                        plans.len()
                    )
                };
                let (key, rec) = capture(q, parent, &note, publish, db, start)?;
                result["aligned"] = json!(key);
                result["aligned_score"] = json!(q.score());
                result["aligned_receipt"] = rec;
                Some(key)
            }
        } else {
            None
        };
        let parent = aligned_parent.as_deref().unwrap_or(parent);
        let root = if let Some((foundation, passes)) = foundation.as_ref() {
            let note = format!(
                "Pack neutral column and reduction moves at seed {seed} in {} passes.",
                passes.as_array().unwrap().len()
            );
            let (key, rec) = capture(foundation, parent, &note, publish, db, start)?;
            result["packing"] = passes.clone();
            result["foundation"] = json!(key);
            result["foundation_score"] = json!(foundation.score());
            result["foundation_receipt"] = rec;
            key
        } else {
            parent.to_owned()
        };
        let (q, base) = if let Some((pre, q, step, motion, phase)) =
            best.filter(|(_, q, _, _, _)| q.score() <= endpoint.score())
        {
            let note=format!("Capture the parity walk at seed {seed}, step {step}, before rescheduling the two chains.");
            let (key, rec) = capture(
                &pre,
                &root,
                &note,
                c.submit && (q.score() < initial || c.keep),
                db,
                start,
            )?;
            result["proposal"] = json!(key);
            result["proposal_score"] = json!(pre.score());
            result["proposal_receipt"] = rec;
            result["move"] = motion;
            result["winner_step"] = json!(step);
            if w.view == View::All {
                result["winner_phase"] = json!(format!("{phase:?}"));
            }
            (q, key)
        } else if let Some(pre) = last_visited.filter(|q| q.score() > endpoint.score()) {
            let note =
                format!("Capture the accepted state at seed {seed} before fragment repairs.");
            let (key, rec) = capture(&pre, &root, &note, c.submit, db, start)?;
            result["proposal"] = json!(key);
            result["proposal_score"] = json!(pre.score());
            result["proposal_receipt"] = rec;
            let rank = |at: usize| {
                pre.ops[..at]
                    .iter()
                    .filter(|o| o.code == super::Code::Mul)
                    .count()
            };
            if let Some(actions) = report["repairs"].as_array() {
                let mut ranges = vec![];
                for op in actions {
                    if op[2].as_i64().is_some_and(|x| x > 0) {
                        let a = op[0].as_u64().unwrap() as usize;
                        let b = op[1].as_u64().unwrap() as usize;
                        ranges.push([a, b, rank(a), rank(b)]);
                    }
                }
                result["intervals"] = json!(ranges);
            }
            (endpoint, key)
        } else {
            (endpoint, root)
        };
        let score = q.score();
        let note = if result["move"].is_null() && w.steps == 0 {
            format!("Reprice the packed schedule at seed {seed}.")
        } else if result["move"].is_null() {
            format!(
                "Parity and fragment walk at seed {seed}, {} follow-up probes.",
                report["focused"]
            )
        } else {
            format!("Reschedule nearby chains and recolor live values on the walk at seed {seed}.")
        };
        let (key, rec) = capture(
            &q,
            &base,
            &note,
            c.submit && (score < initial || c.keep),
            db,
            start,
        )?;
        result["sha"] = json!(key);
        if c.gather.width > 0 || c.chunks.count > 0 || c.align_probe > 0 {
            result["copies"] = json!(q.ops.len() - 7936);
        }
        result["score"] = json!(score);
        result["receipt"] = rec;
        result["seconds"] = json!(start.elapsed().as_secs_f64());
        super::check(c, &result)?;
        progress.rounds += 1;
        progress.wins += usize::from(score < initial);
        progress.tried += tried;
        progress.visited += visited;
        if let Some(f) = follow {
            progress.tried += f.tried;
            progress.visited += f.visited;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn charge_a_carried_repair_to_the_correct_round() {
        let q = |tier| Program {
            ops: vec![],
            tiers: vec![tier],
            outputs: vec![],
        };
        let [a, b, c, d, e] = [1, 2, 3, 4, 5].map(q);
        let cases = [(3, &a, &b, &b), (5, &c, &d, &e)];
        let mut seen = vec![];
        let n = phases(
            cases.into_iter(),
            &e,
            Params::default(),
            |step, phase, p| {
                seen.push((step, phase, p.tiers[0]));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(n, 2);
        assert_eq!(
            seen,
            [
                (3, View::Before, 1),
                (3, View::Edited, 2),
                (3, View::Endpoint, 3),
                (5, View::Edited, 4),
                (5, View::Priced, 5)
            ]
        );
        let mut seen = vec![];
        let n = phases(
            cases.into_iter(),
            &e,
            Params {
                only: 5,
                ..Params::default()
            },
            |step, phase, p| {
                seen.push((step, phase, p.tiers[0]));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(n, 2);
        assert_eq!(
            seen,
            [
                (5, View::Before, 3),
                (5, View::Edited, 4),
                (5, View::Priced, 5)
            ]
        );
    }
}
