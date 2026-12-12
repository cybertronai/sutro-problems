//! Schedule products while relaxing the cut between a pair of address
//! tiers. Provisional costs can go either way. Restore the exact cost and
//! capacities of the whole graph before comparing with the incumbent.
use crate::arm::Trial;
use serde_json::{json, Value};
use sutro16::{flow, Program};
use sutro_copy_search::Mt;
use sutro_fragment::{
    pooled::{Merged, Pair},
    reserve, solve, timing, Config, Patch, VARIED,
};

#[derive(Clone, Copy)]
pub struct Profile {
    pub width: usize,
    pub beam: usize,
    pub delay: u8,
    pub seed: u64,
    pub extra: i32,
    pub budget: usize,
    pub group: usize,
    pub tie: usize,
    pub settle: bool,
    pub rewire: bool,
    pub sum_relays: usize,
    pub raw_relays: usize,
    pub pressure: i32,
}
impl Default for Profile {
    fn default() -> Self {
        Self {
            width: 10,
            beam: 180,
            delay: 1,
            seed: 1,
            extra: 0,
            budget: 40,
            group: 12,
            tie: 0,
            settle: false,
            rewire: false,
            sum_relays: 1,
            raw_relays: 0,
            pressure: 90,
        }
    }
}
#[derive(Default)]
struct Cost {
    tests: usize,
    clips: usize,
    expanded: usize,
    found: usize,
    strict: usize,
    lifts: usize,
    fails: usize,
    ties: usize,
    improves: usize,
    accepted: usize,
    charged: i32,
    delta: i32,
    flow: usize,
}
struct Offer {
    start: usize,
    patch: Patch,
    tie: u32,
}
struct Lift<'a> {
    merged: &'a Merged,
    pairs: &'a [Pair],
    old: &'a Program,
    cfg: Profile,
    current: Option<Program>,
    best: Option<Program>,
    accepted: Vec<&'a Offer>,
    result: Vec<[i32; 4]>,
    cost: Cost,
}
impl<'a> Lift<'a> {
    fn attempt(&mut self, group: &[&'a Offer], credit: usize) -> Result<(), String> {
        if self.cost.lifts >= self.cfg.budget || group.is_empty() {
            return Ok(());
        }
        let mut moves = self.accepted.clone();
        moves.extend_from_slice(group);
        let mut q = self.merged.recover(
            moves.iter().map(|o| &o.patch).collect(),
            self.cfg.seed,
            self.cfg.tie,
        )?;
        self.cost.lifts += 1;
        if self.cfg.rewire {
            for pair in self.pairs {
                sutro_fragment::parity::aliases::assign(
                    &mut q,
                    pair.low,
                    pair.high,
                    self.cfg.seed,
                    self.cfg.tie,
                )?;
            }
        }
        let direct = q.score();
        let base = self.old.score();
        if self.cfg.settle || direct <= base + 1 {
            flow::improve(&mut q, 1, 31, 2)?;
        }
        let score = q.score();
        if score <= base {
            self.cost.ties += usize::from(score == base);
            self.cost.improves += usize::from(score < base);
            // Accepted proposals are reassembled from their original
            // operation boundaries on every lift, including new subsets.
            let keep = self.current.as_ref().map_or(base, Program::score);
            if score <= keep && q != *self.old {
                q.addresses()?;
                self.accepted = moves;
                self.current = Some(q.clone());
                if self.best.as_ref().is_none_or(|b| score <= b.score()) {
                    self.best = Some(q);
                    self.cost.accepted = self.accepted.len();
                    self.cost.charged = self.accepted.iter().map(|p| p.patch.gain).sum();
                    self.cost.delta = base as i32 - direct as i32;
                    self.cost.flow = direct - score;
                    self.result = self
                        .accepted
                        .iter()
                        .map(|o| {
                            [
                                o.start as i32,
                                o.patch.lo as i32,
                                o.patch.hi as i32,
                                o.patch.gain,
                            ]
                        })
                        .collect();
                }
                return Ok(());
            }
        }
        self.cost.fails += 1;
        if group.len() > 1 && credit > 0 {
            let mid = group.len() / 2;
            self.attempt(&group[..mid], credit - 1)?;
            self.attempt(&group[mid..], credit - 1)?;
        }
        Ok(())
    }
}
fn pack(edits: &mut [Offer]) -> Vec<&Offer> {
    edits.sort_by_key(|e| (e.patch.hi, e.patch.lo));
    let mut best = vec![(0i32, 0usize)];
    let mut link = vec![None];
    for (i, p) in edits.iter().enumerate() {
        let j = edits[..i].partition_point(|e| e.patch.hi <= p.patch.lo);
        let extra = p.patch.operations().abs_diff(p.patch.hi - p.patch.lo);
        let switches = p.patch.order.windows(2).filter(|s| s[1] < s[0]).count();
        let merit = (p.tie % 13) as usize + 1 + 2 * extra + 2 * switches;
        let val = (best[j].0 + p.patch.gain.max(0), best[j].1 + merit);
        if val > best[i] {
            best.push(val);
            link.push(Some(j));
        } else {
            best.push(best[i]);
            link.push(None);
        }
    }
    let mut i = edits.len();
    let mut out = vec![];
    while i != 0 {
        if let Some(j) = link[i] {
            out.push(&edits[i - 1]);
            i = j;
        } else {
            i -= 1;
        }
    }
    out.reverse();
    out
}

pub fn search(
    p: &Program,
    pairs: &[Pair],
    starts: &[usize],
    c: Profile,
) -> Result<(Program, Value), String> {
    let pooled = Merged::new(p, pairs)?;
    let t = pooled
        .trace()?
        .with_delay(c.delay)
        .with_forks(true)
        .with_late_exports(true);
    let mut rng = Mt::python(c.seed ^ 6927235);
    let mode = VARIED
        | reserve::JOINT_BOUND
        | timing::BOUNDARY_COPIES
        | timing::POOL_OUTPUTS
        | timing::sum_relays(c.sum_relays)
        | timing::relays(c.raw_relays);
    let mut cost = Cost::default();
    let mut edits = vec![];
    for &start in starts {
        let seed = ((rng.next() as u64) << 32) | rng.next() as u64;
        let Some(f) = t.extract_with(start, start + c.width, mode) else {
            continue;
        };
        let cfg = Config {
            extra: c.extra,
            seed,
            span: 0,
            width: c.beam,
            pressure: c.pressure,
            jitter: 19,
            mode,
            ..Config::default()
        };
        let (hit, stats) = solve(&f, cfg)?;
        cost.tests += 1;
        cost.clips += usize::from(stats.limited > 0);
        cost.expanded += stats.expanded;
        if let Some(patch) = hit {
            cost.found += 1;
            cost.strict += usize::from(patch.gain > 0);
            edits.push(Offer {
                start,
                patch,
                tie: rng.next(),
            });
        }
    }
    let mut take = pack(&mut edits);
    let selected = take.len();
    let mut state = Lift {
        merged: &pooled,
        pairs,
        old: p,
        cfg: c,
        current: None,
        best: None,
        cost,
        accepted: vec![],
        result: vec![],
    };
    if c.group <= 1 {
        take.sort_by_key(|x| (std::cmp::Reverse(x.patch.gain), x.tie));
    }
    let mut groups = take.chunks(c.group.max(1)).collect::<Vec<_>>();
    rng.shuffle(&mut groups);
    for set in groups {
        state.attempt(set, 6)?;
    }
    let q = state.best.unwrap_or_else(|| p.clone());
    if q.score() > p.score() {
        return Err("program increased in cost".into());
    }
    let cost = state.cost;
    let labels = pairs
        .iter()
        .map(|v| [v.low, v.high, v.expensive as usize])
        .collect::<Vec<_>>();
    let summary = json!({"pairs":labels,"beam":c.beam,"width":c.width,"delay":c.delay,"extra":c.extra,"mode":mode.to_string(),
        "seed":c.seed,"group":c.group,"tie":c.tie,"settle":c.settle,"rewire":c.rewire,"pressure":c.pressure,"budget":c.budget,
        "tests":cost.tests,"clipped":cost.clips,"expanded":cost.expanded,"found":cost.found,"strict":cost.strict,
        "selected":selected,"lifts":cost.lifts,"failed":cost.fails,"ties":cost.ties,"wins":cost.improves,
        "kept":cost.accepted,"provisional":cost.charged,"recovered":cost.delta,"flow":cost.flow,"edits":state.result});
    Ok((q, summary))
}

pub fn propose(name: &str, old: &Program, seed: u64, size: usize) -> Result<Trial, String> {
    let mut rng = Mt::python(seed ^ 61030518);
    let mut pairs = vec![];
    let mut expensive = rng.below(2) != 0;
    let mut choices = vec![
        (3, 4),
        (4, 5),
        (5, 6),
        (4, 6),
        (2, 3),
        (6, 7),
        (3, 5),
        (7, 8),
        (2, 4),
        (1, 2),
    ];
    match name {
        "paired_beam" => {
            choices.truncate(6);
        }
        "paired_high" => {
            expensive = true;
            choices.truncate(7);
        }
        "paired_low" => {
            expensive = false;
            choices.truncate(7);
        }
        "paired_double" | "paired_alias" => {}
        "paired_long" => {
            choices.truncate(8);
        }
        _ => return Err("unknown paired beam".into()),
    }
    let (low, high) = choices[rng.below(choices.len())];
    pairs.push(Pair {
        low,
        high,
        expensive,
    });
    if name == "paired_double" {
        choices.retain(|(a, b)| ![*a, *b].iter().any(|z| *z == low || *z == high));
        let (low, high) = choices[rng.below(choices.len())];
        pairs.push(Pair {
            low,
            high,
            expensive: rng.below(2) != 0,
        });
    }
    let big = name == "paired_long";
    let c = Profile {
        seed,
        width: if big {
            [11, 12, 12, 13][rng.below(4)]
        } else {
            [6, 7, 8, 9, 10, 10, 11][rng.below(7)]
        },
        beam: if big { 215 } else { 155 },
        pressure: [30, 65, 90, 120][rng.below(4)],
        sum_relays: 1,
        raw_relays: usize::from(rng.below(4) == 0),
        extra: if rng.below(4) == 0 { -1 } else { 0 },
        tie: rng.below(3),
        budget: if big { 42 } else { 56 },
        settle: rng.below(4) == 0,
        rewire: name == "paired_alias",
        delay: rng.below(3) as u8,
        group: [4, 8, 12, 15][rng.below(4)],
    };
    let band = match rng.below(7) {
        0 | 1 => 3328,
        2 => 2960,
        3 => 1800,
        _ => 0,
    };
    let mut starts = (band..=4096 - c.width).collect::<Vec<_>>();
    rng.shuffle(&mut starts);
    starts.truncate(size);
    let (child, stats) = search(old, &pairs, &starts, c)?;
    let note=format!("Replan {} windows with shared space across tiers. Restored {} assignments and retained {} edits",stats["tests"],stats["lifts"],stats["kept"]);
    Ok(Trial { child, note, stats })
}
