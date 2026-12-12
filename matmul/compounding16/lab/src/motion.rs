//! Combine individually feasible product shifts with whole input plans.
use super::arm::Trial;
use serde_json::json;
use sutro16::Program;
use sutro_copy_search::Mt;
use sutro_pack::relocate::{Counters, Frame};

pub(crate) fn search(
    p: &Program,
    name: &str,
    seed: u64,
    size: usize,
    loss: i32,
) -> Result<Trial, String> {
    let mut rng = Mt::python(seed);
    let mut output = p.clone();
    let mut tally = Counters::default();
    let mut changes = vec![];
    let mut selected = 0;
    let rounds = if name == "relocate" {
        1
    } else {
        2 + rng.below(3)
    };
    for turn in 0..rounds {
        let frame_seed = rng.seed32();
        let mut sample = Mt::native(frame_seed);
        let mut frame = Frame::new(&output)?;
        let mut hits = vec![];
        let budget = [10, 16, 24, 36, 64][sample.below(5)];
        let extra = [0, 1, 2, 2, 3, 4, 5][sample.below(7)];
        let sites = [0, 2, 3, 4, 6, 6, 8][sample.below(7)];
        let span = [2, 2, 3, 4, 5, 7, 9, 13, 16, 24][sample.below(10)];
        let cap = [14, 27, 45, 65, 112][sample.below(5)];
        let spill = matches!(name, "outside" | "outside_pairs");
        let grouped = name == "permutation" || name == "outside_pairs";
        let before = output.score() as i32;
        let mut legal = p.score() as i32 + loss - before;
        if turn + 1 < rounds {
            legal = 0
        }
        let n = size.div_ceil(rounds) * if name == "relocate" { 2 } else { 4 };
        let n = if spill || grouped { (n / 2).max(1) } else { n };
        for _ in 0..n {
            let rank = sample.below(4096);
            let d = 1 + sample.below(span) as i32;
            let d = if sample.below(2) == 0 { d } else { -d };
            let arms = match name {
                "permutation" | "outside_pairs" => {
                    ["window", "rotate", "shuffle", "rotate", "slide", "orbit"]
                }
                "outside" => ["slide", "product", "coupled", "coupled", "swap", "add"],
                "regroup" => ["exchange", "swap", "add", "coupled", "product", "coupled"],
                "cross" => ["exchange", "swap", "swap", "exchange", "coupled", "product"],
                "coupled" => [
                    "coupled", "coupled", "coupled", "coupled", "product", "exchange",
                ],
                _ => [
                    "exchange", "swap", "coupled", "product", "product", "coupled",
                ],
            };
            let kind = arms[sample.below(arms.len())];
            let d = match kind {
                "rotate" => 1 + (d.abs() - 1) % 5,
                "shuffle" => 1 + sample.below(23) as i32,
                "orbit" => 1 + sample.below(119) as i32,
                "window" => 1 + (d.abs() - 1) % 4,
                _ => d.abs(),
            } * d.signum();
            let Some(m) = frame.movement(rank, d, kind) else {
                continue;
            };
            let available = if legal > 0 && sample.below(4) == 0 {
                legal
            } else {
                0
            };
            let hit = if spill {
                let base = [1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7, 9][sample.below(12)];
                let end = base + 1 + usize::from(sample.below(5) == 0);
                let choices = [[base, end], [end + 1, end + 2]];
                let groups = if sample.below(5) == 0 { 2 } else { 1 };
                let radius = [0, 1, 1, 2, 3, 5, 8, 16][sample.below(8)];
                frame.exchange(
                    &m,
                    available,
                    budget * 2,
                    &mut tally,
                    sites,
                    extra.min(2),
                    false,
                    4,
                    &choices[..groups],
                    radius,
                )
            } else if name == "permutation" {
                frame.transfer(&m, available, budget, &mut tally, sites, extra.min(2), 5)
            } else if name == "passage" {
                frame.transfer(&m, available, budget, &mut tally, sites, extra, 5)
            } else if name == "regroup" {
                frame.regroup(&m, available, budget, &mut tally, sites, extra)
            } else {
                frame.flex(&m, available, budget, &mut tally, sites, extra)
            };
            if let Some(hit) = hit {
                hits.push(hit)
            }
        }
        let (child, count) = frame.pack(hits, legal, cap)?;
        selected += count;
        changes.push(json!({"seed":frame_seed,"nodes":budget,"extra":extra,"slots":sites,"span":span,"limit":cap,"selected":count,"saved":before-child.score() as i32}));
        output = child;
    }
    let suffix = if name == "outside" || name == "outside_pairs" {
        " Exchange outside assignments by two-tier flow."
    } else if name == "permutation" {
        " Permute up to five updates including copies."
    } else if name == "passage" {
        " Let up to five partials per proposal change tiers during their lifetime."
    } else if name == "regroup" {
        " Reassign the affected sums by minimum-cost flow."
    } else {
        ""
    };
    let note=format!("Move {selected} product groups in {rounds} passes.{suffix} Resolve conflicts among input and sum lifetimes. {} proposals, {} at the node limit",tally.tried,tally.capped);
    let stats = json!({"tried":tally.tried,"eligible":tally.possible,"hits":tally.hits,"selected":selected,"capped":tally.capped,"states":tally.tree.expanded,"transitions":tally.tree.generated,"replans":tally.reprice,"nodes":tally.nodes,"passes":changes});
    Ok(Trial {
        child: output,
        note,
        stats,
    })
}
