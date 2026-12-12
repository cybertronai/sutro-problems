//! Exact order comparisons in the four cells of tiers one and two.
//! Every run starts from the original schedule. Save observed runtime
//! separately from the checked digests, graph sizes and move counts.
use serde_json::{json, Value};
use std::io::Write;
use std::time::Instant;
use sutro16::{home, sha256, Archive, Program};
use sutro_fragment::{parity::marginal::frontier::forks::order, Trace};

const INPUTS: [(&str, usize); 4] = [
    ("f975e0d3", 62036),
    ("94da8fbc", 61671),
    ("7347543d", 61572),
    ("a5d2ea64", 61572),
];
const RADII: [usize; 15] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24];
const LANE: &str = "rust_order_grid";

fn main() -> Result<(), String> {
    let mode = std::env::args().nth(1);
    let submit = mode.as_deref() == Some("--submit");
    let check = mode.as_deref() == Some("--check");
    if mode.is_some() && !(submit || check) {
        return Err("Use displacement [--submit|--check]".into());
    }
    let mut db = Archive::open()?;
    let saved = if check {
        std::fs::read_to_string(home().join("lab/displacement.jsonl")).map_err(|e| e.to_string())?
    } else {
        String::new()
    };
    let mut source = saved.lines();
    let mut total = 0;
    for (prefix, expect) in INPUTS {
        let parent = db.identify(prefix)?;
        let p = Program::parse(&db.fetch(&parent)?)?;
        let before = p.verify()?;
        if before != expect {
            return Err("Initial order cost changed".into());
        }
        let trace = Trace::new(&p)?;
        let mut last = [before; 2];
        for radius in RADII {
            let opts = order::Options {
                lead: radius,
                lag: radius,
                ..Default::default()
            };
            for terms in [false, true] {
                let now = Instant::now();
                let solve = if terms {
                    order::reorder_terms
                } else {
                    order::reorder
                };
                let out = solve(&trace, [1, 2], opts)?;
                let seconds = now.elapsed().as_secs_f64();
                let q = &out.assignment.program;
                let score = q.verify()?;
                if score > last[terms as usize] || score > last[0] || out.counts.score != score {
                    return Err(format!(
                        "Inconsistent order optimum {prefix} {radius} {terms}: {score}"
                    ));
                }
                last[terms as usize] = score;
                let mut histogram = vec![0usize; radius + 1];
                for [i, k] in &out.changes {
                    let d = i.abs_diff(*k);
                    if d == 0 || d > radius {
                        return Err("Order exceeds permitted radius".into());
                    }
                    histogram[d] += 1;
                }
                let length = p.ops.len() - out.counts.erased;
                histogram[0] = length
                    .checked_sub(out.changes.len())
                    .ok_or("too many order changes")?;
                let ir = q.emit()?;
                let child = sha256(&ir);
                // This experiment predates the optional alias and load
                // transactions. Pin the measurements that are part of
                // this comparison, independent of later cache counters.
                let a = &out.counts;
                let measured = json!({"order_states":a.orders,"transitions":a.transitions,
                    "peak_orders":a.peak,"state_visits":a.visits,"decisions":a.decisions,
                    "erased":a.erased,"rebindings":a.rebindings,"exchanges":a.exchanges,"score":a.score});
                let mut row = json!({"parent":parent,"before":before,"child":child,"score":score,
                    "radius":radius,"terms":terms,"histogram":histogram,
                    "counts":measured,"copies":out.assignment.json()});
                if check {
                    let mut reference: Value =
                        serde_json::from_str(source.next().ok_or("Missing order result")?)
                            .map_err(|e| e.to_string())?;
                    reference
                        .as_object_mut()
                        .ok_or("Invalid result")?
                        .remove("seconds");
                    if row != reference {
                        return Err(format!("Order replay changed {prefix} {radius} {terms}"));
                    }
                }
                if submit {
                    let patch = if terms {
                        "Regroup terms"
                    } else {
                        "Keep the operands"
                    };
                    let note = format!(
                        "Move instructions by at most {radius} places on tiers 1 and 2. {patch}."
                    );
                    let r = db.submit(&ir, &parent, LANE, &note, seconds)?;
                    if r.sha != child || r.score != score {
                        return Err("Order receipt mismatch".into());
                    }
                } else if db.official(&ir)?["score"] != score {
                    return Err("Checked score mismatch".into());
                }
                if !check {
                    row["seconds"] = json!(seconds);
                    println!("{row}");
                    std::io::stdout().flush().map_err(|e| e.to_string())?;
                }
                total += 1;
            }
        }
        eprintln!("{prefix}: {before} to {last:?}");
    }
    if source.next().is_some() {
        return Err("Extra order results".into());
    }
    eprintln!("{total} independent order runs verified.");
    Ok(())
}
