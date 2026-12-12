//! Parallel search for capacity-feasible product and addition shifts.
//! Only complete verified programs are submitted, even for equal scores.
use serde_json::json;
use std::time::Instant;
use sutro16::{Archive, Program};
use sutro_copy_search::Mt;
use sutro_pack::relocate::{Counters, Frame};
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut key = String::new();
    let mut lane = "rust_relocate".to_string();
    let mut kind = "coupled".to_string();
    let (mut first, mut count, mut jobs, mut steps, mut budget) =
        (0usize, 4096usize, 1usize, 1usize, 16usize);
    let mut regroup = false;
    let mut passes = 0usize;
    let mut pools = Vec::new();
    let mut span = 2usize;
    let (mut sites, mut extra) = (0usize, 0usize);
    let mut offsets = vec![-1i32, 1];
    let (mut seed, mut delta) = (0u64, -1i32);
    let (mut submit, mut follow) = (false, false);
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("bad {k}"))?
            };
        }
        match k.as_str() {
            "--pools" => {
                let list: String = read!();
                let mut used = 0u64;
                for item in list.split(',') {
                    let (l, r) = item.split_once('-').ok_or("expected tiers a-b,c-d")?;
                    let a = l.parse::<usize>().map_err(|e| e.to_string())?;
                    let b = r.parse::<usize>().map_err(|e| e.to_string())?;
                    if a == 0 || a >= b || b > 30 || used & ((1 << a) | (1 << b)) != 0 {
                        return Err(
                            "tier pools must be disjoint increasing pairs within 1..30".into()
                        );
                    }
                    used |= (1 << a) | (1 << b);
                    pools.push([a, b]);
                }
            }
            "--span" => span = read!(),
            "--passes" => passes = read!(),
            "--regroup" => regroup = true,
            "--sites" => sites = read!(),
            "--extra" => extra = read!(),
            "--parent" => key = read!(),
            "--lane" => lane = read!(),
            "--kind" => kind = read!(),
            "--first" => first = read!(),
            "--count" => count = read!(),
            "--budget" => budget = read!(),
            "--jobs" => jobs = read!(),
            "--steps" => steps = read!(),
            "--seed" => seed = read!(),
            "--cost" => delta = read!(),
            "--deltas" => {
                let v: String = read!();
                offsets = v
                    .split(',')
                    .map(|x| x.parse::<i32>().map_err(|e| e.to_string()))
                    .collect::<Result<_, _>>()?;
            }
            "--submit" => submit = true,
            "--follow" => follow = true,
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if passes > if sites > 0 { 5 } else { 13 }
        || (passes > 0 && regroup)
        || span > 128
        || sites > 8
        || extra > 20
        || jobs == 0
        || jobs > 32
        || first >= 4096
        || count == 0
        || budget == 0
        || steps == 0
        || !(-10..=20).contains(&delta)
        || !matches!(
            kind.as_str(),
            "coupled"
                | "exchange"
                | "swap"
                | "product"
                | "add"
                | "slide"
                | "window"
                | "rotate"
                | "shuffle"
                | "orbit"
        )
    {
        return Err("invalid search parameters".into());
    }
    let mut db = Archive::open()?;
    let mut parent = if key.is_empty() {
        db.best()?
    } else {
        db.identify(&key)?
    };
    let mut p = Program::parse(&db.fetch(&parent)?)?;
    let (mut total, mut saved) = (0, 0i32);
    for step in 0..steps {
        if follow && step > 0 {
            parent = db.best()?;
            p = Program::parse(&db.fetch(&parent)?)?;
        }
        let begin = Instant::now();
        let cost = p.verify()?;
        let seed = seed.wrapping_add(step as u64 * 9137);
        let mut todo = (first..first.saturating_add(count).min(4096))
            .flat_map(|i| offsets.iter().map(move |d| (i, *d)))
            .collect::<Vec<_>>();
        if seed != 0 {
            Mt::python(seed).shuffle(&mut todo)
        }
        if submit {
            db.brief(&lane,"active",&format!("Relocate {kind} instructions and reassign complete input trees. Pass {} of {steps}, up to {} proposals.",step+1,todo.len()),Some(&parent))?;
        }
        let run = |j| -> Result<_, String> {
            let mut frame = Frame::new(&p)?;
            let mut stats = Counters::default();
            let mut best = None;
            let mut winning = delta;
            for k in (j..todo.len()).step_by(jobs) {
                let (rank, d) = todo[k];
                let Some(m) = frame.movement(rank, d, &kind) else {
                    continue;
                };
                // Keep the first candidate in scan order for every
                // winning cost. Independent workers use the same cap.
                if let Some(hit) = if !pools.is_empty() {
                    frame.exchange(
                        &m, delta, budget, &mut stats, sites, extra, regroup, passes, &pools, span,
                    )
                } else if passes > 0 {
                    frame.transfer(&m, delta, budget, &mut stats, sites, extra, passes)
                } else if regroup {
                    frame.regroup(&m, delta, budget, &mut stats, sites, extra)
                } else {
                    frame.flex(&m, delta, budget, &mut stats, sites, extra)
                } {
                    if hit.delta < winning || best.is_none() {
                        winning = hit.delta;
                        best = Some((winning, k, rank, d, m.from, m.target, frame.apply(&hit)?));
                    }
                }
            }
            Ok((best, stats))
        };
        let mut all = Counters::default();
        let mut wins = vec![];
        for result in std::thread::scope(|s| {
            let workers = (0..jobs)
                .map(|j| s.spawn(move || run(j)))
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .map(|w| w.join().unwrap())
                .collect::<Vec<_>>()
        }) {
            let (best, r) = result?;
            if let Some(b) = best {
                wins.push(b)
            }
            all.tried += r.tried;
            all.possible += r.possible;
            all.nodes += r.nodes;
            all.reprice += r.reprice;
            all.hits += r.hits;
            all.capped += r.capped;
            all.promising += r.promising;
            all.tree.generated += r.tree.generated;
            all.tree.expanded += r.tree.expanded;
        }
        let seconds = begin.elapsed().as_secs_f64();
        total += all.tried;
        let mut row = json!({"pools":pools,"span":span,"regroup":regroup,"passes":passes,"sites":sites,"extra":extra,"parent":parent,"score":cost,"kind":kind,"step":step,"seed":seed,"cost":delta,"budget":budget,"first":first,"count":count,"deltas":offsets,"jobs":jobs,
            "seconds":seconds,"tried":all.tried,"valid_order":all.possible,"lower_pass":all.promising,"capped":all.capped,"hits":all.hits,"replans":all.reprice,"nodes":all.nodes,
            "tree_states":all.tree.expanded,"tree_transitions":all.tree.generated});
        if let Some((change, _, rank, d, t, to, child)) =
            wins.into_iter().min_by_key(|r| (r.0, r.1))
        {
            let ir = child.emit()?;
            let score = child.verify()?;
            let key = sutro16::sha256(&ir);
            if submit {
                let note=format!("Move {kind} at product {} by {d}. Rebuild affected input trees with up to {passes} movable partials and {budget} conflict nodes. {} of {} trials met the cost limit.",rank+1,all.hits,all.tried);
                let r = db.submit(&ir, &parent, &lane, &note, seconds)?;
                if r.sha != key || r.score != score {
                    return Err("archive rejected relocation".into());
                }
                row["status"] = json!(r.status);
                row["seq"] = json!(r.seq);
            } else if db.official(&ir)?["score"] != score {
                return Err("incorrect native score".into());
            }
            row["winner"] = json!({"rank":rank,"offset":d,"step":t,"to":to,"delta":change,"score":score,"sha":key});
            println!("{row}");
            saved -= change;
            p = child;
            parent = key;
        } else {
            println!("{row}");
            if !follow {
                break;
            }
        }
    }
    if submit {
        db.brief(
            &lane,
            "complete",
            &format!("Tested {total} {kind} proposals. Selected programs saved {saved} in total."),
            Some(&parent),
        )?;
    }
    Ok(())
}
