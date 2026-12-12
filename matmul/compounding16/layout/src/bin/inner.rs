//! Survey all pairs of contraction indices. Every accepted program is
//! reconstructed from the masks and checked independently before storage.
use serde_json::json;
use std::time::Instant;
use sutro16::{flow, sha256, Archive, Program};
use sutro_layout::{
    duplex,
    weave::{inner::Inner, Limits},
};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut opt = duplex::Settings::default();
    let mut limits = Limits {
        nodes: 2000,
        draws: 3,
        seed: 615728,
        ..Default::default()
    };
    let (mut budget, mut first, mut count, mut submit, mut passes) =
        (0, 0usize, 120usize, false, 0usize);
    let mut db = Archive::open()?;
    let key = db.identify(&args.next().ok_or("Supply a parent program")?)?;
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("Missing value")?
                    .parse()
                    .map_err(|_| format!("Invalid value for {k}"))?
            };
        }
        match k.as_str() {
            "--first" => first = read!(),
            "--count" => count = read!(),
            "--nodes" => limits.nodes = read!(),
            "--draws" => limits.draws = read!(),
            "--seed" => limits.seed = read!(),
            "--slots" => opt.slots = read!(),
            "--extra" => opt.extra = read!(),
            "--budget" => budget = read!(),
            "--flow" => passes = read!(),
            "--different" => limits.minimum = 1,
            "--partial" => limits.partial = true,
            "--identity" => limits.identity = true,
            "--submit" => submit = true,
            _ => return Err(format!("Unknown option {k}")),
        }
    }
    if first >= 120
        || count == 0
        || opt.slots > 2
        || opt.extra > 30
        || passes > 12
        || limits.draws == 0
        || limits.draws > 2048
    {
        return Err("Invalid survey limits".into());
    }
    let body = db.fetch(&key)?;
    let t = duplex::Trace::new(Program::parse(&body)?)?;
    let score = t.p.verify()?;
    let mut champion = score;
    let base_seed = limits.seed;
    let pairs = (0..16).flat_map(|u| (u + 1..16).map(move |v| [u, v]));
    for (i, pair) in pairs.enumerate().skip(first).take(count) {
        let start = Instant::now();
        limits.seed = base_seed ^ (i as u64).wrapping_mul(123540671);
        let table = Inner::new(&t, pair, opt, budget)?;
        let (moves, stats) = table.solve(limits);
        let mut row = table.report();
        row["parent"] = json!(key);
        row["score"] = json!(score);
        row["stats"] = stats.report();
        row["index"] = json!(i);
        let mut outcomes = vec![];
        for next in moves {
            let (mut q, change) = table.apply(&t.p, next.mask)?;
            if change != next.delta {
                return Err("Mask prices disagree".into());
            }
            let mut item = next.report();
            if let Err(e) = q.addresses() {
                // Borrowing exterior vacancies independently for several
                // pairs can consume the same slot twice. Never emit that.
                if opt.extra == 0 && opt.slots == 0 {
                    return Err(e);
                }
                item["conflict"] = json!(e);
                outcomes.push(item);
                continue;
            }
            if passes > 0 {
                flow::improve(&mut q, 1, 31, passes)?;
            }
            let end = q.verify()?;
            let ir = q.emit()?;
            let child = sha256(&ir);
            item["sha"] = json!(child);
            item["score"] = json!(end);
            if child != key && submit && end <= score {
                let note=format!("Swap contraction indices {pair:?} in {} output cells. Row masks {:?}, slots {}, free tiers {}, passes {passes}.",next.flips(),&next.mask[..16],opt.slots,opt.extra);
                let r = db.submit(
                    &ir,
                    &key,
                    "rust_inner",
                    &note,
                    start.elapsed().as_secs_f64(),
                )?;
                if r.sha != child || r.score != end {
                    return Err("Bad archive receipt".into());
                }
                item["seq"] = json!(r.seq);
            } else if end < score && db.official(&ir)?["score"] != end {
                return Err("Independent score disagrees".into());
            }
            champion = champion.min(end);
            outcomes.push(item);
        }
        row["outcomes"] = json!(outcomes);
        row["seconds"] = json!(start.elapsed().as_secs_f64());
        println!("{row}");
    }
    eprintln!("Best result {champion} from {score}.");
    Ok(())
}
