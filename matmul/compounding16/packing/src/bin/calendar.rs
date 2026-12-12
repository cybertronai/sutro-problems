//! Reuse an arbitrary-copy price table across several orders. An order
//! records the output and contraction label at each product, and only the
//! output at an addition. A prefix of no events and any extra gaps are
//! shared with the source table. No input or partial copy is mandatory.
//! Each raw schedule and each output calendar is priced once, regardless
//! of how many archive programs request it. All costs use integer ticks.
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Program};
use sutro_pack::{
    clock::{
        exact::{strip, Prices},
        Dot, Event,
    },
    expanded::{interleave, Timeline},
    relay, unlimited,
};

#[path = "calendar/align.rs"]
mod align;
#[path = "calendar/control.rs"]
mod control;
#[path = "calendar/portfolio.rs"]
mod portfolio;
#[path = "calendar/rotations.rs"]
mod rotations;
#[path = "calendar/scan.rs"]
mod scan;
#[cfg(feature = "lp")]
#[path = "calendar/tune.rs"]
mod tune;
#[path = "calendar/windows.rs"]
mod windows;
type Order = Vec<u16>;
fn order(p: &Program) -> Result<Order, String> {
    let tags = p.tags()?;
    let mut list = Vec::with_capacity(7936);
    for (i, op) in p.ops.iter().enumerate() {
        let tag = tags[i + 512];
        let k = match op.code {
            Code::Copy => continue,
            Code::Mul => (tag & 65535).trailing_zeros(),
            Code::Add => 16,
        };
        if tag >> 16 >= 256 || k > 16 {
            return Err("bad label".into());
        }
        list.push(((tag >> 16) * 17 + k) as u16);
    }
    if list.len() != 7936 {
        return Err("expected 7936 arithmetic operations".into());
    }
    Ok(list)
}
fn schedules(order: &[u16]) -> Result<Vec<Vec<i16>>, String> {
    let mut patterns = (0..768)
        .map(|id| Vec::with_capacity(if id < 512 { 16 } else { 31 }))
        .collect::<Vec<_>>();
    for (i, &tag) in order.iter().enumerate() {
        let c = tag as usize / 17;
        let k = tag as usize % 17;
        let rank = (i + 1) as i16;
        if k < 16 {
            patterns[(c / 16) * 16 + k].push(rank);
            patterns[256 + 16 * k + c % 16].push(rank);
        }
        patterns[512 + c].push(if k == 16 { -rank } else { rank });
    }
    if patterns[..512].iter().any(|r| r.len() != 16)
        || patterns[512..].iter().any(|r| r.len() != 31)
    {
        return Err("unbalanced part counts".into());
    }
    Ok(patterns)
}

struct Book {
    times: Vec<usize>,
    zero: Vec<i64>,
    line: relay::Rents,
    any: unlimited::Rents,
    price: Prices,
}
impl Book {
    fn new(parent: &Program, table: &Value) -> Result<Book, String> {
        let p = strip(parent)?.0;
        let dummy = interleave(p.ops.len(), &[], &[], 2)?.0;
        let timeline = Timeline::new(&p, &dummy)?;
        let price = Prices::from_relay(table, &timeline)?;
        let spec = &table["relay_paths"];
        if price.k > 30
            || !spec["motion"].is_null()
            || spec.get("sites").is_some()
            || spec["stripped_ops"] != p.ops.len()
        {
            return Err("expected prices on the original timeline".into());
        }
        let mut times = vec![0];
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Copy {
                times.push(2 * (i + 1));
            }
        }
        if times.len() != 7937 {
            return Err("bad arithmetic count".into());
        }
        Ok(Self {
            times,
            zero: vec![0; timeline.program.ops.len() + 2],
            line: relay::Rents::new(&price.prefix, price.unit),
            any: unlimited::Rents::new(&price.prefix, price.unit),
            price,
        })
    }
    fn lookup(&self, ranks: &[i16]) -> Result<i64, String> {
        let index = |r: i16| self.times[r.unsigned_abs() as usize];
        if ranks.len() == 16 {
            let dates = ranks.iter().map(|&x| index(x)).collect::<Vec<_>>();
            // This legal one-carrier plan is an upper bound even when
            // the profitable branching opportunities are very different.
            let cap = self.line.private(0, &dates).fee;
            let ans = self.any.solve(&dates, cap, 1_000_000);
            if ans.clipped {
                return Err("large input frontier".into());
            }
            return Ok(ans.cost);
        }
        let events = ranks
            .iter()
            .map(|&r| {
                let time = index(r);
                Event {
                    time,
                    product: r > 0,
                    choices: vec![time],
                    paired: false,
                }
            })
            .collect::<Vec<_>>();
        let dot = Dot::spaced(events, self.zero.len() - 1, 2)?;
        let costs = dot
            .intervals
            .iter()
            .map(|iv| {
                let p = self.line.private(iv.from, &[iv.until]);
                (p.fee, p.legs[0].tier)
            })
            .collect::<Vec<_>>();
        Ok(dot.choose(&costs, &self.zero).price)
    }
}
struct Entry {
    sha: String,
    score: usize,
    distance: usize,
    count: usize,
    // Changes to the pattern table relative to the source.
    changes: Vec<(usize, usize)>,
}
struct Registry {
    seen: BTreeMap<Order, usize>,
    ids: BTreeMap<Vec<i16>, usize>,
    base: Vec<usize>,
    entries: Vec<Entry>,
}
impl Registry {
    fn new() -> Self {
        Self {
            seen: BTreeMap::new(),
            ids: BTreeMap::new(),
            base: vec![],
            entries: vec![],
        }
    }
    fn remember(
        &mut self,
        key: String,
        score: usize,
        v: Order,
        distance: usize,
    ) -> Result<(), String> {
        if let Some(&j) = self.seen.get(&v) {
            let row = &mut self.entries[j];
            row.count += 1;
            if score < row.score {
                row.score = score;
                row.sha = key;
            }
            return Ok(());
        }
        let mut changes = vec![];
        let initial = self.base.is_empty();
        for (r, pattern) in schedules(&v)?.into_iter().enumerate() {
            let n = self.ids.len();
            let id = *self.ids.entry(pattern).or_insert(n);
            if initial {
                self.base.push(id);
            } else if id != self.base[r] {
                changes.push((r, id));
            }
        }
        self.seen.insert(v, self.entries.len());
        self.entries.push(Entry {
            sha: key,
            score,
            count: 1,
            distance,
            changes,
        });
        Ok(())
    }
    fn price(&self, book: &Book, jobs: usize) -> Result<Vec<i64>, String> {
        self.price_for(book, jobs, &self.entries[0].sha)
    }
    fn price_for(&self, book: &Book, jobs: usize, key: &str) -> Result<Vec<i64>, String> {
        let tasks = self.ids.iter().collect::<Vec<_>>();
        let progress = sutro_pack::progress::Report::series(key, "calendar", tasks.len());
        let progress = &progress;
        std::thread::scope(|s| {
            let jobs = (0..jobs)
                .map(|i| {
                    let tasks = &tasks;
                    s.spawn(move || -> Result<Vec<(usize, i64)>, String> {
                        let mut out = vec![];
                        for &(v, &j) in tasks.iter().skip(i).step_by(jobs) {
                            out.push((j, book.lookup(v)?));
                            progress.finish_input();
                        }
                        Ok(out)
                    })
                })
                .collect::<Vec<_>>();
            let mut fees = vec![0; tasks.len()];
            for worker in jobs {
                for (j, fee) in worker.join().map_err(|_| "worker")?? {
                    fees[j] = fee;
                }
            }
            if fees.contains(&0) {
                return Err("missing fee".into());
            }
            Ok(fees)
        })
    }
}
fn main() -> Result<(), String> {
    let clock = Instant::now();
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(3..=4).contains(&args.len()) {
        return Err(
            "calendar PRICES.json COUNT|@KEYS|scan|within|rotate|windows|slots|portfolio|catalogue:DIR|align:SCAN|price:CHOICES|tune:CASE|witness:FILE|audit:FILE|triples:FILE|refine:FILE|collect:FILE|window-audit:FILE|window-direct:FILE|batch:FILE|repeat:FILE|import:FILE|extend:REPORT|study:CHILD|control:DIR|cycle-control:DIR JOBS [MAX_EDITS|WIDTH|SKIP]".into(),
        );
    }
    let jobs = args[2].parse::<usize>().map_err(|_| "threads")?;
    let limit = args
        .get(3)
        .map_or(Ok(7936), |s| s.parse::<usize>())
        .map_err(|_| "distance")?;
    if !(1..=16).contains(&jobs) {
        return Err("bad worker count".into());
    }
    let mut db = Archive::read_only()?;
    let doc = std::fs::read_to_string(&args[0]).map_err(|e| e.to_string())?;
    let table: Value = serde_json::from_str(&doc).map_err(|e| e.to_string())?;
    let key = table["ir_sha256"].as_str().ok_or("missing key")?;
    let source = Program::parse(&db.fetch(key)?)?;
    let book = Book::new(&source, &table)?;
    let base = order(&source)?;
    if args[1] == "portfolio" {
        println!("{}", portfolio::profile(&mut db, &base, key, limit)?);
        return Ok(());
    }
    if args[1] == "slots" {
        println!(
            "{}",
            json!({"sha":key,"order":base,"times":&book.times[1..]})
        );
        return Ok(());
    }
    if let Some(dir) = args[1].strip_prefix("catalogue:") {
        let result = windows::catalogue(dir, key, &sha256(&doc), &base, source.verify()?, limit)?;
        println!("{result}");
        return Ok(());
    }
    if args[1] == "windows" {
        let mut result = windows::scan_window(&book, key, &base, source.verify()?, limit, jobs)?;
        result["prices"] = json!(sha256(&doc));
        println!("{result}");
        return Ok(());
    }
    let (trial, triple) = args[1]
        .strip_prefix("cycle-")
        .map_or((args[1].as_str(), false), |t| (t, true));
    if let Some(dir) = trial.strip_prefix("control:") {
        println!(
            "{}",
            control::write(
                &book,
                &source,
                &table,
                dir,
                if args.len() == 3 { 0 } else { limit },
                triple
            )?
        );
        return Ok(());
    }
    #[cfg(feature = "lp")]
    if let Some((kind, target)) = args[1].split_once(':') {
        if kind == "refine" {
            let spec: Value =
                serde_json::from_slice(&std::fs::read(target).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let data = tune::refine::refine(
                &book,
                &base,
                source.verify()?,
                spec,
                sha256(&doc),
                jobs,
                limit,
            )?;
            println!("{data}");
            return Ok(());
        }
        if kind == "collect" {
            let spec: Value =
                serde_json::from_slice(&std::fs::read(target).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let data = tune::window_audit::collect(
                &spec,
                key,
                &sha256(&doc),
                source.verify()?,
                book.price.unit,
            )?;
            println!("{data}");
            return Ok(());
        }
        if kind == "import" {
            let spec: Value =
                serde_json::from_slice(&std::fs::read(target).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let path = spec["table"].as_str().ok_or("need another price table")?;
            let other: Value =
                serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let alt = Program::parse(
                &db.fetch(other["ir_sha256"].as_str().ok_or("need source program")?)?,
            )?;
            let result = tune::import(
                &book,
                &base,
                source.verify()?,
                &Book::new(&alt, &other)?,
                spec,
                sha256(&doc),
                jobs,
            )?;
            println!("{result}");
            return Ok(());
        }
        if kind == "repeat" {
            let spec: Value =
                serde_json::from_slice(&std::fs::read(target).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let score = source.verify()?;
            let hash = sha256(&doc);
            for ranks in spec["pairs"].as_array().ok_or("missing pairs")? {
                let trial = json!({"ranks":ranks,"radius":spec["radius"],"tiers":spec["tiers"]});
                let result = tune::run(&book, &base, score, trial, hash.clone(), jobs, limit)?;
                println!("{result}");
            }
            return Ok(());
        }
        if kind == "batch" {
            let spec: Value =
                serde_json::from_slice(&std::fs::read(target).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            return tune::batch(
                key,
                &book,
                &base,
                source.verify()?,
                spec,
                sha256(&doc),
                jobs,
                limit,
            );
        }
        if matches!(kind, "audit" | "triples" | "window-audit" | "window-direct") {
            let spec: Value =
                serde_json::from_slice(&std::fs::read(target).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let score = source.verify()?;
            source.addresses()?;
            if sha256(&db.fetch(key)?) != key {
                return Err("IR digest".into());
            }
            if kind.starts_with("window-") {
                let report = tune::window_audit::audit(
                    &book,
                    &base,
                    key,
                    score,
                    spec,
                    sha256(&doc),
                    jobs,
                    kind == "window-audit",
                )?;
                println!("{report}");
                return Ok(());
            }
            let check = if kind == "triples" {
                tune::triples
            } else {
                tune::audit
            };
            let result = check(&book, &base, key, score, spec, sha256(&doc), jobs)?;
            println!("{result}");
            return Ok(());
        }
        if kind == "tune" || kind == "witness" {
            let input = std::fs::read_to_string(target).map_err(|e| e.to_string())?;
            let spec: Value = serde_json::from_str(&input).map_err(|e| e.to_string())?;
            let result = tune::run(
                &book,
                &base,
                source.score(),
                spec,
                sha256(&doc),
                jobs,
                if kind == "witness" { 0 } else { limit },
            )?;
            println!("{result}");
            return Ok(());
        }
    }
    if let Some(file) = args[1].strip_prefix("price:") {
        let doc_choices = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
        let spec: Value = serde_json::from_str(&doc_choices).map_err(|e| e.to_string())?;
        if spec["sha"] != key {
            return Err("wrong parent".into());
        }
        let list: Vec<[usize; 2]> =
            serde_json::from_value(spec["exchanges"].clone()).map_err(|e| e.to_string())?;
        if list.is_empty() || list.len() > 2000 {
            return Err("expected 1 to 2000 pairs".into());
        }
        let mut batch = Registry::new();
        batch.remember(key.into(), source.score(), base.clone(), 0)?;
        let mut rows = vec![];
        for item in list {
            let rank = |t: usize| {
                book.times
                    .binary_search(&(2 * t))
                    .map_err(|_| "missing arithmetic slot")
            };
            let (i, j) = (rank(item[0])?, rank(item[1])?);
            if i == 0 || j <= i || base[i - 1] / 17 == base[j - 1] / 17 {
                return Err("invalid crossing".into());
            }
            let mut other = base.clone();
            other.swap(i - 1, j - 1);
            let n = batch.entries.len();
            batch.remember(format!("{i} {j}"), usize::MAX, other, 2)?;
            if batch.entries.len() == n {
                return Err("duplicate order".into());
            }
            rows.push([i, j]);
        }
        let values = batch.price(&book, jobs)?;
        let lo = batch.base.iter().map(|&id| values[id]).sum::<i64>() - book.price.deduction;
        let unit = book.price.unit;
        let result=rows.into_iter().zip(&batch.entries[1..]).map(|(ranks,entry)|{
            let price=lo+entry.changes.iter().map(|&(r,j)|values[j]-values[batch.base[r]]).sum::<i64>();
            json!({"ranks":ranks,"ticks":price,"minimum":-(-price).div_euclid(unit),"bound":price as f64/unit as f64})
        }).collect::<Vec<_>>();
        println!(
            "{}",
            json!({"prices":sha256(&doc),"sha":key,"unit":unit,"base":lo,"parent_bound":lo as f64/unit as f64,
            "results":result,"seconds":clock.elapsed().as_secs_f64()})
        );
        return Ok(());
    }
    if let Some(scan) = args[1].strip_prefix("extend:") {
        let input = std::fs::read_to_string(scan).map_err(|e| e.to_string())?;
        let rows: Value = serde_json::from_str(&input).map_err(|e| e.to_string())?;
        if rows["prices"] != sha256(&doc) {
            return Err("wrong price table".into());
        }
        let mut result = align::extend(&book, key, &base, &rows, jobs, source.score(), limit)?;
        result["prices"] = rows["prices"].clone();
        println!("{result}");
        return Ok(());
    }
    if let Some(scan) = args[1].strip_prefix("align:") {
        let input = std::fs::read_to_string(scan).map_err(|e| e.to_string())?;
        let rows: Value = serde_json::from_str(&input).map_err(|e| e.to_string())?;
        let mut result = align::scan(&book, key, &base, &rows, jobs, source.score())?;
        result["prices"] = json!(sha256(&doc));
        println!("{result}");
        return Ok(());
    }
    if args[1] == "rotate" {
        println!("{}", rotations::scan(&book, key, base, limit, jobs)?);
        return Ok(());
    }
    if args[1] == "scan" || args[1] == "within" {
        println!(
            "{}",
            scan::screen(&book, key, base, limit, jobs, args[1] == "within")?
        );
        return Ok(());
    }
    if let Some(target) = args[1].strip_prefix("study:") {
        let doc = scan::study(&book, &source, &mut db, key, target, jobs, &sha256(&doc))?;
        println!(
            "{}",
            serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let mut batch = Registry::new();
    batch.remember(key.into(), source.score(), base.clone(), 0)?;
    let keys = if let Some(file) = args[1].strip_prefix('@') {
        std::fs::read_to_string(file)
            .map_err(|e| e.to_string())?
            .split_whitespace()
            .map(|k| db.identify(k))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        let n = args[1].parse::<usize>().map_err(|_| "count")?;
        db.leaders(n)?.into_iter().map(|t| t.0).collect()
    };
    let mut seen = BTreeSet::from([key.to_string()]);
    let mut skipped = 0;
    for k in keys {
        if !seen.insert(k.clone()) {
            continue;
        }
        let p = Program::parse(&db.fetch(&k)?)?;
        let v = order(&p)?;
        let d = base.iter().zip(&v).filter(|(a, b)| a != b).count();
        if d > limit {
            skipped += 1;
            continue;
        }
        batch.remember(k, p.score(), v, d)?;
    }
    let inputs = batch.ids.keys().filter(|v| v.len() == 16).count();
    let outputs = batch.ids.len() - inputs;
    let prep = clock.elapsed().as_secs_f64();
    eprintln!("{} programs, {} different orders. Price {inputs} inputs and {outputs} reductions in {jobs} threads",seen.len()-skipped,batch.entries.len());
    let fees = batch.price(&book, jobs)?;
    let unit = book.price.unit;
    let lo = batch.base.iter().map(|&j| fees[j]).sum::<i64>() - book.price.deduction;
    let mut results = vec![];
    for e in &batch.entries {
        let bound = lo
            + e.changes
                .iter()
                .map(|&(i, j)| fees[j] - fees[batch.base[i]])
                .sum::<i64>();
        let ceiling = -(-bound).div_euclid(unit);
        if ceiling > e.score as i64 {
            return Err(format!(
                "invalid bound {} > {} for {}",
                ceiling, e.score, e.sha
            ));
        }
        results.push(
            json!({"sha":e.sha,"score":e.score,"count":e.count,"positions":e.distance,
              "inputs":e.changes.iter().filter(|(i,_)|*i<512).count(),
              "outputs":e.changes.iter().filter(|(i,_)|*i>=512).count(),
              "bound":bound,"ceiling":ceiling}),
        );
    }
    println!(
        "{}",
        json!({"origin":key,"prices":sha256(&doc),"unit":unit,"base":lo,"lookups":seen.len(),"skipped":skipped,
        "distinct":batch.entries.len(),"raw":inputs,"dots":outputs,"orders":results,"load_seconds":prep,"seconds":clock.elapsed().as_secs_f64()})
    );
    Ok(())
}
