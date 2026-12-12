//! Compare windows across a frozen set of archived programs. A structural
//! fingerprint chooses which positions to search. Every proposed patch
//! comes from a new beam search using the actual local data, and passes
//! full symbolic, address and independent score checks before publication.
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sutro16::{flow, sha256, Archive, Program};
use sutro_fragment::{
    apply,
    cache::{motif, signature},
    reserve, solve, timing, Config, Trace, VARIED,
};
struct Options {
    seed: u64,
    jobs: usize,
    beam: usize,
    width: usize,
    span: usize,
    parents: String,
    amount: usize,
    skip: usize,
    score: usize,
    save: String,
    first: usize,
    last: usize,
    stride: usize,
    limit: usize,
    offset: usize,
    alias: usize,
    delay: u8,
    sums: usize,
    raw: usize,
    tie: bool,
    submit: bool,
    rank: String,
    lane: String,
    independent: bool,
    phase: usize,
    outputs: usize,
    stats: usize,
}

fn read() -> Result<Options, String> {
    let mut c = Options {
        seed: 19283,
        jobs: 1,
        beam: 192,
        width: 10,
        span: 0,
        parents: String::new(),
        amount: 100,
        skip: 0,
        score: 0,
        save: String::new(),
        first: 0,
        last: 4096,
        stride: 1,
        limit: 4000,
        offset: 0,
        alias: 3,
        delay: 1,
        sums: 1,
        raw: 0,
        tie: false,
        submit: false,
        rank: "shape".to_string(),
        lane: "rust_corpus".into(),
        independent: false,
        phase: 0,
        outputs: 2,
        stats: 100,
    };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        macro_rules! opt {
            () => {
                args.next()
                    .ok_or_else(|| format!("missing value for {flag}"))?
                    .parse()
                    .map_err(|_| format!("bad {flag}"))?
            };
        }
        match flag.as_str() {
            "--seed" => c.seed = opt!(),
            "--jobs" => c.jobs = opt!(),
            "--beam" => c.beam = opt!(),
            "--width" => c.width = opt!(),
            "--span" => c.span = opt!(),
            "--score" => c.score = opt!(),
            "--parents" => c.parents = opt!(),
            "--amount" => c.amount = opt!(),
            "--skip" => c.skip = opt!(),
            "--save" => c.save = opt!(),
            "--first" => c.first = opt!(),
            "--last" => c.last = opt!(),
            "--stride" => c.stride = opt!(),
            "--limit" => c.limit = opt!(),
            "--offset" => c.offset = opt!(),
            "--alias" => c.alias = opt!(),
            "--delay" => c.delay = opt!(),
            "--sums" => c.sums = opt!(),
            "--raw" => c.raw = opt!(),
            "--tie" => c.tie = true,
            "--submit" => c.submit = true,
            "--rank" => c.rank = opt!(),
            "--lane" => c.lane = opt!(),
            "--independent" => c.independent = true,
            "--phase" => c.phase = opt!(),
            "--outputs" => c.outputs = opt!(),
            "--stats" => c.stats = opt!(),
            _ => return Err(format!("invalid option {flag}")),
        }
    }
    if c.first + c.width > c.last
        || c.last > 4096
        || c.stride == 0
        || c.phase >= c.stride
        || !(1..=16).contains(&c.jobs)
        || !(1..=32).contains(&c.width)
        || c.alias > 15
        || c.delay > 3
        || c.sums > 7
        || c.raw > 15
        || c.stats == 0
        || c.beam == 0
        || c.outputs == 0
        || !matches!(
            c.rank.as_str(),
            "shape" | "random" | "exact" | "slack" | "reuse" | "spread"
        )
    {
        return Err("invalid size or ranking".into());
    }
    Ok(c)
}
fn heads(c: &Options) -> Result<Vec<String>, String> {
    let db = Archive::read_only()?;
    let list = if c.parents.is_empty() {
        let score = if c.score > 0 {
            c.score
        } else {
            db.leaders(1)?[0].1
        };
        db.leaders(100_000)?
            .into_iter()
            .filter(|z| z.1 == score)
            .map(|p| p.0)
            .skip(c.skip)
            .take(c.amount)
            .collect::<Vec<_>>()
    } else if c.parents.starts_with('@') {
        std::fs::read_to_string(&c.parents[1..])
            .map_err(|e| e.to_string())?
            .split_whitespace()
            .map(|x| db.identify(x))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        c.parents
            .split(',')
            .map(|x| db.identify(x))
            .collect::<Result<Vec<_>, _>>()?
    };
    if list.is_empty() || list.iter().collect::<HashSet<_>>().len() != list.len() {
        return Err("empty or duplicated cohort".into());
    }
    if !c.save.is_empty() {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&c.save)
            .map_err(|e| e.to_string())?;
        writeln!(f, "{}", list.join("\n")).map_err(|e| e.to_string())?;
    }
    Ok(list)
}
fn load(db: &mut Archive, key: &str) -> Result<Program, String> {
    let body = db.fetch(key)?;
    if sha256(&body) != key {
        return Err("archive key mismatch".into());
    }
    Program::parse(&body)
}
fn trace<'a>(c: &Options, p: &'a Program) -> Result<Trace<'a>, String> {
    Ok(Trace::new(p)?
        .with_delay(c.delay)
        .with_forks(true)
        .with_late_exports(true)
        .with_alias_slots(c.alias))
}
fn cfg(c: &Options, seed: u64) -> Config {
    Config {
        seed,
        width: c.beam,
        span: c.span,
        extra: if c.tie { 0 } else { -1 },
        jitter: 19,
        pressure: 90,
        mode: VARIED
            | reserve::JOINT_BOUND
            | timing::BOUNDARY_COPIES
            | timing::POOL_OUTPUTS
            | timing::sum_relays(c.sums)
            | timing::relays(c.raw),
        ..Config::default()
    }
}
#[derive(Clone, Copy, Debug)]
struct Exposure {
    key: u64,
    full: u64,
    coarse: u64,
    id: u32,
    start: u16,
    bill: i16,
    excess: i16,
    reuse: i16,
    slack: i16,
}
/// The exact order-independent signature clips no tier. A second one
/// regards tiers above four alike. Neither is used as a proof of equality.
fn sample(c: &Options, db: &mut Archive, key: &str, id: usize) -> Result<Vec<Exposure>, String> {
    let p = load(db, key)?;
    let t = trace(c, &p)?;
    let conf = cfg(c, 0);
    let mut entries = vec![];
    for start in (c.first + c.phase..=c.last - c.width).step_by(c.stride) {
        let Some(f) = t.extract_with(start, start + c.width, conf.mode) else {
            continue;
        };
        let m = motif(&f);
        let slack = m.excess - reserve::joint(&f);
        let [a, b] = m.reuse;
        entries.push(Exposure {
            key: m.key,
            full: signature(&f, 31),
            coarse: signature(&f, 4),
            id: id as u32,
            start: start as u16,
            bill: f.bill as i16,
            excess: m.excess as i16,
            reuse: (a + b + a.min(4) * b.min(4)) as i16,
            slack: slack as i16,
        });
    }
    Ok(entries)
}
fn scramble(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
type Bucket = HashMap<u64, i16>;
fn rank(c: &Options, e: &Exposure, all: &Bucket, loose: &Bucket) -> (i32, u64) {
    let delta = (e.bill - all[&e.full]) as i32;
    let similar = (e.excess - loose[&e.coarse]) as i32;
    let hash = scramble(e.key ^ c.seed);
    let value = match c.rank.as_str() {
        "random" => 0,
        "reuse" => e.reuse as i32,
        "slack" => e.slack as i32,
        "exact" => delta,
        "spread" => 8 * similar + e.reuse.min(15) as i32,
        _ => {
            100 * delta
                + 4 * similar
                + e.slack.min(15) as i32
                + e.reuse.min(10) as i32
                + (hash % 13) as i32
        }
    };
    (value, hash)
}
fn collect(c: &Options, keys: &[String]) -> Result<Vec<Exposure>, String> {
    let now = Instant::now();
    let next = AtomicUsize::new(0);
    let mut all = Bucket::new();
    let mut loose = Bucket::new();
    let mut seen = HashSet::new();
    let mut pool = vec![];
    let mut total = 0;
    for batch in keys.chunks(128) {
        let first = next.load(Ordering::Relaxed);
        let end = first + batch.len();
        let draw = || -> Result<Vec<Exposure>, String> {
            let mut db = Archive::read_only()?;
            let mut result = vec![];
            loop {
                let Ok(id) = next.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |k| {
                    (k < end).then_some(k + 1)
                }) else {
                    break;
                };
                result.extend(sample(c, &mut db, &keys[id], id)?);
            }
            Ok(result)
        };
        let mut rows = std::thread::scope(|s| -> Result<Vec<Exposure>, String> {
            let jobs = (0..c.jobs).map(|_| s.spawn(draw)).collect::<Vec<_>>();
            let mut rows = vec![];
            for h in jobs {
                rows.append(&mut h.join().map_err(|_| "sampling panic")??);
            }
            Ok(rows)
        })?;
        rows.sort_unstable_by_key(|r| (r.id, r.start));
        total += rows.len();
        for r in rows {
            if !seen.insert(r.key) {
                continue;
            }
            let x = all.entry(r.full).or_insert(r.bill);
            *x = (*x).min(r.bill);
            let y = loose.entry(r.coarse).or_insert(r.excess);
            *y = (*y).min(r.excess);
            pool.push(r);
        }
        eprintln!(
            "{} parents, {} extracted, {} distinct sampling keys",
            end,
            total,
            pool.len()
        );
    }
    drop(seen);
    let different = pool.iter().filter(|e| e.bill > all[&e.full]).count();
    let weaker = pool.iter().filter(|e| e.excess > loose[&e.coarse]).count();
    let stats = json!({"phase":"sample","parents":keys.len(),"extracted":total,"unique":pool.len(),"shapes":all.len(),"neighborhoods":loose.len(),"dearer":different,"weaker":weaker,"seconds":now.elapsed().as_secs_f64()});
    println!("{stats}");
    if c.limit == 0 {
        return Ok(vec![]);
    }
    let mut order = pool
        .into_iter()
        .map(|e| (rank(c, &e, &all, &loose), e))
        .collect::<Vec<_>>();
    drop(all);
    drop(loose);
    let last = (c.limit.saturating_add(c.offset)).min(order.len());
    if last < order.len() {
        order.select_nth_unstable_by_key(last, |x| std::cmp::Reverse(x.0));
        order.truncate(last);
    }
    order.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
    Ok(order.into_iter().skip(c.offset).map(|x| x.1).collect())
}
fn search(
    c: &Options,
    db: &mut Archive,
    key: &str,
    set: &[(usize, Exposure)],
) -> Result<Value, String> {
    let p = load(db, key)?;
    let before = p.verify()?;
    let t = trace(c, &p)?;
    let mut total = sutro_fragment::Stats::default();
    let mut clips = 0;
    let mut wins = vec![];
    let mut equal = 0;
    let mut start_time = Instant::now();
    for &(number, e) in set {
        let at = e.start as usize;
        let seed = scramble(e.key ^ c.seed);
        let conf = cfg(c, seed);
        let f = t
            .extract_with(at, at + c.width, conf.mode)
            .ok_or("lost a window")?;
        if motif(&f).key != e.key {
            return Err("changing exposure".into());
        }
        let (patch, st) = solve(&f, conf)?;
        clips += usize::from(st.limited > 0);
        total.add(st);
        if let Some(patch) = patch {
            if patch.gain == 0 {
                equal += 1;
            }
            if patch.gain < 0 {
                return Err("unexpected loss".into());
            }
            if patch.gain == 0 && equal > c.outputs {
                continue;
            }
            let mut child = apply(&p, vec![&patch])?;
            let direct = child.verify()?;
            if direct + patch.gain as usize != before {
                return Err("repair accounting".into());
            }
            let changed = flow::improve(&mut child, 1, 31, 2)?;
            let score = child.verify()?;
            if score + changed.savings != direct {
                return Err("exchange accounting".into());
            }
            let ir = child.emit()?;
            let sha = sha256(&ir);
            let mut hit = json!({"number":number,"parent":key,"cost":before,"sha":sha,"score":score,"direct":direct,"ops":[patch.lo,patch.hi],"start":at,"width":c.width,"seed":c.seed,"probe":seed,"fingerprint":e.key,"slack":e.slack,"reuse":e.reuse,"excess":e.excess,"limited":st.limited,"span":c.span,"beam":c.beam,"tie":c.tie,"alias":c.alias,"delay":c.delay,"sums":c.sums,"raw":c.raw});
            if c.submit {
                let note=format!("Revisit {} products at rank {} after comparing archived sections. Saved {} directly and {} from storage. Seed {}.",c.width,at+1,patch.gain,changed.savings,c.seed);
                let r = db.submit(&ir, key, &c.lane, &note, start_time.elapsed().as_secs_f64())?;
                if r.sha != sha || r.score != score {
                    return Err("archive mismatch".into());
                }
                hit["seq"] = json!(r.seq);
                start_time = Instant::now();
            } else if c.independent && db.official(&ir)?["score"] != score {
                return Err("scorer disagrees".into());
            }
            wins.push(hit);
        }
    }
    Ok(
        json!({"parent":key,"tests":set.len(),"clipped":clips,"expanded":total.expanded,"equal":equal,"wins":wins}),
    )
}
fn main() -> Result<(), String> {
    let c = read()?;
    let keys = heads(&c)?;
    if c.submit {
        Archive::open()?.brief(
            &c.lane,
            "active",
            &format!(
                "Comparing {}-product sections across {} verified programs.",
                c.width,
                keys.len()
            ),
            None,
        )?;
    }
    let result = run(&c, &keys);
    if c.submit {
        let (status, note) = match &result {
            Ok((n, m)) => (
                "complete",
                format!(
                    "Checked {n} distinct {}-product windows. Found {m} strict improvements.",
                    c.width
                ),
            ),
            Err(_) => (
                "paused",
                "Search paused before all candidate windows were checked.".to_owned(),
            ),
        };
        Archive::open()?.brief(&c.lane, status, &note, None)?;
    }
    result.map(|_| ())
}
fn run(c: &Options, keys: &[String]) -> Result<(usize, usize), String> {
    let pool = collect(c, keys)?;
    let checked = AtomicUsize::new(0);
    let count = AtomicUsize::new(0);
    if c.submit {
        Archive::open()?.brief(
            &c.lane,
            "active",
            &format!(
                "Searching {} distinct {}-product windows from {} programs.",
                pool.len(),
                c.width,
                keys.len()
            ),
            None,
        )?;
    }
    let mut groups = BTreeMap::<u32, Vec<_>>::new();
    for (j, e) in pool.iter().enumerate() {
        groups.entry(e.id).or_default().push((j + c.offset, *e));
    }
    let mut items = groups.into_iter().collect::<Vec<_>>();
    items.sort_unstable_by_key(|(_, rows)| std::cmp::Reverse(rows.len()));
    let start = Instant::now();
    let next = AtomicUsize::new(0);
    let work = || -> Result<Vec<Value>, String> {
        let mut db = if c.submit || c.independent {
            Archive::open()?
        } else {
            Archive::read_only()?
        };
        let mut rows = vec![];
        loop {
            let j = next.fetch_add(1, Ordering::Relaxed);
            if j >= items.len() {
                break;
            }
            let (id, group) = &items[j];
            let row = search(c, &mut db, &keys[*id as usize], group)?;
            let n = checked.fetch_add(group.len(), Ordering::Relaxed) + group.len();
            let finished = count.fetch_add(1, Ordering::Relaxed) + 1;
            for win in row["wins"].as_array().unwrap() {
                println!("{}", json!({"phase":"hit","hit":win}));
            }
            rows.push(row);
            if finished % c.stats == 0 {
                if c.submit {
                    db.brief(
                        &c.lane,
                        "active",
                        &format!(
                            "Checked {n} of {} {}-product windows across {finished} programs.",
                            pool.len(),
                            c.width
                        ),
                        Some(&keys[*id as usize]),
                    )?;
                }
                eprintln!(
                    "Completed {}/{} parents, {n} windows, {:.2}s",
                    finished,
                    items.len(),
                    start.elapsed().as_secs_f64()
                );
            }
        }
        Ok(rows)
    };
    let mut rows = vec![];
    std::thread::scope(|s| -> Result<(), String> {
        let jobs = (0..c.jobs).map(|_| s.spawn(work)).collect::<Vec<_>>();
        for handle in jobs {
            rows.append(&mut handle.join().map_err(|_| "worker panic")??);
        }
        Ok(())
    })?;
    let sum = |k: &str| rows.iter().map(|r| r[k].as_u64().unwrap()).sum::<u64>();
    let ids = rows
        .iter()
        .flat_map(|r| r["wins"].as_array().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(sum("tests") as usize, pool.len());
    println!(
        "{}",
        json!({"phase":"results","solved":sum("tests"),"parents":rows.len(),"clipped":sum("clipped"),"equal":sum("equal"),"expanded":sum("expanded"),"improved":ids.iter().filter(|x|x["score"].as_u64()<x["cost"].as_u64()).count(),"best":ids.iter().filter_map(|x|x["score"].as_u64()).min(),"seconds":start.elapsed().as_secs_f64()})
    );
    Ok((
        pool.len(),
        ids.iter()
            .filter(|x| x["score"].as_u64() < x["cost"].as_u64())
            .count(),
    ))
}
