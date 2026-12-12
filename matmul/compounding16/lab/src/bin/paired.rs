//! Two fixed comparisons on an archive snapshot. An input cohort is
//! frozen before any proposal; replay depends only on the parent programs,
//! not the database order or the number of workers.
use serde_json::{json, Value};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sutro16::{sha256, work, Archive, Program};
use sutro_copy_search::Mt;
use sutro_lab::arm;

const WIDTHS: [(usize, usize, usize); 2] = [(17, 8, 8000), (25, 10, 18000)];
#[derive(Clone, Copy)]
struct Protocol {
    lane: &'static str,
    size: usize,
    starts: usize,
    last: &'static str,
    parents: usize,
    repeat: usize,
    seed: u64,
    source: &'static str,
    rotation: &'static str,
    policies: &'static [&'static str],
}
const ORIGINAL: Protocol = Protocol {
    lane: "rust_controls",
    size: 290,
    starts: 116,
    last: "d677d67e5f52f765",
    parents: 25,
    repeat: 4,
    seed: 19_200_954,
    source: "lab/cohort.json",
    rotation: "rotate",
    policies: &["uniform", "cost"],
};
const MAP: Protocol = Protocol {
    lane: "rust_map_controls",
    size: 520,
    starts: 129,
    last: "31cbaf4526b97ca5",
    parents: 40,
    repeat: 5,
    seed: 981_320_011,
    source: "lab/map-cohort.json",
    rotation: "hot",
    policies: &["uniform", "cost", "shared", "capture"],
};
fn cohort(plan: Protocol) -> Result<(), String> {
    let db = rusqlite::Connection::open_with_flags(
        work().join("archive.sqlite3"),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .map_err(|e| e.to_string())?;
    let mut q=db.prepare("SELECT p.sha,p.score FROM attempts a JOIN programs p ON p.sha=a.child
            WHERE (a.status='record' OR p.kind='seed') AND a.seq <= (SELECT min(seq) FROM attempts WHERE child GLOB ?)
            GROUP BY p.sha ORDER BY min(a.seq)").map_err(|e|e.to_string())?;
    let rows = q
        .query_map([format!("{}*", plan.last)], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, usize>(1)?))
        })
        .map_err(|e| e.to_string())?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    if rows.len() < plan.parents
        || !rows.last().unwrap().0.starts_with(plan.last)
        || rows[0].1 != 62036
    {
        return Err("original ledger needed to choose the cohort".into());
    }
    let cases = (0..plan.parents)
        .map(|i| {
            let idx = i * (rows.len() - 1) / (plan.parents - 1);
            json!({"rank":idx,"parent":rows[idx].0,"cost":rows[idx].1})
        })
        .collect::<Vec<_>>();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"through":plan.last,"available":rows.len(),"cases":cases,
       "repeat":plan.repeat,"seed":plan.seed,"step":9517,"moves":plan.size,"starts":plan.starts,"widths":WIDTHS}))
        .unwrap()
    );
    Ok(())
}
#[derive(Clone)]
struct Node {
    p: Program,
    key: String,
}
struct Study<'a> {
    plan: Protocol,
    db: &'a mut Archive,
    submit: bool,
    id: usize,
    out: Vec<Value>,
}
impl Study<'_> {
    fn record(
        &mut self,
        old: &Node,
        trial: arm::Trial,
        method: &str,
        draw: u64,
        clock: Instant,
    ) -> Result<Node, String> {
        let score = trial.child.verify()?;
        let ir = trial.child.emit()?;
        let key = sha256(&ir);
        let mut row = json!({"name":method,"parent":old.key,"sha":key,"score":score,"seed":draw});
        let cost = clock.elapsed().as_secs_f64();
        if self.submit {
            let note = format!(
                "Group {} • {method}. {}. Seed {draw}.",
                self.id + 1,
                trial.note
            );
            let r = self.db.submit(&ir, &old.key, self.plan.lane, &note, cost)?;
            if r.sha != key || r.score != score {
                return Err("inconsistent receipt".into());
            }
        } else if self.db.official(&ir)?["score"] != score {
            return Err("unmatched external check".into());
        }
        if let Some(count) = trial.stats.get("starts") {
            row["starts"] = count.clone()
        }
        if self.plan.lane == MAP.lane && trial.stats.get("tested").is_some() {
            if trial.stats["tested"] != self.plan.starts {
                return Err("insufficient sites".into());
            }
            row["search"] = trial.stats;
        }
        self.out.push(row);
        Ok(Node {
            p: trial.child,
            key,
        })
    }
    fn run(&mut self, source: &Value) -> Result<Value, String> {
        let key = self
            .db
            .identify(source["parent"].as_str().ok_or("missing cohort parent")?)?;
        let old = Node {
            p: Program::parse(&self.db.fetch(&key)?)?,
            key,
        };
        let plan = self.plan;
        let score = old.p.verify()?;
        if score != source["cost"] {
            return Err("cohort cost mismatch".into());
        }
        let seed = plan.seed + self.id as u64 * 9517;
        let mut rng = Mt::python(seed);
        let draw = rng.seed32() as u64;
        let repairs = WIDTHS
            .map(|(base, span, budget)| (base + rng.below(span), budget, rng.seed32() as u64));
        let clock = Instant::now();
        let rotated = self.record(
            &old,
            arm::propose(plan.rotation, &old.p, seed, 0, plan.size)?,
            plan.rotation,
            seed,
            clock,
        )?;
        let mut results = json!({});
        let mut initial = vec![];
        if plan.lane == ORIGINAL.lane {
            initial.push(("plain", &old))
        }
        initial.push(("rotated", &rotated));
        for (arm, node) in initial {
            let clock = Instant::now();
            let changed = self.record(
                node,
                arm::propose("joint", &node.p, draw, 0, plan.size)?,
                &format!("{arm} joint"),
                draw,
                clock,
            )?;
            for &focus in plan.policies {
                let mut leaf = changed.clone();
                let label = format!("{arm}_{focus}");
                for (i, &(w, limit, s)) in repairs.iter().enumerate() {
                    let clock = Instant::now();
                    let proposal = arm::repair(&old.p, &leaf.p, focus, s, w, plan.starts, limit)?;
                    leaf = self.record(
                        &leaf,
                        proposal,
                        &format!("{label} pass {}", i + 1),
                        s,
                        clock,
                    )?;
                }
                results[&label] =
                    json!({"cost":leaf.p.score(),"sha":leaf.key,"pre":changed.p.score()});
            }
        }
        Ok(
            json!({"case":self.id,"parent":old.key,"seed":seed,"score":score,"passes":repairs,"result":results,"steps":self.out}),
        )
    }
}

fn main() -> Result<(), String> {
    let plan = if std::env::args().any(|a| a == "--map") {
        MAP
    } else {
        ORIGINAL
    };
    let mut args = std::env::args().skip(1);
    let mut jobs = 1;
    let (mut begin, mut end) = (0, plan.parents * plan.repeat);
    let mut submit = false;
    let mut file = None;
    while let Some(k) = args.next() {
        match k.as_str() {
            "--map" => {}
            "--cohort" => return cohort(plan),
            "--jobs" => {
                jobs = args
                    .next()
                    .ok_or("missing jobs")?
                    .parse()
                    .map_err(|_| "invalid jobs")?
            }
            "--start" => {
                begin = args
                    .next()
                    .ok_or("missing start")?
                    .parse()
                    .map_err(|_| "invalid start")?
            }
            "--end" => {
                end = args
                    .next()
                    .ok_or("missing end")?
                    .parse()
                    .map_err(|_| "invalid end")?
            }
            "--submit" => submit = true,
            "--check" => file = Some(args.next().ok_or("missing file")?),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if jobs < 1
        || jobs > 16
        || begin >= end
        || end > plan.parents * plan.repeat
        || submit && file.is_some()
    {
        return Err("invalid control bounds".into());
    }
    let data: Value = serde_json::from_slice(
        &std::fs::read(sutro16::home().join(plan.source)).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if data["seed"] != plan.seed
        || data["repeat"] != plan.repeat
        || data["widths"] != json!(WIDTHS)
        || data["step"] != 9517
        || data["moves"] != plan.size
        || data["starts"] != plan.starts
    {
        return Err("cohort parameters changed".into());
    }
    let mut expected = vec![Value::Null; plan.parents * plan.repeat];
    let check = file.is_some();
    if let Some(file) = file {
        for line in std::fs::read_to_string(file)
            .map_err(|e| e.to_string())?
            .lines()
        {
            let row: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let i = row["case"].as_u64().ok_or("missing case")? as usize;
            if i >= plan.parents * plan.repeat || !expected[i].is_null() {
                return Err("invalid replay index".into());
            }
            expected[i] = row;
        }
    }
    let next = AtomicUsize::new(begin);
    let done = AtomicUsize::new(0);
    if submit {
        Archive::open()?.brief(
            plan.lane,
            "active",
            &format!(
                "Compare four repair policies across {} archived parents with {} seeds each.",
                plan.parents, plan.repeat
            ),
            None,
        )?;
    }
    std::thread::scope(|scope| {
        let mut handles = vec![];
        for _ in 0..jobs {
            handles.push(scope.spawn(||->Result<(),String>{
                let mut db=Archive::open()?;
                loop{
                    let i=next.fetch_add(1,Ordering::Relaxed);
                    if i>=end {break}
                    let row=Study{db:&mut db,plan,submit,id:i,out:vec![]}.run(&data["cases"][i/plan.repeat])?;
                    if check && row!=expected[i]{return Err(format!("replay mismatch in case {i}"))}
                    let count=done.fetch_add(1,Ordering::Relaxed)+1;
                    if submit && count%10==0{
                        db.brief(plan.lane,"active",&format!("Verified {count} of {} groups with identical starting programs, window widths and search limits.",end-begin),None)?;
                    }
                    writeln!(std::io::stdout().lock(),"{row}").map_err(|e|e.to_string())?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| "worker panic")??;
        }
        Ok::<(), String>(())
    })?;
    if submit {
        Archive::open()?.brief(
            plan.lane,
            "complete",
            &format!(
                "Completed {} matched groups, each with four search policies.",
                end - begin
            ),
            None,
        )?;
    }
    Ok(())
}
