//! Offline test of search restrictions on previously successful windows.
//! This compares interval searches only and never assembles a candidate.
mod support;
use serde_json::{Value, json};
use std::time::Instant;
use sutro_windows::native::{self, Counts, Settings};
use sutro16::Program;

struct Case {
    p: Program,
    start: usize,
    width: usize,
    limit: usize,
    seed: usize,
}
fn load() -> Vec<Case> {
    let rows: Vec<Value> = serde_json::from_str(include_str!("../../probes.json")).unwrap();
    let keys = rows
        .iter()
        .map(|x| x["parent"].as_str().unwrap())
        .collect::<Vec<_>>();
    let texts = support::load(&keys, std::env::args().any(|arg| arg == "--live"));
    rows.iter()
        .zip(texts)
        .map(|(row, text)| {
            let number = |key: &str| row[key].as_u64().unwrap() as usize;
            let p = Program::parse(&text).unwrap();
            assert_eq!(p.verify().unwrap(), number("before"));
            Case {
                p,
                start: number("start"),
                width: number("width"),
                limit: number("budget"),
                seed: number("seed"),
            }
        })
        .collect()
}
fn run(cases: &[Case], policy: &str, percentage: usize) -> Value {
    let start = Instant::now();
    let mut total = Counts::default();
    let mut known = 0;
    let mut regions = 0;
    let mut hits = Vec::new();
    for case in cases {
        let intervals = [-29, -14, -8, -4, -2, -1, 0, 1, 2, 4, 8, 14, 29].map(|d| {
            let lo = case.start.wrapping_add_signed(d);
            (lo, lo + case.width)
        });
        let cfg = Settings {
            budget: case.limit * percentage / 100,
            extra: -1,
            jitter: 0,
            seed: case.seed,
            policy: policy.to_owned(),
        };
        let (offers, counts) = native::search(&case.p, &intervals, &cfg, 1).unwrap();
        known += usize::from(offers.iter().any(|q| q.lo == case.start));
        regions += usize::from(!offers.is_empty());
        hits.push(offers.len());
        total.add(counts);
    }
    let elapsed = start.elapsed().as_secs_f64();
    json!({"policy":policy,"percentage":percentage,"known":known,"regions":regions,"hits":hits,
           "stats":total.json(),"seconds":elapsed})
}
fn main() {
    let cases = load();
    let mut settings = Vec::new();
    for (eager, stage, span, weight, beam, speed, percent) in [
        (1, 1, 20, 55, 0, 6, 100),
        (1, 1, 20, 55, 0, 6, 50),
        (1, 1, 20, 55, 0, 6, 25),
        (1, 1, 20, 55, 0, 14, 100),
        (2, 1, 20, 55, 0, 6, 100),
        (4, 1, 20, 55, 0, 6, 100),
        (5, 1, 20, 55, 0, 6, 100),
        (1, 2, 20, 55, 0, 6, 100),
        (1, 3, 20, 55, 0, 6, 100),
        (1, 4, 20, 55, 0, 6, 100),
        (1, 1, 8, 55, 0, 6, 100),
        (1, 1, 12, 55, 0, 6, 100),
        (1, 1, 16, 55, 0, 6, 100),
        (1, 1, 20, 25, 0, 6, 100),
        (1, 1, 20, 85, 0, 6, 100),
        (1, 1, 20, 135, 0, 6, 100),
        (1, 1, 20, 55, 16, 6, 100),
        (1, 1, 20, 55, 32, 6, 100),
        (1, 1, 20, 55, 64, 6, 100),
        (1, 1, 20, 55, 128, 6, 100),
        (4, 1, 14, 55, 0, 6, 50),
        (4, 1, 14, 55, 0, 14, 50),
        (4, 3, 14, 55, 0, 6, 50),
        (4, 3, 14, 55, 0, 14, 50),
        (2, 1, 12, 55, 64, 6, 60),
        (2, 3, 12, 55, 64, 6, 60),
        (4, 3, 12, 55, 64, 6, 60),
        (4, 3, 12, 90, 64, 6, 60),
        (4, 3, 18, 55, 128, 6, 75),
        (4, 3, 18, 55, 128, 14, 75),
        (1, 1, 20, 55, 0, 7, 100),
        (1, 1, 20, 55, 0, 5, 100),
    ] {
        settings.push((
            format!("0,{eager},{weight},{stage},{span},{beam},0,0,0,0,0,0,0,7,{speed},6,1,2,2"),
            percent,
        ));
    }
    if std::env::args().any(|arg| arg == "--guides") {
        settings.truncate(1);
        for (stage, span, guide, pressure, block) in [
            (1, 20, 0, 1, 0),
            (2, 20, 0, 1, 0),
            (3, 20, 0, 1, 0),
            (1, 20, 10, 0, 0),
            (1, 20, 25, 0, 0),
            (1, 20, 50, 0, 0),
            (1, 20, 100, 0, 0),
            (1, 20, 250, 0, 0),
            (1, 20, 500, 0, 0),
            (1, 20, 1000, 0, 0),
            (2, 20, 50, 0, 0),
            (3, 20, 50, 0, 0),
            (2, 20, 100, 1, 0),
            (3, 20, 100, 1, 0),
            (2, 16, 200, 1, 0),
            (1, 20, 0, 0, 1),
            (1, 20, 0, 0, 2),
            (1, 20, 0, 0, 4),
            (1, 20, 0, 0, 8),
            (1, 20, 0, 0, 9),
            (2, 16, 0, 0, 8),
            (3, 16, 0, 0, 8),
            (2, 16, 50, 0, 8),
        ] {
            settings.push((
                format!("0,1,55,{stage},{span},0,{guide},{pressure},{block},0,0,0,0,7,6,6,1,2,2"),
                100,
            ));
        }
    }
    let mut results = std::thread::scope(|scope| {
        let handles = (0..4)
            .map(|worker| {
                let settings = &settings;
                let cases = &cases;
                scope.spawn(move || {
                    settings
                        .iter()
                        .enumerate()
                        .skip(worker)
                        .step_by(4)
                        .map(|(id, (policy, percent))| (id, run(cases, policy, *percent)))
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    results.sort_by_key(|r| r.0);
    assert_eq!(results[0].1["known"], cases.len());
    for (id, mut row) in results {
        row["id"] = json!(id);
        println!("{row}");
    }
}
