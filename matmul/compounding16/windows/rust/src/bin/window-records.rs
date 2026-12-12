//! Regenerate selected Rust window records from the frozen checkpoint.
//! Each recipe is a single round, starting at its actual archived parent.
mod support;
use serde_json::{Value, json};
use sutro_windows::{
    experiment::{self, Phase, Plan, ResultStep},
    native::{self, Settings},
    pack::Candidate,
};

fn compare(origin: &Candidate, results: &[ResultStep], branch: usize) -> Result<(), String> {
    let mut arms = vec![origin];
    for r in results.iter().filter(|r| r.row["branch"] == branch) {
        let Some(child) = r.candidate.as_ref() else {
            continue;
        };
        if r.row.get("step").is_some() && r.row["step"] != 0 {
            let cfg = &r.row["settings"];
            let settings = Settings {
                budget: cfg["budget"].as_u64().unwrap() as usize,
                extra: -1,
                jitter: 0,
                seed: cfg["seed"].as_u64().unwrap() as usize,
                policy: cfg["policy"].as_str().unwrap().to_owned(),
            };
            let (lo, hi, _) = phase(&r.row["pack"][0]);
            let n = arms.iter().map(|p| p.program.tiers.len()).min().unwrap();
            let ranges = (-24..=24)
                .map(|d| (lo.wrapping_add_signed(d), hi.wrapping_add_signed(d)))
                .filter(|&(l, r)| l >= 512 && r <= n)
                .collect::<Vec<_>>();
            for arm in &arms {
                let (offers, counts) = native::search(&arm.program, &ranges, &settings, 4)?;
                let hit = offers.iter().any(|q| q.lo == lo);
                println!(
                    "{}",
                    json!({"target":child.score,"source":arm.sha,"window":[lo,hi],
                    "recovered":hit,"tested":counts.tested,"hits":counts.winners,"capped":counts.truncated})
                );
            }
        }
        arms.push(child);
    }
    Ok(())
}

fn phase(x: &Value) -> Phase {
    let get = |i: usize| x[i].as_u64().unwrap() as usize;
    (get(0), get(1), get(2))
}

// Compare the winning start with all other starts at the same width on
// the same pre-repair program. This measures the ranking alone.
fn density(recipes: &[Value], live: bool) -> Result<(), String> {
    let mut seen = std::collections::BTreeSet::new();
    let rows = recipes
        .iter()
        .flat_map(|recipe| recipe["path"].as_array().unwrap())
        .filter(|row| row["step"].as_u64().unwrap_or(0) > 0)
        .filter(|row| !row["strict"].as_array().unwrap().is_empty())
        .filter(|row| seen.insert(row["sha"].as_str().unwrap()))
        .collect::<Vec<_>>();
    let keys = rows
        .iter()
        .map(|r| r["parent"].as_str().unwrap())
        .collect::<Vec<_>>();
    for (row, body) in rows.iter().zip(support::load(&keys, live)) {
        let parent = Candidate::parse(body)?;
        let p = &parent.program;
        for edit in row["strict"].as_array().unwrap() {
            let (lo, hi, _) = phase(edit);
            let width = hi - lo;
            let actual = experiment::density::priority(p, (lo, hi));
            let (mut lower, mut equal, mut higher) = (0, 0, 0);
            for l in 512..=p.tiers.len() - width {
                match experiment::density::priority(p, (l, l + width)).cmp(&actual) {
                    std::cmp::Ordering::Less => lower += 1,
                    std::cmp::Ordering::Equal => equal += 1,
                    std::cmp::Ordering::Greater => higher += 1,
                }
            }
            let percentile =
                50.0 * f64::from(2 * lower + equal) / f64::from(lower + equal + higher);
            println!(
                "{}",
                json!({"score":row["score"],"parent":parent.sha,"lo":lo,"hi":hi,
                    "priority":actual,"lower":lower,"equal":equal,"higher":higher,"percentile":percentile})
            );
        }
    }
    Ok(())
}

fn plan(data: &Value) -> Plan {
    let count = |key: &str| data[key].as_u64().unwrap_or(0) as usize;
    let text = |key: &str| data[key].as_str().unwrap().to_owned();
    Plan {
        seed: count("seed"),
        width: count("width"),
        budget: count("budget"),
        jobs: count("jobs"),
        stride: count("stride"),
        offset: count("offset"),
        stop: count("stop"),
        limit: count("limit"),
        extra: data["extra"].as_i64().unwrap() as i32,
        jitter: count("jitter"),
        policy: text("policy"),
        chain: data["chain"] == true,
        spread: data["spread"] == true,
        uphill_only: data["uphill_only"] == true,
        kind: text("kind"),
        distance: count("distance"),
        remote_only: data["remote_only"] == true,
        repair: data["repair"]
            .as_array()
            .unwrap()
            .iter()
            .map(phase)
            .collect(),
        repair_policy: text("repair_policy"),
        count: count("count"),
        paired_radius: count("paired_radius"),
        flow: data["flow"].is_array().then(|| phase(&data["flow"])),
        rotate: count("rotate"),
        follow: data["follow"]
            .as_array()
            .into_iter()
            .flatten()
            .map(phase)
            .collect(),
        focus: data["focus"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|v| {
                (
                    v[0].as_u64().unwrap() as usize,
                    v[1].as_u64().unwrap() as usize,
                )
            })
            .collect(),
    }
}

fn main() -> Result<(), String> {
    if std::env::var_os("SUTRO_WINDOW_ORIGINAL_BOUND").is_some() {
        return Err("unset SUTRO_WINDOW_ORIGINAL_BOUND for the current search".into());
    }
    let live = std::env::args().any(|a| a == "--live");
    let neighbors = std::env::args().any(|a| a == "--neighbors");
    let scores = std::env::args()
        .skip(1)
        .filter(|a| a != "--live" && a != "--neighbors" && a != "--density")
        .map(|s| s.parse::<usize>().map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let data = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("records.json"),
    )
    .map_err(|e| e.to_string())?;
    let mut recipes: Vec<Value> = serde_json::from_str(&data).map_err(|e| e.to_string())?;
    for &score in &scores {
        if !recipes.iter().any(|x| x["score"] == score) {
            return Err(format!("unknown record {score}"));
        }
    }
    recipes.retain(|x| scores.is_empty() || scores.iter().any(|&v| x["score"] == v));
    if std::env::args().any(|a| a == "--density") {
        return density(&recipes, live);
    }
    let keys = recipes
        .iter()
        .map(|r| r["source"].as_str().unwrap())
        .collect::<Vec<_>>();
    let bodies = support::load(&keys, live);
    for (recipe, text) in recipes.iter().zip(bodies) {
        let p = plan(&recipe["plan"]);
        let origin = Candidate::parse(text)?;
        let branch = recipe["branch"].as_u64().unwrap() as usize;
        let results = if branch == 0 {
            experiment::expand(&origin, &p, None)?
        } else {
            experiment::siblings(&origin, &p, None, branch + 1, false)?
        };
        if neighbors {
            compare(&origin, &results, branch)?;
        }
        let expected = recipe["path"].as_array().unwrap();
        let mut matched = 0;
        for result in results {
            let row = &result.row;
            if row["branch"] != branch {
                continue;
            }
            let Some(child) = result.candidate else {
                continue;
            };
            let target = &expected[matched];
            assert_eq!(row["parent"], target["parent"]);
            assert_eq!(child.score, target["score"].as_u64().unwrap() as usize);
            assert_eq!(child.sha, target["sha"].as_str().unwrap());
            assert_eq!(child.program.verify()?, child.score);
            if let Some(selected) = row["pack"].as_array() {
                let strict = selected
                    .iter()
                    .filter(|v| v[2].as_i64().unwrap() > 0)
                    .collect::<Vec<_>>();
                assert_eq!(json!(strict), target["strict"]);
                assert_eq!(selected.len(), target["changes"].as_u64().unwrap() as usize);
                assert_eq!(row["settings"]["seed"], target["seed"]);
            } else {
                assert_eq!(row["mode"], target["mode"]);
                assert_eq!(row["seed"], target["seed"]);
            }
            matched += 1;
            if matched == expected.len() {
                break;
            }
        }
        assert_eq!(matched, expected.len());
        println!(
            "Regenerated {} from {} with seed {} and {} verified child programs",
            recipe["score"],
            &origin.sha[..16],
            p.seed,
            matched
        );
    }
    Ok(())
}
