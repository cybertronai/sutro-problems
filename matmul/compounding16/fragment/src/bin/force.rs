//! Search forced assignments, then repair direct users and their aliases.
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{flow, sha256, Archive, Program};
use sutro_fragment::parity::{charge::lift, marginal::frontier::forks::order};
use sutro_fragment::{
    apply,
    parity::charge::force::{self, Counts, Outcome, Settings},
    reserve, solve, timing, Config, Trace, VARIED,
};

fn mix(seed: u64) -> u64 {
    let y = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let z = (y ^ (y >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
fn trace(p: &Program) -> Result<Trace<'_>, String> {
    Ok(Trace::new(p)?
        .with_delay(1)
        .with_alias_slots(6)
        .with_late_exports(true)
        .with_forks(true))
}
fn check(db: &mut Archive, p: &Program) -> Result<String, String> {
    let ir = p.emit()?;
    let result = db.official(&ir)?;
    let digest = sha256(&ir);
    if result["score"] != p.score() || result["sha256"] != digest {
        return Err("independent force check failed".into());
    }
    Ok(digest)
}

fn audit(db: &mut Archive, p: &Program, hit: &Outcome, c: Settings) -> Result<Value, String> {
    let [a, b] = c.window.ok_or("audit needs a fixed window")?;
    let variables = &hit.cycle.changed;
    if variables.len() > 16 {
        return Err("exhaustive audit supports at most 16 changes".into());
    }
    let mut viable = vec![];
    let mut conflicts = vec![];
    for subset in 0..1usize << variables.len() {
        let mut q = p.clone();
        for (i, &id) in variables.iter().enumerate() {
            if subset & (1 << i) != 0 {
                q.tiers[id] = hit.precursor.tiers[id]
            }
        }
        if q.addresses().is_err() {
            conflicts.push(subset);
            continue;
        }
        let mut checked = json!({"assignment":subset,"before":q.verify()?,"parent":check(db,&q)?});
        let t = trace(&q)?;
        if let Some(f) = t.extract_with(a, b, c.cfg.mode) {
            let (edit, work) = solve(&f, c.cfg)?;
            checked["limited"] = json!(work.limited);
            if let Some(patch) = edit {
                let next = apply(&q, vec![&patch])?;
                checked["after"] = json!(next.score());
                checked["child"] = json!(check(db, &next)?);
            }
        }
        viable.push(checked);
    }
    Ok(json!({"feasible":viable,"infeasible":conflicts}))
}
fn draw(p: &mut Program, n: usize, mut seed: u64) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let mut pick = |m: usize| {
        seed = mix(seed.wrapping_add(0x9e3779b97f4a7c15));
        seed as usize % m
    };
    let mut pairs = vec![];
    for _ in 0..n {
        let a = 1 + pick(10);
        pairs.push((a, a + 1 + pick(3)));
    }
    flow::walk(p, &pairs, 10, &mut pick)?;
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let has = |k: &str| args.iter().any(|a| a == k);
    if has("--help") || has("-h") {
        println!(
            "force --parent HASH|best|seed [--file FILE] [--tiers 3,4 | --range 2,10 --delta 2]"
        );
        println!("      --mask 1 --sites 3 --debt 0 --probes 10 --limit 0 --min 7 --max 13");
        println!("      --beam 176 --seed 1 --repeat 1 --stride 7 --pre-flow 0 [--neutral]");
        println!("      --branch 0 --finish 0 --shift 5 --allowance 0 [--accept-tie]");
        println!(
            "      [--target SSA] [--window FIRST,LAST] [--window-seed N] [--witness] [--audit]"
        );
        println!("      [--lift PRODUCT_GAP] --lift-mask 59 --lift-price 2 --radius 10 --flex 3");
        println!("      [--origin RECEIVER,MOVED] --shift 5 --pool 1,2");
        println!("      [--out FILE] [--precursor FILE] [--submit] [--check]");
        println!("Mask 1 raises raw values, 2 discounts raw, 4 raises arithmetic, 8 discounts arithmetic.");
        println!("Sites 1 direct, 2 nearby cheaper alias, 4 lifetime boundaries, 8 include lowered, 16 any alias.");
        return Ok(());
    }
    let val = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
    };
    let uint = |k: &str, d: usize| -> Result<usize, String> {
        if !has(k) {
            return Ok(d);
        }
        val(k)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("invalid {k}"))
    };
    let pair = |k: &str| -> Result<[usize; 2], String> {
        let (a, b) = val(k)
            .and_then(|v| v.split_once(','))
            .ok_or_else(|| format!("expected two values for {k}"))?;
        Ok([
            a.parse().map_err(|_| format!("invalid {k}"))?,
            b.parse().map_err(|_| format!("invalid {k}"))?,
        ])
    };
    let tiers = if has("--range") {
        let [a, b] = pair("--range")?;
        if a == 0 || a >= b || b >= 32 || has("--tiers") {
            return Err("select one ordered range of tiers in 1..31".into());
        }
        let delta = uint("--delta", 2)?.min(31);
        (a..b)
            .flat_map(|x| (x + 1..=(x + delta).min(b)).map(move |y| [x, y]))
            .collect::<Vec<_>>()
    } else if has("--tiers") {
        vec![pair("--tiers")?]
    } else {
        vec![[3, 4]]
    };
    let seed = uint("--seed", 1)? as u64;
    let repeat = uint("--repeat", 1)?;
    let stride = uint("--stride", 7)? as u64;
    let pre = uint("--pre-flow", 0)?;
    let base = Settings {
        seed,
        target: has("--target").then(|| uint("--target", 0)).transpose()?,
        window: has("--window").then(|| pair("--window")).transpose()?,
        mask: uint("--mask", 1)?,
        sites: uint("--sites", 3)?,
        probes: uint("--probes", 10)?,
        limit: uint("--limit", 0)?,
        min: uint("--min", 7)?,
        max: uint("--max", 13)?,
        debt: uint("--debt", 0)?,
        branch: uint("--branch", 0)?,
        finish: uint("--finish", 0)?,
        shift: uint("--shift", 5)?,
        allowance: uint("--allowance", 0)?,
        accept_tie: has("--accept-tie"),
        witness: has("--witness") || has("--audit"),
        ..Default::default()
    };
    if tiers.is_empty() || repeat == 0 || has("--submit") && has("--file") {
        return Err("invalid force run".into());
    }
    if has("--audit") && base.window.is_none() {
        return Err("audit needs a fixed --window".into());
    }
    let window_seed = if has("--window-seed") {
        if base.window.is_none() {
            return Err("--window-seed requires --window".into());
        }
        Some(uint("--window-seed", 0)? as u64)
    } else {
        None
    };
    let ordered = if has("--lift") {
        let flex = uint("--flex", 3)?;
        let pool = if has("--pool") {
            pair("--pool")?
        } else {
            [1, 2]
        };
        if flex > 15 || pool[0] == 0 || pool[0] >= pool[1] || pool[1] > 5 || pool[0] + pool[1] > 6 {
            return Err("invalid lift mask or ordered pool".into());
        }
        Some(lift::Settings {
            gap: uint("--lift", 16)?,
            mask: uint("--lift-mask", 59)?,
            price: uint("--lift-price", 2)?,
            radius: uint("--radius", 10)?,
            target: has("--origin").then(|| pair("--origin")).transpose()?,
            tiers: pool,
            order: order::Options {
                lag: base.shift,
                lead: base.shift,
                ..Default::default()
            },
            flex: order::Flexibility {
                local_terms: flex & 1 != 0,
                alias_reads: flex & 2 != 0,
                bridges: flex & 4 != 0,
                tie_mask: if flex & 8 != 0 { 257 } else { 0 },
                ..Default::default()
            },
            debt: base.allowance.min(16),
            ..Default::default()
        })
    } else {
        if [
            "--origin",
            "--pool",
            "--lift-mask",
            "--lift-price",
            "--radius",
            "--flex",
        ]
        .iter()
        .any(|k| has(k))
        {
            return Err("product move options require --lift".into());
        }
        None
    };
    let beam = uint("--beam", 176)?;
    if beam == 0 {
        return Err("invalid beam".into());
    }
    let mut db = Archive::open()?;
    for j in 0..repeat {
        let now = Instant::now();
        let seed = seed.wrapping_add(stride.wrapping_mul(j as u64));
        let raw = if let Some(file) = val("--file") {
            std::fs::read_to_string(file).map_err(|e| e.to_string())?
        } else if val("--parent").is_some_and(|s| s == "seed") {
            include_str!("../../../seeds/best_62036.ir").to_owned()
        } else {
            let key = match val("--parent") {
                Some(k) if k != "best" => db.identify(k)?,
                _ => db.best()?,
            };
            db.fetch(&key)?
        };
        let parent = sha256(&raw);
        let mut p = Program::parse(&raw)?;
        let before = p.verify()?;
        draw(&mut p, pre, seed)?;
        let trace = trace(&p)?;
        let mut report =
            json!({"parent":parent,"before":before,"args":args,"seed":seed,"armed":p.score()});
        let mut counts = Counts::default();
        let mut moves = lift::Counts::default();
        let mut q = p.clone();
        for &pair in &tiers {
            let cfg = Config {
                width: beam,
                span: 0,
                jitter: [0, 19, 35, 80, 170][(seed as usize >> 4) % 5],
                // Automatic sites mix their own seed after choosing the
                // settings and residual path. Replay that draw separately.
                seed: window_seed.unwrap_or(seed),
                pressure: [20, 30, 60, 90, 120][(seed as usize >> 9) % 5],
                mode: VARIED
                    | timing::POOL_OUTPUTS
                    | reserve::JOINT_BOUND
                    | timing::BOUNDARY_COPIES
                    | timing::sum_relays(1),
                extra: if has("--neutral") { 0 } else { -1 },
                ..Default::default()
            };
            let c = Settings {
                seed,
                tiers: pair,
                cfg,
                ..base
            };
            let hit = if let Some(mut options) = ordered {
                options.order.seed = seed;
                force::ordered::search(&trace, c, options, &mut counts, &mut moves)?
            } else {
                force::search(&trace, c, &mut counts)?
            };
            let Some(hit) = hit else {
                continue;
            };
            let ir = hit.precursor.emit()?;
            report["precursor"] = json!(sha256(&ir));
            if has("--check") || has("--audit") {
                check(&mut db, &hit.precursor)?;
            }
            if has("--audit") {
                report["audit"] = audit(&mut db, &p, &hit, c)?
            }
            if let Some(file) = val("--precursor") {
                std::fs::write(file.replace("%seed", &seed.to_string()), ir)
                    .map_err(|e| e.to_string())?;
            }
            report["details"] = hit.details;
            q = hit.program;
            break;
        }
        let score = q.verify()?;
        let ir = q.emit()?;
        let seconds = now.elapsed().as_secs_f64();
        report["child"] = json!(sha256(&ir));
        report["score"] = json!(score);
        report["seconds"] = json!(seconds);
        report["counts"] = counts.json();
        if ordered.is_some() {
            report["lifted"] = json!({"trials":moves.tested,"staged":moves.staged,"feasible":moves.feasible,
                "overdraw":moves.missing,"states":moves.states,"visits":moves.visits});
        }
        if has("--check") || has("--audit") {
            check(&mut db, &q)?;
            report["verified"] = json!(true);
        }
        if has("--submit") && score < before {
            let note = format!(
                "Forced a directed storage cycle and repaired its users, seed {seed}, settings {}",
                args.join(" ")
            );
            let receipt = db.submit(&ir, &parent, "rust_fragment", &note, seconds)?;
            report["receipt"] = json!({"seq":receipt.seq,"status":receipt.status,"score":receipt.score,"sha":receipt.sha});
        }
        if let Some(file) = val("--out") {
            if repeat == 1 || score < before {
                std::fs::write(file.replace("%seed", &seed.to_string()), ir)
                    .map_err(|e| e.to_string())?;
            }
        }
        println!("{report}");
    }
    Ok(())
}
