//! Combine equal-score changes in many short windows. Keep the parent
//! prices fixed throughout one sweep. They guide the search after the
//! first mutation but cannot certify a bound on a modified order.
use crate::{model::Model, Archive, Config, Prices, Program};
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{sha256, Code};

struct Rng(u64);
impl Rng {
    fn draw(&mut self, cap: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) % (cap as u64)) as usize
    }
}

/// Find a second, disjoint region whose products share either the
/// output or an input with the first one. Prefer the same result and
/// a different contraction index to permit long-distance role exchanges.
fn buddy(
    p: &Program,
    i: usize,
    first: crate::Bounds,
    c: &Config,
    rng: &mut Rng,
) -> Result<Option<crate::Bounds>, String> {
    let tags = p.tags()?;
    let op = p.ops[i];
    let (a, b) = (tags[op.a], tags[op.b]);
    let owner = tags[i + crate::N] >> 16;
    let mut peers = vec![];
    for j in i.saturating_sub(c.reach)..(i + c.reach + 1).min(p.ops.len()) {
        let other = p.ops[j];
        if other.code != Code::Mul || i.abs_diff(j) < c.minimum {
            continue;
        }
        let lo = j
            .saturating_sub((c.width - 1) / 2)
            .min(p.ops.len() - c.width);
        let hi = lo + c.width;
        if lo < first.1 && hi > first.0 {
            continue;
        }
        let same = tags[j + crate::N] >> 16 == owner;
        if !same
            && ![tags[other.a], tags[other.b]]
                .iter()
                .any(|&v| v == a || v == b)
        {
            continue;
        }
        peers.push((!same, i.abs_diff(j), lo, hi));
    }
    if peers.is_empty() {
        return Ok(None);
    }
    peers.sort_unstable();
    let count = if !peers[0].0 && rng.draw(4) != 0 {
        peers.iter().take_while(|x| !x.0).count()
    } else {
        peers.len()
    };
    let (_, _, lo, hi) = peers[rng.draw(count.min(7))];
    Ok(Some((lo, hi)))
}
fn capture(
    db: &mut Archive,
    p: &Program,
    parent: &str,
    note: &str,
    submit: bool,
    start: Instant,
) -> Result<(String, Value), String> {
    let ir = p.emit()?;
    let score = p.verify()?;
    let sha = sha256(&ir);
    if db.official(&ir)?["score"] != score || Program::parse(&ir)?.verify()? != score {
        return Err("independent score mismatch".into());
    }
    let mut receipt = Value::Null;
    if submit && sha != parent {
        let rec = db.submit(
            &ir,
            parent,
            "rust_migration",
            note,
            start.elapsed().as_secs_f64(),
        )?;
        if rec.sha != sha || rec.score != score {
            return Err("receipt mismatch".into());
        }
        receipt = json!({"status":rec.status,"seq":rec.seq});
    }
    Ok((sha, receipt))
}

pub fn run(
    c: &Config,
    db: &mut Archive,
    parent: &Program,
    r: &Prices,
    seed: i32,
) -> Result<Value, String> {
    let start = Instant::now();
    let mut rng = Rng(seed as u64);
    let mut p = parent.clone();
    let initial = parent.score();
    let mut guide = r.clone();
    let mut stats = json!({});
    let mut accepted = 0;
    let mut changed = 0;
    let mut steps = 0;
    let mut limited = 0;
    let mut released = 0.;
    let mut flips = 0u64;
    let mut rebound = 0u64;
    let mut moves = vec![];
    let mut last = None::<usize>;
    let mut paired = 0;
    let mut paired_changes = 0;
    let mut shifts = 0;
    let mut offered = 0;
    let mut removed = 0;
    let mut crossed = 0;
    let mut crossings = vec![];
    let mut rotated = 0;
    let mut active_transfers = 0;
    for _ in 0..c.walk {
        let rank = if let Some(old) = last.filter(|_| c.follow != 0 && rng.draw(100) < c.follow) {
            (old + rng.draw(23) + 4096 - 11) % 4096
        } else if c.sites.is_empty() {
            rng.draw(4096)
        } else {
            c.sites[rng.draw(c.sites.len())] - 1
        };
        let i = p
            .ops
            .iter()
            .enumerate()
            .filter(|(_, op)| op.code == Code::Mul)
            .nth(rank)
            .ok_or("short product list")?
            .0;
        let lo = i
            .saturating_sub(rng.draw(c.width - 2) + 1)
            .min(p.ops.len() - c.width);
        let hi = lo + c.width;
        let mut windows = vec![(lo, hi)];
        if c.tandem != 0 && rng.draw(100) < c.tandem {
            if let Some(other) = buddy(&p, i, (lo, hi), c, &mut rng)? {
                windows.push(other);
                windows.sort_unstable();
                paired += 1;
            }
        }
        let supply = if c.carriers > 0 || c.extra > 0 || !c.offer.is_empty() {
            Some(crate::supplies::prepare(&p, &guide, &mut windows, c)?)
        } else {
            None
        };
        let (trial, prices) = supply.as_ref().map_or((&p, &guide), |t| (&t.p, &t.prices));
        let model = Model::new(trial, prices, &windows, c, true, initial)?;
        let (q, k) = model.solve(trial, c)?;
        steps += 1;
        limited += usize::from(k["status"] != "Optimal");
        let Some(q) = q else { continue };
        if q == p || q.score() > initial {
            continue;
        }
        let graph = q.ops != p.ops || q.outputs != p.outputs;
        if graph {
            last = Some(rank);
            paired_changes += usize::from(windows.len() == 2);
        }
        if let Some(t) = supply {
            offered += t.requests.len();
            guide = t.prices;
        }
        if let Some(deleted) = k["disabled"].as_array() {
            removed += deleted.len();
            for x in deleted.iter().rev() {
                guide.prefix.remove(x.as_u64().unwrap() as usize + 1);
            }
        }
        if guide.prefix.len() != q.ops.len() + 2 {
            return Err("guide and schedule lengths differ".into());
        }
        active_transfers += k["transfers"].as_u64().unwrap_or_default();
        shifts += k["extended"].as_u64().unwrap_or_default()
            + k["shortened"].as_u64().unwrap_or_default();
        if let Some(roles) = k["rotations"].as_array() {
            rotated += roles.len();
            for pair in roles {
                let a = pair[0].as_u64().unwrap() as usize;
                let b = pair[1].as_u64().unwrap() as usize;
                if (a < windows[0].1) != (b < windows[0].1) {
                    crossed += 1;
                    if c.detail {
                        crossings.push(json!([steps, rank + 1, &windows, a, b]));
                    }
                }
            }
        }
        let d = k["released"].as_f64().unwrap_or_default();
        released += d;
        accepted += 1;
        changed += usize::from(graph);
        flips += k["flips"].as_u64().unwrap_or_default();
        rebound += k["rebound"].as_u64().unwrap_or_default();
        if c.detail {
            moves.push(json!([rank + 1, lo, d, k["flips"], k["rebound"], graph]));
        }
        p = q;
        if p.score() < initial {
            break;
        }
    }
    let r = &guide;
    if c.prune || c.tandem != 0 || c.rotate || c.elastic != 0 {
        stats["transfers"] = json!(active_transfers);
        stats["paired"] = json!(paired);
        stats["paired_changes"] = json!(paired_changes);
        stats["shifts"] = json!(shifts);
        stats["offers"] = json!(offered);
        stats["removed"] = json!(removed);
        stats["copies"] = json!(p.ops.len() - 4096 - 3840);
        stats["rotated"] = json!(rotated);
        stats["crossed"] = json!(crossed);
        if !crossings.is_empty() {
            stats["crossings"] = json!(crossings);
        }
    }
    let proposal_score = p.score();
    let note = format!(
        "A storage-guided walk at seed {seed} accepted {accepted} moves across {steps} windows."
    );
    let (proposal, receipt) = capture(
        db,
        &p,
        &c.parent,
        &note,
        c.submit && (c.keep || proposal_score < initial),
        start,
    )?;
    let mut out = json!({"parent":c.parent,"initial":initial,"probe":format!("walk,{seed}"),"seed":seed,"score":proposal_score,"sha":proposal,"receipt":receipt,"proposal":proposal,"proposal_score":proposal_score,"steps":steps});
    if c.flow > 0 && accepted > 0 {
        let f = sutro16::flow::improve(&mut p, 1, 31, c.flow)?;
        stats["flow"] =
            json!({"pairs":f.pairs,"cycles":f.cycles,"savings":f.savings,"edits":f.edits});
        if p.score() < proposal_score {
            let note =
                format!("Reallocate pairs of tiers after a storage-guided walk at seed {seed}.");
            let (sha, receipt) = capture(db, &p, &proposal, &note, c.submit, start)?;
            out["proposal_receipt"] = out["receipt"].clone();
            out["receipt"] = receipt;
            out["sha"] = json!(sha);
            out["score"] = json!(p.score());
        }
    }
    if c.after > 0 && accepted > 0 && p.score() == proposal_score {
        let mut trials = vec![None];
        if c.after > 1 {
            trials.extend(
                r.stages(&p, c.delay, c.phase)
                    .into_iter()
                    .take(c.after - 1)
                    .map(Some),
            );
        }
        let mut results = vec![];
        for stage in trials {
            let mut cfg = Config {
                integer: true,
                tie: 0.,
                nodes: c.nodes,
                seed: c.seed,
                solver_seed: c.solver_seed,
                gain: Some(1),
                ..Default::default()
            };
            let temp;
            let split;
            let (trial, prices, region) = if let Some(spec) = &stage {
                let pair = spec
                    .split(',')
                    .skip(1)
                    .map(|x| x.parse::<usize>().unwrap())
                    .collect::<Vec<_>>();
                let (q, w) = crate::mutate::stage(&p, pair[0], pair[1])?;
                temp = q;
                split = r.split(pair[1], c.phase);
                (&temp, &split, w)
            } else {
                cfg.long = 0;
                cfg.slack = 0.;
                (&p, r, (0, 1))
            };
            let model = match Model::new(trial, prices, &[region], &cfg, false, proposal_score) {
                Ok(m) => m,
                Err(e) if e == "unrepairable exterior overload" => {
                    results.push(json!([stage, e]));
                    continue;
                }
                Err(e) => return Err(e),
            };
            let (q, k) = model.solve(trial, &cfg)?;
            results.push(json!([stage, k["status"], k["columns"], k["flips"]]));
            if let Some(q) = q {
                let note = format!(
                    "Reallocate all eligible tiers after a storage-guided walk at seed {seed}."
                );
                let (sha, receipt) = capture(db, &q, &proposal, &note, c.submit, start)?;
                out["proposal_receipt"] = out["receipt"].clone();
                out["receipt"] = receipt;
                out["sha"] = json!(sha);
                out["score"] = json!(q.score());
                break;
            }
        }
        stats["after"] = json!(results);
    }
    stats["old_dual"] = json!(r.lower(&p));
    if c.detail {
        stats["moves"] = json!(moves);
    }
    stats["solver_seed"] = json!(c.solver_seed.unwrap_or(c.seed));
    stats["accepted"] = json!(accepted);
    stats["changed"] = json!(changed);
    stats["released"] = json!(released);
    stats["flips"] = json!(flips);
    stats["rebound"] = json!(rebound);
    stats["limited"] = json!(limited);
    out["stats"] = stats;
    out["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(out)
}
