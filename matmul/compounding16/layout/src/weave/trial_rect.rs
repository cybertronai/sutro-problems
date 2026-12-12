//! Focused search over either four products or all 64 products of four outputs.
use super::{
    crossed, joint, mix, pairs,
    swap::{Motion, Sites},
    trial::{bridge, stream, Options},
    Problem, Projection,
};
use serde_json::{json, Value};
use sutro16::{Code, Program};

#[derive(Clone, Debug)]
pub struct Rectangle {
    pub attempts: usize,
    pub classes: Option<usize>,
    pub live: Option<bool>,
    pub contractions: Option<(
        crossed::lifetimes::contract::Request,
        crossed::lifetimes::contract::Policy,
    )>,
    pub groups: Option<String>,
    pub wide: bool,
    pub width: usize,
    pub motion: Motion,
    pub axis: String,
    pub spread: usize,
    pub gap: usize,
    pub band: [usize; 2],
    pub pattern: usize,
    pub debt: i32,
    pub repay: usize,
}
fn labels(p: &Program) -> Result<Vec<u32>, String> {
    let tags = p.tags()?;
    Ok(p.ops
        .iter()
        .enumerate()
        .filter(|(_, o)| o.code == Code::Mul)
        .map(|(i, _)| tags[i + 512])
        .collect())
}
pub(super) fn select(
    p: &Program,
    c: &Options,
    r: &Rectangle,
    seed: u64,
) -> Result<(Option<Program>, Value), String> {
    let problem = Problem::new(p.clone())?;
    let sites = Sites::new(&problem);
    let mut cache = std::collections::BTreeMap::new();
    let contracts = if let Some((request, _)) = r.contractions {
        crossed::lifetimes::contract::candidates(&problem, request)?
    } else {
        Vec::new()
    };
    let mut keys = if r.contractions.is_some() {
        contracts
            .iter()
            .enumerate()
            .map(|(i, r)| [i, 0, 0, r.copy()])
            .collect()
    } else if let Some(kind) = &r.groups {
        crossed::lifetimes::groups(&problem, kind, r.wide, r.band)?
    } else if r.classes.is_some() {
        let pairs = pairs(r.wide);
        let mut keys = Vec::new();
        for row in pairs.iter().copied().filter(|&id| id < 256) {
            for col in pairs.iter().copied().filter(|&id| id >= 256) {
                if crossed::touches(&problem, [row, col], r.band)? {
                    keys.push([row, 0, 0, col]);
                }
            }
        }
        keys
    } else {
        let mut keys = sites.rectangles(&r.axis, r.spread, r.gap);
        keys.retain(|v| v[0] >= r.band[0] && v[3] < r.band[1]);
        keys
    };
    let mut rng = stream(seed, 71);
    rng.shuffle(&mut keys);
    let mut tried = 0;
    let mut feasible = 0;
    let mut accepted = 0;
    let mut rank = None;
    let mut best = None;
    let mut report = Value::Null;
    let mut total = 0;
    let original = labels(p)?;
    let before = p.score();
    for xy in keys.into_iter().take(r.attempts) {
        tried += 1;
        let key = if r.groups.is_some() {
            mix(seed ^ xy.into_iter().fold(0, |x, y| x << 8 ^ y as u64))
        } else {
            mix(seed ^ xy[0] as u64 ^ ((xy[3] as u64) << 16))
        };
        let cfg = joint::Limits {
            settings: c.pricing,
            width: r.width,
            budget: r.debt,
            seed: if c.vary { key } else { 0 },
            hold: c.search.identity,
            free: c.free,
            sites: c.sites,
        };
        let (candidate, stats) = if let Some((_, policy)) = r.contractions {
            contracts[xy[0]].search(&problem, cfg, r.motion, policy)?
        } else if let Some(refetch) = r.live {
            if r.groups.is_some() {
                crossed::lifetimes::group(&problem, xy, cfg, r.motion, refetch)?
            } else {
                crossed::lifetimes::search(&problem, [xy[0], xy[3]], cfg, r.motion, refetch)?
            }
        } else if let Some(axes) = r.classes {
            for id in [xy[0], xy[3]] {
                if let std::collections::btree_map::Entry::Vacant(slot) = cache.entry(id) {
                    slot.insert(Projection::new(&problem, id)?);
                }
            }
            crossed::search(
                &problem,
                [&cache[&xy[0]], &cache[&xy[3]]],
                cfg,
                axes,
                r.motion,
            )?
        } else {
            let (q, stats) = sites.solve(&xy, r.pattern, cfg, r.motion)?;
            (q, stats.report())
        };
        let Some(mut q) = candidate else {
            continue;
        };
        feasible += 1;
        let proposal = q.score();
        let mut repair = Value::Null;
        if proposal > before && r.repay > 0 {
            let opt = Options {
                steps: r.repay,
                targets: c.post_targets,
                ..c.clone()
            };
            (q, repair) = bridge(p, q, &opt, key)?;
            total += repair["tested"].as_u64().unwrap() as usize;
        }
        let score = q.score();
        if score > before || q == *p {
            continue;
        }
        accepted += 1;
        let bill = if r.live.is_some() {
            let shifted = stats["reordered"].as_u64().unwrap();
            let released = stats["usage"][0].as_u64().unwrap_or(0);
            let deals = stats["redirects"].as_array().map_or(0, |x| x.len() as u64);
            let capture = ["capture", "second_capture"]
                .into_iter()
                .map(|name| {
                    stats[name].as_array().map_or(0, |v| {
                        let changed = u64::from(v[2] != v[3]);
                        let d = v[0].as_u64().unwrap().abs_diff(v[1].as_u64().unwrap());
                        (changed << 8) + d
                    })
                })
                .sum::<u64>();
            (capture << 48) | (deals << 32) | (shifted << 16) | released
        } else if r.classes.is_some() {
            let both = stats["class"].as_array().unwrap().iter().all(|w| *w != 0);
            let mixed = stats["directions"][3].as_u64().unwrap();
            let shifted = stats["reordered"].as_u64().unwrap();
            (u64::from(both) << 32) | (shifted << 16) | mixed
        } else {
            stats["fees"][0].as_i64().unwrap().unsigned_abs()
        };
        let moved = labels(&q)?
            .iter()
            .zip(&original)
            .filter(|(a, b)| a != b)
            .count();
        let priority = (before - score, usize::from(moved > 0), bill, moved);
        if rank.is_none_or(|k| priority > k) {
            best = Some(q);
            rank = Some(priority);
            report = json!({"score":score,"moved":moved,"fees":stats["fees"],"proposal":proposal,"repairs":repair});
            if r.classes.is_some() {
                for field in [
                    "crossed",
                    "class",
                    "advanced",
                    "reordered",
                    "directions",
                    "swapped",
                    "pool",
                    "removed",
                    "capture",
                    "partner",
                    "siblings",
                    "ranks",
                    "pressure",
                    "prices",
                    "residents",
                    "exchanges",
                    "links",
                    "division",
                    "supplier",
                    "birth",
                    "relays",
                    "remaining_relays",
                    "trade",
                    "aim",
                    "delivery",
                    "carry",
                    "fold",
                    "fusion",
                    "forwarded",
                    "forked",
                    "outside_users",
                    "second_capture",
                    "second_outside_users",
                    "raw_delta",
                    "fixed",
                    "outputs",
                    "usage",
                    "shifts",
                    "redirects",
                    "order",
                ] {
                    if let Some(v) = stats.get(field) {
                        report[field] = v.clone();
                    }
                }
            } else {
                report["sites"] = json!(xy);
                report["positions"] = stats["positions"].clone();
                report["transfers"] = stats["transfers"].clone();
            }
        }
        if score < before {
            break;
        }
    }
    Ok((
        best,
        json!({"tried":tried,"feasible":feasible,"accepted":accepted,"tested":total,"chosen":report}),
    ))
}
