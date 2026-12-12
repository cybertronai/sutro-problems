//! A two-tier path can expose a saving if the schedule is allowed to
//! violate one capacity constraint over a short region. Keep these
//! proposals internal. Rebuild the region, including fresh copy and
//! partial-sum orders, before handing anything to the common verifier.
use super::arm::Trial;
use serde_json::json;
use std::collections::BTreeSet;
use sutro16::{
    flow::retime::{self, Offer, Options},
    Program,
};
use sutro_windows::{experiment, native, pack, rng::Rng};

pub fn search(
    p: &Program,
    seed: u64,
    size: usize,
    slack: i32,
    strict: bool,
) -> Result<Trial, String> {
    let mut rng = Rng::new(seed);
    let mut offers = vec![];
    let gaps = [1, 2, 2, 3, 4, 5, 7];
    let cfg = Options {
        seed,
        first: 1,
        last: 7 + rng.below(7),
        width: 1 + rng.below(3),
        gap: gaps[rng.below(gaps.len())],
        pad: 2,
        budget: 64,
        max_proposals: 5500,
    };
    let (direct, stats) = retime::search_with(p, &cfg, Some(&mut offers))?;
    if stats.gain > 0 {
        return Ok(Trial {
            child: direct,
            note: format!(
                "Reorder instructions to fit {} tier exchanges near gap {}",
                stats.flips.len(),
                stats.region.0
            ),
            stats: json!({"proposals":stats.proposals,"tiers":stats.tiers,"region":stats.region,"order":stats.order,"flips":stats.flips}),
        });
    }
    let live = p.lives();
    let mut seen = BTreeSet::new();
    offers.retain(|a| seen.insert((a.lo, a.hi, a.flips.clone())));
    let policy = rng.below(6);
    let distance = 9 + rng.below(15);
    let mut entries = vec![];
    for a in &offers {
        let mut far = 0;
        let mut span = 0;
        for &v in &a.flips {
            let (l, r, _) = live[v];
            span = span.max(r - l);
            if l + distance < a.start || r > a.end + distance {
                far += 1
            }
        }
        if far == 0 {
            continue;
        }
        let priority = match policy {
            0 => a.gain * 7 + far.min(6),
            1 => usize::from(a.gain == 1) * 3 + usize::from(far >= 2),
            2 => 32usize.saturating_sub(far.abs_diff(3)),
            3 => span.ilog2() as usize,
            4 => a.flips.len().min(13),
            _ => 0,
        };
        entries.push((priority, rng.tie(), a))
    }
    entries.sort_unstable_by_key(|(score, coin, _)| std::cmp::Reverse((*score, *coin)));
    let mut total = native::Counts::default();
    let mut count = 0;
    let mut chosen = None;
    let mut seen = BTreeSet::new();
    let mut q = p.clone();
    let width = 15 + rng.below(15);
    let tries = 1 + rng.below(2);
    let maxloss = if strict { -1 } else { slack };
    for &(_, _, a) in &entries {
        if count == size {
            break;
        }
        if !seen.insert((a.start, a.end, a.lo, a.hi)) {
            continue;
        }
        count += 1;
        for &v in &a.flips {
            q.tiers[v] = a.lo + a.hi - p.tiers[v]
        }
        if q.score() + a.gain != p.score() {
            return Err("unexpected provisional gain".into());
        }
        let settings = native::Settings {
            seed: rng.below(i32::MAX as usize),
            budget: if width > 23 { 16000 } else { 7200 },
            extra: a.gain as i32 + maxloss,
            jitter: 0,
            policy: experiment::DOWN.replace("SPAN", &(width - 3).min(20).to_string()),
        };
        let locations = intervals(a, width, tries, p.ops.len(), &mut rng);
        let (patches, metrics) = native::search(&q, &locations, &settings, 1)?;
        total.add(metrics);
        if let Some(patch) = patches.iter().max_by_key(|a| a.saved()) {
            let (result, _) = pack::compatible(&q, vec![patch])?;
            if result.score as i32 > p.score() as i32 + maxloss {
                return Err("overpriced repair".into());
            }
            if result.program != *p {
                chosen = Some((
                    result.program,
                    json!({"lo":a.lo,"hi":a.hi,"flips":a.flips,"start":a.start,"end":a.end,"gain":a.gain,
                  "window":[patch.lo,patch.hi],"saving":patch.saved(),"settings":settings.json()}),
                ));
                break;
            }
        }
        for &v in &a.flips {
            q.tiers[v] = p.tiers[v]
        }
    }
    let (child, detail) = chosen.unwrap_or_else(|| (p.clone(), json!(null)));
    let note = if detail.is_null() {
        format!("Test {count} storage exchanges with a local rewrite of {width} instructions")
    } else {
        format!("Exchange {} values across tiers {} and {} and rebuild {width} instructions from operation {}",detail["flips"].as_array().unwrap().len(),detail["lo"],detail["hi"],detail["window"][0].as_u64().unwrap()-512)
    };
    Ok(Trial {
        child,
        note,
        stats: json!({"policy":policy,"distance":distance,"paths":stats.proposals,"unique":offers.len(),
        "remote":entries.len(),"tried":count,"detail":detail,"windows":total.json()}),
    })
}
fn intervals(
    a: &Offer,
    width: usize,
    tries: usize,
    n: usize,
    rng: &mut Rng,
) -> Vec<native::Interval> {
    // [a.start,a.end) contains the failing *cuts*, so both endpoint
    // instructions belong inside the reconstructed region.
    let low = a.end.saturating_sub(width);
    let high = (a.start - 1).min(n - width);
    let mut cuts = vec![];
    for i in 0..tries {
        let x = if i == 0 && tries > 1 {
            (low + high) / 2
        } else {
            low + rng.below(high - low + 1)
        };
        cuts.push((512 + x, 512 + x + width));
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// A contracted time window leaves one residual path outside. Synthesize
/// its interior from scratch. No masks or partial placements are archived.
pub fn exterior(
    p: &Program,
    seed: u64,
    size: usize,
    slack: i32,
    mode: &str,
) -> Result<Trial, String> {
    use sutro16::flow::exterior::{collect, Options as Setup};
    let mut rng = Rng::new(seed);
    let mut pairs = vec![];
    let max_tier = 6 + rng.below(9);
    for gap in 1..=1 + rng.below(3) {
        for lo in 1..=max_tier - gap {
            pairs.push((lo, lo + gap))
        }
    }
    rng.shuffle(&mut pairs);
    let width = if mode == "deep" {
        31 + rng.below(9)
    } else {
        13 + rng.below(18)
    };
    let budget = if width < 22 {
        9700
    } else if width < 31 {
        23500
    } else {
        49000
    };
    let mut windows = (0..=p.ops.len() - width)
        .map(|k| (k, k + width))
        .collect::<Vec<_>>();
    rng.shuffle(&mut windows);
    windows.truncate((size * 5).clamp(150, 1600));
    let allowance = if mode == "outer" {
        -1
    } else if mode == "drift" {
        1
    } else {
        0
    };
    let opts = Setup {
        windows,
        pairs,
        cap: size * 50,
        budget: [40, 90, 170, 380][rng.below(4)],
        allowance,
    };
    let (mut offers, metrics) = collect(p, &opts)?;
    let policy = rng.below(7);
    let live = p.lives();
    rng.shuffle(&mut offers);
    offers.sort_by_key(|a| {
        let span = a
            .flips
            .iter()
            .map(|&v| live[v].1 - live[v].0)
            .max()
            .unwrap() as i32;
        let f = a.flips.len() as i32;
        match policy {
            0 => -a.gain,
            1 => a.gain.abs(),
            2 => -f.min(9),
            3 => -span.min(65),
            4 => -a.gain.clamp(0, 1) * 18 - f.min(15),
            5 => -i32::from(f > 2),
            _ => 0,
        }
    });
    let template = if rng.below(3) == 0 {
        experiment::UP
    } else {
        experiment::DOWN
    };
    let mut settings = native::Settings {
        seed: rng.below(i32::MAX as usize),
        budget,
        extra: 0,
        jitter: 0,
        policy: template.replace("SPAN", &(width - 3).min(20).to_string()),
    };
    let mut total = native::Counts::default();
    let mut q = p.clone();
    let mut seen = BTreeSet::new();
    let mut chosen = None;
    let maxloss = if mode == "drift" { slack } else { -1 };
    let mut work = 0;
    for a in &offers {
        if work == size {
            break;
        }
        if !seen.insert((a.lo, a.hi, &a.flips)) {
            continue;
        }
        work += 1;
        for &v in &a.flips {
            q.tiers[v] = a.lo + a.hi - p.tiers[v]
        }
        let window = (512 + a.first, 512 + a.stop);
        settings.extra = a.gain + maxloss;
        let (patches, stats) = native::search(&q, &[window], &settings, 1)?;
        total.add(stats);
        if let Some(patch) = patches.first() {
            let (result, _) = pack::compatible(&q, vec![patch])?;
            if result.score as i32 > p.score() as i32 + maxloss {
                return Err("overpriced exterior repair".into());
            }
            if result.program != *p {
                chosen = Some((
                    result.program,
                    json!({"lo":a.lo,"hi":a.hi,"flips":a.flips,"start":a.first,"end":a.stop,"gain":a.gain,
                    "saving":patch.saved(),"settings":settings.json()}),
                ));
                break;
            }
        }
        for &v in &a.flips {
            q.tiers[v] = p.tiers[v]
        }
    }
    let (child, detail) = chosen.unwrap_or_else(|| (p.clone(), json!(null)));
    let note = if detail.is_null() {
        format!("Retest {work} storage assignments with {width}-instruction rewrites across their endpoints")
    } else {
        format!("Reassign {} values across tiers {} and {} and rebuild {width} instructions from operation {}",detail["flips"].as_array().unwrap().len(),detail["lo"],detail["hi"],detail["start"])
    };
    Ok(Trial {
        child,
        note,
        stats: json!({"policy":policy,"width":width,"detail":detail,"windows":total.json(),
      "pairs":metrics.pairs,"fixed":metrics.fixed,"count":metrics.windows,"visited":metrics.expanded,"limited":metrics.limited,"profitable":metrics.profitable,
      "neutral":metrics.neutral,"costly":metrics.costly,"tried":work}),
    })
}
