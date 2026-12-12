//! A locally expensive handoff may let a second, overlapping interval
//! save more than its cost. Test independent proposals against a fixed
//! parent, and keep only a verified net improvement.
use crate::carrier::Cache;
use crate::emit::{apply, Edit};
use crate::handoff;
use crate::sweep::{Args, Rng};
use crate::twins::joint::Win;
use serde_json::json;
use sutro16::{sha256, Code, Program};
use sutro_fragment::{Config, Patch, Trace};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub debt: i32,
    pub limit: usize,
    pub samples: usize,
    pub low: usize,
    pub high: usize,
    pub beam: usize,
    pub span: usize,
    pub delay: u8,
    pub forks: bool,
    pub multi: bool,
    pub endpoints: bool,
    pub baseline: bool,
}
fn neighborhood(
    p: &Program,
    e: &Edit,
    width: usize,
    c: Options,
    rng: &mut Rng,
) -> Vec<(usize, usize)> {
    let start = e.details["at"].as_u64().unwrap() as usize;
    let mut anchors = vec![(start, width)];
    if c.endpoints {
        for tick in [e.left, e.guard]
            .into_iter()
            .chain(e.retime.add.map(|x| x.0))
            .chain(e.retime.skip.map(|x| x.0))
        {
            let pos = p.ops[..tick.min(p.ops.len())]
                .iter()
                .filter(|x| x.code == Code::Mul)
                .count();
            if pos < start || pos >= start + width {
                anchors.push((pos.min(4095), 1))
            }
        }
    }
    let mut list = vec![];
    for (a, n) in anchors {
        for w in c.low..=c.high {
            for i in (a + 1).saturating_sub(w)..=(a + n - 1).min(4096 - w) {
                list.push((i, w))
            }
        }
    }
    list.sort_unstable();
    list.dedup();
    rng.shuffle(&mut list);
    if c.samples > 0 {
        list.truncate(c.samples);
    }
    list
}
/// Maximum saving over nonoverlapping repairs.
fn select(patches: &[Patch]) -> Vec<usize> {
    let mut ids = (0..patches.len()).collect::<Vec<_>>();
    ids.sort_by_key(|&j| patches[j].hi);
    let mut value = vec![0; ids.len() + 1];
    let mut take = vec![None; ids.len() + 1];
    for (i, &j) in ids.iter().enumerate() {
        let k = ids[..i].partition_point(|&h| patches[h].hi <= patches[j].lo);
        value[i + 1] = value[i];
        if value[k] + patches[j].gain > value[i] {
            value[i + 1] = value[k] + patches[j].gain;
            take[i + 1] = Some(k);
        }
    }
    let mut i = ids.len();
    let mut out = vec![];
    while i != 0 {
        if let Some(k) = take[i] {
            out.push(ids[i - 1]);
            i = k
        } else {
            i -= 1;
        }
    }
    out
}
pub fn search(p: &Program, args: &Args, c: Options) -> Result<Win, String> {
    let mut a = args.clone();
    a.cfg.extra = c.debt;
    let bank = handoff::generate(p, &a, &mut Cache::default(), Some(c.debt))?;
    let mut attempts = 0;
    let mut probes = 0;
    let mut neutral = 0;
    let mut strict = 0;
    let mut closest = 0;
    let mut stats = sutro_fragment::Stats::default();
    for (e, _) in bank.choices.into_iter().take(c.limit) {
        attempts += 1;
        let mid = if c.baseline {
            p.clone()
        } else {
            apply(p, std::slice::from_ref(&e))?
        };
        let after = Trace::new(&mid)?
            .with_late_exports(true)
            .with_forks(c.forks)
            .with_delay(c.delay);
        let mut rng = Rng(args.cfg.seed
            ^ (e.details["at"].as_u64().unwrap() + 1000).wrapping_mul(0x9e3779b97f4a7c15));
        let positions = neighborhood(p, &e, args.width, c, &mut rng);
        let debt = (mid.score() - p.score()) as i32;
        let mut patches = vec![];
        let mut details = vec![];
        for (i, w) in positions {
            let cfg = Config {
                width: c.beam,
                choices: args.cfg.choices,
                span: c.span,
                jitter: 22,
                pressure: rng.pick(&[20, 40, 60, 90]),
                seed: rng.next(),
                extra: if c.multi { -1 } else { -1 - debt },
                ..Default::default()
            };
            let Some(f) = after.extract(i, i + w) else {
                continue;
            };
            probes += 1;
            let (patch, work) = sutro_fragment::solve(&f, cfg)?;
            stats.add(work);
            let Some(x) = patch else { continue };
            strict += 1;
            details.push(json!({"at":i,"width":w,"seed":cfg.seed,"pressure":cfg.pressure,"lo":x.lo,"hi":x.hi,"products":x.order,"saving":x.gain}));
            patches.push(x);
            let ids = select(&patches);
            let gain = ids.iter().map(|&j| patches[j].gain).sum::<i32>();
            closest = closest.max(gain);
            if gain == debt {
                neutral += 1;
            }
            if gain <= debt {
                continue;
            }
            let q = sutro_fragment::apply(&mid, ids.iter().map(|&j| &patches[j]).collect())?;
            if q.score() as i32 + gain != mid.score() as i32 {
                return Err("vault bill mismatch".into());
            }
            let meta = ids.iter().map(|&j| &details[j]).collect::<Vec<_>>();
            let data = json!({"trials":attempts,"follow":probes,"neutral":neutral,"strict":strict,"bank":bank.data,
                "move":e.details,"repairs":meta,"intermediate":sha256(&mid.emit()?),"cost":debt,"recovered":gain});
            return Ok(Win {
                q,
                bridge: (!c.baseline).then_some(mid),
                data,
            });
        }
    }
    let data = json!({"trials":attempts,"follow":probes,"neutral":neutral,"strict":strict,"bank":bank.data,
        "max_repair":closest,"expanded":stats.expanded,"generated":stats.generated});
    Ok(Win {
        q: p.clone(),
        bridge: None,
        data,
    })
}

/// Let every proposed boundary spend a small positive budget. The first
/// pass prices overlapping repairs in a single tentative program. Reject
/// all unfunded boundaries together. Then rerun retained repairs at the
/// same product ordinals in the reduced program. Guard intervals include
/// both cuts and the two exterior multiplications used during extraction.
pub fn funded(
    p: &Program,
    args: &Args,
    cache: &mut Cache,
    opts: &crate::walk::Walk,
) -> Result<crate::sweep::ResultSet, String> {
    let mut a = args.clone();
    a.cfg.extra = opts.debt;
    let bank = handoff::generate(p, &a, cache, Some(opts.debt))?;
    let slots = p
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, x)| (x.code == Code::Mul).then_some(i))
        .collect::<Vec<_>>();
    let (low, high) = if opts.size > 0 {
        (opts.size, opts.size)
    } else {
        (opts.low, opts.high)
    };
    let c = Options {
        debt: opts.debt,
        limit: 0,
        samples: opts.funded,
        low,
        high,
        beam: opts.beam,
        span: opts.span,
        delay: opts.delay,
        forks: opts.forks,
        multi: false,
        endpoints: false,
        baseline: false,
    };
    let mut candidates = bank.choices;
    for (e, _) in &mut candidates {
        let at = e.details["at"].as_u64().unwrap() as usize;
        e.left = e.left.min(slots[at.saturating_sub(high)].saturating_sub(1));
        e.guard = e.guard.max(
            slots
                .get(at + args.width + high)
                .map_or(p.ops.len(), |x| x + 1),
        );
        e.gain = 0;
    }
    let mut trials = crate::sweep::select(candidates);
    for e in &mut trials {
        e.gain = -opts.debt;
    }
    let count = trials.len();
    fn setup<'a>(p: &'a Program, opts: &crate::walk::Walk) -> Result<Trace<'a>, String> {
        Ok(Trace::new(p)?
            .with_late_exports(true)
            .with_forks(opts.forks)
            .with_delay(opts.delay))
    }
    let tentative = apply(p, &trials)?;
    let table = setup(&tentative, opts)?;
    let mut edits = vec![];
    let mut repair = vec![];
    let mut probes = 0;
    let mut recovered = 0;
    let mut strict = vec![];
    for mut e in trials {
        let at = e.details["at"].as_u64().unwrap();
        let mut rng = Rng(args.cfg.seed ^ (at + 1000).wrapping_mul(0x9e3779b97f4a7c15));
        let positions = neighborhood(p, &e, args.width, c, &mut rng);
        let mut best = None;
        for (i, w) in positions {
            let cfg = Config {
                width: c.beam,
                choices: args.cfg.choices,
                span: c.span,
                jitter: 22,
                pressure: rng.pick(&[20, 40, 60, 90]),
                seed: rng.next(),
                extra: -opts.debt,
                ..Default::default()
            };
            let Some(f) = table.extract(i, i + w) else {
                continue;
            };
            probes += 1;
            let (patch, _) = sutro_fragment::solve(&f, cfg)?;
            if let Some(x) = patch {
                let moved = x.order.windows(2).filter(|v| v[0] > v[1]).count();
                let key = (x.gain, moved);
                if best.as_ref().is_none_or(|(old, _)| *old < key) {
                    best = Some((key, (i, w, cfg)));
                }
                if x.gain > opts.debt {
                    break;
                }
            }
        }
        let Some(((gain, _), (i, w, cfg))) = best else {
            continue;
        };
        if gain > opts.debt {
            strict.push([at, i as u64, (gain - opts.debt) as u64])
        }
        recovered += gain;
        e.details["funded"] =
            json!({"at":i,"width":w,"seed":cfg.seed,"pressure":cfg.pressure,"recovered":gain});
        edits.push(e);
        repair.push((i, w, cfg, gain));
    }
    let mid = apply(p, &edits)?;
    let confirmed = setup(&mid, opts)?;
    let mut patches = vec![];
    for (i, w, cfg, gain) in repair {
        let f = confirmed
            .extract(i, i + w)
            .ok_or("missing retained repair")?;
        let patch = sutro_fragment::solve(&f, cfg)?
            .0
            .ok_or("incompatible retained repair")?;
        if patch.gain != gain {
            return Err("retained repair charge changed".into());
        }
        patches.push(patch)
    }
    let q = sutro_fragment::apply(&mid, patches.iter().collect())?;
    if q.score() > p.score() {
        return Err("positive unrecovered cost".into());
    }
    let data = json!({"bank":bank.data,"attempted":count,"selected":edits.len(),"recovered":recovered,
        "probes":probes,"strict":strict,"debt":opts.debt});
    Ok(crate::sweep::ResultSet { q, edits, data })
}
