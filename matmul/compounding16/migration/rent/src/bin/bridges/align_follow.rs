//! After each reverse sweep, look for products whose raw identity,
//! alias length or fee changed. Rebuild short arithmetic neighborhoods
//! covering them and reprice the carried result before the next sweep.
//! The shadow control uses the same proposed line and probe plan, but
//! solves on the program immediately preceding that line proposal.
use super::super::{
    align::{prepare, scramble},
    Code, N,
};
use super::{json, sha256, Config, Program, Value};
use std::cmp::Reverse;
use sutro_fragment::{apply, solve, Patch, Trace};

#[derive(Default)]
pub(super) struct Journey {
    pub frames: Vec<(Program, String)>,
    pub summary: Value,
    pub tried: u64,
    pub visited: usize,
}
impl Journey {
    fn append(&mut self, q: &Program, note: String) -> Result<Value, String> {
        q.verify()?;
        let key = sha256(&q.emit()?);
        self.frames.push((q.clone(), note));
        Ok(json!([key, q.score(), q.ops.len() - 7936]))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Port {
    name: usize,
    tier: usize,
    parent: usize,
    born: usize,
    until: usize,
    reads: usize,
}
type Product = [Port; 2];

fn signatures(p: &Program) -> Result<Vec<Product>, String> {
    let tags = p.tags()?;
    let live = p.lives();
    let mut out = Vec::with_capacity(4096);
    let mut positions = vec![0usize; p.ops.len() + 2];
    let mut rank = 0;
    for (i, op) in p.ops.iter().enumerate() {
        rank += usize::from(op.code == Code::Mul);
        positions[i + 1] = rank;
    }
    for op in &p.ops {
        if op.code != Code::Mul {
            continue;
        }
        let mut pair = [op.a, op.b].map(|v| {
            let (start, end, reads) = live[v];
            Port {
                name: tags[v] as usize % N,
                tier: p.tiers[v],
                parent: if v < N { 0 } else { p.tiers[p.ops[v - N].a] },
                born: positions[start],
                until: positions[end],
                reads,
            }
        });
        if pair[0].name > pair[1].name {
            pair.swap(0, 1)
        }
        out.push(pair);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Interval {
    priority: usize,
    order: u64,
    a: usize,
    b: usize,
}

/// Prefer newly shared aliases and newly expensive products, then
/// windows with many changed retirements. The random term is keyed on
/// the interval, so two proposals with the same window share one draw.
fn plan(old: &[Product], new: &[Product], seed: u64, take: usize) -> (usize, usize, Vec<Interval>) {
    let n = old.len();
    assert_eq!(n, new.len());
    let mut delta = vec![0; n];
    let mut changed = 0;
    let mut switched = 0;
    for i in 0..n {
        if old[i] == new[i] {
            continue;
        }
        changed += 1;
        switched += usize::from(new[i][0].name != old[i][0].name);
        for side in 0..2 {
            let x = new[i][side];
            let y = old[i][side];
            if x == y {
                continue;
            }
            delta[i] +=
                3 + 4 * usize::from(x.name != y.name) + x.tier.saturating_sub(y.tier).min(6);
            for j in i.saturating_sub(9)..(i + 10).min(n) {
                if j != i && new[j][side].name == x.name && old[j][side].name != y.name {
                    delta[i] += 6 + (9 - i.abs_diff(j));
                }
            }
        }
    }
    let mut prefix = vec![0usize; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + delta[i]
    }
    let mut all = Vec::with_capacity(changed * 8);
    for width in [6, 8, 10, 12] {
        if width > n {
            continue;
        }
        for a in 0..=n - width {
            let b = a + width;
            let density = prefix[b] - prefix[a];
            if density == 0 {
                continue;
            }
            let order = scramble(seed ^ ((a as u64) << 32) ^ b as u64);
            let priority = density * 8 / width + ((order % 56) as usize);
            all.push(Interval {
                a,
                b,
                priority,
                order,
            });
        }
    }
    all.sort_unstable_by_key(|x| Reverse(*x));
    // Reserve half the probes for dispersed windows, then fill in
    // alternatives near the highest-priority windows.
    let mut occupied = vec![false; n];
    let mut picked = vec![];
    let mut alternate = vec![];
    for iv in all {
        if picked.len() < take.div_ceil(2) && !occupied[iv.a..iv.b].iter().any(|&v| v) {
            occupied[iv.a..iv.b].fill(true);
            picked.push(iv);
        } else if alternate.len() < take {
            alternate.push(iv);
        }
    }
    picked.extend(alternate.into_iter().take(take - picked.len()));
    (changed, switched, picked)
}

struct Repair {
    trials: usize,
    neutral: usize,
    better: usize,
    shorter: usize,
    selected: Vec<(Patch, Interval)>,
    expanded: usize,
}
impl Repair {
    fn summary(&self) -> Value {
        let saved = self.selected.iter().map(|(h, _)| h.gain).sum::<i32>();
        let cuts = self
            .selected
            .iter()
            .filter(|(h, _)| h.gain > 0)
            .map(|(h, v)| json!([v.a, v.b, h.lo, h.hi, h.gain, v.order]))
            .collect::<Vec<_>>();
        let mut out = json!({"trials":self.trials,"neutral":self.neutral,"better":self.better,
            "shorter":self.shorter,"kept":self.selected.len(),"saved":saved,"expanded":self.expanded});
        if !cuts.is_empty() {
            out["wins"] = json!(cuts);
        }
        out
    }
}
fn repair(p: &Program, c: &Config, windows: &[Interval]) -> Result<Repair, String> {
    let trace = Trace::new(p)?
        .with_late_exports(true)
        .with_forks(true)
        .with_delay(c.stream.delay as u8)
        .with_alias_slots((c.stream.mask >> 49) & 15);
    let mut candidates = vec![];
    let mut out = Repair {
        trials: 0,
        neutral: 0,
        better: 0,
        shorter: 0,
        selected: vec![],
        expanded: 0,
    };
    for &iv in windows {
        let mut cfg = c.stream.options(iv.order).cfg;
        cfg.jitter = 19;
        cfg.pressure = 60;
        cfg.extra = if c.align_order == 3 { -1 } else { 0 };
        let Some(f) = trace.extract_with(iv.a, iv.b, cfg.mode) else {
            continue;
        };
        out.trials += 1;
        let (hit, stats) = solve(&f, cfg)?;
        out.expanded += stats.expanded;
        let Some(h) = hit else { continue };
        let saved = (h.hi - h.lo) as i32 - h.operations() as i32;
        out.shorter += usize::from(saved > 0);
        out.neutral += usize::from(h.gain == 0);
        out.better += usize::from(h.gain > 0);
        if h.gain > 0
            || h.gain == 0
                && match c.align_order {
                    0 => saved >= 0,
                    1 => true,
                    2 => saved > 0,
                    _ => false,
                }
        {
            candidates.push((h, iv, saved));
        }
    }
    candidates.sort_unstable_by_key(|(h, iv, saved)| Reverse((h.gain, *saved, *iv)));
    let mut occupied = vec![false; p.ops.len()];
    for (hit, iv, _) in candidates {
        if !occupied[hit.lo..hit.hi].iter().any(|&v| v) {
            occupied[hit.lo..hit.hi].fill(true);
            out.selected.push((hit, iv));
        }
    }
    Ok(out)
}
pub(super) fn run(p: &Program, c: &Config, seed: u64) -> Result<Journey, String> {
    let mut log = Journey::default();
    let mut stages = vec![];
    let mut q = p.clone();
    let baseline = p.score();
    for pass in 0..c.align_cycles {
        let draw = if pass == 0 {
            seed
        } else {
            scramble(seed ^ ((pass as u64) << 48))
        };
        let (candidate, plans) = prepare(&q, c, draw)?;
        let (changed, switched, windows) = plan(
            &signatures(&q)?,
            &signatures(&candidate)?,
            draw,
            c.align_probe,
        );
        let mut row = json!({"seed":draw,"lines":plans.len(),"changed":changed,"switched":switched,"windows":windows.len()});
        log.visited += 1;
        if !c.align_shadow && candidate != q {
            q = candidate;
            row["assembly"] = log.append(
                &q,
                format!(
                    "Pack {} reverse line schedules at seed {seed}, pass {}.",
                    plans.len(),
                    pass + 1
                ),
            )?;
        }
        if q.score() < baseline {
            row["line_wins"] = json!(plans);
            stages.push(row);
            break;
        }
        if !windows.is_empty() {
            let answers = repair(&q, c, &windows)?;
            log.tried += answers.trials as u64;
            row["repairs"] = answers.summary();
            if !answers.selected.is_empty() {
                let next = apply(&q, answers.selected.iter().map(|(h, _)| h).collect())?;
                if next != q {
                    q = next;
                    row["patched"]=log.append(&q,format!("Reschedule {} regions with changed raw demands at seed {seed}, pass {}.",answers.selected.len(),pass+1))?;
                }
            }
        }
        if c.align_flow > 0 && q.score() == baseline {
            let gain = sutro16::flow::improve(&mut q, 1, 31, c.align_flow)?.savings;
            if gain > 0 {
                row["flow"] = log.append(
                    &q,
                    format!(
                        "Exchange tier assignments after the line edits at seed {seed}, pass {}.",
                        pass + 1
                    ),
                )?;
            }
        }
        stages.push(row);
        if q.score() < baseline {
            break;
        }
    }
    log.summary = json!(stages);
    if log.frames.last().map_or(p, |a| &a.0) != &q {
        return Err("untracked state after a line probe".into());
    }
    Ok(log)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Program {
        Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap()
    }
    #[test]
    fn affected_windows_exclude_unrelated_products() {
        let sig = signatures(&seed()).unwrap();
        assert_eq!(plan(&sig, &sig, 12, 100), (0, 0, vec![]));
        let mut other = sig.clone();
        other[91][0].tier += 1;
        other[130][1].reads += 1;
        let (changed, switched, probes) = plan(&sig, &other, 13, 16);
        assert_eq!((changed, switched, probes.len()), (2, 0, 16));
        for v in probes {
            assert!((v.a..v.b).contains(&91) || (v.a..v.b).contains(&130));
        }
    }
    #[test]
    fn shadow_probes_cover_the_proposed_sites() {
        let q = seed();
        let mut c=super::super::super::parse("--parent a --align 1 --axis 3 --align-stage 16 --align-probe 12 --align-sweep 4 --align-take 180 --align-width 32 --align-gap 32 --align-span 32 --align-look 7 --walk-span 0 --beam 80 --ablate".split_whitespace().map(str::to_owned)).unwrap();
        let x = run(&q, &c, 49581).unwrap();
        c.align_shadow = true;
        let y = run(&q, &c, 49581).unwrap();
        for field in ["lines", "changed", "switched", "windows"] {
            assert_eq!(x.summary[0][field], y.summary[0][field]);
        }
        assert!(x.summary[0]["changed"].as_u64().unwrap() > 0);
        assert!(x.summary[0]["assembly"].is_array());
        assert!(y.summary[0]["assembly"].is_null());
        for (frame, _) in x.frames.iter().chain(&y.frames) {
            assert!(frame.verify().unwrap() <= q.score());
            frame.addresses().unwrap();
        }
    }
}
