//! Retry captures whose readers briefly change their input supply during
//! a walk. Observation consumes no random draws from the walk itself.
//! Except on a strict gain the trajectory keeps its original endpoint.
use super::{
    crossed::lifetimes::contract::{self, Request},
    joint, mix,
    trial::{self, Options},
    Problem,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use sutro16::{Code, Program};
use sutro_fragment::walk;

#[derive(Clone, Copy, Debug, Default)]
struct Reader {
    input: usize,
    rank: usize,
    begin: usize,
    end: usize,
    count: usize,
    fee: usize,
}
impl Reader {
    /// Product ranks ignore insertions of unrelated arithmetic and copies.
    fn origins(p: &Program) -> Result<Vec<Self>, String> {
        let tags = p.tags()?;
        let lives = p.lives();
        let mut rank = vec![0usize; p.ops.len() + 2];
        for (i, op) in p.ops.iter().enumerate() {
            rank[i + 1] = rank[i] + usize::from(op.code == Code::Mul);
        }
        let mut origins = vec![Self::default(); 8192];
        for (t, op) in p.ops.iter().enumerate() {
            if op.code != Code::Mul {
                continue;
            }
            let key = tags[t + 512];
            let term = (key >> 16) as usize * 16 + key.trailing_zeros() as usize;
            for input in [op.a, op.b] {
                let side = ((tags[input] >> 8) & 1) as usize;
                let (begin, end, count) = lives[input];
                origins[term * 2 + side] = Self {
                    input,
                    rank: rank[t],
                    begin: rank[begin],
                    end: rank[end],
                    count,
                    fee: p.tiers[input],
                };
            }
        }
        Ok(origins)
    }
    fn distance(self, other: Self) -> usize {
        4 * usize::from(self.rank != other.rank)
            + 8 * usize::from(self.begin != other.begin)
            + 8 * usize::from(self.end != other.end)
            + 5 * usize::from(self.count != other.count)
            + 9 * usize::from(self.fee != other.fee)
    }
    fn weight(self, prev: Self, next: Self) -> usize {
        let a = self.distance(prev);
        let b = self.distance(next);
        if a == 0 && b == 0 {
            return 0;
        }
        let temporary = a.min(b);
        let restored = usize::from(prev.distance(next) == 0);
        let rise = self.fee.saturating_sub(prev.fee.max(next.fee));
        a + b + 3 * temporary + 16 * restored + 8 * rise
    }
}

fn selected(p: &Program, request: Request) -> Vec<bool> {
    if request.fold_gap > 0 {
        return contract::fold_captures(p, request.fold_gap);
    }
    let mut keep = vec![request.gap == 0 || !request.fork && !request.siblings; p.tiers.len()];
    let mut last = vec![0; p.tiers.len()];
    for (i, op) in p.ops.iter().enumerate().rev() {
        if op.code != Code::Copy {
            continue;
        }
        let v = i + 512;
        if request.fork && v - op.a <= request.gap {
            keep[op.a] = true;
        }
        if request.siblings {
            let w = last[op.a];
            if w != 0 && w - v <= request.gap {
                keep[v] = true;
            }
            last[op.a] = v;
        }
    }
    keep
}

struct Site {
    frame: usize,
    copy: usize,
    input: usize,
    priority: usize,
    tie: u64,
}

fn rank(frames: &[(usize, Program)], request: Request, seed: u64) -> Result<Vec<Site>, String> {
    let origins = frames
        .iter()
        .map(|(_, p)| Reader::origins(p))
        .collect::<Result<Vec<_>, _>>()?;
    let mut sites = Vec::new();
    for (t, triple) in origins.windows(3).enumerate() {
        let frame = t + 1;
        let p = &frames[frame].1;
        let mut weights = vec![0usize; p.tiers.len()];
        for (i, &here) in triple[1].iter().enumerate() {
            if (request.band[0]..request.band[1]).contains(&here.rank) {
                weights[here.input] += here.weight(triple[0][i], triple[2][i]);
            }
        }
        let tags = p.tags()?;
        let keep = selected(p, request);
        for v in (512..weights.len()).rev() {
            if weights[v] == 0 {
                continue;
            }
            let input = tags[v] as usize & 511;
            let priority = weights[v];
            let parent = p.ops[v - 512].a;
            // A capture with only copy readers inherits the evidence of
            // the branches that supply actual multiplications.
            if request.fork || request.siblings {
                weights[parent] = weights[parent].max(priority * 3 / 4);
            }
            if keep[v] {
                sites.push(Site {
                    frame,
                    copy: v,
                    input,
                    priority,
                    tie: mix(seed ^ ((v as u64) << 16) ^ frame as u64),
                });
            }
        }
    }
    sites.sort_unstable_by_key(|s| std::cmp::Reverse((s.priority, s.tie)));
    Ok(sites)
}

pub(super) fn search(
    p: &Program,
    c: &Options,
    policy: walk::Options,
    seed: u64,
) -> Result<(Program, Value), String> {
    let r = c.rectangles.as_ref().ok_or("missing capture settings")?;
    let (request, allocation) = r.contractions.ok_or("missing contraction settings")?;
    let mut frames = vec![(0, p.clone())];
    let (mut q, mut report) = walk::study::stream(p, policy, |round, v| {
        if v.score() == p.score() && v != &frames.last().unwrap().1 {
            frames.push((round, v.clone()));
        }
        Ok(())
    })?;
    if q.score() < p.score() {
        return Ok((q, report));
    }
    frames.push((usize::MAX, q.clone()));
    let sites = rank(&frames, request, seed)?;
    let mut seen = BTreeSet::new();
    let mut grouped = BTreeMap::new();
    for s in &sites {
        if seen.len() >= c.trail {
            break;
        }
        if seen.insert(s.input) {
            grouped.entry(s.frame).or_insert_with(Vec::new).push(s);
        }
    }
    let before = p.score();
    let mut proposals = 0usize;
    let mut feasible = 0usize;
    let mut ties = 0usize;
    let mut repaired = 0u64;
    let mut winner = Value::Null;
    let mut changed = 0usize;
    'frames: for (id, targets) in grouped {
        let (round, current) = &frames[id];
        let problem = Problem::new(current.clone())?;
        for site in targets {
            let mut keys = contract::candidates(
                &problem,
                Request {
                    carrier: Some(site.copy),
                    ..request
                },
            )?;
            trial::stream(site.tie, 751).shuffle(&mut keys);
            for (ordinal, key) in keys.into_iter().take(r.attempts).enumerate() {
                let split = mix(site.tie ^ ordinal as u64);
                let cfg = joint::Limits {
                    settings: c.pricing,
                    width: r.width,
                    budget: r.debt,
                    seed: if c.vary { split } else { 0 },
                    hold: true,
                    free: c.free,
                    sites: c.sites,
                };
                proposals += 1;
                let (candidate, settings) = key.search(&problem, cfg, r.motion, allocation)?;
                let Some(mut candidate) = candidate.filter(|v| v != current) else {
                    continue;
                };
                feasible += 1;
                let mut follow = Value::Null;
                if r.repay > 0 && candidate.score() >= before {
                    let options = Options {
                        steps: r.repay,
                        targets: c.post_targets,
                        ..c.clone()
                    };
                    (candidate, follow) = trial::bridge(current, candidate, &options, split)?;
                    repaired += follow["tested"].as_u64().unwrap();
                }
                if candidate.score() == before {
                    ties += 1;
                }
                if candidate.score() < before {
                    changed = settings["products"].as_u64().unwrap_or(0) as usize;
                    winner = json!({"round":round,"copy":site.copy,"input":site.input,"priority":site.priority,
                        "setup":settings,"repair":follow,"score":candidate.score()});
                    q = candidate;
                    break 'frames;
                }
            }
        }
    }
    report["trail"] = json!({"frames":frames.len()-2,"eligible":sites.len(),"targets":seen.len(),
        "proposals":proposals,"feasible":feasible,"ties":ties,"repairs":repaired,
        "changed":changed,"winner":winner});
    Ok((q, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signatures_ignore_definition_numbers_and_favor_reversals() {
        let a = Reader {
            input: 623,
            fee: 2,
            begin: 5,
            end: 8,
            count: 2,
            rank: 6,
        };
        let b = Reader { input: 999, ..a };
        assert_eq!(a.distance(b), 0);
        let expensive = Reader { fee: 3, ..a };
        assert!(expensive.weight(a, b) > expensive.weight(a, expensive));
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let origins = Reader::origins(&p).unwrap();
        assert_eq!(origins.len(), 8192);
        for pair in origins.chunks_exact(2) {
            assert_eq!(pair[0].rank, pair[1].rank);
            assert!(pair
                .iter()
                .all(|v| v.count > 0 && v.begin <= v.rank && v.rank < v.end));
        }
    }
}
