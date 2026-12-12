//! Deliberately retain a specified loss on a row, column or contraction
//! exchange. After choosing its priced switches, find zero-price
//! dependencies that can create new nearby shared operands. Excluding
//! the already charged endpoints before elimination avoids proposing
//! free completions which conflict with the original choice.
use super::{collect, mix, Options, Search, Switch, System};
use crate::parity::{
    self, projection, switches::Labels, Counts, ResultProgram, AFTER, BEFORE, COLUMNS, INNER,
    LINKS, NEUTRAL, PROJECT, ROWS,
};
use crate::{Config, Trace};
use std::cmp::Reverse;
use std::collections::BTreeSet;
pub mod force;
pub mod high;
pub mod lift;
pub mod repair;

#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Desired actual bill increase. Strict decreases pass the final filter.
    pub debt: usize,
    /// Number of priced representatives passed to the projection.
    pub roots: usize,
    /// Number of candidates given to physical validation.
    pub attempts: usize,
    /// Include nonzero capacity defects and repair them before accepting.
    pub deficits: bool,
    /// Extend each representative with a completion from free dependencies.
    pub complete: bool,
    /// Keep the endpoints of priced switches out of the free basis.
    pub protect: bool,
    /// Optional product rank. Prefer new link sites near this point.
    pub target: Option<usize>,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            debt: 1,
            roots: 12,
            attempts: 4,
            deficits: false,
            complete: true,
            protect: true,
            target: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Contact {
    /// 0 or 1 for the newly shared left or right input, 2 for an output.
    pub kind: usize,
    /// Product ranks in the original order, both inclusive.
    pub pair: [usize; 2],
    pub weight: usize,
}
pub struct Variant {
    pub change: ResultProgram,
    pub contacts: Vec<Contact>,
    pub nominal: i32,
    pub defects: usize,
}

#[derive(Default)]
pub struct Observations {
    pub recovery: repair::Counts,
    pub search: Counts,
    pub retained_bases: usize,
    pub eligible: usize,
    pub extended: usize,
    pub projected: usize,
    pub equal_or_cheaper: usize,
}

fn dependencies(all: &[Switch], fixed: &[Switch], seed: u64) -> projection::Free {
    let mut basis = System::default();
    let mut free = projection::Free::default();
    let mut candidates: Vec<Switch> = all
        .iter()
        .copied()
        .filter(|&s| {
            s.safe()
                && (s.cut == 0 && s.reverse || !fixed.iter().any(|&v| !v.safe() && s.common(v)))
        })
        .collect();
    candidates.sort_unstable_by_key(|s| (s.bits.weight(), mix(s.key() ^ seed)));
    for s in candidates {
        if let Some(used) = basis.insert(s) {
            let mut dependency = vec![s];
            basis.complete(used, &mut dependency);
            free.add(dependency);
        }
    }
    free
}

/// Compute a small set of validated variants for one parity pair. This
/// search is separate from the ordinary best-gain ranking. The result
/// is ordered by direct savings and the weight of the projected links.
pub fn menu(
    t: &Trace<'_>,
    id: usize,
    c: Options,
    request: Request,
) -> Result<(Vec<Variant>, Observations), String> {
    alternatives(t, id, c, request, None)
}

/// Retain a line exchange with provisional capacity violations. Apply
/// the order DP before testing the price allowance. In this mode a
/// returned schedule can have any price up to the requested debt.
pub fn overdraw(
    t: &Trace<'_>,
    id: usize,
    c: Options,
    request: Request,
    settings: repair::Settings,
) -> Result<(Vec<Variant>, Observations), String> {
    settings.check()?;
    alternatives(t, id, c, request, Some(settings))
}

fn alternatives(
    t: &Trace<'_>,
    id: usize,
    c: Options,
    request: Request,
    recovery: Option<repair::Settings>,
) -> Result<(Vec<Variant>, Observations), String> {
    if id >= 768
        || id / 16 % 16 >= id % 16
        || c.mask & [ROWS, COLUMNS, INNER][id / 256] == 0
        || c.mask & (AFTER | BEFORE) == 0
        || !(1..=32).contains(&c.width)
        || c.mask & (parity::ROUTING | parity::ORBIT | parity::FUSE | parity::DIRECT | parity::PACK)
            != 0
        || !(0..=32).contains(&c.slack)
        || !(1..=8).contains(&c.steps)
        || c.cap == 0
        || request.roots == 0
        || request.attempts == 0
        || request.debt > 8
        || request.target.is_some_and(|x| x >= t.mul.len())
    {
        return Err("invalid charged line request".into());
    }
    let debt = request.debt as i32;
    let mut stats = Observations::default();
    let mut results = Vec::new();
    let c = Options {
        mask: (c.mask | LINKS) & !(parity::FOCUS | parity::SETTLE | NEUTRAL | PROJECT),
        cfg: Config {
            extra: debt,
            ..c.cfg
        },
        ..c
    };
    let mut links = projection::Targets::new(t, id, c);
    if links.0.is_empty() {
        return Ok((results, stats));
    }
    if let Some(at) = request.target {
        for v in &mut links.0 {
            let [a, b] = v.rank;
            let d = a.abs_diff(at).min(b.abs_diff(at));
            if d <= 2 * c.width {
                v.weight *= 8;
            }
        }
    }
    let source = Options {
        // Keep candidates with no link yet. A free completion can create
        // one. A large internal cap avoids pruning losses behind ties.
        mask: (c.mask & !LINKS)
            | if recovery.is_some() {
                parity::DEFICIT
            } else if debt == 0 {
                NEUTRAL
            } else {
                0
            },
        cap: 1024,
        ..c
    };
    let labels = Labels::new(t, source.mask);
    let list = labels.choices(t, source, id);
    let forests = labels.forests(t, source, id);
    stats.search.pairs += 1;
    let mut roots = collect(t, id, source, list.clone(), &forests, &mut stats.search);
    stats.retained_bases = roots.len();
    if let Some(r) = recovery {
        roots.retain(|p| !p.bad.is_empty() && p.gain >= r.gain);
    } else {
        roots.retain(|p| {
            p.gain == -debt || request.deficits && !p.bad.is_empty() && p.gain >= -debt - c.slack
        });
        if !request.deficits {
            roots.retain(|p| p.bad.is_empty());
        }
    }
    stats.eligible = roots.len();
    let priority = |p: &parity::Plan| {
        if let Some(r) = recovery {
            let over = p.bad.iter().map(|(a, b, _)| b - a).sum::<usize>();
            (over + 4 * p.bad.len()).saturating_sub(p.gain.max(0) as usize * r.displacement)
        } else {
            p.gain.abs_diff(-debt) as usize
        }
    };
    roots.sort_unstable_by_key(|p| {
        let active = projection::mask(&p.switches);
        (
            priority(p),
            p.bad.len(),
            Reverse(links.score(active)),
            mix(p.key ^ c.cfg.seed.rotate_left(21)),
        )
    });
    let mut q = Search {
        t,
        id,
        c: Options {
            cap: usize::MAX,
            ..c
        },
        n: &mut stats.search,
        system: Default::default(),
        candidates: vec![],
        seen: BTreeSet::new(),
        links,
    };
    for p in roots.into_iter().take(request.roots) {
        if request.complete {
            let avoid = if request.protect {
                &p.switches[..]
            } else {
                &[][..]
            };
            let free = dependencies(&list, avoid, p.key ^ c.cfg.seed);
            for s in free.combinations(&q.links, c, &p.switches) {
                stats.extended += 1;
                q.admit(s);
            }
        }
        q.admit(p.switches);
    }
    stats.projected = q.candidates.len();
    if let Some(r) = recovery {
        q.candidates
            .retain(|p| !p.bad.is_empty() && p.gain >= r.gain);
    }
    q.candidates
        .sort_unstable_by_key(|p| (priority(p), p.bad.len(), Reverse(p.key)));
    for p in q.candidates.into_iter().take(request.attempts) {
        if results.len() >= c.cap {
            break;
        }
        let active = projection::mask(&p.switches);
        let mut contacts: Vec<Contact> = q
            .links
            .0
            .iter()
            .filter(|s| s.crosses(active))
            .map(|s| Contact {
                kind: s.kind,
                pair: s.rank,
                weight: s.weight,
            })
            .collect();
        contacts.sort_unstable_by_key(|s| (Reverse(s.weight), s.pair, s.kind));
        let accepted = if let Some(r) = recovery {
            repair::recover(
                t,
                &p,
                c,
                r,
                t.p.score() + request.debt,
                &mut contacts,
                &mut stats.recovery,
            )?
        } else {
            p.test(t, c, debt, q.n, None)?
        };
        let Some(change) = accepted else { continue };
        stats.equal_or_cheaper += usize::from(change.gain >= 0);
        if recovery.is_none() && change.gain <= 0 && change.gain != -debt {
            continue;
        }
        if t.p.score() as i32 - change.program.verify()? as i32 != change.gain {
            return Err("charged projection emitted a different bill".into());
        }
        results.push(Variant {
            change,
            contacts,
            nominal: p.gain,
            defects: p.bad.len(),
        });
    }
    results.sort_by_key(|v| Reverse((v.change.gain, v.change.key)));
    Ok((results, stats))
}

#[cfg(test)]
mod tests;
