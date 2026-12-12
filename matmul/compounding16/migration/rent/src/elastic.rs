//! An affected raw value chooses one tier and one last-use region.
//! A region may be far from its previous retirement. An unchanged read
//! outside the windows sets a mandatory lower bound on that retirement.
//!
//! Once the reader edges and tier are integral, exactly one endpoint
//! remains possible. The joint endpoint/tier variables can therefore be
//! continuous. Each contributes a normal interval outside the changing
//! windows, and conditional nodes to the local path covers at both ends.
use crate::{model::Event, order::Order, paths::Paths, Bounds, Life};
use highs::{Col, RowProblem};
use sutro16::{Code, Program};

pub fn mandatory(p: &Program, windows: &[Bounds]) -> Vec<usize> {
    let mut end = vec![0; p.tiers.len()];
    for (i, op) in p.ops.iter().enumerate() {
        if windows.iter().any(|&(lo, hi)| (lo..hi).contains(&i)) {
            continue;
        }
        end[op.a] = i + 1;
        if op.code != Code::Copy {
            end[op.b] = i + 1;
        }
    }
    end
}

struct Terminal {
    at: usize,
    tiers: Vec<(usize, Col)>,
}

pub struct Alias<'a> {
    pub v: usize,
    pub a: usize,
    pub end: usize,
    pub original: usize,
    pub reward: f64,
    pub old: usize,
    pub menu: &'a [(usize, Col)],
}
impl Alias<'_> {
    pub fn add(
        self,
        db: &mut RowProblem,
        paths: &mut [(Bounds, Paths)],
        events: &mut [Vec<Event>],
    ) -> usize {
        let Self {
            v,
            a,
            end,
            original,
            reward,
            old,
            menu,
        } = self;
        let keep = db.add_column(0., 0..=1);
        let mut tiers = vec![(old, keep)];
        tiers.extend_from_slice(menu);
        let mut live = tiers.iter().map(|&(_, col)| (col, 1.)).collect::<Vec<_>>();
        let idle = paths
            .iter()
            .flat_map(|(_, p)| &p.bindings.disabled)
            .find(|&&(id, _)| id == v);
        if let Some(&(_, col)) = idle {
            if end != 0 {
                db.add_row(0..=0, [(col, 1.)]);
            }
            live.push((col, 1.));
        }
        db.add_row(1..=1, live);
        let original = paths
            .iter()
            .find(|((lo, hi), _)| *lo < original && original <= *hi)
            .map_or(original, |((_, hi), _)| *hi);
        let arms = |db: &mut RowProblem, at: usize| {
            let charge = if at == original { 0. } else { -reward };
            tiers
                .iter()
                .map(|&(z, _)| (z, db.add_column(charge, 0..=1)))
                .collect::<Vec<_>>()
        };
        let mut ends = vec![];
        if end != 0 {
            ends.push(Terminal {
                at: end,
                tiers: arms(db, end),
            });
        }
        let mut optional = vec![];
        for ((_, hi), path) in paths.iter() {
            let Some(edges) = path.bindings.optional.get(v) else {
                continue;
            };
            if edges.is_empty() || *hi < end {
                continue;
            }
            let last = Terminal {
                at: *hi,
                tiers: arms(db, *hi),
            };
            // A selected terminal needs at least one selected read there.
            db.add_row(
                ..=0,
                last.tiers
                    .iter()
                    .map(|&(_, x)| (x, 1.))
                    .chain(edges.iter().map(|&(_, x)| (x, -1.))),
            );
            optional.push((ends.len(), edges));
            ends.push(last);
        }
        for (i, &(_, col)) in tiers.iter().enumerate() {
            db.add_row(
                0..=0,
                ends.iter().map(|s| (s.tiers[i].1, 1.)).chain([(col, -1.)]),
            );
        }
        for (k, edges) in optional {
            // No read may occur after the chosen retirement.
            for &(_, edge) in edges {
                db.add_row(
                    ..=0,
                    std::iter::once((edge, 1.)).chain(
                        ends[k..]
                            .iter()
                            .flat_map(|x| x.tiers.iter().map(|&(_, c)| (c, -1.))),
                    ),
                );
            }
        }
        for last in &ends {
            occupy(paths, events, v, a, last.at, &last.tiers);
        }
        ends.len()
    }
}

/// Charge a conditional interval whose birth and retirement may be
/// in distinct order windows. The exterior includes both boundary cuts.
pub fn occupy(
    paths: &mut [(Bounds, Paths)],
    events: &mut [Vec<Event>],
    v: usize,
    a: usize,
    b: usize,
    tiers: &[(usize, Col)],
) {
    debug_assert!(a <= b);
    let mut cursor = a;
    let charge = |events: &mut [Vec<Event>], x: usize, y: usize| {
        if x >= y {
            return;
        }
        for &(z, col) in tiers {
            events[z].push(Event {
                t: x,
                col,
                delta: 1.,
            });
            events[z].push(Event {
                t: y,
                col,
                delta: -1.,
            });
        }
    };
    let life: Life = (a, b, 0);
    for (window, path) in paths.iter_mut() {
        if !Order::touches(*window, life) {
            continue;
        }
        charge(events, cursor, window.0 + 1);
        path.conditional(v, a, b, tiers.to_vec());
        cursor = window.1;
    }
    charge(events, cursor, b);
}
