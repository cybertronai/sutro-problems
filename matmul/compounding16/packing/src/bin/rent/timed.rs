//! Movable product and addition times, with the original order of events of each
//! output preserved. Each extra time is a private slot for exactly one
//! operation. An addition takes two intervals and produces one. When a
//! product moves, both of its raw input trees must provide its operands
//! at the new time. Optionally pair it with the following addition.
//!
//! Each candidate is a replacement [start, end) at one tier. Its origin
//! v remains the column owner even when it moves to a private time. The
//! baseline route always exists. At an integral solution each owner has
//! one birth and one consumer. Equality of incoming and outgoing counts
//! reduces to ordinary induction through this acyclic computation.
use super::*;
use sutro16::Op;

pub(super) use sutro_pack::clock::motion::{expand_spaced, Motion};

impl Columns {
    /// Starting from the allowed fixed-time routes, expand both endpoints.
    /// The last reduction has exactly one route to the exit per birth.
    pub(super) fn enable_motion(
        &mut self,
        model: &mut ColProblem,
        live: &[Life],
        extra: &[Vec<usize>],
        coupled: bool,
        blocks: bool,
        carry: bool,
        p: &Program,
    ) -> Result<(), String> {
        self.ports = vec![None; extra.len()];
        for (orig, slots) in extra.iter().enumerate() {
            for &t in slots {
                if p.ops[orig - 1].code == Code::Mul {
                    self.ports[t] = Some([
                        (self.offset, model.add_row(0..=0)),
                        (self.offset + 1, model.add_row(0..=0)),
                    ]);
                    self.offset += 2;
                    continue;
                }
                if self.shift[orig].is_none() || self.shift[t].is_some() {
                    return Err("invalid addition choice".into());
                }
                self.shift[t] = Some((self.offset, model.add_row(0..=0)));
                self.offset += 1;
            }
        }
        if blocks {
            self.birth = self.routes.iter().map(|&(v, _)| live[v].0).collect();
            self.blocks.graphs =
                sutro_pack::clock::reductions_spaced(p, live, extra, carry, self.blocks.stride())?;
            self.blocks
                .graphs
                .retain(|d| d.events.iter().any(|e| e.choices.len() > 1));
            return Ok(());
        }
        if carry {
            self.tie = vec![None; extra.len()];
            for t in 0..extra.len() {
                if self.ports[t].is_none() {
                    continue;
                }
                if self.shift[t + 1].is_none() {
                    return Err("missing paired addition".into());
                }
                let row = model.add_row(0..=0);
                self.tie[t] = Some((self.offset, row, 1.));
                self.tie[t + 1] = Some((self.offset, row, -1.));
                self.offset += 1;
            }
        }
        if coupled {
            // At a fractional addition time of mass q, a single operand
            // could otherwise supply both reads. Each *distinct* producer
            // can contribute at most q. This is automatic on every integral
            // schedule, so it only strengthens the relaxation.
            self.incidence = vec![vec![]; extra.len()];
            for &(v, b) in &self.routes {
                if live[v].2 == 0 || v < 512 || p.ops[v - 512].code == Code::Copy {
                    continue;
                }
                for &t in &extra[b] {
                    self.incidence[t].push((v, self.offset, model.add_row(..=0)));
                    self.offset += 1;
                }
            }
        }
        self.birth = self.routes.iter().map(|&(v, _)| live[v].0).collect();
        for r in 0..self.standard {
            let (v, stop) = self.routes[r];
            let (a, _, w) = live[v];
            if v < 512
                || p.ops[v - 512].code == Code::Copy
                || w == 0
                || (extra[a].is_empty() && extra[stop].is_empty())
            {
                continue;
            }
            // A read of an input is never an operand of an addition.
            if w != 1 {
                return Err("movable non-partial".into());
            }
            for start in std::iter::once(a).chain(extra[a].iter().copied()) {
                for end in std::iter::once(stop).chain(extra[stop].iter().copied()) {
                    if start == a && end == stop {
                        continue;
                    }
                    if start >= end {
                        if carry {
                            continue;
                        }
                        return Err("addition order changed".into());
                    }
                    // If both ends move as a pair the link rows enforce
                    // the same selected alternative. Exclude impossible
                    // cross-pair routes to strengthen the fractional model.
                    if carry
                        && p.ops[v - 512].code == Code::Mul
                        && !extra[a].is_empty()
                        && !extra[stop].is_empty()
                        && extra[a][0] + 1 == extra[stop][0]
                        && (start == a || end != start + 1)
                    {
                        continue;
                    }
                    self.routes.push((v, end));
                    self.birth.push(start);
                    self.used.push(0);
                }
            }
        }
        self.standard = self.routes.len();
        Ok(())
    }

    /// Relabel moved births and wire their two consumers before removing
    /// unused slots. Occupied slots receive exactly two operand suppliers.
    pub(super) fn assemble_sums(
        &self,
        p: &Program,
        child: &mut Program,
        live: &[Life],
        births: &[usize],
        ends: &[usize],
    ) -> Result<(), String> {
        let mut sources = vec![vec![]; self.shift.len()];
        let mut owner = vec![None; self.shift.len()];
        let mut rename = (0..live.len()).collect::<Vec<_>>();
        for v in 512..live.len() {
            let (a, _, w) = live[v];
            if w == 0 || p.ops[v - 512].code == Code::Copy {
                continue;
            }
            let start = births[v];
            let product = p.ops[v - 512].code == Code::Mul;
            if !product && (self.shift[start].is_none() || owner[start].replace(v).is_some()) {
                return Err("conflicting addition starts".into());
            }
            if start != a {
                let to = start + 511;
                if child.tiers[to] != 0 || live[to].2 != 0 {
                    return Err("occupied private time".into());
                }
                if product {
                    if self.ports[start].is_none() {
                        return Err("unknown product shift".into());
                    }
                    child.ops[start - 1] = p.ops[a - 1];
                }
                rename[v] = to;
                child.tiers[to] = std::mem::take(&mut child.tiers[v]);
                child.ops[a - 1] = Op {
                    code: Code::Copy,
                    a: 0,
                    b: 0,
                };
            }
        }
        for (v, &stop) in ends.iter().enumerate() {
            if live[v].2 > 0 && self.shift[stop].is_some() {
                if births[v] >= stop {
                    return Err("noncausal addition".into());
                }
                sources[stop].push(rename[v]);
            }
        }
        for (t, row) in sources.into_iter().enumerate() {
            let Some(v) = owner[t] else {
                if !row.is_empty() {
                    return Err("unscheduled addition has inputs".into());
                }
                continue;
            };
            if row.len() != 2 {
                return Err("wrong addition arity".into());
            }
            let old = p.ops[v - 512];
            let (mut a, mut b) = (row[0], row[1]);
            if a == rename[old.b] || b == rename[old.a] {
                std::mem::swap(&mut a, &mut b)
            }
            child.ops[t - 1] = Op {
                code: Code::Add,
                a,
                b,
            };
        }
        for v in &mut child.outputs {
            *v = rename[*v];
        }
        Ok(())
    }
}

/// Signed symmetric difference of old and proposed reservations. When
/// disjoint, emit both entire intervals. Otherwise keep just the ends.
pub(super) fn changes(
    z: usize,
    a: usize,
    b: usize,
    k: usize,
    start: usize,
    end: usize,
) -> [(usize, usize, usize, f64); 2] {
    if z != k || b <= start || end <= a {
        return [(k, start, end, 1.), (z, a, b, -1.)];
    }
    [
        (
            z,
            a.min(start),
            a.max(start),
            if a < start { -1. } else { 1. },
        ),
        (z, b.min(end), b.max(end), if b < end { 1. } else { -1. }),
    ]
}

#[cfg(test)]
mod tests {
    #[test]
    fn signed_segments_never_overlap() {
        for a in 0..8 {
            for b in a + 1..9 {
                for start in 0..8 {
                    for end in start..9 {
                        for k in 0..=2 {
                            let parts = super::changes(1, a, b, k, start, end);
                            for z in 0..=2 {
                                for t in 0..9 {
                                    let mut count = 0;
                                    let mut sum = 0;
                                    for (u, l, h, d) in parts {
                                        if u == z && (l..h).contains(&t) {
                                            count += 1;
                                            sum += d as i32
                                        }
                                    }
                                    assert!(count <= 1);
                                    assert_eq!(
                                        sum,
                                        (k == z && (start..end).contains(&t)) as i32
                                            - (z == 1 && (a..b).contains(&t)) as i32
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
