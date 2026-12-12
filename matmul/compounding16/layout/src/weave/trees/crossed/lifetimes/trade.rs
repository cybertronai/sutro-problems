//! A rotation sends each product to the following product's input
//! reservation. Its timing window can also follow that reservation.
//! On two independent captures the permutation consists of two disjoint
//! transpositions. The other input of every product keeps its identity.
use super::{contract::Request, Problem, Removal, N};

#[derive(Clone, Copy, Debug)]
pub(super) struct Trade {
    terms: [usize; 4],
    // Zero for an old predecessor, 1 or 2 for a replacement capture.
    pub aim: [u8; 4],
    pub role: u8,
    pub peer: usize,
    pub parallel: bool,
    pub carry: bool,
    pub firm: bool,
}

impl Trade {
    pub fn terms(&self) -> &[usize] {
        &self.terms[..self.terms.iter().position(|&id| id == 0).unwrap_or(4)]
    }
    pub fn clock(&self, v: usize) -> usize {
        if self.carry {
            if let Some(i) = self.terms().iter().position(|&id| id == v) {
                let j = if self.parallel {
                    i ^ 1
                } else {
                    (i + 1) % self.terms().len()
                };
                return self.terms[j];
            }
        }
        v
    }
    pub fn target(&self, v: usize) -> Option<u8> {
        let i = self.terms().iter().position(|&id| id == v)?;
        if self.parallel && i / 2 + 1 != self.role as usize {
            return None;
        }
        Some(self.aim[i])
    }
}

/// A common raw predecessor exists at both old product sites. Require
/// the other input's original definition to precede the new site.
struct Group<'a> {
    p: &'a Problem,
    uses: &'a [Vec<usize>],
    request: Request,
    copy: usize,
    peer: usize,
}

impl Group<'_> {
    fn permitted(&self, from: usize, to: usize) -> bool {
        let op = self.p.trace.p.ops[from - N];
        let other = if self.p.groups.tags[op.a] == self.p.groups.tags[self.copy] {
            op.b
        } else {
            op.a
        };
        self.p.groups.lives[other].0 + N <= to
    }

    /// Keep a unique cyclic orientation by starting at the lowest
    /// numbered selected reader of the first capture.
    fn extend(&self, terms: &mut [usize; 4], at: usize, emit: &mut impl FnMut([usize; 4])) {
        if at == self.request.ring {
            let from_peer = terms[..at].iter().any(|v| self.uses[self.peer].contains(v));
            if from_peer && self.permitted(terms[at - 1], terms[0]) {
                emit(*terms);
            }
            return;
        }
        for u in [self.copy, self.peer] {
            if at == 0 && u != self.copy {
                continue;
            }
            for &v in &self.uses[u] {
                if at > 0 && (u == self.copy && v < terms[0] || !self.permitted(terms[at - 1], v)) {
                    continue;
                }
                if terms[..at]
                    .iter()
                    .any(|&old| old == v || old.abs_diff(v) > self.request.trade)
                {
                    continue;
                }
                terms[at] = v;
                self.extend(terms, at + 1, emit);
                terms[at] = 0;
            }
        }
    }
}

pub(super) fn exchange(
    p: &Problem,
    uses: &[Vec<usize>],
    request: Request,
    a: Removal,
    b: Option<Removal>,
    mut offer: impl FnMut(Removal, Option<Removal>),
) {
    if request.trade == 0 {
        offer(a, b);
        return;
    }
    let parallel = request.gap > 0 && !(request.fork || request.siblings);
    let peer = b.filter(|_| !parallel).map_or(a.parent, |r| r.copy);
    let first = Group {
        p,
        uses,
        request,
        copy: a.copy,
        peer,
    };
    let mut call = |terms, aim| {
        if request.terms.is_some_and(|ids| terms != ids) {
            return;
        }
        let route = Trade {
            terms,
            aim,
            parallel,
            peer,
            role: 1,
            carry: request.carry,
            firm: request.firm,
        };
        let mut left = a;
        left.trade = Some(route);
        let mut right = b;
        if let Some(r) = &mut right {
            r.trade = Some(Trade {
                role: 2,
                peer: if parallel { r.parent } else { a.copy },
                ..route
            });
        }
        offer(left, right);
    };
    first.extend(&mut [0; 4], 0, &mut |terms| {
        if parallel {
            let r = b.unwrap();
            let second = Group {
                copy: r.copy,
                peer: r.parent,
                ..first
            };
            second.extend(&mut [0; 4], 0, &mut |other| {
                if !terms[..2].iter().any(|v| other.contains(v)) {
                    call([terms[0], terms[1], other[0], other[1]], [0, 1, 0, 2]);
                }
            });
        } else {
            let mut aim = [0; 4];
            for (i, dst) in aim.iter_mut().enumerate().take(request.ring) {
                let next = terms[(i + 1) % request.ring];
                *dst = if uses[a.copy].contains(&next) {
                    1
                } else if b.is_some() {
                    2
                } else {
                    0
                };
            }
            call(terms, aim);
        }
    });
}
