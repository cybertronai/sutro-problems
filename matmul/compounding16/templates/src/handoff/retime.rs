//! An addition whose other operand is already live can be pulled into
//! the region. Defer a different addition to pay for the change. The two
//! can share the same exterior instruction slot.
use super::{Context, Offer};
use crate::emit::{Edit, Retime};
use crate::trace::Tile;
use crate::{Slots, K, MAX, N};
use serde_json::json;
use sutro16::{Code, Program};

const EARLY: usize = 32768;
const LATE: usize = 65536;
const BOTH: usize = 131072;
const SAME: usize = 262144;
const TIERS: usize = 524288;
const BRANCH: usize = 1048576;
const LATER: usize = 2097152;

#[derive(Clone, Copy, Debug)]
struct Term {
    group: usize,
    value: usize,
    stop: usize,
    z: usize,
    /// Early moves can draw any older partial from this output. Its
    /// previous addition aliases this sibling. Late moves can instead
    /// combine with another value of the same output at its birth.
    branch: Option<(usize, usize)>,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Shift {
    early: Option<Term>,
    late: Option<Term>,
    at: usize,
}
impl Shift {
    fn same(self) -> bool {
        self.early
            .zip(self.late)
            .is_some_and(|(x, y)| x.group == y.group)
    }
    fn shared_op(self) -> bool {
        self.same() && self.early.unwrap().branch.is_none()
    }
    pub(super) fn patch(self, t: &mut Tile, p: &Program) {
        if let Some(a) = self.early {
            let g = &mut t.groups[a.group];
            g.from.push(a.value);
            t.lower += 1;
            if !self.same() {
                t.lower += a.z as i32 - g.dst as i32;
                g.dst = a.z as u8;
            }
        }
        if let Some(b) = self.late {
            let g = &mut t.groups[b.group];
            g.from.retain(|&v| v != b.value);
            t.lower += b.z as i32 - g.dst as i32 - 1;
            g.dst = b.z as u8;
        }
        t.parts.fill(0);
        let mut start = 0;
        for g in &mut t.groups {
            g.from.sort_unstable_by_key(|&u| (p.tiers[u], u));
            g.start = start;
            for (j, &v) in g.from.iter().enumerate() {
                t.parts[start + j] = p.tiers[v] as u8;
            }
            start += g.from.len() + g.mask.count_ones() as usize;
        }
        assert!(start <= MAX * 2);
    }
    pub(super) fn finish(self, e: &mut Edit, t: &Tile) {
        e.retime = Retime {
            skip: self
                .early
                .map(|x| (x.stop - 1, x.branch.map_or(t.groups[x.group].end, |b| b.0))),
            add: self.late.map(|x| {
                (
                    self.at - 1,
                    x.branch.map_or(t.groups[x.group].end, |b| b.0),
                    x.value,
                )
            }),
        };
        let details = |x: Term| [x.group, x.value, x.stop, x.z];
        e.details["shift"] = json!({"advance":self.early.map(details),"defer":self.late.map(details),"at":self.at,"same":self.same(),"sibling":self.early.and_then(|x|x.branch),"alternate":self.late.and_then(|x|x.branch)});
    }
}
fn fits(ctx: &Context<'_>, spans: &[(usize, usize, usize, i8)]) -> bool {
    let mut cuts = vec![];
    for &(a, b, _, _) in spans {
        cuts.extend([a, b]);
    }
    cuts.sort_unstable();
    cuts.dedup();
    for pair in cuts.windows(2) {
        let t = pair[0];
        let mut delta: Slots = [0; K];
        for &(a, b, z, change) in spans {
            if a <= t && t < b {
                delta[z] += change;
            }
        }
        if delta
            .iter()
            .enumerate()
            .any(|(z, &n)| n < 0 && !ctx.capacity.permits_many(z, t, pair[1], -n))
        {
            return false;
        }
    }
    true
}
fn price(ctx: &Context<'_>, t: &Tile, s: Shift, relocate: bool) -> Option<Offer> {
    let p = ctx.tr.p;
    let mut external = 0;
    let mut spans = vec![];
    let mut flips = vec![];
    let mut guard = s.at;
    if let Some(a) = s.early {
        let g = &t.groups[a.group];
        spans.push((t.hi, a.stop, p.tiers[a.value], 1));
        guard = guard.max(a.stop);
        if let Some((c, z)) = a.branch {
            let from = p.tiers[c];
            let born = ctx.tr.live[c].0;
            let end = ctx.tr.live[N + a.stop - 1].1;
            if relocate {
                if born <= t.hi || from == z {
                    return None;
                }
                external += from as i32;
                flips.push((c, z));
                spans.push((born, a.stop, from, 1));
                spans.push((born, a.stop, z, -1));
            } else {
                external += z as i32;
                if from != z {
                    guard = guard.max(end);
                    spans.push((a.stop, end, z, 1));
                    spans.push((a.stop, end, from, -1));
                }
            }
        } else if !s.same() {
            spans.push((t.hi, a.stop, g.dst as usize, 1));
            spans.push((t.hi, a.stop, a.z, -1));
            external += a.z as i32;
        }
    }
    if let Some(b) = s.late {
        let g = &t.groups[b.group];
        spans.push((t.hi, s.at, p.tiers[b.value], -1));
        if let Some((u, z)) = b.branch {
            if s.at != b.stop
                || s.early
                    .is_some_and(|x| ctx.tr.tags[x.value] >> 16 == ctx.tr.tags[u] >> 16)
            {
                return None;
            }
            external -= z as i32;
        } else {
            spans.push((t.hi, s.at, g.dst as usize, 1));
            spans.push((t.hi, s.at, b.z, -1));
            if !s.shared_op() {
                external -= g.dst as i32;
            }
        }
    }
    if !fits(ctx, &spans) {
        return None;
    }
    Some(Offer {
        retime: Some(s),
        guard,
        external,
        flips,
        changes: vec![],
    })
}
pub(super) fn append(ctx: &Context<'_>, t: &Tile, mask: usize, out: &mut Vec<Offer>) {
    let p = ctx.tr.p;
    let mut early = vec![];
    let mut late = vec![];
    let mut total = 0;
    for (i, g) in t.groups.iter().enumerate() {
        total += g.mask.count_ones() as usize + g.from.len();
        let stop = ctx.tr.live[g.end].1;
        let row = (ctx.tr.tags[g.end] >> 16) as usize;
        if mask & BRANCH != 0 {
            for &v in &ctx.sums[row] {
                if v >= N + t.lo {
                    break;
                }
                let at = ctx.tr.live[v].1;
                if at <= t.hi || at > p.ops.len() {
                    continue;
                }
                let op = p.ops[at - 1];
                let sibling = if op.a == v { op.b } else { op.a };
                if (N + t.lo..N + t.hi).contains(&sibling) || op.code != Code::Add {
                    continue;
                }
                early.push(Term {
                    group: i,
                    value: v,
                    stop: at,
                    z: g.dst as usize,
                    branch: Some((sibling, p.tiers[N + at - 1])),
                });
            }
        }
        for &v in &g.from {
            if mask & LATER != 0 {
                for &dst in &ctx.sums[row] {
                    let at = ctx.tr.live[dst].0 + 1;
                    if at <= t.hi + 1 || at > t.hi + 240 || p.tiers[dst] > 3 {
                        continue;
                    }
                    late.push(Term {
                        group: i,
                        value: v,
                        stop: at,
                        z: g.dst as usize,
                        branch: Some((dst, p.tiers[dst])),
                    });
                }
            }
            late.push(Term {
                group: i,
                value: v,
                stop,
                z: g.dst as usize,
                branch: None,
            });
        }
        if stop <= p.ops.len() {
            let op = p.ops[stop - 1];
            let u = if op.a == g.end { op.b } else { op.a };
            if op.code == Code::Add && u < N + t.lo {
                early.push(Term {
                    group: i,
                    value: u,
                    stop,
                    z: p.tiers[stop - 1 + N],
                    branch: None,
                });
            }
        }
    }
    let mut attempt = |a: Option<Term>, b: Option<Term>| {
        let at = a.into_iter().chain(b).map(|x| x.stop).min().unwrap();
        let same = a.zip(b).is_some_and(|(x, y)| x.group == y.group);
        if let Some(x) = a {
            let g = &t.groups[x.group];
            if !same
                && (g.from.len() + g.mask.count_ones() as usize >= 6
                    || (b.is_none() && total == MAX * 2))
            {
                return;
            }
        }
        let mut emit = |late| {
            let s = Shift { early: a, late, at };
            if a.is_some_and(|x| x.branch.is_some()) {
                if let Some(v) = price(ctx, t, s, true) {
                    out.push(v)
                }
            }
            if let Some(v) = price(ctx, t, s, false) {
                out.push(v)
            }
        };
        if let Some(b) = b.filter(|x| x.branch.is_none() && mask & TIERS != 0) {
            for z in 1..K.min(b.z + 3) {
                emit(Some(Term { z, ..b }));
            }
        } else {
            emit(b)
        }
    };
    if mask & EARLY != 0 {
        for &a in &early {
            attempt(Some(a), None)
        }
    }
    if mask & LATE != 0 {
        for &b in &late {
            attempt(None, Some(b))
        }
    }
    if mask & (BOTH | SAME) != 0 {
        for &a in &early {
            for &b in &late {
                let bit = if a.group == b.group { SAME } else { BOTH };
                if mask & bit != 0 {
                    attempt(Some(a), Some(b))
                }
            }
        }
    }
}
