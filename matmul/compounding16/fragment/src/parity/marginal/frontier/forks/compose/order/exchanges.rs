//! A pair of consumers of the same output or input may exchange
//! one of their requested operands. While the second consumer is
//! pending, its identity and replacement remain part of the order
//! state. The original capacities apply throughout. No second
//! exchange may start until this one closes. A raw handoff changes
//! only the second consumer. The first is where the two retirement
//! schedules initially diverge.
use super::bridges;
use super::terms::Inventory;
use super::{sources, Flexibility, Op, Trace, N, T, UNSET};
use sutro16::Code;
mod pivots;
use pivots::Pivot;

#[derive(Clone, Copy, Default)]
struct Pending {
    handoff: bool,
    first_port: usize,
    second_port: usize,
    second: usize,
    left: usize,
    right: usize,
    pivot: usize,
}
fn substitute(mut op: Op, port: usize, v: usize) -> Op {
    if port == 0 {
        op.a = v;
    } else {
        op.b = v;
    }
    if op.code == Code::Copy {
        op.b = op.a;
    }
    op
}
pub(super) struct Exchanges {
    records: Vec<Pending>,
    start: Vec<(usize, usize)>,
    pivots: Vec<Pivot>,
}
impl Exchanges {
    pub fn pivots(t: &Trace<'_>, mobile: &[bool; T], gap: usize) -> Vec<usize> {
        Pivot::choices(t, mobile, gap)
            .into_iter()
            .enumerate()
            .filter_map(|(id, choices)| (!choices.is_empty()).then_some(id))
            .collect()
    }
    pub fn new(
        t: &Trace<'_>,
        inventory: &Inventory,
        mobile: &[bool; T],
        cfg: Flexibility,
        groups: &super::groups::Groups,
    ) -> Result<Self, String> {
        let mut records = vec![Pending::default()];
        let mut start = vec![(0, 0); t.p.ops.len()];
        let mut pivots = vec![Pivot::default()];
        let gap = cfg.term_swaps;
        if gap != 0
            || cfg.raw_swaps != 0
            || cfg.alias_reads
            || cfg.pivot_gap != 0
            || cfg.redirect_gap != 0
            || cfg.handoff_gap != 0
        {
            let mut choices = Pivot::choices(t, mobile, cfg.pivot_gap);
            Pivot::extend(t, mobile, cfg.redirect_gap, cfg.redirect_size, &mut choices);
            let tag = |v: usize| (t.tags[v] & 511) as usize;
            let mut raw = vec![vec![]; N];
            let mut aliases = vec![vec![]; N];
            if cfg.alias_reads || cfg.handoff_gap != 0 {
                for (id, &x) in t.tags.iter().enumerate() {
                    if x >> 31 != 0 {
                        aliases[tag(id)].push(id);
                    }
                }
            }
            // Internal copies were already erased. Swapping the
            // source of an exterior copy must not create one.
            let internal = |i: usize, v: usize| {
                t.p.ops[i].code == Code::Copy && mobile[t.p.tiers[N + i]] && mobile[t.p.tiers[v]]
            };
            let mut roles = vec![vec![]; 256];
            for (i, &op) in t.p.ops.iter().enumerate() {
                for (port, v) in sources(op).enumerate() {
                    if t.tags[v] >> 31 == 0 {
                        roles[(t.tags[v] >> 16) as usize].push((i, port, v));
                    } else if cfg.raw_swaps != 0 || cfg.handoff_gap != 0 {
                        raw[tag(v)].push((i, port, v));
                    }
                }
            }
            for (i, &op) in t.p.ops.iter().enumerate() {
                let at = records.len();
                for (first_port, left) in sources(op).enumerate() {
                    if t.tags[left] >> 31 != 0 {
                        for &(second, second_port, right) in &raw[tag(left)] {
                            if second != i
                                && second.abs_diff(i) <= cfg.handoff_gap
                                && t.reads[right].len() >= 2
                            {
                                // The original last use of the borrowing
                                // alias, or the new last use of the alias
                                // giving up its final consumer.
                                let offer = |records: &mut Vec<Pending>, donor: usize| {
                                    if donor != right
                                        && donor != N + second
                                        && !internal(second, donor)
                                    {
                                        records.push(Pending {
                                            handoff: true,
                                            first_port,
                                            second_port,
                                            second,
                                            left: donor,
                                            right,
                                            pivot: 0,
                                        });
                                    }
                                };
                                if left == right {
                                    for &v in &aliases[tag(left)] {
                                        offer(&mut records, v);
                                    }
                                } else {
                                    offer(&mut records, left);
                                }
                            }
                            if left == right
                                || second == i
                                || second.abs_diff(i) > cfg.raw_swaps
                                || internal(i, right)
                                || internal(second, left)
                            {
                                continue;
                            }
                            records.push(Pending {
                                handoff: false,
                                first_port,
                                second_port,
                                second,
                                left,
                                right,
                                pivot: 0,
                            });
                        }
                        if cfg.alias_reads && t.reads[left].len() > 1 {
                            for &right in &aliases[tag(left)] {
                                if left == right || internal(i, right) {
                                    continue;
                                }
                                records.push(Pending {
                                    handoff: false,
                                    first_port,
                                    second_port: 0,
                                    second: UNSET,
                                    left,
                                    right,
                                    pivot: 0,
                                });
                            }
                        }
                        continue;
                    }
                    for &(second, second_port, right) in &roles[(t.tags[left] >> 16) as usize] {
                        if second == i
                            || second.abs_diff(i) > gap
                            || groups.active(i)
                            || groups.active(second)
                        {
                            continue;
                        }
                        if inventory.contains(left) && inventory.contains(right) {
                            continue;
                        }
                        records.push(Pending {
                            handoff: false,
                            first_port,
                            second_port,
                            second,
                            left,
                            right,
                            pivot: 0,
                        });
                    }
                }
                for p in choices[i].drain(..) {
                    records.push(Pending {
                        pivot: pivots.len(),
                        ..Default::default()
                    });
                    pivots.push(p);
                }
                let count = records.len() - at;
                if count >= super::groups::OPEN {
                    return Err("too many exchanges at one operation".into());
                }
                start[i] = (at, count);
            }
        }
        Ok(Self {
            records,
            start,
            pivots,
        })
    }
    pub fn terminal(
        &self,
        t: &Trace<'_>,
        v: usize,
        state: (usize, usize),
        done: impl Fn(usize) -> bool,
    ) -> bool {
        if t.tags[v] >> 31 == 0 {
            return true;
        }
        let (old, open) = state;
        if open == 0 && old != 0 && old < bridges::ACTIVE {
            let j = self.records[old].pivot;
            if j != 0 {
                return self.pivots[j].last(t, v, done);
            }
        }
        if open != 0 && open < bridges::ACTIVE {
            let swap = self.records[open];
            if swap.pivot != 0 {
                return self.pivots[swap.pivot].last(t, v, done);
            }
            if v == swap.left {
                return false;
            }
            if v == swap.right {
                return t.reads[v].iter().all(|&u| u == swap.second || done(u));
            }
        }
        t.reads[v].iter().all(|&u| done(u))
    }
    pub fn offers<'a>(
        &'a self,
        t: &'a Trace<'_>,
        id: usize,
        open: usize,
        done: impl Fn(usize) -> bool + 'a,
    ) -> impl Iterator<Item = (Op, usize, usize)> + 'a {
        let op = t.p.ops[id];
        let (base, count) = self.start[id];
        let first = if open == 0 || open >= bridges::ACTIVE {
            (op, open, 0)
        } else {
            let pending = self.records[open];
            if pending.pivot != 0 {
                let p = &self.pivots[pending.pivot];
                let next = if p.closes(t, id, &done) { 0 } else { open };
                (p.redirect(op, id), next, 0)
            } else if pending.second == id {
                (substitute(op, pending.second_port, pending.left), 0, 0)
            } else {
                (op, open, 0)
            }
        };
        let available = if open == 0 { count } else { 0 };
        std::iter::once(first).chain((0..available).filter_map(move |i| {
            let x = self.records[base + i];
            if x.pivot != 0 {
                let p = &self.pivots[x.pivot];
                p.ready(t, &done)
                    .then(|| (p.redirect(op, id), base + i, i + 1))
            } else if x.second == UNSET {
                // Both originals have an outstanding mandatory use,
                // so their retirements are unchanged by this read.
                let later = |v: usize| t.reads[v].iter().any(|&u| u != id && !done(u));
                if later(x.left) && later(x.right) {
                    Some((substitute(op, x.first_port, x.right), 0, i + 1))
                } else {
                    None
                }
            } else if done(x.second) {
                None
            } else if x.handoff {
                let first = if x.first_port == 0 { op.a } else { op.b };
                let borrowed = first == x.left;
                let left_pending = t.reads[x.left].iter().any(|&u| u != id && !done(u));
                let right_pending = t.reads[x.right]
                    .iter()
                    .any(|&u| u != id && u != x.second && !done(u));
                // If the borrowing alias is read now it must have no
                // more original users. The other alias needs a future
                // last use available to retire it. Reverse these
                // conditions if the other alias is the one read now.
                (left_pending != borrowed && right_pending == borrowed).then_some((
                    op,
                    base + i,
                    i + 1,
                ))
            } else {
                Some((substitute(op, x.first_port, x.right), base + i, i + 1))
            }
        }))
    }
    pub fn rebuild(
        &self,
        t: &Trace<'_>,
        edits: &[[usize; 2]],
        selected: &[usize],
    ) -> Result<(Vec<Op>, usize, usize, usize), String> {
        let mut ops = t.p.ops.clone();
        let mut pivots = 0;
        let mut redirected = 0;
        let mut handoffs = 0;
        let mut order = (0..ops.len()).collect::<Vec<_>>();
        for &[to, from] in edits {
            order[to] = from;
        }
        let mut used = vec![false; ops.len()];
        for (at, &i) in order.iter().enumerate() {
            let code = selected[at];
            if code == 0 || code >= super::groups::OPEN {
                continue;
            }
            let (base, count) = self.start[i];
            if code > count {
                return Err("invalid order exchange choice".into());
            }
            let x = self.records[base + code - 1];
            if x.pivot != 0 {
                self.pivots[x.pivot].apply(t, &mut ops, &mut used)?;
                redirected += usize::from(self.pivots[x.pivot].redirected);
                pivots += 1;
                continue;
            }
            if x.second == UNSET {
                if used[i] {
                    return Err("duplicate alias read".into());
                }
                used[i] = true;
                ops[i] = substitute(ops[i], x.first_port, x.right);
                continue;
            }
            if used[i] || used[x.second] {
                return Err("duplicate order exchange endpoint".into());
            }
            used[i] = true;
            used[x.second] = true;
            if x.handoff {
                handoffs += 1;
            } else {
                ops[i] = substitute(ops[i], x.first_port, x.right);
            }
            ops[x.second] = substitute(ops[x.second], x.second_port, x.left);
        }
        Ok((ops, pivots, redirected, handoffs))
    }
}
