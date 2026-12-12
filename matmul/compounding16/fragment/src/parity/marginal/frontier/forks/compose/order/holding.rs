//! Temporarily change one arithmetic result's storage class. A
//! promoted result occupies a carrier that is distinct from other
//! terms until its original consumer reads it. A demoted result is
//! kept in one exterior slot until the first matching mobile demand.
//! For a given executed set, the token says which extra term is
//! resident and how to price it. For a raw copy, the same token
//! records its new home until its last original use. If a mobile
//! value would move back to the carrier pool, omit its export and
//! keep the old source live for the union of both demand sets.
use super::{sources, Flexibility, Inventory, Op, Trace, N, T, UNSET};
use sutro16::Code;

pub(super) const ACTIVE: usize = 1 << 34;
pub(super) const OPEN: usize = 65_100;
pub(super) const CLOSE: usize = OPEN + T;
pub(super) const DROP_EXPORT: usize = CLOSE + 2;
pub(super) const FOLD: usize = CLOSE + 3;

#[derive(Clone, Copy)]
pub(super) struct Move {
    pub pending: usize,
    pub variant: usize,
    pub birth: usize,
    read_port: usize,
    read_tier: usize,
    export: Option<(usize, usize)>,
}
impl Move {
    pub fn omits(self) -> bool {
        matches!(self.variant, DROP_EXPORT | FOLD)
    }
    /// The export does not occupy a new component. Until the last
    /// alias read the original component must remain available, even
    /// if its last original use was the export itself.
    pub fn redirect(self, mut op: Op) -> (Op, usize) {
        if let Some((alias, source)) = self.export {
            if op.a == alias {
                op.a = source;
            }
            if op.b == alias {
                op.b = source;
            }
            (op, if self.pending == 0 { UNSET } else { source })
        } else {
            (op, UNSET)
        }
    }
    pub fn price(self, port: usize, tier: usize) -> usize {
        if self.read_port == port {
            self.read_tier
        } else {
            tier
        }
    }
}

pub(super) struct Policy {
    groups: [bool; 256],
    mobile: [bool; T],
    first: usize,
    gap: usize,
    raw_gap: usize,
    fold: bool,
    max_tier: usize,
}

impl Policy {
    pub fn new(
        mobile: [bool; T],
        first: usize,
        cfg: Flexibility,
        groups: [bool; 256],
    ) -> Result<Self, String> {
        if cfg.max_tier >= T {
            return Err("holding tier must be at most 31".into());
        }
        Ok(Self {
            groups,
            mobile,
            first,
            gap: cfg.hold_gap,
            raw_gap: cfg.raw_hold_gap,
            fold: cfg.fold_reloads,
            max_tier: cfg.max_tier,
        })
    }

    pub fn choices(
        &self,
        t: &Trace<'_>,
        inv: &Inventory,
        op: Op,
        id: usize,
        request: (usize, usize, usize),
        done: impl Fn(usize) -> bool,
    ) -> impl Iterator<Item = Move> + '_ {
        let (old, pending, variant) = request;
        let birth = t.p.tiers[N + id];
        let mut base = Move {
            pending,
            variant,
            birth,
            read_port: UNSET,
            read_tier: UNSET,
            export: None,
        };
        let mut count = 0;
        let reload = |u: usize| t.p.ops[u].code == Code::Copy && self.mobile[t.p.tiers[N + u]];
        let mut allow_mobile = !self.mobile[birth];
        let mut omit_export = false;
        if old >= super::sharing::ACTIVE {
            // Raw demand sharing already owns the transaction token.
        } else if old >= ACTIVE {
            let code = old - ACTIVE;
            let source = code / T;
            let dest = code % T;
            let raw = t.tags[source] >> 31 != 0;
            let folded = raw && dest == 0 && self.fold;
            if raw && dest == 0 {
                let origin = t.p.ops[source - N].a;
                let root = if self.mobile[t.p.tiers[origin]] {
                    origin
                } else {
                    source
                };
                base.export = Some((source, root));
            }
            for (port, v) in sources(op).enumerate() {
                let child = folded && v >= N && reload(v - N) && t.p.ops[v - N].a == source;
                if child
                    || source == v
                    || inv.contains(source)
                        && inv.contains(v)
                        && t.tags[source] >> 16 == t.tags[v] >> 16
                {
                    if child {
                        base.export.as_mut().unwrap().0 = v;
                    }
                    let finished = |u: usize| u == id || done(u);
                    if folded && reload(id) {
                        // This direct child needs no new carrier.
                        // It is the same component from now on.
                        base.variant = FOLD;
                    } else if !raw
                        || t.reads[source].iter().all(|&u| {
                            finished(u)
                                && (!folded
                                    || !reload(u)
                                    || t.reads[N + u].iter().all(|&j| finished(j)))
                        })
                    {
                        base.pending = 0;
                        base.variant = CLOSE + port;
                    }
                    base.read_port = port;
                    base.read_tier = if dest == 0 { self.first } else { dest };
                    break;
                }
            }
        } else if self.raw_gap != 0
            && old == 0
            && variant == 0
            && op.code == Code::Copy
            && t.tags[N + id] >> 31 != 0
            && t.reads[N + id]
                .last()
                .is_some_and(|&u| u - id <= self.raw_gap)
        {
            count = self.max_tier + 1;
            // A mobile child becomes part of the same component.
            // All of its users count against the old span limit.
            allow_mobile &= t.reads[N + id].iter().all(|&u| {
                !reload(u)
                    || self.fold
                        && t.reads[N + u]
                            .last()
                            .is_some_and(|&j| j - id <= self.raw_gap)
            });
            omit_export = self.mobile[t.p.tiers[op.a]];
        } else if self.gap != 0
            && old == 0
            && variant == 0
            && op.code != Code::Copy
            && !self.groups[(t.tags[N + id] >> 16) as usize]
        {
            if let [use_at] = t.reads[N + id][..] {
                if use_at - id <= self.gap && !done(use_at) && t.p.ops[use_at].code == Code::Add {
                    count = self.max_tier + 1;
                }
            }
        }
        std::iter::once(base).chain((0..count).filter_map(move |z| {
            if z == birth || z != 0 && self.mobile[z] || z == 0 && !allow_mobile {
                None
            } else {
                let omit = z == 0 && omit_export;
                Some(Move {
                    pending: ACTIVE + (N + id) * T + z,
                    variant: if omit { DROP_EXPORT } else { OPEN + z },
                    birth: if z == 0 { self.first } else { z },
                    export: omit.then_some((N + id, op.a)),
                    ..base
                })
            }
        }))
    }
}

#[derive(Default)]
pub(super) struct Restore {
    source: Option<usize>,
}
impl Restore {
    pub fn active(&self) -> bool {
        self.source.is_some()
    }
    pub fn apply(
        &mut self,
        code: usize,
        value: usize,
        normal: usize,
        first: usize,
    ) -> Result<(usize, usize, usize), String> {
        let mut tier = normal;
        let mut port = UNSET;
        let mut id = UNSET;
        if (OPEN..CLOSE).contains(&code) || code == DROP_EXPORT {
            if self.source.replace(value).is_some() {
                return Err("overlapping placement changes".into());
            }
            tier = if code == OPEN || code == DROP_EXPORT {
                first
            } else {
                code - OPEN
            };
        } else if (CLOSE..DROP_EXPORT).contains(&code) {
            port = code - CLOSE;
            id = self.source.take().ok_or("lost placement change")?;
        }
        Ok((tier, port, id))
    }
}
