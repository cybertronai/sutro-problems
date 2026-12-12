//! Introduce a new raw copy on the mobile tiers. A suffix transfer
//! retires its exterior source immediately. A fork keeps the source
//! and covers a contiguous group of uses in the chosen order. A last
//! use that is itself an incoming copy can instead hand off the same
//! carrier to that component at zero cost. Conversely, bypassing a
//! load delays (or omits) the copy and extends the original lifetime
//! until every redirected read has finished.
use super::{sources, Engine, Instruction, Op, Program, Row, Trace, N, T, UNSET};
use sutro16::Code;

pub(super) const ACTIVE: usize = 1 << 31;
const DEFERRED: usize = 1 << 32;
pub(super) const OPEN: usize = 65_000;
pub(super) const END: usize = OPEN + 4;
pub(super) const ABSORB: usize = END + 1;
pub(super) const OMIT: usize = ABSORB + 1;
const STOP: usize = OMIT + 1;
pub(super) const RELOAD: usize = STOP + 1;
const RELEASE: usize = RELOAD + 1;

#[derive(Clone, Copy)]
pub(super) struct Move {
    pub pending: usize,
    pub variant: usize,
    pub source: usize,
}
impl Move {
    pub fn opens(self) -> bool {
        (OPEN..END).contains(&self.variant) || self.reloads()
    }
    pub fn closes(self) -> bool {
        (END..=ABSORB).contains(&self.variant)
    }
    pub fn reloads(self) -> bool {
        (RELOAD..super::cover::JOIN).contains(&self.variant)
    }
    pub fn omits(self) -> bool {
        self.variant == OMIT
    }
    pub fn absorbs(self) -> bool {
        self.variant == ABSORB
    }
    /// Return the physical reads and the raw source which must
    /// stay live even at its last scheduled read.
    pub fn redirect(self, mut op: Op, t: &Trace<'_>) -> (Op, usize) {
        if (DEFERRED..super::holding::ACTIVE).contains(&self.pending) || self.variant == STOP {
            let alias = if self.pending >= DEFERRED {
                self.pending - DEFERRED
            } else {
                self.source
            };
            let source = t.p.ops[alias - N].a;
            if op.a == alias {
                op.a = source;
            }
            if op.b == alias {
                op.b = source;
            }
            return (op, if self.variant == STOP { UNSET } else { source });
        }
        (op, UNSET)
    }
    fn origin(self, t: &Trace<'_>) -> usize {
        if self.reloads() {
            t.p.ops[self.source - N].a
        } else {
            self.source
        }
    }
    pub fn release(self, free: &mut [i8; T], t: &Trace<'_>) {
        if self.variant == RELEASE {
            free[t.p.tiers[self.origin(t)]] += 1;
        } else if (OPEN..END).contains(&self.variant) && self.variant & 1 == 0 {
            free[t.p.tiers[self.source]] += 1;
        }
    }
    pub fn begin(
        self,
        c: &mut impl Engine,
        t: &Trace<'_>,
        row: &mut Row,
        visits: &mut usize,
    ) -> Result<(), String> {
        if self.opens() {
            let event = Instruction {
                fixed: t.p.tiers[self.origin(t)] as i32,
                data: [UNSET; 2],
                raw: true,
                result: self.source,
            };
            row.step(c, &event, |_| false, visits)?;
            row.normalize(c, t)?;
        }
        Ok(())
    }
    pub fn handoff(self, row: &mut Row, id: usize) -> Result<(), String> {
        let i = row
            .live
            .binary_search(&self.source)
            .map_err(|_| "missing exterior bridge")?;
        row.live[i] = N + id;
        Ok(())
    }
}

pub(super) struct Policy {
    pub mobile: [bool; T],
    pub enabled: bool,
    pub bypass: bool,
}
impl Policy {
    pub fn choices(
        &self,
        t: &Trace<'_>,
        op: Op,
        id: usize,
        request: (usize, usize, usize),
        done: impl Fn(usize) -> bool,
    ) -> impl Iterator<Item = Move> {
        let (old, pending, variant) = request;
        let base = Move {
            pending,
            variant,
            source: UNSET,
        };
        let mut rows = [base; 5];
        let mut len = 1;
        if old >= super::holding::ACTIVE {
            // A temporary arithmetic placement has exclusive use of the token.
        } else if old >= DEFERRED {
            let alias = old - DEFERRED;
            if sources(op).any(|x| x == alias) {
                let source = t.p.ops[alias - N].a;
                let retire = t.reads[source].iter().all(|&u| done(u));
                let more = t.reads[alias].iter().any(|&u| !done(u));
                let step = Move {
                    pending: 0,
                    source: alias,
                    ..base
                };
                if !more {
                    rows[0] = Move {
                        variant: STOP,
                        ..step
                    };
                }
                rows[1] = Move {
                    variant: if retire { RELEASE } else { RELOAD },
                    ..step
                };
                len = 2;
            }
        } else if old >= ACTIVE {
            let source = (old - ACTIVE) >> 1;
            let fork = old & 1 != 0;
            let mut active = Move { source, ..base };
            rows[0] = active;
            if sources(op).any(|x| x == source) {
                let more = t.reads[source].iter().any(|&u| !done(u));
                let absorb = op.code == Code::Copy && self.mobile[t.p.tiers[N + id]];
                len = usize::from(more && !absorb);
                if more == fork {
                    active.pending = 0;
                    active.variant = if absorb { ABSORB } else { END };
                    rows[len] = active;
                    len += 1;
                }
            }
        } else if self.bypass
            && old == 0
            && variant == 0
            && op.code == Code::Copy
            && self.mobile[t.p.tiers[N + id]]
            && t.tags[op.a] >> 31 != 0
        {
            rows[1] = Move {
                pending: DEFERRED + N + id,
                variant: OMIT,
                ..base
            };
            len = 2;
        } else if self.enabled && old == 0 && variant == 0 && op.code == Code::Mul {
            for (port, source) in sources(op).enumerate() {
                if self.mobile[t.p.tiers[source]] {
                    continue;
                }
                let more = t.reads[source]
                    .iter()
                    .filter(|&&u| !done(u))
                    .take(2)
                    .count();
                for fork in 0..more {
                    rows[len] = Move {
                        source,
                        pending: ACTIVE + 2 * source + fork,
                        variant: OPEN + 2 * port + fork,
                    };
                    len += 1;
                }
            }
        }
        rows.into_iter().take(len)
    }
}

#[derive(Default)]
pub(super) struct Restore {
    active: Option<(usize, usize)>,
}
impl Restore {
    pub fn active(&self) -> bool {
        self.active.is_some()
    }
    pub fn resolve(
        &mut self,
        code: usize,
        v: usize,
        args: [usize; 2],
        map: &mut [usize],
        p: &mut Program,
        member: usize,
    ) -> Result<Option<[usize; 2]>, String> {
        if code == OMIT {
            let source = map[args[0]];
            if self.active.is_some() || source == UNSET {
                return Err("invalid raw bypass".into());
            }
            map[v] = source;
            self.active = Some((v, source));
            return Ok(None);
        }
        if (STOP..super::cover::JOIN).contains(&code) {
            let (alias, source) = self.active.take().ok_or("lost raw bypass")?;
            if !args.contains(&alias) {
                return Err("inactive bypass retirement".into());
            }
            if code >= RELOAD {
                map[alias] = p.tiers.len();
                p.ops.push(Op {
                    code: Code::Copy,
                    a: source,
                    b: source,
                });
                p.tiers.push(member);
            }
        }
        if (OPEN..END).contains(&code) {
            let source = args[(code - OPEN) >> 1];
            let src = map[source];
            if src == UNSET || self.active.is_some() {
                return Err("invalid exterior bridge start".into());
            }
            self.active = Some((source, p.tiers.len()));
            p.ops.push(Op {
                code: Code::Copy,
                a: src,
                b: src,
            });
            p.tiers.push(member);
        }
        let sources = args.map(|id| self.active.filter(|x| x.0 == id).map_or(map[id], |x| x.1));
        if code == END || code == ABSORB {
            let (source, alias) = self.active.take().ok_or("missing exterior bridge end")?;
            if !args.contains(&source) {
                return Err("inactive bridge retirement".into());
            }
            if code == ABSORB {
                map[v] = alias;
                return Ok(None);
            }
        }
        Ok(Some(sources))
    }
}
