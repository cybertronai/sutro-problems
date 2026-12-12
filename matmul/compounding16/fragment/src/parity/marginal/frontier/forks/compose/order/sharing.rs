//! Temporarily merge the demand lists of two raw aliases. At each
//! read choose any surviving owner, then either retire it immediately
//! or keep it for a later user. A difference from ordinary liveness
//! persists as one token until both live sets agree. An alias can
//! retire only on a real read, so no unused value is introduced.
use super::{jumps::Clock, sources, Op, Options, Trace, N, T};
use sutro16::Code;

pub(super) const ACTIVE: usize = 1 << 56;
const MARK: usize = 65_200;
pub(super) const REASSIGN: usize = MARK + 1;

#[derive(Clone, Copy)]
struct Pair {
    aliases: [usize; 2],
    live: usize,
    deadline: usize,
}
impl Pair {
    fn encode(self) -> usize {
        ACTIVE
            | (self.deadline << 34)
            | (self.aliases[0] << 18)
            | (self.aliases[1] << 2)
            | self.live
    }
    fn decode(x: usize) -> Self {
        Self {
            aliases: [(x >> 18) & 65535, (x >> 2) & 65535],
            live: x & 3,
            deadline: (x ^ ACTIVE) >> 34,
        }
    }
    fn seat(self, v: usize) -> usize {
        if self.aliases[0] == v {
            1
        } else if self.aliases[1] == v {
            2
        } else {
            0
        }
    }
}
pub(super) fn last(pending: usize, v: usize) -> Option<bool> {
    if pending < ACTIVE {
        return None;
    }
    let pair = Pair::decode(pending);
    let at = pair.seat(v);
    (at != 0).then_some(at & pair.live == 0)
}

fn change(mut op: Op, port: usize, v: usize) -> Op {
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
fn label(t: &Trace<'_>, v: usize) -> usize {
    (t.tags[v] & 511) as usize
}

pub(super) struct Policy {
    aliases: Vec<Vec<usize>>,
    rank: Vec<usize>,
    mobile: [bool; T],
    earliest: Vec<usize>,
    gap: usize,
}
impl Policy {
    pub fn new(
        t: &Trace<'_>,
        mobile: [bool; T],
        clock: &Clock,
        cfg: Options,
        gap: usize,
    ) -> Result<Self, String> {
        let mut p = Self {
            aliases: vec![],
            rank: vec![],
            mobile,
            earliest: vec![],
            gap,
        };
        if gap == 0 {
            return Ok(p);
        }
        if gap > 65535 || t.tags.len() > 65536 {
            return Err("raw sharing needs 16-bit value ids and distances".into());
        }
        p.aliases = vec![vec![]; N];
        p.rank = vec![0; t.tags.len()];
        p.earliest = (0..t.p.ops.len()).map(|i| clock.range(i, cfg).0).collect();
        for (v, &tag) in t.tags.iter().enumerate() {
            if tag >> 31 == 0 {
                continue;
            }
            let row = &mut p.aliases[label(t, v)];
            if REASSIGN + 2 * row.len() + 1 > 65535 {
                return Err("too many aliases for a raw sharing choice".into());
            }
            p.rank[v] = row.len();
            row.push(v);
        }
        Ok(p)
    }
    pub fn offers(
        &self,
        t: &Trace<'_>,
        id: usize,
        at: usize,
        old: usize,
        done: impl Fn(usize) -> bool,
    ) -> Vec<(Op, usize, usize)> {
        let mut out = vec![];
        if self.gap == 0 || (old != 0 && old < ACTIVE) {
            return out;
        }
        let op = t.p.ops[id];
        let pending = old >= ACTIVE;
        let remaining = |v: usize| t.reads[v].iter().any(|&u| u != id && !done(u));
        let near = |v: usize, deadline: usize| {
            t.reads[v]
                .iter()
                .any(|&u| u != id && !done(u) && self.earliest[u] <= deadline)
        };
        let mut pair_choices = |pair: Pair, port: usize, source: usize| {
            let [x, y] = pair.aliases;
            let canonical = usize::from(remaining(x)) + 2 * usize::from(remaining(y));
            for (index, &v) in pair.aliases.iter().enumerate() {
                let bit = 1 << index;
                if pair.live & bit == 0
                    || v == N + id
                    || op.code == Code::Copy
                        && self.mobile[t.p.tiers[v]]
                        && self.mobile[t.p.tiers[N + id]]
                {
                    continue;
                }
                let special = if v == source {
                    MARK
                } else {
                    REASSIGN + 2 * self.rank[v] + port
                };
                for live in [pair.live, pair.live ^ bit] {
                    if live == canonical {
                        if pending || v != source {
                            out.push((change(op, port, v), 0, special));
                        }
                        continue;
                    }
                    if live == 0 || canonical == 0 || at >= pair.deadline {
                        continue;
                    }
                    // The missing owner must have no outstanding
                    // originals beyond the deadline. The extra owner
                    // needs at least one reachable read before then.
                    if pair.aliases.iter().enumerate().any(|(i, &a)| {
                        let b = 1 << i;
                        canonical & b != 0
                            && live & b == 0
                            && t.reads[a]
                                .iter()
                                .any(|&u| u != id && !done(u) && self.earliest[u] > pair.deadline)
                            || canonical & b == 0
                                && live & b != 0
                                && !near(pair.aliases[1 - i], pair.deadline)
                    }) {
                        continue;
                    }
                    let next = Pair { live, ..pair };
                    out.push((change(op, port, v), next.encode(), special));
                }
            }
        };
        if pending {
            let pair = Pair::decode(old);
            if let Some((port, v)) = sources(op).enumerate().find(|&(_, v)| pair.seat(v) != 0) {
                pair_choices(pair, port, v);
            } else if at < pair.deadline {
                out.push((op, old, 0));
            }
        } else {
            for (port, x) in sources(op).enumerate() {
                if t.tags[x] >> 31 == 0 || x >= N && !done(x - N) {
                    continue;
                }
                for &y in &self.aliases[label(t, x)] {
                    if x == y || y >= N && y != N + id && !done(y - N) || !remaining(y) {
                        continue;
                    }
                    let mut aliases = [x, y];
                    aliases.sort_unstable();
                    pair_choices(
                        Pair {
                            aliases,
                            live: 3,
                            deadline: at + self.gap,
                        },
                        port,
                        x,
                    );
                }
            }
        }
        out
    }

    pub fn restore(
        &self,
        t: &Trace<'_>,
        ops: &mut [Op],
        edits: &[[usize; 2]],
        selected: &[usize],
    ) -> Result<usize, String> {
        if self.gap == 0 {
            return Ok(0);
        }
        let mut order = (0..ops.len()).collect::<Vec<_>>();
        for &[at, id] in edits {
            order[at] = id;
        }
        let mut count = 0;
        for (&code, &id) in selected.iter().zip(&order) {
            if code < REASSIGN {
                continue;
            }
            let key = code - REASSIGN;
            let port = key & 1;
            let x = sources(ops[id]).nth(port).ok_or("lost raw sharing port")?;
            let v = *self.aliases[label(t, x)]
                .get(key >> 1)
                .ok_or("lost raw sharing alias")?;
            ops[id] = change(ops[id], port, v);
            count += 1;
        }
        Ok(count)
    }
}
