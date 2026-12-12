//! Movable reduction inputs. A one-use arithmetic value belongs to one
//! output and can feed any addition of that output. Treat the values that
//! cross packet boundaries as a per-output inventory. In each transition
//! withdraw the terms needed by the next packet, then deposit its results.
//! No term can be duplicated. Acyclic scheduling ensures the computed
//! subtrees remain disjoint. The final physical replay checks all k masks.
use super::{reads, Index, Op, Piece, Results, N};

#[derive(Default)]
pub(super) struct Ports {
    reads: Vec<Read>,
    needs: Vec<(u128, u32)>,
    produced: u128,
    scoped: bool,
}
struct Read {
    index: usize,
    old: usize,
    options: u128,
    at: usize,
    op: Op,
}
struct Term {
    id: usize,
    born: usize,
    tier: usize,
    channel: u8,
}
#[derive(Default)]
pub(super) struct Inventory {
    terms: Vec<Term>,
    pub initial: u128,
}

impl Inventory {
    pub fn contains(&self, id: usize) -> bool {
        self.terms.iter().any(|e| e.id == id)
    }
    /// Bring selected single-use internal terms into the same matching
    /// problem. Their old fixed wire becomes a release at the reader.
    /// They may now cross the packet boundary in either direction.
    pub fn expand(t: &Index<'_>, pieces: &mut [Piece], mask: usize) {
        let mut totals = [0usize; 256];
        let exit = pieces[0].edit.exit;
        let kind = |v: usize| {
            if t.tags[v] >> 31 != 0 {
                return false;
            }
            let flag = if t.p.ops[v - N].code == super::Code::Mul {
                1
            } else {
                2
            };
            mask & flag != 0
        };
        for piece in pieces.iter() {
            for e in &piece.incoming {
                if t.tags[e.input] >> 31 == 0 && piece.edit.life(t, e.input).2 == 1 {
                    totals[(t.tags[e.input] >> 16) as usize] += 1;
                }
            }
            for &(pos, _, w) in &piece.internal {
                let v = N + piece.lo + pos;
                if w == 1 && kind(v) {
                    totals[(t.tags[v] >> 16) as usize] += 1;
                }
            }
        }
        for piece in pieces {
            piece.ports.scoped = true;
            piece.internal.retain(|&(pos, end, w)| {
                let v = N + piece.lo + pos;
                if w != 1
                    || !kind(v)
                    || (totals[(t.tags[v] >> 16) as usize] < 2 && v != exit.promote)
                {
                    return true;
                }
                let tier = t.p.tiers[v];
                let prior = piece.local[end].iter().position(|&x| x == tier).unwrap();
                piece.local[end].swap_remove(prior);
                piece.cost -= tier as i32;
                piece.fixed.push((pos, tier));
                piece.out[tier] += 1;
                piece.incoming.push(super::Expiry {
                    input: v,
                    current: v,
                    channel: 0,
                    at: end,
                    tier,
                    required: 0,
                });
                false
            });
            piece.incoming.sort_unstable_by_key(|e| (e.at, e.input));
        }
    }

    /// Each label needs a bit in the live set. Encode each of the
    /// chosen labels in one byte for reconstructing the winning packet.
    /// Groups outside either budget retain their original wires.
    pub fn new(t: &Index<'_>, pieces: &mut [Piece], cut: &[usize], r: &mut Results) -> Self {
        let mut pool = Self::default();
        let exit = pieces[0].edit.exit;
        let mut list = vec![];
        for (k, piece) in pieces.iter().enumerate() {
            for (j, e) in piece.incoming.iter().enumerate() {
                let tag = t.tags[e.input];
                if tag >> 31 == 0 && piece.edit.life(t, e.input).2 == 1 {
                    debug_assert_eq!(e.required, 0);
                    list.push((tag >> 16, k, j));
                }
            }
        }
        list.sort_unstable();
        for group in list.chunk_by(|a, b| a.0 == b.0) {
            if (group.len() < 2 && (!exit.enabled() || group[0].0 != t.tags[exit.promote] >> 16))
                || pool.terms.len() + group.len() > 128
            {
                continue;
            }
            let mut size = [0; 14];
            for &(_, k, _) in group {
                size[k] += 1;
            }
            if group
                .iter()
                .any(|&(_, k, _)| size[k] + pieces[k].ports.reads.len() > 16)
            {
                continue;
            }
            let bits = (u128::MAX >> (128 - group.len())) << pool.terms.len();
            r.chains += 1;
            r.bindings += group.len();
            for &(_, k, index) in group {
                let piece = &mut pieces[k];
                let e = &piece.incoming[index];
                let id = e.input;
                let born = exit.born(id);
                let old = pool.terms.len();
                let at = piece.lo + e.at;
                let op = piece.edit.op(t.p.ops[at]);
                piece.ports.reads.push(Read {
                    index,
                    old,
                    options: bits,
                    at,
                    op,
                });
                pool.terms.push(Term {
                    id,
                    born,
                    tier: e.tier,
                    channel: e.channel,
                });
                if born < N + cut[0] {
                    pool.initial |= 1u128 << old;
                } else {
                    let owner = cut.partition_point(|&x| N + x <= born) - 1;
                    pieces[owner].ports.produced |= 1u128 << old;
                }
            }
        }
        for piece in pieces {
            if piece.ports.reads.is_empty() {
                continue;
            }
            for group in piece.ports.reads.chunk_by(|a, b| a.options == b.options) {
                piece
                    .ports
                    .needs
                    .push((group[0].options, group.len() as u32));
            }
            piece.ports.reads.sort_unstable_by_key(|r| (r.at, r.old));
            if piece.ports.scoped {
                // At each read all earlier contributions to this dot have
                // already been withdrawn. Its options only grow between
                // such withdrawals, so checking every prefix is sufficient.
                piece.ports.needs.clear();
                let mut count = [0u32; 256];
                for read in &mut piece.ports.reads {
                    let mut local = piece.ports.produced & read.options;
                    while local != 0 {
                        let k = local.trailing_zeros() as usize;
                        local &= local - 1;
                        if pool.terms[k].born >= N + read.at {
                            read.options &= !(1u128 << k);
                        }
                    }
                    let label = (t.tags[pool.terms[read.old].id] >> 16) as usize;
                    count[label] += 1;
                    piece.ports.needs.push((read.options, count[label]));
                }
            }
            piece.needs = 0;
            for i in piece.lo..piece.hi {
                if piece.edit.hidden(i) {
                    continue;
                }
                for v in reads(piece.edit.op(t.p.ops[i])) {
                    if v >= N + piece.lo || v < N + cut[0] {
                        continue;
                    }
                    if piece.ports.reads.iter().any(|r| pool.terms[r.old].id == v) {
                        continue;
                    }
                    let owner = cut.partition_point(|&x| N + x <= v) - 1;
                    piece.needs |= 1 << owner;
                }
            }
        }
        pool
    }
    pub fn prepare(&self, piece: &mut Piece, draw: Draw) {
        if piece.ports.reads.is_empty() {
            return;
        }
        piece.phase = draw.code;
        piece.reward = 0;
        for (i, demand) in piece.ports.reads.iter().enumerate() {
            let index = label(draw.code, i);
            let chosen = &self.terms[index];
            let e = &mut piece.incoming[demand.index];
            e.tier = chosen.tier;
            e.current = chosen.id;
            e.channel = chosen.channel;
            piece.reward += usize::from(index != demand.old);
        }
    }
    pub fn rewrite(&self, piece: &Piece, at: usize, code: u128) -> Option<(usize, Op)> {
        let mut op = None;
        for (i, demand) in piece.ports.reads.iter().enumerate() {
            if demand.at != at {
                continue;
            }
            let index = label(code, i);
            if index == demand.old {
                continue;
            }
            let before = self.terms[demand.old].id;
            let after = self.terms[index].id;
            let new = op.get_or_insert(demand.op);
            if demand.op.a == before {
                new.a = after;
            }
            if demand.op.b == before {
                new.b = after;
            }
        }
        op.map(|o| (at, o))
    }
}
#[derive(Clone, Copy, Default)]
pub(super) struct Draw {
    pub open: u128,
    pub code: u128,
}
fn label(code: u128, k: usize) -> usize {
    ((code >> (8 * k)) & 255) as usize
}
impl Ports {
    pub fn draws(&self, open: u128, cap: usize, out: &mut Vec<Draw>, r: &mut Results) {
        out.clear();
        if self.reads.is_empty() {
            out.push(Draw {
                open: open | self.produced,
                code: 0,
            });
            return;
        }
        let open = if self.scoped {
            open | self.produced
        } else {
            open
        };
        if self
            .needs
            .iter()
            .any(|&(mask, n)| (mask & open).count_ones() < n)
        {
            return;
        }
        // One extra complete vector distinguishes an exact tie at the
        // cap from actual truncation. No storage is used for partial ones.
        self.assign(0, Draw { open, code: 0 }, cap, out);
        if out.len() > cap {
            out.pop();
            r.clipped_matches += 1;
        }
        r.matches += out.len();
    }
    fn assign(&self, k: usize, prior: Draw, cap: usize, out: &mut Vec<Draw>) {
        if k == self.reads.len() {
            out.push(Draw {
                open: if self.scoped {
                    prior.open
                } else {
                    prior.open | self.produced
                },
                code: prior.code,
            });
            return;
        }
        let current = &self.reads[k];
        let mut options = prior.open & current.options;
        if k > 0 && self.reads[k - 1].at == current.at {
            // Interchanging the two arguments of a sum is immaterial.
            let previous = label(prior.code, k - 1);
            options &= u128::MAX.checked_shl((previous + 1) as u32).unwrap_or(0);
        }
        while options != 0 && out.len() <= cap {
            let own = 1u128 << current.old;
            let bit = if options & own != 0 {
                own
            } else {
                options & options.wrapping_neg()
            };
            options ^= bit;
            let index = bit.trailing_zeros();
            self.assign(
                k + 1,
                Draw {
                    open: prior.open ^ bit,
                    code: prior.code | ((index as u128) << (8 * k)),
                },
                cap,
                out,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Code;
    use super::*;

    fn read(index: usize, old: usize, options: u128, at: usize) -> Read {
        Read {
            index,
            old,
            options,
            at,
            op: Op {
                code: Code::Add,
                a: 0,
                b: 1,
            },
        }
    }
    #[test]
    fn unordered_add_pair_and_independent_source() {
        let ports = Ports {
            reads: vec![read(0, 0, 7, 0), read(1, 1, 7, 0), read(2, 3, 24, 1)],
            needs: vec![(7, 2), (24, 1)],
            produced: 1u128 << 127,
            scoped: false,
        };
        let mut r = Results::default();
        let mut out = vec![];
        ports.draws(31, 6, &mut out, &mut r);
        assert_eq!(r.clipped_matches, 0);
        assert_eq!(out.len(), 6);
        for d in &out {
            let [a, b, c] = std::array::from_fn(|i| label(d.code, i));
            assert!(a < b && b < 3 && (3..5).contains(&c));
            assert_eq!(
                d.open,
                (1u128 << 127) | (31 ^ (1 << a) ^ (1 << b) ^ (1 << c))
            );
        }
        ports.draws(31, 5, &mut out, &mut r);
        assert_eq!(r.clipped_matches, 1);
        assert_eq!(out.len(), 5);
    }
    #[test]
    fn local_output_withdrawals_follow_the_birth_cut() {
        let ports = Ports {
            reads: vec![read(0, 1, 3, 2), read(1, 2, 7, 4)],
            needs: vec![(3, 1), (7, 2)],
            produced: 6,
            scoped: true,
        };
        let mut out = vec![];
        ports.draws(1, 8, &mut out, &mut Results::default());
        assert_eq!(out.len(), 4);
        for d in out {
            let a = label(d.code, 0);
            let b = label(d.code, 1);
            assert!(a < 2 && b < 3 && a != b);
            assert_eq!(d.open, 7 ^ (1 << a) ^ (1 << b));
        }
    }
}
