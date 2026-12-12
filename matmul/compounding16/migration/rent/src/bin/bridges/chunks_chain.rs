//! An addition carried by a moving packet need not apply to the same
//! prefix of its dot product after the packets move. When several
//! packets each add a fresh term to one chain, the subset already placed
//! determines the next accumulator slot. A packet consumes that slot's
//! previous value and publishes the next one under the original SSA name.
//! The terminal consumer waits for all the participating packets.
use super::{reads, Code, Config, Index, Op, Piece, Results, N};

#[derive(Clone, Copy)]
struct Node {
    at: usize,
    group: usize,
    carry: usize,
    term: usize,
    left: bool,
}
fn node(t: &Index<'_>, at: usize, group: usize, piece: &Piece, mode: usize) -> Option<Node> {
    let op = t.p.ops[at];
    if op.code != Code::Add || t.lives[N + at].1 <= piece.hi || t.lives[N + at].2 != 1 {
        return None;
    }
    if [op.a, op.b]
        .iter()
        .any(|&v| v < N || t.p.ops[v - N].code == Code::Copy || t.lives[v].2 != 1)
    {
        return None;
    }
    let start = N + piece.lo;
    let left = if op.a < start && op.b >= start {
        true
    } else if op.b < start && op.a >= start {
        false
    } else if mode == 3 && op.a < start && op.b < start {
        // Prefer continuing an existing sequence of additions.
        let key = |v: usize| (t.p.ops[v - N].code == Code::Add, v);
        key(op.a) >= key(op.b)
    } else {
        return None;
    };
    let (carry, term) = if left { (op.a, op.b) } else { (op.b, op.a) };
    if mode == 1 && t.p.ops[term - N].code != Code::Mul {
        return None;
    }
    Some(Node {
        at,
        group,
        carry,
        term,
        left,
    })
}

pub(super) struct Role {
    op: Node,
    groups: usize,
    slots: Vec<usize>,
    input: usize,
    output: usize,
}
impl Role {
    fn step(&self, done: usize) -> usize {
        (self.groups & done).count_ones() as usize
    }
    pub fn applies(&self, at: usize) -> bool {
        self.op.at == at
    }
    pub fn placed(&self, done: usize) -> Option<(usize, Op)> {
        let k = self.step(done);
        let before = self.slots[k];
        let after = self.slots[k + 1];
        if after == self.op.at + N {
            return None;
        }
        let (a, b) = if self.op.left {
            (before, self.op.term)
        } else {
            (self.op.term, before)
        };
        Some((
            after - N,
            Op {
                code: Code::Add,
                a,
                b,
            },
        ))
    }
}

pub(super) fn configure(
    t: &Index<'_>,
    pieces: &mut [Piece],
    cut: &[usize],
    c: &Config,
    results: &mut Results,
) {
    let mut list = vec![];
    for (group, piece) in pieces.iter().enumerate() {
        for i in piece.lo..piece.hi {
            if let Some(item) = node(t, i, group, piece, c.chunks.turn) {
                list.push(item);
            }
        }
    }
    if list.len() < 2 {
        return;
    }
    let mut terminals = vec![];
    let mut seen = vec![false; list.len()];
    let group_of = |v: usize| cut.partition_point(|&x| N + x <= v) - 1;
    for start in 0..list.len() {
        if seen[start] {
            continue;
        }
        let root = list[start].carry;
        let mut slots = vec![root];
        let mut path = vec![];
        let mut groups = 0;
        let mut j = start;
        loop {
            let item = list[j];
            seen[j] = true;
            path.push(item);
            let dest = N + item.at;
            slots.push(dest);
            groups |= 1 << item.group;
            let at = t.lives[dest].1 - 1;
            let Ok(k) = list.binary_search_by_key(&at, |v| v.at) else {
                break;
            };
            if list[k].carry != dest {
                break;
            }
            debug_assert!(list[k].group > item.group);
            j = k;
        }
        // Each participating role in a group gets a 4-bit cache key.
        if path.len() < 2 || path.iter().any(|item| pieces[item.group].roles.len() == 32) {
            continue;
        }
        results.chains += 1;
        results.bindings += path.len();
        if root >= N + cut[0] {
            let producer = &mut pieces[group_of(root)];
            producer.bound |= 1 << (root - N - producer.lo);
        }
        terminals.push((*slots.last().unwrap(), groups));
        for item in path {
            let piece = &mut pieces[item.group];
            let pos = item.at - piece.lo;
            let input = piece
                .incoming
                .iter()
                .position(|v| v.input == item.carry)
                .unwrap();
            let output = piece.fixed.iter().position(|&(i, _)| i == pos).unwrap();
            debug_assert_eq!(piece.incoming[input].required, 0);
            piece.bound |= 1 << pos;
            piece.roles.push(Role {
                op: item,
                groups,
                slots: slots.clone(),
                input,
                output,
            });
        }
    }
    if terminals.is_empty() {
        return;
    }
    for piece in pieces {
        piece.needs = 0;
        for i in piece.lo..piece.hi {
            if piece.edit.hidden(i) {
                continue;
            }
            for mut v in reads(piece.edit.op(t.p.ops[i])) {
                if let Some(role) = piece.roles.iter().find(|r| r.op.carry == v) {
                    v = role.slots[0];
                }
                if v >= N + piece.lo || v < N + cut[0] {
                    continue;
                }
                let mut need = 1 << group_of(v);
                if let Some(&(_, mask)) = terminals.iter().find(|&&(terminal, _)| terminal == v) {
                    need |= mask;
                }
                piece.needs |= need;
            }
        }
    }
}

pub(super) fn prepare(t: &Index<'_>, piece: &mut Piece, done: usize) {
    let mut phase = 0;
    piece.reward = 0;
    for role in &piece.roles {
        let k = role.step(done);
        phase = (phase << 4) | k as u128;
        piece.reward += usize::from(role.slots[k + 1] != role.op.at + N);
        let before = t.p.tiers[role.slots[k]];
        let after = t.p.tiers[role.slots[k + 1]];
        let (pos, old) = piece.fixed[role.output];
        piece.out[old] -= 1;
        piece.out[after] += 1;
        piece.fixed[role.output].1 = after;
        piece.base.tiers[pos] = after as u8;
        piece.incoming[role.input].tier = before;
        piece.incoming[role.input].current = role.slots[k];
        debug_assert_eq!(piece.incoming[role.input].channel, 0);
    }
    piece.phase = phase;
}
