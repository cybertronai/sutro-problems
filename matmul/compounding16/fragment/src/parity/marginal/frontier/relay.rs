//! Exact transfer closure at one cut, plus backtracking through a
//! chosen fixed schedule. Transfers consume one read and free the
//! previous address. A value can move again before its next use.
use super::{Layer, Line, Machine, Patterns, Readers, Trace, EMPTY, N, NONE, SLOTS};
use sutro16::{Code, Op, Program};

/// A difference between two feasible assignments costs the sum of
/// prices on its departing bits. If one address is vacant, a feasible
/// destination can always be reached by moving a differing value to
/// the vacant side. Two full tiers allow no first move.
///
/// To price all destinations quickly, first relax cheap-to-dear arcs
/// and then dear-to-cheap arcs. Intermediate masks in this calculation
/// can overdraw the dear tier. Replay orders the same set of bit flips
/// to keep every actual intermediate mask feasible.
pub(super) struct Moves {
    states: usize,
    down: Vec<(usize, usize)>,
}
impl Moves {
    fn new(s: &Patterns, low: usize, full: bool) -> Self {
        let mut states = s.masks.len();
        let mut down = vec![];
        if !full {
            let mut ids = s.ids.clone();
            for (mask, id) in ids.iter_mut().enumerate() {
                if *id == NONE && mask.count_ones() as usize <= low {
                    *id = states;
                    states += 1;
                }
            }
            for (mask, &i) in ids.iter().enumerate().rev() {
                if i == NONE {
                    continue;
                }
                let mut left = mask;
                while left != 0 {
                    let bit = left & left.wrapping_neg();
                    down.push((i, ids[mask ^ bit]));
                    left ^= bit;
                }
            }
        }
        Self { states, down }
    }

    fn close(&self, lines: &mut Vec<Line>, [a, b]: [usize; 2]) {
        let n = lines.len();
        lines.resize(self.states, EMPTY);
        for &(i, j) in &self.down {
            let mut v = lines[i];
            v.cost += a as i32;
            if v.better(lines[j]) {
                lines[j] = v;
            }
        }
        for &(i, j) in self.down.iter().rev() {
            let mut v = lines[j];
            v.cost += b as i32;
            if v.better(lines[i]) {
                lines[i] = v;
            }
        }
        lines.truncate(n);
    }
}
impl Machine {
    pub(super) fn transfers(&mut self) {
        self.moves = self
            .sets
            .iter()
            .enumerate()
            .map(|(n, s)| Moves::new(s, 2 * self.tier[0] - 1, n + 1 == self.sets.len()))
            .collect();
    }
}
impl Layer {
    pub(super) fn close(&mut self, m: &Machine) {
        if let Some(graph) = m.moves.get(self.live.len()) {
            graph.close(&mut self.lines, m.tier)
        }
    }
}

// One backpointer records the previous live assignment, its permutation
// before the reads, and the post-write assignment before any transfers.
// The low ten bits are initialized to the previous live assignment.
const MASK: usize = (1 << SLOTS) - 1;
pub(super) fn record(line: &mut Line, read: usize, birth: usize, skip: bool) {
    line.history |= read << SLOTS | birth << (SLOTS * 2) | usize::from(skip) << (SLOTS * 3);
}
struct Cut {
    live: Vec<usize>,
    prior: Vec<usize>,
    mask: usize,
}
impl Cut {
    fn new(row: &Layer) -> Self {
        Self {
            live: row.live.clone(),
            prior: row.lines.iter().map(|x| x.history).collect(),
            mask: NONE,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Assignment {
    pub program: Program,
    pub inserted: usize,
    pub omitted: usize,
}

/// Optimize moves within two tiers, preserving all scheduled operations
/// except redundant last-use copies. Mask 4 permits permutations of
/// arithmetic users, mask 8 also reassigns raw aliases as in select_readers.
pub fn assign(t: &Trace<'_>, tiers: [usize; 2], mask: usize) -> Result<Assignment, String> {
    let mut m = Machine::new(tiers)?;
    m.readers = Readers::new(t, tiers, mask);
    m.transfers();
    m.record = true;
    let mut row = Layer::initial(&m, t)?;
    let mut cuts = Vec::with_capacity(t.p.ops.len() + 1);
    cuts.push(Cut::new(&row));
    for i in 0..t.p.ops.len() {
        for (x, &source) in row.lines.iter_mut().zip(&m.sets[row.live.len()].masks) {
            x.history = source;
        }
        row.ordinary(&mut m, t, i)?;
        cuts.push(Cut::new(&row));
    }
    m.record = false;
    for (x, &source) in row.lines.iter_mut().zip(&m.sets[row.live.len()].masks) {
        x.history = source;
    }
    let best = row.settle(&mut m, t)?;
    let mut current = best.history;
    for c in cuts.iter_mut().rev() {
        c.mask = current;
        let id = m.sets[c.live.len()].ids[current];
        current = *c.prior.get(id).ok_or("missing relay backpointer")? & MASK;
    }
    let q = emit(&m, t, &cuts)?;
    if q.program.verify()? != best.cost as usize {
        return Err(format!(
            "relay cost mismatch {} vs {}",
            q.program.score(),
            best.cost
        ));
    }
    q.program.addresses()?;
    Ok(q)
}

fn emit(m: &Machine, t: &Trace<'_>, cuts: &[Cut]) -> Result<Assignment, String> {
    let [a, b] = m.tier;
    let tier = |mask: usize, i: usize| if mask & (1 << i) != 0 { a } else { b };
    let mut q = Program {
        tiers: t.p.tiers[..N].to_vec(),
        ops: Vec::with_capacity(t.p.ops.len()),
        outputs: vec![],
    };
    let mut map = (0..t.p.tiers.len()).collect::<Vec<_>>();
    for (i, &v) in cuts[0].live.iter().enumerate() {
        q.tiers[v] = tier(cuts[0].mask, i);
    }
    let mut inserted = 0;
    let mut omitted = 0;
    for (i, &op) in t.p.ops.iter().enumerate() {
        let old = &cuts[i];
        let new = &cuts[i + 1];
        let ptr = new.prior[m.sets[new.live.len()].ids[new.mask]];
        let read = (ptr >> SLOTS) & MASK;
        let mut active = (ptr >> (SLOTS * 2)) & MASK;
        let skip = ptr >> (SLOTS * 3) != 0;
        // Realize any chosen same-label permutations using disjoint
        // cheap/dear exchanges of the corresponding live value names.
        let mut left = old.mask & !read;
        let mut right = read & !old.mask;
        while left != 0 {
            let j = left.trailing_zeros() as usize;
            let source = old.live[j];
            let k = (0..old.live.len())
                .find(|&k| {
                    right & (1 << k) != 0 && m.readers.old[old.live[k]] == m.readers.old[source]
                })
                .ok_or("unmatched reader permutation")?;
            map.swap(source, old.live[k]);
            left &= left - 1;
            right ^= 1 << k;
        }
        if right != 0 {
            return Err("unbalanced reader permutation".into());
        }
        let input = |v: usize| {
            let mut id = map[v];
            if m.readers.mode & 8 == 0 || t.live[v].1 == i + 1 || m.readers.old[v] >= N {
                return id;
            }
            let name = m.readers.old[v];
            if !old.live.iter().any(|&x| m.readers.old[x] == name) {
                return id;
            }
            for &x in old.live.iter().chain(&m.readers.fixed[name]) {
                let (s, e, _) = t.live[x];
                if m.readers.old[x] == name
                    && s < i + 1
                    && i + 1 < e
                    && q.tiers[map[x]] < q.tiers[id]
                {
                    id = map[x];
                }
            }
            id
        };
        let src = input(op.a);
        let z = if m.tier.contains(&t.p.tiers[N + i]) {
            tier(active, new.live.len() - 1)
        } else {
            t.p.tiers[N + i]
        };
        if skip {
            if op.code != Code::Copy || q.tiers[src] != z {
                return Err("invalid terminal copy skip".into());
            }
            map[N + i] = src;
            omitted += 1;
        } else {
            let second = if op.code == Code::Copy {
                src
            } else {
                input(op.b)
            };
            q.ops.push(Op {
                code: op.code,
                a: src,
                b: second,
            });
            map[N + i] = q.tiers.len();
            q.tiers.push(z);
        }
        while active != new.mask {
            let n = active.count_ones() as usize;
            let j = (0..new.live.len())
                .find(|&j| {
                    (active ^ new.mask) & (1 << j) != 0
                        && if active & (1 << j) != 0 {
                            new.live.len() - n < 2 * b - 1
                        } else {
                            n < 2 * a - 1
                        }
                })
                .ok_or("no available address for relay")?;
            let v = new.live[j];
            let src = map[v];
            active ^= 1 << j;
            q.ops.push(Op {
                code: Code::Copy,
                a: src,
                b: src,
            });
            map[v] = q.tiers.len();
            q.tiers.push(tier(active, j));
            inserted += 1;
        }
    }
    q.outputs = t.p.outputs.iter().map(|&v| map[v]).collect();
    Ok(Assignment {
        program: q,
        inserted,
        omitted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fast_closure_matches_every_path_of_legal_single_moves() {
        for tiers in [[1, 2], [1, 3], [1, 4], [1, 5], [2, 3], [2, 4]] {
            let mut m = Machine::new(tiers).unwrap();
            m.transfers();
            for (n, (s, graph)) in m.sets.iter().zip(&m.moves).enumerate() {
                for origin in 0..s.masks.len() {
                    let mut fast = vec![EMPTY; s.masks.len()];
                    fast[origin] = Line {
                        cost: 0,
                        history: origin,
                        bonus: 1,
                    };
                    let mut slow = fast.clone();
                    graph.close(&mut fast, tiers);
                    for _ in 0..n {
                        let prior = slow.clone();
                        for (&mask, &start) in s.masks.iter().zip(&prior) {
                            for bit in 0..n {
                                let change = 1 << bit;
                                let j = s.ids[mask ^ change];
                                if j == NONE {
                                    continue;
                                }
                                let mut v = start;
                                v.cost += tiers[usize::from(mask & change == 0)] as i32;
                                if v.better(slow[j]) {
                                    slow[j] = v;
                                }
                            }
                        }
                    }
                    assert_eq!(fast, slow, "tiers {tiers:?}, n {n}, origin {origin}");
                }
            }
        }
    }
    #[test]
    fn decoded_relay_costs_match_the_selection_on_every_pair() {
        let p = super::super::tests::program();
        let t = Trace::new(&p).unwrap();
        for tiers in [[1, 2], [1, 3], [1, 4], [1, 5], [2, 3], [2, 4]] {
            for mask in [0, 4, 8] {
                let projected = super::super::select_relays(&t, tiers, &[], 1, mask).unwrap();
                let result = assign(&t, tiers, mask).unwrap();
                let q = Program::parse(&result.program.emit().unwrap()).unwrap();
                assert_eq!(q.verify().unwrap(), projected.cost);
                assert!(q.score() <= p.score());
                assert_eq!(q.ops.len() + result.omitted, p.ops.len() + result.inserted);
                Trace::new(&q).unwrap();
            }
        }
    }
}
