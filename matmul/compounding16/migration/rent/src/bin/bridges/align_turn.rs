//! Exchange two product packets before rescheduling a k pair. A packet
//! is one product followed by zero or more contiguous reductions. Its
//! incoming partials and final consumer stay in place. Arithmetic values
//! may travel with a packet or use the destination tiers with a separate
//! choice for the final partial. Charge every shifted birth and retirement.
use super::{scramble, Code, Index, Op, Schedule, Task, N};
use crate::Z;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Turn {
    pub a: usize,
    pub b: usize,
    pub length: usize,
    pub third: Option<usize>,
    pub ends: [usize; 3],
}
impl Turn {
    fn directions(self) -> impl Iterator<Item = (usize, usize)> {
        [(self.a, self.b), (self.b, self.third.unwrap_or(self.a))]
            .into_iter()
            .chain(self.third.map(|d| (d, self.a)))
    }
    fn old(self, t: &Index<'_>) -> [usize; 2] {
        [self.a, self.b].map(|i| t.p.tiers[N + i + self.length - 1])
    }
    pub fn gain(self, t: &Index<'_>) -> i32 {
        if self.ends[0] == 0 || self.third.is_some() {
            return 0;
        }
        self.old(t).iter().sum::<usize>() as i32 - self.ends.iter().sum::<usize>() as i32
    }
    fn legal(self, t: &Index<'_>) -> bool {
        if self
            .directions()
            .any(|(a, b)| a.abs_diff(b) < self.length || a + self.length > t.p.ops.len())
        {
            return false;
        }
        for (src, dst) in self.directions() {
            for d in 1..self.length {
                let op = t.p.ops[src + d];
                if op.code != Code::Add {
                    return false;
                }
                let prev = N + src + d - 1;
                let other = if op.a == prev {
                    op.b
                } else if op.b == prev {
                    op.a
                } else {
                    return false;
                };
                if other >= N + dst + d {
                    return false;
                }
            }
            // The final old result is still read by its original consumer.
            let consumer = t.lives[N + src + self.length - 1].1 - 1;
            if consumer < dst + self.length || consumer >= t.p.ops.len() {
                return false;
            }
        }
        true
    }
    pub fn location(self, at: usize) -> usize {
        self.directions()
            .find_map(|(i, j)| (i == at).then_some(j))
            .unwrap_or(at)
    }
    pub fn source(self, at: usize) -> usize {
        self.directions()
            .find_map(|(i, j)| (j == at).then_some(i))
            .unwrap_or(at)
    }
    /// At a moved product, raw demand comes from the outer DP. At
    /// subsequent adds, both incoming arithmetic values retire here.
    pub fn deltas(self, t: &Index<'_>) -> Vec<(usize, [i16; Z])> {
        let mut shifts = vec![];
        for (i, (src, dst)) in self.directions().enumerate() {
            if self.ends[0] != 0 {
                // Interior arithmetic slots keep exactly the same live
                // intervals and tiers. Only outside terms retire at new
                // times. Terminal values also start at different cuts.
                for d in 1..self.length {
                    let op = t.p.ops[src + d];
                    let other = if op.a == N + src + d - 1 { op.b } else { op.a };
                    let mut move_end = [0i16; Z];
                    move_end[t.p.tiers[other]] = -1;
                    shifts.push((2 * (src + d + 1), move_end));
                    shifts.push((2 * (dst + d + 1), move_end.map(|x| -x)));
                }
                let old = t.p.tiers[N + src + self.length - 1];
                let new = self.ends[i];
                let mut from = [0i16; Z];
                let mut to = [0i16; Z];
                let mut end = [0i16; Z];
                from[old] += 1;
                to[new] -= 1;
                end[old] -= 1;
                end[new] += 1;
                shifts.push((2 * (src + self.length), from));
                shifts.push((2 * (dst + self.length), to));
                shifts.push((2 * t.lives[N + src + self.length - 1].1, end));
                continue;
            }
            for d in 0..self.length {
                let old = src + d;
                let new = dst + d;
                let mut free = [0i16; Z];
                free[t.p.tiers[N + old]] += 1;
                if d != 0 {
                    let o = t.p.ops[old];
                    free[t.p.tiers[o.a]] -= 1;
                    free[t.p.tiers[o.b]] -= 1;
                }
                shifts.push((2 * (old + 1), free));
                shifts.push((2 * (new + 1), free.map(|x| -x)));
            }
        }
        shifts.sort_unstable_by_key(|x| x.0);
        shifts
    }
    pub fn append(self, t: &Index<'_>, edits: &mut Vec<(usize, Op)>, tiers: &mut Vec<[usize; 2]>) {
        for (i, (src, dst)) in self.directions().enumerate() {
            for d in 0..self.length {
                let z = if self.ends[0] == 0 {
                    t.p.tiers[N + src + d]
                } else if d + 1 == self.length {
                    self.ends[i]
                } else {
                    t.p.tiers[N + dst + d]
                };
                if z != t.p.tiers[N + dst + d] {
                    tiers.push([dst + d, z]);
                }
                if d > 0 {
                    let mut op = t.p.ops[src + d];
                    let shift = |id| {
                        if id == N + src + d - 1 {
                            N + dst + d - 1
                        } else {
                            id
                        }
                    };
                    op.a = shift(op.a);
                    op.b = shift(op.b);
                    edits.push((dst + d, op));
                }
            }
            let old = N + src + self.length - 1;
            let new = N + dst + self.length - 1;
            let read = t.lives[old].1 - 1;
            let mut consumer = t.p.ops[read];
            if consumer.a == old {
                consumer.a = new;
            }
            if consumer.b == old {
                consumer.b = new;
            }
            edits.push((read, consumer));
        }
    }
}

/// Choose either direction of a cycle across three distinct outputs.
/// All three packets have the same number of contiguous operations.
fn cycles(s: &Schedule<'_, '_>, task: Task) -> Vec<Task> {
    let c = s.c;
    let [axis, _, k, l] = task.0;
    let mut list = vec![];
    let mut items = Vec::with_capacity(64);
    for line in task.lines() {
        for j in 0..16 {
            let output = if axis == 1 {
                16 * line + j
            } else {
                16 * j + line
            };
            for key in [k, l] {
                items.push((s.products[output][key], output, line, j, key));
            }
        }
    }
    items.sort_unstable();
    for (i, &(a, out_a, line_a, j_a, key_a)) in items.iter().enumerate() {
        for (r, &(b, out_b, line_b, j_b, key_b)) in items.iter().enumerate().skip(i + 1) {
            if s.t.rank[b] - s.t.rank[a] > c.align_turn {
                break;
            }
            if out_a == out_b {
                continue;
            }
            for &(d, out_d, line_d, j_d, key_d) in &items[r + 1..] {
                if s.t.rank[d] - s.t.rank[a] > c.align_turn {
                    break;
                }
                if out_d == out_a
                    || out_d == out_b
                    || (task.1.is_some() && line_a == line_b && line_b == line_d)
                {
                    continue;
                }
                let one = key_a == key_b && key_b == key_d;
                if c.align_style & 2 != 0 && !one || c.align_style & 8 != 0 && one {
                    continue;
                }
                if c.align_style & 16 != 0 && (j_a == j_b || j_b == j_d || j_a == j_d) {
                    continue;
                }
                for (b, d) in [(b, d), (d, b)] {
                    for length in (1 + usize::from(c.align_style & 4 != 0))..=c.align_run {
                        let m = Turn {
                            a,
                            b,
                            third: Some(d),
                            length,
                            ends: [0; 3],
                        };
                        if m.legal(s.t) {
                            list.push(Task(task.0, task.1, Some(m)))
                        }
                    }
                }
            }
        }
    }
    list
}

pub(super) fn candidates(s: &Schedule<'_, '_>, task: Task) -> Vec<Task> {
    let c = s.c;
    if c.align_turn == 0 {
        return vec![task];
    }
    let [axis, first, k, l] = task.0;
    let second = task.1.unwrap_or(first);
    let at = |line: usize, j: usize, key: usize| {
        let output = if axis == 1 {
            16 * line + j
        } else {
            16 * j + line
        };
        s.products[output][key]
    };
    let mut list = if c.align_rotate {
        cycles(s, task)
    } else {
        vec![]
    };
    if !c.align_rotate {
        for i in 0..16 {
            for j in 0..16 {
                if (task.1.is_none() && i >= j)
                    || (c.align_style & 1 != 0 && i != j)
                    || (c.align_style & 16 != 0 && i == j)
                {
                    continue;
                }
                for x in [k, l] {
                    for y in [k, l] {
                        if (c.align_style & 2 != 0 && x != y) || (c.align_style & 8 != 0 && x == y)
                        {
                            continue;
                        }
                        let a = at(first, i, x);
                        let b = at(second, j, y);
                        if s.t.rank[a].abs_diff(s.t.rank[b]) > c.align_turn {
                            continue;
                        }
                        for length in (1 + usize::from(c.align_style & 4 != 0))..=c.align_run {
                            let turn = Turn {
                                a: a.min(b),
                                b: a.max(b),
                                length,
                                third: None,
                                ends: [0; 3],
                            };
                            if turn.legal(s.t) {
                                let mut next = task;
                                next.2 = Some(turn);
                                list.push(next);
                            }
                        }
                    }
                }
            }
        }
    }
    if c.align_places > 0 && list.len() > c.align_places {
        list.sort_unstable_by_key(|x| {
            let m = x.2.unwrap();
            scramble(
                c.stream.seed as u64
                    ^ ((m.a as u64) << 32)
                    ^ ((m.b as u64) << 8)
                    ^ m.length as u64
                    ^ ((m.third.unwrap_or(0) as u64) << 48),
            )
        });
        list.truncate(c.align_places);
    }
    if c.align_end == 0 {
        return list;
    }
    let mut out = vec![];
    for task in list {
        let m = task.2.unwrap();
        let [a, b] = m.old(s.t);
        if c.align_end == 1 {
            let ends = if let Some(d) = m.third {
                [b, s.t.p.tiers[N + d + m.length - 1], a]
            } else {
                [b, a, 0]
            };
            out.push(Task(task.0, task.1, Some(Turn { ends, ..m })));
        } else {
            let range =
                |old| std::iter::once(old).chain((1..=c.align_end).filter(move |&x| x != old));
            for x in range(a) {
                for y in range(b) {
                    out.push(Task(
                        task.0,
                        task.1,
                        Some(Turn {
                            ends: [x, y, 0],
                            ..m
                        }),
                    ));
                }
            }
        }
    }
    out
}
