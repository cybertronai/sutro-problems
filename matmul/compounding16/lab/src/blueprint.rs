//! Emit an independent classical program from dimensions alone. The
//! baseline follows design.py and shares no IR with any warm start.
use sutro16::{Code, Op, Program};
use sutro_copy_search::{Cell, Mt, Room};
const N: usize = 512;
const EMPTY: usize = usize::MAX;

#[derive(Clone, Debug)]
pub struct Design {
    pub split: usize,
    /// Two row partitions, in visit order within each column panel.
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub inner: Vec<usize>,
    pub order: usize,
    pub relay: usize,
    pub weave: usize,
    pub serial: bool,
    pub seed: u32,
}
impl Default for Design {
    fn default() -> Self {
        Self {
            split: 8,
            left: vec![5, 5, 6],
            right: vec![6, 5, 5],
            inner: vec![2; 8],
            order: 0,
            relay: 0,
            weave: 0,
            serial: false,
            seed: 1,
        }
    }
}
fn partition(line: &[usize], counts: &[usize]) -> Vec<Vec<usize>> {
    let mut at = 0;
    counts
        .iter()
        .map(|&len| {
            let out = line[at..at + len].to_vec();
            at += len;
            out
        })
        .collect()
}
/// A walk over the rows and columns of one rectangle. Every coordinate
/// is visited once for each chunk of contracted indices.
impl Design {
    pub fn arithmetic(&self) -> Result<Program, String> {
        let valid = |list: &Vec<usize>| {
            list.iter().all(|&k| (1..=16).contains(&k)) && list.iter().sum::<usize>() == 16
        };
        if !(1..16).contains(&self.split)
            || !valid(&self.left)
            || !valid(&self.right)
            || !valid(&self.inner)
            || self.order > 6
            || self.relay > 4
            || self.weave > 4
        {
            return Err("invalid partition".into());
        }
        let mut rng = Mt::native(self.seed);
        let mut ops = Vec::with_capacity(7936);
        let mut emit = |code, a, b| {
            ops.push(Op { code, a, b });
            ops.len() - 1 + N
        };
        let mut acc = vec![EMPTY; 256];
        let mut flip = false;
        let mut reverse = false;
        let mut band = 0;
        let all = (0..16).collect::<Vec<usize>>();
        let mut ids = all.clone();
        let mut groups = partition(&all, &self.inner);
        for (panel, cols) in [0..self.split, self.split..16].iter().cloned().enumerate() {
            let right = panel == 1;
            if right {
                ids.reverse();
                match self.weave {
                    1 => rng.shuffle(&mut ids),
                    2 => {
                        let shift = 1 + rng.below(5);
                        ids.rotate_left(shift)
                    }
                    3 => {
                        for i in 0..4 {
                            let s = 4 * i;
                            rng.shuffle(&mut ids[s..s + 4])
                        }
                    }
                    4 => {
                        let shift = 1 + rng.below(15);
                        groups = partition(
                            &all.iter().map(|&k| (k + shift) % 16).collect::<Vec<_>>(),
                            &self.inner,
                        );
                        if band % 2 == 1 {
                            groups.reverse()
                        }
                    }
                    _ => {}
                }
            }
            let mut blocks = partition(&ids, if right { &self.right } else { &self.left });
            if right {
                for row in &mut blocks {
                    row.reverse()
                }
            }
            for rows in blocks {
                for (idx, group) in groups.iter().enumerate() {
                    let mut js = cols.clone().collect::<Vec<_>>();
                    if idx % 2 == 1 {
                        js.reverse()
                    }
                    let mut line = rows.clone();
                    if self.order == 4 {
                        rng.shuffle(&mut line)
                    }
                    for (step, j) in js.into_iter().enumerate() {
                        let mut visit = line.clone();
                        let count = visit.len();
                        if reverse && self.order != 1 {
                            visit.reverse()
                        }
                        match self.order {
                            2 if count > 3 && step % 2 == 0 => visit.swap(1, count - 2),
                            3 => visit.rotate_left((step / 2) % count),
                            4 if count > 2 => rng.shuffle(&mut visit[1..count - 1]),
                            5 if count > 2 => {
                                let t = 1 + rng.below(count - 1);
                                visit.swap(1, t)
                            }
                            6 => {
                                if step > 0 {
                                    let t = 1 + step % count;
                                    visit.rotate_right(t % count)
                                }
                            }
                            _ => {}
                        }
                        for i in visit {
                            let g = i * 16 + j;
                            let mut v = if self.serial { acc[g] } else { EMPTY };
                            for pos in 0..group.len() {
                                let k = group[if flip { group.len() - pos - 1 } else { pos }];
                                let mul = emit(Code::Mul, i * 16 + k, 256 + k * 16 + j);
                                v = if v == EMPTY {
                                    mul
                                } else {
                                    emit(Code::Add, v, mul)
                                }
                            }
                            if !self.serial && acc[g] != EMPTY {
                                v = emit(Code::Add, acc[g], v)
                            }
                            acc[g] = v;
                            flip = !flip;
                        }
                        reverse = !reverse;
                    }
                }
                groups.reverse();
                band += 1;
            }
        }
        let p = Program {
            tiers: vec![1; N + ops.len()],
            ops,
            outputs: acc,
        };
        p.tags()?;
        Ok(p)
    }
    pub fn construct(&self) -> Result<Program, String> {
        let p = self.arithmetic()?;
        let mut requests = vec![vec![]; N];
        // Mutate the operand numbers in the unplaced arithmetic first.
        for (i, op) in p.ops.iter().enumerate() {
            if op.code == Code::Mul {
                requests[op.a].push((i, 0));
                requests[op.b].push((i, 1));
            }
        }
        let mut before = vec![vec![]; p.ops.len()];
        let mut size = p.tiers.len();
        let mut copy = |t: usize, v| {
            let x = size;
            size += 1;
            before[t].push((x, v));
            x
        };
        let mut ops = p.ops;
        for (v, uses) in requests.iter().enumerate() {
            assert_eq!(uses.len(), 16);
            let a = v < 256;
            let threshold = if a { 72 } else { 35 };
            let mut old = v;
            let mut offset = 0;
            let mut group = 0;
            while offset < uses.len() {
                let mut end = offset + 1;
                while end < uses.len() && uses[end].0 - uses[end - 1].0 <= threshold {
                    end += 1
                }
                let head = uses[offset].0;
                let tail = uses[end - 1].0;
                let mut supply = |t: usize, port, raw| {
                    if port == 0 {
                        ops[t].a = raw
                    } else {
                        ops[t].b = raw
                    }
                };
                if end == offset + 1 {
                    supply(head, uses[offset].1, old)
                } else {
                    let warm = if head < 11 && group == 0 {
                        old
                    } else {
                        copy(head, old)
                    };
                    let hot = if a && warm != old && end - offset > 3 && self.relay != 4 {
                        copy(head, warm)
                    } else {
                        warm
                    };
                    for &(t, port) in &uses[offset..end] {
                        supply(t, port, if t == head { warm } else { hot });
                    }
                    if end < uses.len()
                        && self.relay != 1
                        && (self.relay == 2
                            || a && head > 2800
                            || !a && (group > 0 || !(900..=3900).contains(&head)))
                    {
                        if self.relay == 3 {
                            old = copy(head, warm);
                        } else {
                            let mut source = hot;
                            if a {
                                source = copy(tail, hot);
                                supply(tail, uses[end - 1].1, source);
                            }
                            old = copy(tail, source);
                        }
                    }
                }
                offset = end;
                group += 1;
            }
        }
        let mut ids = vec![EMPTY; size];
        for (i, v) in ids.iter_mut().take(N).enumerate() {
            *v = i
        }
        let mut list = Vec::with_capacity(size - N);
        for (t, op) in ops.iter().enumerate() {
            for &(v, source) in &before[t] {
                let x = ids[source];
                ids[v] = N + list.len();
                list.push(Op {
                    code: Code::Copy,
                    a: x,
                    b: x,
                });
            }
            ids[t + N] = N + list.len();
            list.push(Op {
                code: op.code,
                a: ids[op.a],
                b: ids[op.b],
            });
        }
        let mut q = Program {
            ops: list,
            tiers: vec![1; size],
            outputs: p.outputs.iter().map(|&v| ids[v]).collect(),
        };
        greedy(&mut q)?;
        q.verify()?;
        q.addresses()?;
        Ok(q)
    }
}
/// Charge long residence against multiple reads. Range-minimum lookups
/// avoid building a fresh rectangular occupancy matrix per candidate.
pub fn greedy(p: &mut Program) -> Result<(), String> {
    let life = p.lives();
    if life.iter().any(|&(a, b, w)| w == 0 || a >= b) {
        return Err("dead initial code".into());
    }
    let mut best = usize::MAX;
    let mut levels = vec![0; life.len()];
    let mut costs = vec![0.0; life.len()];
    for (add, power) in [(0, 1.15), (1, 1.3), (0, 1.9), (2, 1.45), (3, 1.75)] {
        let mut ids = (0..life.len()).collect::<Vec<_>>();
        let mut room = Room::new(30, p.ops.len() + 1);
        for (i, &(l, r, w)) in life.iter().enumerate() {
            costs[i] = (r - l + add) as f64 / (w as f64).powf(power);
        }
        ids.sort_unstable_by(|&a, &b| costs[a].total_cmp(&costs[b]).then(a.cmp(&b)));
        let mut cost = 0;
        for v in ids {
            let (a, b, w) = life[v];
            let z = (1..=room.k)
                .find(|&z| room.end(z, a) >= b)
                .ok_or("no storage available for initial design")?;
            room.change(Cell { a, b, z }, false);
            levels[v] = z;
            cost += z * w;
        }
        if cost < best {
            p.tiers.copy_from_slice(&levels);
            best = cost
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::sha256;
    #[test]
    fn exact_independent_design() {
        let q = Design::default().construct().unwrap();
        assert_eq!(q.verify().unwrap(), 66881);
        assert_eq!(
            sha256(&q.emit().unwrap()),
            "eab31165f3a4d10205b8d310d5aa76862816ecfccc2c29346dea7ef3e26a28b3"
        );
    }
    #[test]
    fn variable_rows_and_pairs() {
        for i in 0..7 {
            let d = Design {
                left: vec![6, 4, 6],
                right: vec![5, 4, 3, 4],
                split: 5 + i,
                order: i,
                inner: vec![1, 2, 3, 2, 3, 2, 2, 1],
                relay: i % 5,
                serial: i % 2 == 0,
                weave: i % 5,
                ..Default::default()
            };
            let q = d.construct().unwrap();
            assert_eq!(q.ops.iter().filter(|op| op.code == Code::Mul).count(), 4096);
            assert!(q.emit().is_ok());
        }
    }
}
