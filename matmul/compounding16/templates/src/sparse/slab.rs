//! Compare each short run of a repeated input with the corresponding
//! positions in other two-k panels. Normalize by order of use, so a change
//! in traversal direction or row numbering does not change the pattern.
use super::*;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use targets::{intersects, Target};

#[derive(Clone, Debug)]
pub struct Params {
    pub min: usize,
    pub max: usize,
    pub axis: usize,
    pub stage: usize,
    pub edge: usize,
    pub weight: i32,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            min: 2,
            max: 4,
            axis: 3,
            stage: 7,
            edge: 7,
            weight: 45,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Pattern {
    pub from: usize,
    pub order: Vec<usize>,
    pub old: i32,
    pub template: i32,
}
impl Pattern {
    pub fn distance(&self, t: &Trace<'_>, ops: impl Iterator<Item = usize>) -> (usize, i32) {
        let mut order = vec![];
        let mut discord = 0;
        for i in ops {
            if t.p.ops[i].code != Code::Mul {
                continue;
            }
            let key = term(t, i);
            if let Some(at) = self.order.iter().position(|&x| x == key) {
                discord += order.iter().filter(|&&j| j > at).count() as i32;
                order.push(at);
            }
        }
        (order.len(), discord)
    }
    pub fn bind(&self, w: &mut Window, t: &Trace<'_>) {
        if self.order.is_empty() {
            return;
        }
        let mut previous = 0;
        for &idx in &self.order {
            if let Some((j, task)) = w
                .tasks
                .iter_mut()
                .enumerate()
                .find(|(_, a)| a.copy_tier == 0 && term(t, a.op) == idx)
            {
                task.leads = previous;
                previous |= 1u16 << j;
            }
        }
    }
}

fn term(t: &Trace<'_>, i: usize) -> usize {
    let code = t.tags[N + i];
    ((code >> 16) * 16 + code.trailing_zeros()) as usize
}
// Column halves use the 5,5,6 row strips in opposite orders.
fn panel(output: usize) -> usize {
    let row = (output / 16 / 5).min(2);
    if output % 16 < 8 {
        row
    } else {
        5 - row
    }
}
fn stage(b: usize, k: usize) -> usize {
    let q = if b.is_multiple_of(2) {
        k / 2
    } else {
        7 - k / 2
    };
    match q {
        0 => 1,
        7 => 4,
        _ => 2,
    }
}
struct Sample {
    first: usize,
    last: usize,
    labels: Vec<usize>,
    k: usize,
    v: usize,
    cost: i32,
}

/// Include the cost of short relays. Exclude distant compulsory imports
/// and final output placement, both mostly set by the other panels.
fn costs(tr: &Trace<'_>) -> Vec<i32> {
    let p = tr.p;
    let mut leaves = vec![0i32; p.tiers.len()];
    for (i, op) in p.ops.iter().enumerate().rev() {
        match op.code {
            Code::Copy => leaves[op.a] += leaves[N + i],
            Code::Mul => {
                leaves[op.a] += 1;
                leaves[op.b] += 1
            }
            Code::Add => (),
        }
    }
    let mut fee = vec![0; p.tiers.len()];
    for (i, op) in p.ops.iter().enumerate() {
        if op.code == Code::Copy && tr.tags[op.a] >> 31 != 0 && p.tiers[op.a] <= 6 {
            fee[N + i] = fee[op.a] + 100 * p.tiers[op.a] as i32 / leaves[N + i].max(1)
        }
    }
    for (a, &z) in fee.iter_mut().zip(&p.tiers) {
        *a += 100 * z as i32;
    }
    fee
}
pub(super) fn all(t: &Trace<'_>, args: &Args, c: &Options) -> Vec<Target> {
    let p = &c.slab;
    let mut strips: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    let mut pos = [0usize; 4096];
    for (j, &i) in t.slots.iter().enumerate() {
        let q = term(t, i);
        pos[q] = j;
        let b = panel(q / 16);
        let op = t.p.ops[i];
        for v in [op.a, op.b] {
            let id = t.tags[v] as usize & 511;
            if p.axis & (1 << (id / 256)) != 0 {
                strips.entry((id, b)).or_default().push((j, v))
            }
        }
    }
    let charge = costs(t);
    let mut families = BTreeMap::<[usize; 5], Vec<Sample>>::new();
    for ((id, b), items) in strips {
        let side = id / 256;
        let k = if side == 0 { id % 16 } else { (id - 256) / 16 };
        let height = if b == 2 || b == 3 { 6 } else { 5 };
        if p.stage & stage(b, k) == 0 {
            continue;
        }
        for n in p.min..=p.max {
            for (off, slice) in items.windows(n).enumerate() {
                let edge = if off == 0 {
                    1
                } else if off + n == items.len() {
                    4
                } else {
                    2
                };
                if p.edge & edge == 0 {
                    continue;
                }
                let (first, v) = slice[0];
                let last = slice[n - 1].0 + 1;
                let mut cost = 0;
                let mut labels = vec![];
                for &(j, x) in slice {
                    let i = t.slots[j];
                    let op = t.p.ops[i];
                    let u = if x == op.a { op.b } else { op.a };
                    let out = term(t, i) / 16;
                    labels.push(out);
                    let other = t.slots[pos[16 * out + (k ^ 1)]];
                    cost += charge[x]
                        + charge[u] / 2
                        + 80 * (t.p.tiers[N + i] + t.p.tiers[N + other]) as i32;
                }
                families
                    .entry([side, height, stage(b, k), n, off])
                    .or_default()
                    .push(Sample {
                        first,
                        last,
                        labels,
                        k,
                        v,
                        cost,
                    });
            }
        }
    }
    let mut out = vec![];
    for (shape, mut family) in families {
        family.sort_by_key(|s| (s.cost, s.first, s.v));
        for s in &family {
            if s.first < args.from
                || s.first >= args.to
                || intersects(s.first, s.last, c)
                || s.last - s.first > c.gap
            {
                continue;
            }
            // A transfer must come from a different panel or k pair.
            let Some(d) = family.iter().find(|d| {
                d.first.abs_diff(s.first) >= args.distance
                    && (d.k / 2 != s.k / 2 || panel(d.labels[0]) != panel(s.labels[0]))
            }) else {
                continue;
            };
            let mut mapped = vec![];
            for (&a, &b) in s.labels.iter().zip(&d.labels) {
                for x in 0..2 {
                    mapped.push((pos[b * 16 + (d.k ^ x)], a * 16 + (s.k ^ x)))
                }
            }
            mapped.sort_unstable();
            let pattern = Pattern {
                from: d.first,
                order: mapped.into_iter().map(|x| x.1).collect(),
                old: s.cost,
                template: d.cost,
            };
            let mut labels = s.labels.clone();
            labels.sort_unstable();
            let benefit = match c.kind.as_str() {
                "absolute" => s.cost,
                _ => s.cost - d.cost,
            };
            out.push(Target {
                v: s.v,
                first: s.first,
                last: s.last,
                labels,
                near: shape[4],
                kind: if shape[0] == 0 { "row" } else { "column" },
                benefit,
                pattern,
                gate: None,
                anchor: None,
            });
        }
    }
    if c.shuffle {
        Rng(args.cfg.seed).shuffle(&mut out)
    } else {
        out.sort_by_key(|s| {
            (
                Reverse(100 * s.benefit / s.labels.len() as i32),
                s.last - s.first,
                s.first,
                s.v,
            )
        })
    }
    out.truncate(args.count);
    out
}
