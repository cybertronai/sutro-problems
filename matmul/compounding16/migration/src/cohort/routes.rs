//! Reconnect one left operand at a time. Every frame consumes each such
//! raw once, which allows contracting its interior chain to zero, one,
//! or two copies while preserving the original exterior carrier.
use super::{Gap, Line, Resident, Row};
use crate::trace::{Trace, N, X};
use sutro16::{Code, Op};

struct Envelope<'a> {
    t: &'a Trace<'a>,
    lo: usize,
    hi: usize,
    removed: &'a [usize],
}
fn uses(line: &Line, v: usize) -> bool {
    line.1.a == v || line.1.b == v
}
fn copy(v: usize, x: usize, z: usize) -> Line {
    (
        v,
        Op {
            code: Code::Copy,
            a: x,
            b: x,
        },
        z,
    )
}
impl Envelope<'_> {
    fn build(&self, mut rows: Vec<Row>, lines: &[Line], delta: i32) -> Option<Gap> {
        let t = self.t;
        let tier = |v: usize| {
            lines
                .iter()
                .find(|line| line.0 == v)
                .map_or_else(|| t.p.tiers[v], |line| line.2)
        };
        for row in &mut rows {
            if row.src != X
                && row.dependency == 0
                && (row.src >= t.life.len() || t.life[row.src].0 > self.lo)
            {
                row.ready = 1 + lines.iter().position(|line| line.0 == row.src)?;
            }
            for j in 0..2 {
                let v = row.left[j];
                if v >= t.life.len() || t.life[v].0 > self.lo {
                    row.arrival[j] = 1 + lines.iter().position(|line| line.0 == v)?
                }
                row.hold[j] = lines
                    .iter()
                    .rposition(|line| uses(line, v))
                    .map_or(0, |i| i + 1);
                row.release[j] = if v < t.life.len() && t.life[v].1 > self.hi {
                    0
                } else {
                    tier(v)
                };
            }
        }
        let mut fixed = Vec::new();
        for (i, &line) in lines.iter().enumerate() {
            let op = line.1;
            let mut item = Resident {
                line,
                release: [0; 2],
                wait: [None; 2],
                users: [0; 2],
                dependencies: 0,
            };
            for (port, x) in [op.a, op.b].into_iter().enumerate() {
                if port == 1 && op.code == Code::Copy {
                    break;
                }
                if self.removed.contains(&x) {
                    let j = rows.iter().position(|r| r.dest == x)?;
                    item.dependencies |= 1 << j;
                    if x >= t.life.len() {
                        item.release[port] = rows[j].exit;
                        continue;
                    }
                }
                if x < t.life.len() && t.life[x].1 > self.hi
                    || lines[i + 1..].iter().any(|other| uses(other, x))
                {
                    continue;
                }
                item.release[port] = tier(x);
                item.wait[port] = rows
                    .iter()
                    .enumerate()
                    .find_map(|(r, row)| row.left.iter().position(|&u| u == x).map(|k| (r, k)));
            }
            fixed.push(item);
        }
        Some(Gap {
            paired: false,
            slide: 0,
            path: vec![],
            bypass: None,
            locked: vec![],
            channels: None,
            cut: self.lo,
            room: t.free[self.lo],
            after: t.free[self.hi],
            rows,
            fixed,
            delta,
        })
    }
    fn alternatives(&self, rows: &[Row], lines: &[Line], out: &mut Vec<Gap>) {
        let t = self.t;
        for (index, row) in rows.iter().enumerate() {
            'left: for j in 0..2 {
                let old = row.left[j];
                let key = t.tags[old];
                let mut src = if t.life[old].0 <= self.lo { old } else { X };
                let mut dest = X;
                let mut copies = vec![];
                let mut old_price = t.p.tiers[old];
                for (i, &(v, op, _)) in lines.iter().enumerate() {
                    if op.code == Code::Mul && (t.tags[op.a] == key || t.tags[op.b] == key) {
                        continue 'left;
                    }
                    if t.tags[v] != key {
                        continue;
                    }
                    debug_assert_eq!(op.code, Code::Copy);
                    copies.push(i);
                    old_price += t.p.tiers[op.a];
                    if t.life[op.a].0 <= self.lo {
                        if src != X && src != op.a {
                            continue 'left;
                        }
                        src = op.a;
                    }
                    if t.life[v].1 > self.hi {
                        if dest != X {
                            continue 'left;
                        }
                        dest = v;
                    }
                }
                if src == X || copies.is_empty() {
                    continue;
                }
                let mut offer = |supplier: usize, relay: &[Line]| {
                    let z = |v: usize| {
                        relay
                            .iter()
                            .find(|l| l.0 == v)
                            .map_or(t.p.tiers[v], |l| l.2)
                    };
                    let cost = z(supplier) + relay.iter().map(|l| z(l.1.a)).sum::<usize>();
                    let delta = cost as i32 - old_price as i32;
                    if delta > 1 {
                        return;
                    }
                    let mut next = Vec::<Line>::new();
                    for (i, &line) in lines.iter().enumerate() {
                        if !copies.contains(&i) {
                            next.push(line);
                            continue;
                        }
                        if i == copies[0] && !relay.is_empty() {
                            next.push(relay[0])
                        }
                        if i == copies[copies.len() - 1] && relay.len() > 1 {
                            next.push(relay[1])
                        }
                    }
                    if supplier == old && next == lines {
                        return;
                    }
                    let mut assignment = rows.to_vec();
                    assignment[index].left[j] = supplier;
                    if let Some(q) = self.build(assignment, &next, delta) {
                        out.push(q)
                    }
                };
                if dest == X {
                    offer(src, &[])
                } else {
                    let forward = copy(dest, src, t.p.tiers[dest]);
                    offer(src, &[forward]);
                    offer(dest, &[forward]);
                }
                let Some(tmp) = copies.iter().map(|&i| lines[i].0).find(|&v| v != dest) else {
                    continue;
                };
                for z in 1..=4 {
                    let capture = copy(tmp, src, z);
                    if dest == X {
                        offer(tmp, &[capture])
                    } else {
                        let path = [capture, copy(dest, tmp, t.p.tiers[dest])];
                        offer(tmp, &path);
                        offer(dest, &path);
                        offer(src, &path);
                    }
                }
            }
        }
    }
}
pub(super) fn specified(
    t: &Trace<'_>,
    range: (usize, usize),
    removed: &[usize],
    rows: Vec<Row>,
    lines: &[Line],
    delta: i32,
) -> Option<Gap> {
    Envelope {
        t,
        lo: range.0,
        hi: range.1,
        removed,
    }
    .build(rows, lines, delta)
}
pub(super) fn choices(
    t: &Trace<'_>,
    lo: usize,
    hi: usize,
    removed: &[usize],
    rows: &[Row],
    limit: usize,
    internal: bool,
) -> Option<Vec<Gap>> {
    if !internal
        && rows
            .iter()
            .any(|r| r.src != X && t.life[r.src].0 > lo || t.life[r.dest].1 <= hi)
    {
        return None;
    }
    let base = Envelope { t, lo, hi, removed };
    let fixed = (lo + N..hi + N)
        .filter(|v| !removed.contains(v))
        .map(|v| (v, t.p.ops[v - N], t.p.tiers[v]))
        .collect::<Vec<_>>();
    let mut out = vec![base.build(rows.to_vec(), &fixed, 0)?];
    if limit > 0 {
        base.alternatives(rows, &fixed, &mut out);
        out[1..].sort_by_key(|g| g.delta);
        out.truncate(1 + limit);
    }
    Some(out)
}
