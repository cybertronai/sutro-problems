//! Move unrelated two-product updates through a fixed sequence of copies
//! and other instructions. Multiple updates can share either input. A
//! use mask determines which operation may release each input tier.
use super::{routes, Channel, Frame, Packet, Row, Settings};
use crate::trace::{Trace, N, X};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default)]
pub(super) struct Locked {
    pub right: [usize; 2],
    pub left_users: [u16; 2],
    pub right_users: [u16; 2],
    pub release: [usize; 2],
    pub hold: [usize; 2],
}

pub(super) fn families(t: &Trace<'_>, s: &Settings) -> Vec<Vec<Packet>> {
    // Chained packets can cover disjoint pieces of the same output
    // reduction. Open products may be computed before the preceding
    // update, but adding the partial requires that update to be done.
    let mut packets = if s.chain {
        let mut v = super::tree::packets(t);
        v.retain(|p| p.all.last().unwrap() - p.all[0] < s.obstacles + 4 * s.max);
        v
    } else {
        let mut packets = Vec::new();
        for g in 0..256 {
            for j in 0..15 {
                let Some(p) = Packet::extract(t, g, j, 2) else {
                    continue;
                };
                if p.all.last().unwrap() - p.all[0] < s.obstacles + 4 * s.max {
                    packets.push(p);
                }
            }
        }
        packets
    };
    packets.sort_unstable_by_key(|p| p.products[0]);
    let mut out = Vec::new();
    if s.chain {
        link(&packets, s, &mut out);
    }
    for (i, p) in packets.iter().enumerate() {
        for stride in 1..=s.tiles {
            let mut rows = vec![p.clone()];
            for q in packets[i + 1..].iter().skip(stride - 1).step_by(stride) {
                if q.products[0] - p.products[0] > s.obstacles + 4 * s.max {
                    break;
                }
                if rows.iter().any(|r| {
                    r.owner == q.owner && (!s.chain || r.all.iter().any(|v| q.all.contains(v)))
                }) {
                    continue;
                }
                rows.push(q.clone());
                if rows.len() >= s.min {
                    out.push(rows.clone())
                }
                if rows.len() == s.max {
                    break;
                }
            }
        }
    }
    out
}

/// Also sample a reduction edge directly. Its two sides need not be
/// consecutive in product order or even execute left-to-right.
fn link(packets: &[Packet], s: &Settings, out: &mut Vec<Vec<Packet>>) {
    let mut producers = BTreeMap::<usize, Vec<&Packet>>::new();
    for p in packets {
        producers.entry(p.dest).or_default().push(p);
    }
    for q in packets {
        let Some(prev) = producers.get(&q.src) else {
            continue;
        };
        for &p in prev {
            let begin = p.products[0].min(q.products[0]);
            if q.dest - begin >= s.obstacles + 4 * s.max {
                continue;
            }
            let mut rows = vec![p.clone(), q.clone()];
            if s.min == 2 {
                out.push(rows.clone());
            }
            if s.max == 2 {
                continue;
            }
            // Include the next pair on the same reduction if available.
            if let Some(half) = producers.get(&p.src) {
                if let Some(&v) = half
                    .iter()
                    .find(|r| q.dest - begin.min(r.products[0]) < s.obstacles + 4 * s.max)
                {
                    rows.insert(0, v.clone());
                    if rows.len() >= s.min {
                        out.push(rows.clone());
                    }
                }
            }
            if rows.len() == s.max {
                continue;
            }
            let l = packets.partition_point(|r| r.products[0] < begin);
            for r in &packets[l..] {
                if r.products[0] >= q.dest {
                    break;
                }
                if rows.iter().any(|a| a.owner == r.owner) {
                    continue;
                }
                rows.push(r.clone());
                if rows.len() >= s.min {
                    out.push(rows.clone());
                }
                if rows.len() == s.max {
                    break;
                }
            }
        }
    }
}
pub(super) fn extract(t: &Trace<'_>, packets: &[Packet], s: &Settings) -> Option<Frame> {
    let moved = packets
        .iter()
        .flat_map(|x| x.all.iter().copied())
        .collect::<Vec<_>>();
    let lo = *moved.iter().min()? - N;
    let hi = *moved.iter().max()? - N + 1;
    if hi - lo > moved.len() + s.obstacles {
        return None;
    }
    let (lo, hi) = if s.fork > 0 {
        super::fork::enlarge(t, packets, (lo, hi), moved.len() + s.obstacles)
    } else {
        (lo, hi)
    };
    let (lo, hi) = if s.shift > 0 || s.cross > 0 || s.relay > 0 {
        let limit = moved.len() + s.obstacles;
        let l = lo.saturating_sub((limit - (hi - lo)).min(6));
        let r = (hi + 6).min(l + limit).min(t.p.ops.len());
        (l, r)
    } else {
        (lo, hi)
    };
    let p = t.p;
    let mut rows = Vec::new();
    let mut locks = vec![Locked::default(); packets.len()];
    let mut old = 0;
    for (i, q) in packets.iter().enumerate() {
        let mut row = Row {
            dots: [q.products[0], q.products[1]],
            left: [0; 2],
            release: [0; 2],
            release2: [0; 2],
            arrival: [0; 2],
            hold: [0; 2],
            entry: if q.src == X { 0 } else { p.tiers[q.src] },
            ready: 0,
            dependency: packets
                .iter()
                .position(|p| p.dest == q.src)
                .map_or(0, |i| 1 << i),
            exit: p.tiers[q.dest],
            src: q.src,
            dest: q.dest,
            mid: if q.src == X { X } else { q.sums[0] },
        };
        // Input read prices are invariant. Charge a constant unit for
        // each product on both sides to reuse the existing DP bound.
        old += (q.before - row.entry + 2) as i32;
        for (k, &v) in q.products.iter().enumerate() {
            let op = p.ops[v - N];
            row.left[k] = op.a;
            locks[i].right[k] = op.b;
        }
        rows.push(row);
    }
    let g = routes::choices(t, lo, hi, &moved, &rows, 0, true)?.pop()?;
    let base = bind(t, (lo, hi), g, locks.clone())?;
    let mut gaps = vec![base];
    if s.capture > 0 || s.duo > 0 {
        let lines = gaps[0].fixed.iter().map(|x| x.line).collect::<Vec<_>>();
        let mut moves = Vec::new();
        for (j, &(v, op, z)) in lines.iter().enumerate() {
            if op.code != sutro16::Code::Copy || t.tags[v] >> 31 == 0 {
                continue;
            }
            let src = op.a;
            let source = p.tiers[src] as i32;
            let count = t.life[v].2 as i32;
            let diff = source - z as i32;
            if t.life[v].1 <= hi {
                let delete = diff * count - source;
                if delete <= 1 {
                    moves.push((delete, j, Rewrite::Delete));
                }
                for new in z.saturating_sub(2).max(1)..z {
                    moves.push(((new as i32 - z as i32) * count, j, Rewrite::Tier(new)));
                }
            }
            if diff <= 1 && count > 1 {
                for (i, (row, lock)) in rows.iter().zip(&locks).enumerate() {
                    for k in 0..2 {
                        if row.left[k] == v || lock.right[k] == v {
                            moves.push((diff, j, Rewrite::Reroute(i, k)));
                        }
                    }
                }
            }
        }
        moves.sort_by_key(|x| x.0);
        let mut trials = moves
            .iter()
            .take(s.capture)
            .map(|&m| (m, None))
            .collect::<Vec<_>>();
        if s.duo > 0 {
            // Moving one copy up a tier can pay for reducing another. A
            // different raw tag makes the two read-price deltas additive.
            // The DP still needs to check both lifetimes jointly.
            for (j, &(v, op, z)) in lines.iter().enumerate() {
                if op.code == sutro16::Code::Copy && t.tags[v] >> 31 != 0 && t.life[v].1 <= hi {
                    for new in z + 1..=(z + 2).min(8) {
                        moves.push(((new - z) as i32 * t.life[v].2 as i32, j, Rewrite::Tier(new)));
                    }
                }
            }
            let mut pairs = Vec::new();
            for (i, &a) in moves.iter().enumerate() {
                for &b in &moves[i + 1..] {
                    let cost = a.0 + b.0;
                    if cost > 1 || t.tags[lines[a.1].0] == t.tags[lines[b.1].0] {
                        continue;
                    }
                    // Pair a tier vacancy with a requested slot first.
                    let opposite = matches!(a.2,Rewrite::Tier(z) if z==lines[b.1].2)
                        || matches!(b.2,Rewrite::Tier(z) if z==lines[a.1].2);
                    let key = (!opposite, cost, a.1.abs_diff(b.1));
                    let order = if a.1 > b.1 {
                        (a, Some(b))
                    } else {
                        (b, Some(a))
                    };
                    pairs.push((key, order));
                }
            }
            pairs.sort_by_key(|x| x.0);
            trials.extend(pairs.into_iter().take(s.duo).map(|x| x.1));
        }
        for (first, second) in trials {
            let cost = first.0 + second.map_or(0, |x| x.0);
            let mut next = lines.clone();
            let mut next_rows = rows.clone();
            let mut next_locks = locks.clone();
            for (_, at, edit) in std::iter::once(first).chain(second) {
                let (v, op, _) = next[at];
                let src = op.a;
                match edit {
                    Rewrite::Delete => {
                        next.remove(at);
                        for (_, op, _) in &mut next {
                            if op.a == v {
                                op.a = src;
                            }
                            if op.b == v {
                                op.b = src;
                            }
                        }
                        for (row, lock) in next_rows.iter_mut().zip(&mut next_locks) {
                            for x in row.left.iter_mut().chain(&mut lock.right) {
                                if *x == v {
                                    *x = src;
                                }
                            }
                        }
                    }
                    Rewrite::Tier(new) => next[at].2 = new,
                    Rewrite::Reroute(i, k) => {
                        if next_rows[i].left[k] == v {
                            next_rows[i].left[k] = src;
                        } else {
                            next_locks[i].right[k] = src;
                        }
                    }
                }
            }
            if let Some(g) = routes::specified(t, (lo, hi), &moved, next_rows, &next, cost) {
                if let Some(mut candidate) = bind(t, (lo, hi), g, next_locks) {
                    candidate.paired = second.is_some();
                    gaps.push(candidate);
                }
            }
        }
    }
    let channels = [Channel {
        input: X,
        output: X,
        z: 1,
        ..Default::default()
    }; 2];
    Some(Frame {
        across: false,
        lo,
        hi,
        removed: (lo + N..hi + N).collect(),
        channels,
        gaps,
        old,
    })
}

#[derive(Clone, Copy)]
enum Rewrite {
    Delete,
    Tier(usize),
    Reroute(usize, usize),
}
pub(super) fn bind(
    t: &Trace<'_>,
    (lo, hi): (usize, usize),
    mut g: super::Gap,
    mut locks: Vec<Locked>,
) -> Option<super::Gap> {
    let mut users = BTreeMap::<usize, u16>::new();
    for (i, (row, lock)) in g.rows.iter().zip(&locks).enumerate() {
        for k in 0..2 {
            for x in [row.left[k], lock.right[k]] {
                *users.entry(x).or_default() |= 1 << (i * 2 + k);
            }
        }
    }
    for resident in &mut g.fixed {
        let op = resident.line.1;
        resident.wait = [None; 2];
        resident.users = [op.a, op.b].map(|x| users.get(&x).copied().unwrap_or(0));
    }
    for (i, (row, lock)) in g.rows.iter_mut().zip(&mut locks).enumerate() {
        for k in 0..2 {
            let v = lock.right[k];
            let bit = 1 << (i * 2 + k);
            lock.left_users[k] = users[&row.left[k]] & !bit;
            lock.right_users[k] = users[&v] & !bit;
            if v >= t.life.len() || t.life[v].0 > lo {
                let arrival = 1 + g.fixed.iter().position(|item| item.line.0 == v)?;
                row.arrival[k] = row.arrival[k].max(arrival);
            }
            if v >= t.life.len() || t.life[v].1 <= hi {
                lock.release[k] = g
                    .fixed
                    .iter()
                    .find(|line| line.line.0 == v)
                    .map_or_else(|| t.p.tiers[v], |line| line.line.2);
                lock.hold[k] = g
                    .fixed
                    .iter()
                    .rposition(|item| item.line.1.a == v || item.line.1.b == v)
                    .map_or(0, |x| x + 1);
            }
        }
    }
    g.locked = locks;

    Some(g)
}
