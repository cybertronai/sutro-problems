//! Introduce a short-lived accumulator or input before the value that
//! survives the window. Price the extra read and rebuild SSA numbers
//! after all disjoint insertions have been selected.
use super::{pack::Offer, route::Route, Motion, Settings, Trace, N};
use crate::trace::RAW;
use sutro16::{Code, Op, Program};
use sutro_copy_search::Mt;

impl Motion {
    pub(super) fn incoming(&self) -> Option<usize> {
        self.route
            .filter(|r| self.stage && r.at != self.at)
            .map(|r| r.src)
    }
}
pub(super) fn candidates(
    t: &Trace<'_>,
    s: &Settings,
    products: &[usize],
    sites: &[usize],
    rng: &mut Mt,
) -> Vec<Motion> {
    if s.pin == 0 || s.flex == 0 {
        return vec![];
    }
    let mut list = vec![];
    for (at, op) in t.p.ops.iter().enumerate() {
        let v = at + N;
        let allowed = match s.mode {
            12 => op.code != Code::Copy && t.p.tiers[v] >= 2,
            13 => op.code == Code::Copy && t.tags[v] & RAW != 0 && t.p.tiers[v] >= 2,
            14 => op.code == Code::Mul,
            _ => false,
        };
        if !allowed {
            continue;
        }
        let rank = products.partition_point(|&i| i <= at);
        let mut m = Motion {
            rank,
            at,
            width: 0,
            by: 0,
            pinned: None,
            feed: None,
            tail: None,
            stage: true,
            rotate: None,
            route: None,
            excise: None,
        };
        let Some((lo, hi)) = m.region(t.p, s.margin) else {
            continue;
        };
        let near = sites.iter().map(|&r| r.abs_diff(rank)).min().unwrap_or(0);
        let uses = |v: usize| {
            t.p.ops[lo..hi]
                .iter()
                .filter(|o| o.a == v || o.b == v)
                .count()
        };
        if s.mode == 14 {
            for x in [op.a, op.b] {
                if t.p.tiers[x] < 2 || t.life[x].0 > lo || t.life[x].2 < 2 || uses(x) < 2 {
                    continue;
                }
                m.route = Some(Route {
                    at: hi,
                    src: x,
                    changes: 0,
                    delta: 0,
                });
                list.push(((near, rng.seed32()), m));
            }
        } else {
            if t.life[v].1 <= hi {
                continue;
            }
            if s.mode == 13 {
                if uses(v) == 0 {
                    continue;
                }
                m.route = Some(Route {
                    at,
                    src: N + hi,
                    changes: 0,
                    delta: 0,
                });
            }
            list.push(((near, rng.seed32()), m));
        }
    }
    list.sort_unstable_by_key(|x| x.0);
    list.into_iter().take(s.count).map(|x| x.1).collect()
}

pub(super) fn price(t: &Trace<'_>, m: Motion) -> (i32, Vec<(usize, usize)>) {
    let order = m.pinned.unwrap();
    let mut edits = Vec::new();
    if let Some(tail) = m.tail {
        edits.extend(tail.edits());
    }
    for (i, &z) in order.tiers[..order.n].iter().enumerate() {
        let v = order.lo + N + i;
        if z != 0 && z as usize != t.p.tiers[v] {
            edits.push((v, z as usize));
        }
    }
    let temp = order.tiers[order.n] as i32;
    debug_assert!(temp > 0);
    // A fork buys an extra read of an incoming value. A staged
    // publication buys an extra read of the temporary value itself.
    let mut cost = match (m.incoming(), m.route) {
        (Some(src), Some(r)) => {
            let z = m.tier(t, src) as i32;
            z + r.delta * (temp - z)
        }
        (None, Some(r)) => {
            let z = m.tier(t, r.dst()) as i32;
            temp + r.delta * (z - temp)
        }
        _ => temp,
    };
    for &(v, z) in &edits {
        cost += (z as i32 - t.p.tiers[v] as i32) * t.life[v].2 as i32;
    }
    (cost, edits)
}

pub(super) fn materialize(p: &Program, selected: &[Offer]) -> Program {
    let extra = p.tiers.len();
    let mut ids = vec![usize::MAX; extra + selected.len()];
    let mut tiers = p.tiers.clone();
    for offer in selected {
        for &(v, z) in &offer.edits {
            tiers[v] = z;
        }
    }
    for (v, id) in ids[..N].iter_mut().enumerate() {
        *id = v;
    }
    let mut out = Program {
        ops: Vec::with_capacity(p.ops.len() + selected.len()),
        tiers: tiers[..N].to_vec(),
        outputs: p.outputs.clone(),
    };
    let mut write = |v: usize, op: Op, z: usize| {
        ids[v] = out.ops.len() + N;
        out.ops.push(op);
        out.tiers.push(z);
    };
    let mut windows = selected.iter().map(|o| o.motion).collect::<Vec<_>>();
    windows.sort_by_key(|m| m.bounds().0);
    let mut cursor = 0;
    for (i, m) in windows.into_iter().enumerate() {
        let o = m.pinned.unwrap();
        for j in cursor..o.lo {
            write(j + N, p.ops[j], tiers[j + N]);
        }
        let temp = extra + i;
        for &idx in &o.seq[..=o.n] {
            let at = o.lo + idx as usize;
            if idx as usize == o.n {
                let op = if let Some(x) = m.incoming() {
                    Op {
                        code: Code::Copy,
                        a: x,
                        b: x,
                    }
                } else {
                    p.ops[m.at]
                };
                write(temp, op, o.tiers[o.n] as usize);
            } else if at == m.at && m.incoming().is_none() {
                write(
                    at + N,
                    Op {
                        code: Code::Copy,
                        a: temp,
                        b: temp,
                    },
                    tiers[at + N],
                );
            } else {
                let mut op = p.ops[at];
                if let Some(r) = m.route {
                    r.edit(idx as usize, &mut op);
                    let virtual_id = N + o.lo + o.n;
                    for v in [&mut op.a, &mut op.b] {
                        if *v == virtual_id {
                            *v = temp;
                        }
                    }
                }
                write(at + N, op, tiers[at + N]);
            }
        }
        cursor = o.lo + o.n;
    }
    for j in cursor..p.ops.len() {
        write(j + N, p.ops[j], tiers[j + N]);
    }
    for op in &mut out.ops {
        op.a = ids[op.a];
        op.b = ids[op.b];
    }
    for v in &mut out.outputs {
        *v = ids[*v];
    }
    out
}
