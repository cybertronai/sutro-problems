//! Price changes to partials and shared operands crossing frame boundaries.
//! A swap needs one free slot between two births or two retirements.
//! Only reads outside the DP are charged as a constant offset.
use super::{Frame, Gap};
use crate::trace::{Trace, N, TIERS, X};
use sutro_copy_search::Mt;

#[derive(Clone, Copy)]
struct Port {
    row: usize,
    input: bool,
    z: usize,
    at: usize,
    reads: i32,
    paid_here: i32,
}
impl Port {
    fn price(self, z: usize) -> i32 {
        self.reads * (z as i32 - self.z as i32)
    }
    fn set(self, g: &mut Gap, z: usize) {
        if self.row < g.rows.len() {
            let row = &mut g.rows[self.row];
            if self.input {
                row.entry = z;
            } else {
                row.exit = z;
            }
        } else {
            let channel = &mut g.channels.as_mut().unwrap()[self.row - g.rows.len()];
            if self.input {
                channel.z = z;
            } else {
                channel.terminal = z;
            }
        }
        g.delta += self.paid_here * (z as i32 - self.z as i32);
    }
}
#[derive(Clone, Copy)]
struct Change {
    a: Port,
    other: Option<Port>,
    tier: usize,
    cost: i32,
}
impl Change {
    fn apply(self, g: &mut Gap) {
        self.a.set(g, self.tier);
        if let Some(b) = self.other {
            b.set(g, self.a.z);
        } else {
            let room = if self.a.input {
                &mut g.room
            } else {
                &mut g.after
            };
            room[self.a.z] += 1;
            room[self.tier] -= 1;
            debug_assert!(room[self.tier] >= 0);
        }
    }
}

fn candidates(t: &Trace<'_>, f: &Frame, g: &Gap, input: bool, ports: bool) -> Vec<Change> {
    let mut list = Vec::new();
    let mut boundary = Vec::new();
    for (row, r) in g.rows.iter().enumerate() {
        if input && r.src == X {
            continue;
        }
        let (z, at) = if input {
            (r.entry, t.life[r.src].0)
        } else {
            (r.exit, t.life[r.dest].1)
        };
        boundary.push(Port {
            row,
            input,
            z,
            at,
            reads: 1,
            paid_here: i32::from(input),
        });
    }
    if ports {
        for (j, &c) in f.channels.iter().enumerate() {
            let v = if input { c.input } else { c.output };
            if v == X || v < N || input && !c.drop {
                continue;
            }
            let (a, b, w) = t.life[v];
            let local = t.p.ops[f.lo..f.hi]
                .iter()
                .filter(|op| op.a == v || op.b == v)
                .count();
            let outside = (w - local) as i32;
            boundary.push(Port {
                row: g.rows.len() + j,
                input,
                z: t.p.tiers[v],
                at: if input { a } else { b },
                reads: outside + i32::from(input),
                paid_here: outside,
            });
        }
    }
    let fits = |z: usize, a: usize, b: usize| t.free[a..b].iter().all(|v| v[z] > 0);
    for (i, &item) in boundary.iter().enumerate() {
        let old = item.z;
        let at = item.at;
        let (start, end) = if input { (at, f.lo + 1) } else { (f.hi, at) };
        for z in 1..=(old + 1).min(TIERS - 1) {
            if old != z && fits(z, start, end) {
                list.push(Change {
                    a: item,
                    tier: z,
                    other: None,
                    cost: item.price(z),
                });
            }
        }
        for &other in &boundary[..i] {
            let z = other.z;
            let next = other.at;
            if z == old {
                continue;
            }
            let extended = if (at < next) == input { z } else { old };
            if fits(extended, at.min(next), at.max(next)) {
                list.push(Change {
                    a: item,
                    tier: z,
                    other: Some(other),
                    cost: item.price(z) + other.price(old),
                });
            }
        }
    }
    list
}

pub(super) fn expand(t: &Trace<'_>, f: &mut Frame, limit: usize, ports: bool, rng: &mut Mt) {
    if limit == 0 || f.removed.len() != f.hi - f.lo || f.gaps.is_empty() {
        return;
    }
    let g = &f.gaps[0];
    if g.rows
        .iter()
        .any(|r| r.src != X && t.life[r.src].0 > f.lo || t.life[r.dest].1 <= f.hi)
    {
        return;
    }
    let incoming = candidates(t, f, g, true, ports);
    let outgoing = candidates(t, f, g, false, ports);
    let mut pairs = Vec::new();
    for src in incoming.iter().map(Some).chain([None]) {
        for dest in outgoing.iter().map(Some).chain([None]) {
            if src.is_none() && dest.is_none() {
                continue;
            }
            let cost = src.map_or(0, |x| x.cost) + dest.map_or(0, |x| x.cost);
            if cost <= 1 {
                pairs.push((cost, rng.seed32(), src, dest));
            }
        }
    }
    pairs.sort_unstable_by_key(|x| (x.0, x.1));
    for (_, _, src, dest) in pairs.into_iter().take(limit) {
        let mut next = f.gaps[0].clone();
        if ports {
            next.channels = Some(f.channels);
        }
        for change in [src, dest].into_iter().flatten() {
            change.apply(&mut next);
        }
        f.gaps.push(next)
    }
}

pub(super) fn exterior(t: &Trace<'_>, f: &Frame, g: &Gap) -> ([usize; 2], Vec<(usize, usize)>) {
    let mut bounds = [f.lo, f.hi];
    let mut updates = Vec::new();
    if !g.path.is_empty() {
        for &(v, z) in &g.path {
            let (start, end, _) = t.life[v];
            bounds[0] = bounds[0].min(start.saturating_sub(1));
            bounds[1] = bounds[1].max(end);
            if start <= f.lo || start > f.hi {
                updates.push((v, z));
            }
        }
        return (bounds, updates);
    }
    if let Some((v, z)) = g.bypass {
        bounds[0] = bounds[0].min(t.life[v].0 - 1);
        bounds[1] = bounds[1].max(t.life[v].1);
        updates.push((v, z));
    }
    for row in &g.rows {
        if row.src < t.p.tiers.len() && row.entry != t.p.tiers[row.src] {
            bounds[0] = bounds[0].min(t.life[row.src].0 - 1);
            updates.push((row.src, row.entry));
        }
        if row.dest < t.p.tiers.len() && row.exit != t.p.tiers[row.dest] {
            bounds[1] = bounds[1].max(t.life[row.dest].1);
        }
    }
    if let Some(channels) = g.channels {
        for (old, c) in f.channels.iter().zip(channels) {
            if old.z != c.z {
                bounds[0] = bounds[0].min(t.life[c.input].0 - 1);
                updates.push((c.input, c.z));
            }
            if old.terminal != c.terminal {
                bounds[1] = bounds[1].max(t.life[c.output].1);
            }
        }
    }
    (bounds, updates)
}
