//! Transport products across the untouched span. A complete group can
//! advance its inputs' last use and start its output earlier, or vice
//! versa. A linked group can contribute fewer or more products to the
//! partial sum that the two beams exchange.
use super::*;
use crate::{bits, input::Raw, Mask, Product, M};

fn receive(t: &Trace<'_>, from: &Raw, to: &mut Fragment) -> Option<usize> {
    let symbol = t.tags[from.origin];
    if let Some(i) = to.raw.iter().position(|u| t.tags[u.origin] == symbol) {
        return Some(i);
    }
    if to.raw.len() == M {
        return None;
    }
    let v = [from.origin, from.exit, from.secondary]
        .into_iter()
        .filter(|&v| v != NIL && v < N + to.lo && t.live[v].1 > to.hi)
        .min_by_key(|&v| t.p.tiers[v])?;
    to.raw.push(Raw::new(v, NIL, t.p.tiers[v] as u8, 0, 0));
    Some(to.raw.len() - 1)
}

fn rebuild(t: &Trace<'_>, f: &mut Fragment) -> bool {
    let n = f.products.len();
    if n == 0 || n > M || f.groups.len() > M {
        return false;
    }
    f.initial.todo = bits(n);
    let mut masks = [0u32; M];
    for g in &mut f.groups {
        g.jobs = 0
    }
    for (i, p) in f.products.iter().enumerate() {
        f.groups[p.g].jobs |= 1 << i;
        masks[p.x] |= 1 << i;
        masks[p.y] |= 1 << i;
    }
    f.base = (2 * n) as i32;
    for (i, x) in f.raw.iter_mut().enumerate() {
        let old = x.jobs.count_ones();
        x.jobs = masks[i];
        if x.jobs == 0 && (f.initial.mobile[i] != 0 || x.exit != NIL) {
            return false;
        }
        // Moving the last user can leave a fixed alias with no local
        // reads. Refresh its minimum to zero too. A later partition
        // can assign this alias new users and subtracts that minimum.
        if old != x.jobs.count_ones() {
            let before = x.minimum;
            x.prepare(f.initial.mobile[i]);
            x.bill += x.minimum - before;
        }
        f.base += x.minimum;
    }
    for g in &f.groups {
        if g.jobs == 0 && g.inputs.len() < 2 {
            return false;
        }
        f.base += g.inputs.len() as i32 + g.tier as i32 - 2;
    }
    update_parts(f, t, &[])
}

fn remove_group(f: &mut Fragment, g: usize) {
    f.groups.remove(g);
    for p in &mut f.products {
        debug_assert_ne!(p.g, g);
        if p.g > g {
            p.g -= 1
        }
    }
}
/// Move products with the indicated original slot numbers. If an entire
/// component is removed, update the exact live inventory in the gap.
#[derive(Clone, Copy)]
struct Edit {
    early: bool,
    src: usize,
    dst: Option<usize>,
    jobs: Mask,
}
fn apply_edit(t: &Trace<'_>, a: &Fragment, b: &Fragment, e: Edit) -> Option<(Fragment, Fragment)> {
    let (mut l, mut r) = (a.clone(), b.clone());
    let (from, to) = if e.early {
        (&mut r, &mut l)
    } else {
        (&mut l, &mut r)
    };
    let src = e.src;
    let group = &from.groups[src];
    let whole = e.jobs == group.jobs;
    let mut delta = [0i8; T];
    let target = if let Some(dst) = e.dst {
        if whole {
            if e.early {
                return None;
            }
            // No partial was produced on the left. Carry its summands.
            delta[group.tier as usize] += 1;
            to.groups[dst].inputs.retain(|&v| v != group.end);
            for &v in &group.inputs {
                delta[t.p.tiers[v]] -= 1;
                to.groups[dst].inputs.push(v)
            }
        }
        dst
    } else {
        if !whole || group.inputs.iter().any(|&v| v >= a.lo + N) || t.live[group.end].1 <= b.hi {
            return None;
        }
        let sign = if e.early { 1 } else { -1 };
        delta[group.tier as usize] -= sign;
        for &v in &group.inputs {
            delta[t.p.tiers[v]] += sign
        }
        to.groups.push(group.clone());
        to.groups.len() - 1
    };
    for z in 1..T {
        if delta[z] < 0 && t.free[a.hi..=b.lo].iter().any(|row| row[z] + delta[z] < 0) {
            return None;
        }
    }
    let mut moved = vec![];
    let mut keep = vec![];
    for (j, p) in from.products.iter().enumerate() {
        if e.jobs & (1 << j) == 0 {
            keep.push(*p);
            continue;
        }
        let x = receive(t, &from.raw[p.x], to)?;
        let y = receive(t, &from.raw[p.y], to)?;
        moved.push(Product {
            x,
            y,
            g: target,
            id: p.id,
        });
    }
    from.products = keep;
    if e.early {
        to.products.extend(moved)
    } else {
        moved.append(&mut to.products);
        to.products = moved
    }
    if whole {
        remove_group(from, src)
    }
    for (room, d) in r.free.iter_mut().zip(delta) {
        *room += d
    }
    if rebuild(t, &mut l) && rebuild(t, &mut r) {
        Some((l, r))
    } else {
        None
    }
}

pub(super) fn run(
    t: &Trace<'_>,
    a: &Fragment,
    b: &Fragment,
    c: Options,
    cfg: Config,
    counts: &mut Counts,
    wins: &mut Vec<Win>,
) -> Result<(), String> {
    let mut plans = vec![];
    if c.mask & 16 != 0 {
        for (f, early) in [(a, false), (b, true)] {
            for (src, g) in f.groups.iter().enumerate() {
                if g.jobs != 0 && g.inputs.iter().all(|&v| v < a.lo + N) && t.live[g.end].1 > b.hi {
                    plans.push(Edit {
                        early,
                        src,
                        dst: None,
                        jobs: g.jobs,
                    })
                }
            }
        }
    }
    if c.mask & 32 != 0 {
        for u in links(t, a, b) {
            if let Kind::Sum(i, j) = u.kind {
                for (early, src, dst, all) in [
                    (false, i, j, a.groups[i].jobs),
                    (true, j, i, b.groups[j].jobs),
                ] {
                    let mut jobs = all;
                    while jobs != 0 {
                        if !(early && jobs == all) {
                            plans.push(Edit {
                                early,
                                src,
                                dst: Some(dst),
                                jobs,
                            })
                        }
                        jobs = (jobs - 1) & all;
                    }
                }
            }
        }
    }
    if !plans.is_empty() {
        counts.pairs += 1
    }
    for e in plans {
        counts.choices += 1;
        let Some((l, r)) = apply_edit(t, a, b, e) else {
            continue;
        };
        let moved = if e.early { &b.products } else { &a.products };
        let ids = moved
            .iter()
            .enumerate()
            .filter(|(j, _)| e.jobs & (1 << j) != 0)
            .map(|(_, p)| p.id - N)
            .collect::<Vec<_>>();
        let p = Proposal {
            shift: None,
            change: vec![],
            gap: 0,
            delta: [0; T],
        };
        if let Some(mut w) = evaluate((a, b), (l, r), c, cfg, &p, counts)? {
            if w.gain() > 0 {
                w.details["terms"] = json!(ids
                    .iter()
                    .map(|&id| crate::isolate::describe(t, id + N))
                    .collect::<Vec<_>>());
            }
            w.details["products"] = json!(ids);
            w.details["earlier"] = json!(e.early);
            w.details["linked"] = json!(e.dst.is_some());
            wins.push(w);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reactivating_a_vacated_alias_restores_its_original_bill() {
        let p = sutro16::Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap().with_alias_slots(4);
        // B[14,4] is read at tier one by product 591, and tier two
        // by product 592. The latter alias is still live at the exit.
        let mut f = t.slice(1517, 1521).unwrap();
        let mobile = f.raw.iter().position(|v| v.origin == 1514 + N).unwrap();
        let fixed = f.raw.iter().position(|v| v.origin == 1516 + N).unwrap();
        let original = f.base;
        let old = f.raw[fixed].jobs;
        assert_eq!(f.raw[fixed].minimum, 2);
        // Rebuild a transported schedule in which the assignment to
        // the fixed alias goes away, then recover the original via
        // the same partition generator used in the search.
        for p in &mut f.products {
            for id in [&mut p.x, &mut p.y] {
                if *id == fixed {
                    *id = mobile
                }
            }
        }
        assert!(rebuild(&t, &mut f));
        assert_eq!((f.raw[fixed].jobs, f.raw[fixed].minimum), (0, 0));
        let variants = f.partitions(1);
        let back = variants.iter().find(|q| q.raw[fixed].jobs == old).unwrap();
        assert_eq!(back.base, original);
        let (patch, _) = crate::solve(
            back,
            crate::Config {
                extra: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let q = crate::apply(&p, vec![&patch.unwrap()]).unwrap();
        assert_eq!(q.verify().unwrap(), p.score());
    }
}
