//! Compare the backwards recurrence with a forward shortest-path
//! search which enumerates every move, branch and free release.
use super::{
    backward::{Ban, Work},
    calendar::Input,
};
use crate::labels::draw;
const INF: u32 = u32::MAX / 4;
fn brute(space: &[u32], reads: &[usize], width: u32, bans: &[Ban]) -> u32 {
    let mut cut = vec![[0, 0]; space.len()];
    for b in bans {
        cut[b.i][b.side] |= b.bit
    }
    let mut dp = [INF; 64];
    for z in 1..=5 {
        if space[0] >> z & 1 != 0 {
            dp[1 << z] = 0
        }
    }
    for (i, &area) in space[..space.len() - 1].iter().enumerate() {
        let mut heap = std::collections::BinaryHeap::new();
        for (m, c) in dp.iter_mut().enumerate() {
            if m as u32 & cut[i][0] != 0 {
                *c = INF
            }
            if *c < INF {
                heap.push((std::cmp::Reverse(*c), m))
            }
        }
        while let Some((std::cmp::Reverse(price), m)) = heap.pop() {
            if dp[m] != price {
                continue;
            }
            let mut update = |x: usize, c: u32| {
                if x != 0 && x.count_ones() <= width && dp[x] > c {
                    dp[x] = c;
                    heap.push((std::cmp::Reverse(c), x));
                }
            };
            for j in 1..=5 {
                if m >> j & 1 == 0 {
                    continue;
                }
                update(m ^ (1 << j), price);
                for t in 1..=5 {
                    if m >> t & 1 == 0 && area >> t & 1 == 1 {
                        update(m | 1 << t, price + j);
                        update((m ^ (1 << j)) | 1 << t, price + j);
                    }
                }
            }
        }
        let mut next = [INF; 64];
        let hit = reads.contains(&(i + 1));
        for (m, c) in dp.into_iter().enumerate() {
            if c == INF || m as u32 & cut[i][1] != 0 {
                continue;
            }
            let mut update = |x: usize, v: u32| {
                if x as u32 & !space[i + 1] == 0 {
                    next[x] = v.min(next[x])
                }
            };
            if hit {
                for j in 1..=5 {
                    if m >> j & 1 != 0 {
                        update(m, c + j);
                        update(m ^ (1 << j), c + j)
                    }
                }
            } else {
                update(m, c)
            }
        }
        dp = next;
    }
    dp[0]
}
#[test]
fn backward_agrees_with_forward_closure() {
    let mut seed = 1234567;
    let mut w = Work::default();
    let mut counts = [0; 5];
    for trial in 0..100000 {
        let n = 2 + draw(&mut seed, 14);
        let mut space = vec![];
        let mut bans = vec![];
        let mut reads = vec![];
        let size = (3 + draw(&mut seed, 3)) as u32;
        let hi = 1u32 << size;
        for i in 0..=n {
            let x = match trial % 4 {
                0 => 2 * draw(&mut seed, hi as usize) as u32,
                1 if i > 0 => space[i - 1] ^ 1 << (1 + draw(&mut seed, size as usize)),
                _ => hi | (2 * draw(&mut seed, hi as usize) as u32),
            };
            space.push(x);
            if i != 0 && (i == n || draw(&mut seed, 4) == 0) {
                reads.push(i)
            }
            if trial % 3 != 0 && i < n && draw(&mut seed, 7) == 0 {
                bans.push(Ban {
                    i,
                    side: draw(&mut seed, 2),
                    bit: 1 << (1 + draw(&mut seed, size as usize)),
                })
            }
        }
        let raw = Input {
            reads: reads.clone(),
            ..Default::default()
        };
        w.plan(&raw, &space, &bans);
        let width = 1 + draw(&mut seed, size as usize) as u32;
        let x = w.run::<true>(width, 100);
        let y = brute(&space, &reads, width, &bans).min(100);
        assert_eq!(
            x.cost, y,
            "trial={trial} width={width} space={space:?} reads={reads:?} bans={bans:?}"
        );
        counts[width as usize - 1] += 1;
    }
    assert_eq!(counts, [26120, 25988, 26074, 15238, 6580]);
}

// A small, deliberately literal forward enumeration of all operand
// pairs, tiers and times. Retain the completed sum all the way to the
// end instead of computing the cheapest surviving output tier.
use super::reduction::Calendar;
use std::collections::BTreeMap;
fn enumerate(d: &Calendar, width: usize, tiers: usize, bans: &[Ban]) -> u32 {
    let mut layer = BTreeMap::from([(vec![], 0u32)]);
    for i in 1..d.room.len() {
        let fits = |terms: &[usize], side: Option<usize>| {
            terms.iter().all(|&z| {
                let bound = usize::from(d.room[i][z]);
                let reserved = usize::from(
                    bans.iter()
                        .any(|b| b.i == i && Some(b.side) == side && b.bit == 1 << z),
                );
                terms.iter().filter(|&&t| t == z).count() + reserved <= bound
            })
        };
        let mut pending = vec![];
        for (terms, price) in layer {
            if d.product[i] == 0 {
                if fits(&terms, Some(0)) {
                    pending.push((terms, price))
                }
            } else if terms.len() < width {
                for z in 1..=tiers {
                    let mut added = terms.clone();
                    added.push(z);
                    if fits(&added, Some(0)) {
                        pending.push((added, price + z as u32))
                    }
                }
            }
        }
        layer = BTreeMap::new();
        while let Some((mut terms, c)) = pending.pop() {
            terms.sort_unstable();
            if fits(&terms, Some(1)) {
                let x = layer.entry(terms.clone()).or_insert(INF);
                *x = (*x).min(c);
            }
            let high = tiers + usize::from(i >= d.last && terms.len() == 2);
            for j in 1..terms.len() {
                for k in 0..j {
                    for z in 1..=high {
                        let mut after = terms.clone();
                        after.remove(j);
                        after.remove(k);
                        after.push(z);
                        if fits(&after, None) {
                            pending.push((after, c + z as u32))
                        }
                    }
                }
            }
        }
    }
    layer
        .into_iter()
        .filter(|(terms, _)| terms.len() == 1)
        .map(|(_, price)| price)
        .min()
        .unwrap_or(100)
}

#[test]
fn reduction_matches_explicit_gap_closures() {
    let mut seed = 0x45ef2a1;
    let mut solutions = 0;
    for trial in 0..2500 {
        let n = 3 + draw(&mut seed, 6);
        let width = 2 + draw(&mut seed, 3);
        let tiers = 1 + draw(&mut seed, 4);
        let mut room = vec![[0u8; 32]; n + 1];
        let mut prod = vec![0; n + 1];
        let mut bans = vec![];
        let mut remaining = 2 + draw(&mut seed, n.min(5) - 1);
        for i in 1..=n {
            if draw(&mut seed, n + 1 - i) < remaining {
                prod[i] = i;
                remaining -= 1
            }
            for (z, count) in room[i].iter_mut().enumerate().skip(1).take(tiers + 1) {
                *count = draw(&mut seed, width.min(2 * z - 1) + 1) as u8;
                if *count > 0 && draw(&mut seed, 7) == 0 {
                    bans.push(Ban {
                        i,
                        side: draw(&mut seed, 2),
                        bit: 1 << z,
                    })
                }
            }
        }
        let d = Calendar::new(room, prod);
        let cost = enumerate(&d, width, tiers, &bans);
        let trace = d.run::<true>(width, tiers, 100, &bans);
        assert_eq!(trace.cost, cost, "trial {trial}");
        if cost < 100 {
            solutions += 1;
            assert_eq!(trace.actions.len(), 2 * d.count - 1);
            assert_eq!(trace.actions.iter().map(|a| a.z as u32).sum::<u32>(), cost);
            assert_eq!(d.run::<false>(width, tiers, cost, &bans).cost, cost);
        }
    }
    assert!(solutions > 250);
}
#[test]
fn relays_and_full_output_schedule_have_independent_positive_controls() {
    let p = sutro16::Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
    let q = super::dot::run(
        &p,
        super::dot::Limits {
            first: 47,
            last: 47,
            width: 5,
            tiers: 10,
            radius: 32,
            switch: Some(6),
            product: Some(9969),
            gap: Some(9461),
            ..Default::default()
        },
    )
    .unwrap()
    .best
    .unwrap();
    assert_eq!(q.verify().unwrap(), 62035);
    q.addresses().unwrap();
    let r = super::scan(&p, 16, None, None).unwrap();
    assert_eq!(r.report["savings"], 47);
    let first = &r.report["edits"].as_array().unwrap()[..1];
    let q = super::replay(p.clone(), first).unwrap();
    assert_eq!(q.score(), 62035);
    assert!(super::replay(q, first).is_err());
    assert!(super::scan(&p, 0, None, None).is_err());
    assert!(super::scan(&p, 16, Some(1), Some(2)).is_err());
}
