use super::{Limits, Pair, Source};
use crate::labels::draw;
use std::collections::BTreeMap;
use sutro16::Program;

// Enumerate all legal choices on a miniature calendar. Use vectors
// for the actual terms including the two final outputs. This avoids
// the packed state, final-slot shortcut, gap filter and price bounds.
type State = [Vec<usize>; 2];
fn exhaustive(p: &Pair) -> u32 {
    let mut layer = BTreeMap::from([([vec![], vec![]], 0u32)]);
    for i in 1..p.room.len() {
        let fits = |s: &State| {
            let mut used = [0u8; 32];
            for &z in s.iter().flatten() {
                used[z] += 1;
                if used[z] > p.room[i][z] {
                    return false;
                }
            }
            true
        };
        let mut stack = vec![];
        let birth = p.product.iter().position(|v| v.contains(&i));
        for (s, c) in layer {
            if let Some(b) = birth {
                if s[b].len() >= p.limits.width || s[0].len() + s[1].len() >= 7 {
                    continue;
                }
                for z in 1..=p.limits.tiers {
                    let mut next = s.clone();
                    next[b].push(z);
                    if fits(&next) {
                        stack.push((next, c + z as u32))
                    }
                }
            } else if fits(&s) {
                stack.push((s, c))
            }
        }
        layer = BTreeMap::new();
        while let Some((mut s, c)) = stack.pop() {
            for row in &mut s {
                row.sort_unstable()
            }
            if layer.get(&s).is_some_and(|&old| old <= c) {
                continue;
            }
            layer.insert(s.clone(), c);
            for b in 0..2 {
                let done = s[b].len() == 2 && i >= *p.product[b].last().unwrap();
                let high = p.limits.tiers + 2 * usize::from(done);
                for j in 1..s[b].len() {
                    for k in 0..j {
                        for z in 1..=high {
                            let mut next = s.clone();
                            next[b].remove(j);
                            next[b].remove(k);
                            next[b].push(z);
                            if fits(&next) {
                                stack.push((next, c + z as u32))
                            }
                        }
                    }
                }
            }
        }
    }
    layer
        .into_iter()
        .filter(|(s, _)| s.iter().all(|v| v.len() == 1))
        .map(|(_, c)| c)
        .min()
        .unwrap_or(p.budget)
}

#[test]
fn paired_calendar_matches_explicit_joint_enumeration() {
    let program = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
    let src = Source::new(&program).unwrap();
    let mut seed = 0x1eadd1e;
    let mut solved = 0;
    for trial in 0..1200 {
        let n = 5 + draw(&mut seed, 4);
        let tiers = 1 + draw(&mut seed, 3);
        let width = 2 + draw(&mut seed, 2);
        let mut room = vec![[0u8; 32]; n + 1];
        let mut prod = [vec![], vec![]];
        let mut slots = vec![0, 0, 1, 1];
        for _ in 4..n {
            slots.push(draw(&mut seed, 3))
        }
        for i in 1..n {
            slots.swap(i, draw(&mut seed, i + 1))
        }
        for (i, &which) in slots.iter().enumerate() {
            if which < 2 {
                prod[which].push(i + 1)
            }
            for (z, count) in room[i + 1].iter_mut().enumerate().skip(1).take(tiers + 2) {
                *count = draw(&mut seed, (2 * z - 1).min(3) + 1) as u8
            }
            room[i + 1][tiers + 2] = 2;
        }
        let limits = Limits {
            tiers,
            width,
            cap: 0,
            ..Default::default()
        };
        let item = Pair {
            src: &src,
            pair: [0, 1],
            moves: &[],
            room,
            product: prod,
            budget: 100,
            limits,
        };
        let cost = exhaustive(&item);
        let result = item.combine::<true>();
        assert_eq!(result.cost, cost, "trial {trial}");
        assert_eq!(item.combine::<false>().cost, cost);
        if cost < 100 {
            solved += 1;
            assert_eq!(
                result.actions.iter().map(|(_, e)| e.z as u32).sum::<u32>(),
                cost
            );
        }
    }
    assert!(solved > 20);
}
