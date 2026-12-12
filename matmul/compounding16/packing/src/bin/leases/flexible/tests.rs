//! Small, exhaustive allocation oracle. Every request has known time, a
//! copy can be skipped, and each live tier can serve the event even when
//! a cheaper supplier is present. No menus or directional pruning.
use super::{forward, solve, Instance, Reserve, EMPTY, MAX};
use crate::{Bid, Prices};

fn allocation(data: &Instance, fees: &Reserve, edits: u32) -> i64 {
    let mut pending = [MAX; 16];
    for z in 1..=4 {
        pending[1 << (z - 1)] = 0;
    }
    let mut last = 0;
    for event in &data.offer[0] {
        let copy = event.local >= 16;
        let change = event.change != EMPTY;
        if !copy && change != (edits & (1 << event.local) != 0) {
            continue;
        }
        let discount = if change {
            fees.charged[event.change]
        } else {
            0
        };
        let mut next = [MAX; 16];
        for (m, &score) in pending.iter().enumerate() {
            if score == MAX {
                continue;
            }
            let mut bill = score;
            for z in 1..=4 {
                if m & (1 << (z - 1)) != 0 {
                    bill += (data.rents[event.time][z] - data.rents[last][z]) * fees.scale;
                }
            }
            if copy {
                next[m] = next[m].min(bill);
            }
            for z in 1..=4 {
                let b = 1 << (z - 1);
                if m & b == 0 {
                    continue;
                }
                let used = bill + z as i64 * fees.unit - discount;
                for remaining in [m, m ^ b] {
                    if copy {
                        for q in 0..4 {
                            let end = remaining | (1 << q);
                            next[end] = next[end].min(used);
                        }
                    } else {
                        next[remaining] = next[remaining].min(used);
                    }
                }
            }
        }
        pending = next;
        last = event.time;
    }
    pending[0]
}

#[test]
fn matches_unpruned_assignments_at_six_move_limits() {
    let mut state = 97u64;
    let mut random = |n: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(17);
        (state >> 25) as usize % n
    };
    for trial in 0..90 {
        let mut offer = vec![];
        let mut rewards = vec![0; 2 * 65536];
        let mut times = (1..=23).collect::<Vec<_>>();
        for end in (1..23).rev() {
            let a = random(end + 1);
            times.swap(a, end);
        }
        for local in 0..16 {
            offer.push(Bid {
                time: times[local],
                local,
                account: 0,
                change: EMPTY,
                b: false,
            });
            if local < 4 {
                let change = local * 256 + 1;
                offer.push(Bid {
                    time: times[16 + local],
                    local,
                    account: 0,
                    change,
                    b: false,
                });
                rewards[change] = random(100) as i64 - 36;
            }
        }
        for index in 0..3 {
            offer.push(Bid {
                time: times[20 + index],
                local: 16 + index,
                account: 0,
                change: EMPTY,
                b: false,
            });
        }
        offer.sort_by_key(|e| e.time);
        let mut rents = vec![vec![0; 5]; 24];
        let mut prefix = vec![vec![0; 24]; 5];
        for i in 1..=23 {
            for z in 1..=3 {
                rents[i][z] = rents[i - 1][z] + random((4 - z) * 7 + 1) as i64;
                prefix[z][i] = rents[i][z];
            }
        }
        let data = Instance {
            score: 0,
            price: Prices {
                k: 3,
                unit: 3,
                prefix,
                deduction: 0,
            },
            rents,
            offer: vec![offer],
            sources: vec![],
            lower: vec![],
        };
        let mut fees = Reserve {
            potential: vec![],
            charged: rewards,
            unit: 15,
            scale: 5,
            base: vec![0],
        };
        let exact = (0u32..16)
            .map(|moves| allocation(&data, &fees, moves))
            .collect::<Vec<_>>();
        fees.base[0] = exact[0];
        for radius in [0, 1, 2, 3, 4, 16] {
            let expected = exact
                .iter()
                .enumerate()
                .filter(|(i, _)| i.count_ones() as usize <= radius)
                .map(|(_, x)| *x)
                .min()
                .unwrap()
                - exact[0];
            for answer in [
                solve(&data, &fees, 0, radius, 100000),
                forward::solve(&data, &fees, 0, radius, 100000, true),
                forward::solve(&data, &fees, 0, radius, 100000, false),
            ] {
                assert!(!answer.clipped);
                assert_eq!(answer.delta, expected, "trial {trial}, radius {radius}");
                let choice = answer
                    .edits
                    .iter()
                    .map(|[c, _, _]| 1usize << c)
                    .sum::<usize>();
                assert_eq!(answer.delta, exact[choice] - exact[0]);
            }
        }
    }
}
