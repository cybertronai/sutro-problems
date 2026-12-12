//! Capacity constraints for stretches outside the reordered window.
use super::*;
use crate::sat::load::Count;
pub(super) fn post(
    events: &mut [(usize, Lit, bool)],
    z: usize,
    room: &Room,
    f: &mut Formula,
    rent: Option<&Prices>,
) {
    let mut counter = Count::new(2 * z - 1);
    let mut active = 0usize;
    let mut prev = 0;
    events.sort_unstable_by_key(|&(t, x, on)| (t, on, x));
    for &(at, x, on) in events.iter() {
        if prev < at && active > 0 {
            let cap = room.minimum(z, prev, at, 2 * z - 1);
            counter.constrain(f, cap, rent.is_some_and(|p| p.charge(z, prev, at) > 0));
        }
        if on {
            counter.insert(f, x);
            active += 1;
        } else {
            counter.remove(f, x);
            active -= 1;
            if active == 0 {
                counter.constrain(f, 0, true)
            }
        }
        prev = at;
    }
    assert_eq!(active, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_against_all_subsets() {
        for n in 2..=8 {
            for k in 0..=n {
                for exact in [false, true] {
                    let mut f = Formula::default();
                    let mut count = Count::new(n + 2);
                    let vars = (0..n)
                        .map(|i| if i % 3 == 0 { -f.var() } else { f.var() })
                        .collect::<Vec<_>>();
                    for &x in &vars {
                        count.insert(&mut f, x)
                    }
                    count.constrain(&mut f, k, exact);
                    count.remove(&mut f, vars[n - 1]);
                    count.insert(&mut f, vars[0]);
                    count.constrain(&mut f, n / 2, false);
                    let mut expected = BTreeSet::new();
                    for mask in 0..1usize << n {
                        let sum = mask.count_ones() as usize;
                        if sum <= k
                            && (!exact || sum == k)
                            && sum + mask % 2 - (mask >> (n - 1)) <= n / 2
                        {
                            expected.insert(mask);
                        }
                    }
                    while f.solve(0).unwrap() == Some(true) {
                        let index = vars
                            .iter()
                            .enumerate()
                            .fold(0usize, |x, (i, &v)| x | (usize::from(f.get(v)) << i));
                        assert!(expected.remove(&index));
                        f.clause(
                            &vars
                                .iter()
                                .map(|&v| if f.get(v) { -v } else { v })
                                .collect::<Vec<_>>(),
                        );
                    }
                    assert!(expected.is_empty());
                }
            }
        }
    }
}
