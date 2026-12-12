use super::{Dates, Gap, Key, Pair};
use crate::{
    labels::draw,
    physical::paired::{Change, Limits, Source},
};
use sutro16::Program;

fn seed() -> Program {
    Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap()
}

#[test]
fn supplier_capacity_matches_recount_after_assigning_read_dates() {
    let p = seed();
    let src = Source::new(&p).unwrap();
    let mut random = 82371;
    let mut heavy = 0;
    for pair in [
        [0, 1],
        [6, 22],
        [8, 24],
        [17, 18],
        [38, 40],
        [155, 201],
        [219, 251],
        [235, 254],
    ] {
        let model = Pair::new(&src, pair, &[], Limits::default()).unwrap();
        let dates = Dates::new(&model, 35);
        let mut values = vec![];
        for &t in model.product.iter().flatten() {
            let op = p.ops[t - 1];
            values.extend([op.a, op.b]);
        }
        values.sort_unstable();
        values.dedup();
        let cuts = dates
            .gaps
            .iter()
            .enumerate()
            .filter(|(_, g)| g.active != 0)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        for _ in 0..1000 {
            let t = cuts[draw(&mut random, cuts.len())];
            let mut selected = vec![];
            let mut state = Key([0; 2]);
            for i in 0..2 {
                for (j, &old) in model.product[i].iter().enumerate() {
                    let op = p.ops[old - 1];
                    let left = old
                        .saturating_sub(35)
                        .max(src.lives[op.a].0)
                        .max(src.lives[op.b].0)
                        .max(1);
                    let right = (old + 35).min(p.ops.len());
                    let time = left + draw(&mut random, right + 1 - left);
                    if time <= t {
                        state.0[i] |= 1 << (32 + j);
                    }
                    selected.push((old, time));
                }
            }
            let mut room = model.room[t].map(i32::from);
            for &r in &values {
                let (birth, end, _) = src.lives[r];
                if t < birth {
                    continue;
                }
                let z = p.tiers[r];
                if t < end {
                    room[z] += 1
                }
                let remains = src.uses[r]
                    .iter()
                    .any(|&old| selected.iter().find(|e| e.0 == old).map_or(old, |e| e.1) > t);
                if remains {
                    room[z] -= 1
                }
            }
            let actual = dates.room(&dates.gaps[t], state).map(|v| v.0);
            let expected = room
                .iter()
                .all(|&x| x >= 0)
                .then(|| Gap::pack(&room.map(|v| v as u8), dates.tiers));
            assert_eq!(actual, expected, "pair {pair:?} cut {t}");
            heavy += usize::from(expected.is_none());
        }
    }
    assert!(heavy > 0);
}

#[test]
fn zero_window_matches_fixed_dates_and_larger_windows_are_feasible() {
    let p = seed();
    let src = Source::new(&p).unwrap();
    let mut matched = 0;
    let mut random = 8086;
    for _ in 0..48 {
        let i = draw(&mut random, 224);
        let j = i + 1 + draw(&mut random, 31);
        let mut model = Pair::new(
            &src,
            [i, j],
            &[],
            Limits {
                cap: 0,
                ..Limits::default()
            },
        )
        .unwrap();
        model.budget += 1;
        let price = model.combine::<false>().cost;
        model.limits.change = Change::Retime(0);
        let fixed = model.combine::<false>();
        assert_eq!(fixed.cost, price);
        model.limits.change = Change::Retime(8);
        let plan = model.combine::<true>();
        assert!(plan.cost <= price);
        if plan.cost < model.budget {
            matched += 1;
            model.budget -= 1;
            let q = model.emit(&plan).unwrap();
            assert!(q.verify().unwrap() <= p.score());
            q.addresses().unwrap();
        }
    }
    assert!(matched > 32);
}
