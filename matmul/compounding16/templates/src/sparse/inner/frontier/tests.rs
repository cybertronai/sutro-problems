use super::super::line;
use super::*;
use crate::sparse::tests::seed;

#[test]
fn paired_line_minima_agree_with_the_mask_join_solver() {
    let p = seed();
    let t = Trace::staged(&p).unwrap();
    let ix = Index::new(&t);
    let mut w = line::Work::default();
    let settings = Params {
        slots: 1,
        graph: 150_000,
        ..Params::default()
    };
    for pair in [[0, 1], [1, 14]] {
        for index in 0..32 {
            let g = line::Graph::build(
                &t,
                &ix,
                pair,
                index,
                &settings,
                &mut |_, _| unreachable!(),
                None,
            )
            .unwrap();
            let data = g.evaluate(line::Fix::default(), &[0; 16], &mut w, false);
            let one = Line::build(&t, &ix, &pair, index, &settings, None);
            assert_eq!(one.paid, g.old);
            let expected = Some(data.best / SCALE);
            for level in [0, 2] {
                assert_eq!(one.evaluate(settings.graph, level).delta, expected)
            }
        }
    }
}

#[test]
fn pruning_finds_asymmetric_reduction_with_an_optional_copy() {
    // Two inputs need three products each. The tier-4 input can pay
    // four once, then consume at tier 1 for three reads instead of 12.
    let start = State {
        seen: [!7, !7, DONE, DONE],
        names: [8, 16, 0, 0],
    };
    let mut room = Space::default();
    for z in [1, 3, 4] {
        room.add(z)
    }
    let mut events = vec![Port {
        bit: 0,
        before: 24,
        room,
        slots: 2,
    }];
    for (i, bit) in [1, 2, 4, 1, 2, 4].into_iter().enumerate() {
        events.push(Port {
            bit,
            before: room.one,
            room: if i == 5 { Space::default() } else { room },
            slots: 0,
        });
    }
    let one = Line {
        width: 2,
        start,
        events,
        paid: 21,
    };
    for level in 0..=2 {
        assert_eq!(one.evaluate(1000, level).delta, Some(-5));
    }
    let mut prices = quote::Bounds::build(&one, 2);
    assert!(!prices.reject(0, &start, 3000, 17));
    assert_eq!(one.evaluate(1, 2).delta, None)
}

#[test]
fn shared_capacity_drops_every_illegal_owner_combination() {
    let s = State {
        seen: [0; 4],
        names: [6, 10, 18, 34],
    };
    let mut room = Space::default();
    for z in [1, 1, 2, 3, 4, 5] {
        room.add(z)
    }
    let mut states = Table::default();
    room.keep(s, 0, &mut states);
    assert_eq!(states.len(), 6);
    for v in states.keys() {
        assert_eq!(v.names.iter().filter(|&&m| m & 2 != 0).count(), 2)
    }
}
