use super::*;
use sutro16::Op;

pub(super) fn seed() -> Program {
    Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap()
}

fn run_opts() -> Args {
    Args {
        arm: "donor".into(),
        route: "cycle".into(),
        width: 10,
        count: 16,
        tries: 1,
        from: 0,
        to: 4096,
        distance: 96,
        cfg: crate::Settings {
            beam: 115,
            extra: -1,
            choices: 3,
            jitter: 22,
            pressure: 30,
            seed: 287,
        },
        contracts: 0,
        allowance: 1,
        reroute: 0,
    }
}

fn round_trip(result: &ResultSet) {
    let ir = result.q.emit().unwrap();
    let reread = Program::parse(&ir).unwrap();
    assert_eq!(reread.verify().unwrap(), result.q.score());
    assert_eq!(reread, result.q);
}

#[test]
fn remove_redundant_partial_copy_with_fixed_product_and_gap() {
    let mut p = seed();
    let base = p.score();
    let tr = Trace::new(&p).unwrap();
    let i = tr.slots[0];
    let v = N + i;
    let label = (tr.tags[v] >> 16) as usize;
    // An inserted copy at the producer's tier is unconditionally legal.
    // The following references, including outputs, move up by one ID.
    let advance = |u: &mut usize| *u += usize::from(*u >= v);
    for op in &mut p.ops[i + 1..] {
        advance(&mut op.a);
        advance(&mut op.b);
    }
    for u in &mut p.outputs {
        advance(u);
    }
    p.ops.insert(
        i + 1,
        Op {
            code: Code::Copy,
            a: v,
            b: v,
        },
    );
    p.tiers.insert(v + 1, p.tiers[v]);
    assert!(p.verify().unwrap() > base);
    assert!(Trace::new(&p).is_err());
    let t = Trace::staged(&p).unwrap();
    assert_eq!(t.tags[v], t.tags[v + 1]);
    let c = Options {
        manual: vec![0, 1, label],
        detach: 0,
        exact_relays: true,
        lock: true,
        ..Options::default()
    };
    let result = search(&p, &run_opts(), &c).unwrap();
    assert_eq!(result.q.score(), base);
    assert!(result.changed);
    assert_eq!(result.details[0]["old_optional"], 1);
    round_trip(&result)
}

#[test]
fn gate_and_terminal_alias_search_find_verified_distinct_edits() {
    let p = seed();
    for (kind, prefix) in [("spill", "77e6406031e4e7de"), ("gate", "4bfd62baaf9963b6")] {
        let mut c = Options {
            kind: kind.into(),
            span: 4,
            ..Options::default()
        };
        c.gates.life = 4;
        let result = search(&p, &run_opts(), &c).unwrap();
        assert_eq!(result.q.score(), 62035);
        assert!(sutro16::sha256(&result.q.emit().unwrap()).starts_with(prefix));
        assert_eq!(result.data["accepted"], 1);
        assert_eq!(result.data["search"]["calls"], 16);
        round_trip(&result)
    }
}

#[test]
fn wide_windows_can_admit_fixed_terms_after_the_first_selection() {
    let p = seed();
    let c = Options {
        kind: "arch".into(),
        wide: true,
        freeze: 100,
        parks: 3,
        hold: true,
        detach: 3,
        active: 8,
        span: 4,
        depth: 5,
        ..Options::default()
    };
    let mut a = run_opts();
    a.cfg.extra = 0;
    let x = search(&p, &a, &c).unwrap();
    assert_eq!(x.q.score(), p.score());
    assert!(x.changed);
    let list = x.details.as_array().unwrap();
    assert_eq!(list.len(), 7);
    assert!(list.iter().any(|e| e["future"].as_u64().unwrap() >= 6));
    round_trip(&x)
}

#[test]
fn paired_k_agrees_on_both_indices_at_all_changed_positions() {
    let p = seed();
    let mut c = Options {
        kind: "inner-pair".into(),
        ..Options::default()
    };
    c.inner.pair = vec![0, 1];
    let mut a = run_opts();
    a.cfg.extra = 0;
    let x = search(&p, &a, &c).unwrap();
    let first = Trace::staged(&p).unwrap();
    let second = Trace::staged(&x.q).unwrap();
    let mut masks = [0u16; 256];
    for (rank, (&i, &j)) in first.slots.iter().zip(&second.slots).enumerate() {
        let (u, v) = (first.tags[N + i], second.tags[N + j]);
        assert_eq!(u >> 16, v >> 16);
        if u != v {
            assert_eq!(u ^ v, 3);
            assert!(!(1280..1440).contains(&rank));
            masks[(u >> 16) as usize] |= u as u16;
        }
    }
    assert!(masks.iter().all(|&m| m == 0 || m == 3));
    let changed = masks.iter().filter(|&&m| m != 0).count();
    assert_eq!(changed, 84);
    assert_eq!(x.data["cells"], changed);
    assert_eq!(x.q.score(), p.score());
    round_trip(&x)
}

#[test]
fn profitable_exterior_moves_have_only_the_reported_slot_deficit() {
    use crate::outside::gaps::{Scan, Stats};
    let mut p = seed();
    sutro16::flow::improve(&mut p, 1, 2, 1).unwrap();
    let t = Trace::staged(&p).unwrap();
    let mut found = vec![];
    Scan {
        first: 0,
        stop: p.ops.len() + 1,
        length: 5,
        life: 2,
        budget: 512,
        side: 3,
    }
    .pair(&t, 1, 2, &mut Stats::default(), &mut found);
    assert!(found.len() > 5);
    for g in found.iter().take(30) {
        let mut room = t.room.clone();
        let mut q = p.clone();
        for &(v, z) in &g.moves {
            let (a, b, _) = t.live[v];
            assert_eq!(p.tiers[v] + z, 3);
            for row in &mut room[a..b] {
                row[p.tiers[v]] += 1;
                row[z] -= 1;
            }
            q.tiers[v] = z;
        }
        let mut lo = NONE;
        let mut hi = 0;
        for (u, row) in room[..=p.ops.len()].iter().enumerate() {
            assert!(row[g.other] >= 0);
            if row[g.tier] < 0 {
                assert_eq!(row[g.tier], -1);
                lo = lo.min(u);
                hi = u + 1;
            }
        }
        assert_eq!((lo, hi), (g.start, g.end));
        assert!(g.gain > 0);
        assert_eq!(g.gain, (p.score() - q.score()) as i32);
    }
}

#[test]
fn paired_charge_excess_points_to_repair_on_bundled_seed() {
    let p = seed();
    let mut args = run_opts();
    args.count = 2;
    let mut c = Options {
        kind: "balance".into(),
        span: 4,
        ..Options::default()
    };
    let result = search(&p, &args, &c).unwrap();
    let d = &result.data["balance"];
    let hits = d["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["excess"] == 1)
        .map(|v| v["after"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(hits, [716, 3372]);
    assert_eq!(result.q.score(), 62035);
    assert_eq!(result.data["search"]["calls"], 2);
    round_trip(&result);
    c.lock = true;
    let control = search(&p, &args, &c).unwrap();
    assert_eq!(control.q.score(), 62036);
}

#[test]
fn carry_pin_respects_fixed_positions_and_checks_ranges() {
    let p = seed();
    let t = Trace::staged(&p).unwrap();
    let mul = t
        .slots
        .iter()
        .copied()
        .find(|&i| {
            let next = p.ops[i + 1];
            next.code == Code::Add && (next.a == i + N || next.b == i + N)
        })
        .unwrap();
    let rank = t.slots.binary_search(&mul).unwrap();
    let label = (t.tags[N + mul] >> 16) as usize;
    let mut args = run_opts();
    args.cfg.extra = 0;
    let mut c = Options {
        manual: vec![rank, rank + 1, label],
        carry: Some((mul, mul + 1)),
        detach: 0,
        ..Options::default()
    };
    let x = search(&p, &args, &c).unwrap();
    assert!(x.changed);
    assert_eq!(x.q.score(), p.score());
    assert_eq!(x.q.ops[mul].code, Code::Mul);
    assert_eq!(x.q.ops[mul + 1].code, Code::Add);
    c.carry = Some((usize::MAX, mul + 1));
    let y = search(&p, &args, &c).unwrap();
    assert!(!y.changed);
    c.carry = Some((mul, mul + 2));
    assert!(!search(&p, &args, &c).unwrap().changed);
}

#[test]
fn batch_stops_on_a_direct_gain() {
    let p = seed();
    let c = Options {
        span: 4,
        ..Options::default()
    };
    let m = mix::Batch::parse(Some("balance@2,gate@8".into()), 0, false, false).unwrap();
    let mut a = run_opts();
    a.cfg.beam = 230;
    let (result, before) = m.run(&p, &a, &c, 0).unwrap();
    assert_eq!(result.q.score(), 62035);
    assert_eq!(result.data["transforms"].as_array().unwrap().len(), 1);
    assert!(before.is_none());
    round_trip(&result);
    assert!(mix::Batch::parse(Some("balance@0".into()), 1, false, true).is_err());
    assert!(mix::Batch::parse(None, 1, false, true).is_err());
}
