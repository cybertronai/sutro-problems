use super::*;
use sutro16::{sha256, Program};

pub(super) fn seed() -> Program {
    Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap()
}

fn roundtrip(p: &Program) -> String {
    let text = p.emit().unwrap();
    let reread = Program::parse(&text).unwrap();
    assert_eq!(reread.verify().unwrap(), p.score());
    sha256(&text)
}

fn coupled_lines(id: usize, root: u64, complete: bool, depth: usize) -> Variant {
    let p = seed();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_alias_slots(6)
        .with_late_exports(true)
        .with_forks(true);
    // The per-line seed used by the repay command.
    let m = mix(root ^ (id as u64).wrapping_mul(0x9e3779b97f4a7c15));
    let seed = m ^ (m >> 31);
    let settings = Options {
        mask: ROWS
            | COLUMNS
            | INNER
            | 124
            | parity::DOTS
            | parity::ALIASES
            | parity::BRANCH
            | parity::PICK,
        width: 13,
        cap: 2,
        length: 512,
        steps: 4,
        slack: 1,
        budget: 8,
        bases: 2,
        reassign: 2,
        delta: 2,
        cfg: Config {
            seed,
            width: 176,
            span: 0,
            ..Default::default()
        },
    };
    let charge = Request {
        attempts: 2,
        deficits: true,
        complete,
        ..Default::default()
    };
    let c = repair::Settings {
        gain: 0,
        displacement: 4,
        radius: 14,
        contacts: 4,
        mode: 11,
        balance: repair::Balance {
            lines: 6,
            depth,
            mask: 1,
        },
        ..Default::default()
    };
    let (hits, n) = overdraw(&t, id, settings, charge, c).unwrap();
    if depth > 0 {
        assert!(n.recovery.side_steps > 0)
    }
    hits.into_iter().next().unwrap()
}

#[test]
fn coupled_lines_release_six_cuts_and_allow_one_point() {
    let h = coupled_lines(89, 2050056, true, 1);
    assert_eq!(h.change.details["extensions"][0]["pair"], 86);
    assert_eq!(h.change.details["extensions"][0]["freed"], 6);
    assert_eq!(h.change.gain, 1);
    assert!(roundtrip(&h.change.program).starts_with("4bb6d99121e330ec"));
}

#[test]
fn projected_contraction_needs_its_balancing_row_for_this_seed() {
    let h = coupled_lines(717, 2050210, true, 1);
    assert_eq!(h.change.details["extensions"][0]["pair"], 103);
    assert_eq!(
        h.change.details["root_overdraw"],
        serde_json::json!([[1982, 1983, 3]])
    );
    assert_eq!(
        h.change.details["bands"],
        serde_json::json!([[1891, 1935], [1951, 1989], [4755, 4801]])
    );
    assert_eq!(h.change.gain, 1);
    assert!(roundtrip(&h.change.program).starts_with("61881c7cbec5"));
    for (enabled, depth) in [(true, 0), (false, 1)] {
        let control = coupled_lines(717, 2050210, enabled, depth);
        assert_eq!(control.change.gain, 0);
        roundtrip(&control.change.program);
    }
}

#[test]
fn raising_the_read_price_by_one_unlocks_a_two_point_saving() {
    let p = seed();
    fn trace(q: &Program) -> Trace<'_> {
        Trace::new(q)
            .unwrap()
            .with_delay(1)
            .with_alias_slots(6)
            .with_late_exports(true)
            .with_forks(true)
    }
    let seed = 2_127_448u64;
    let cfg = Config {
        seed,
        width: 4000,
        span: 0,
        jitter: [0, 19, 35, 80, 170][(seed as usize >> 4) % 5],
        pressure: [20, 30, 60, 90, 120][(seed as usize >> 9) % 5],
        mode: crate::VARIED
            | crate::timing::POOL_OUTPUTS
            | crate::reserve::JOINT_BOUND
            | crate::timing::BOUNDARY_COPIES
            | crate::timing::sum_relays(1),
        extra: -1,
        ..Default::default()
    };
    let c = force::Settings {
        tiers: [1, 2],
        seed,
        cfg,
        target: Some(9957),
        window: Some([3686, 3693]),
        debt: 1,
        ..Default::default()
    };
    let mut n = force::Counts::default();
    let hit = force::search(&trace(&p), c, &mut n).unwrap().unwrap();
    assert_eq!(hit.cycle.changed, [9957, 9958]);
    assert_eq!(n.work.limited, 0);
    assert_eq!(hit.precursor.score(), 62037);
    assert_eq!(hit.program.score(), 62035);
    assert!(roundtrip(&hit.program).starts_with("a9b3fa94121f6dd1"));
    // Holding the other assignments fixed, test each proper subset
    // with the same product window, seed, settings and cut capacities.
    for subset in 0..3 {
        let mut q = p.clone();
        for (i, &v) in hit.cycle.changed.iter().enumerate() {
            if subset & (1 << i) != 0 {
                q.tiers[v] = hit.precursor.tiers[v];
            }
        }
        if subset == 2 {
            assert!(q.addresses().is_err());
            continue;
        }
        let f = trace(&q).extract_with(3686, 3693, cfg.mode).unwrap();
        let (patch, work) = crate::solve(&f, cfg).unwrap();
        assert_eq!(work.limited, 0);
        assert_eq!(patch.is_some(), subset == 1);
        if let Some(patch) = patch {
            assert_eq!(q.score(), 62038);
            let last = crate::apply(&q, vec![&patch]).unwrap();
            assert_eq!(last.score(), 62036);
            roundtrip(&last);
        }
    }
}

#[test]
fn directed_cycle_search_passes_a_repriced_source_to_the_order_solver() {
    let p = seed();
    let t = Trace::new(&p).unwrap();
    let mut counts = force::Counts::default();
    let mut staged = lift::Counts::default();
    for tiers in [[2, 3], [2, 4], [3, 4], [3, 5], [4, 5], [4, 6]] {
        let c = force::Settings {
            seed: 2099007,
            tiers,
            probes: 1,
            limit: 1,
            debt: 1,
            ..Default::default()
        };
        let cfg = lift::Settings {
            mask: 9,
            ..Default::default()
        };
        let hit = force::ordered::search(&t, c, cfg, &mut counts, &mut staged).unwrap();
        if let Some(q) = hit {
            roundtrip(&q.program);
        }
        if staged.staged > 0 {
            break;
        }
    }
    assert_eq!(counts.probes, staged.tested);
    assert_eq!(staged.staged, 1);
    assert_eq!(staged.searched, 1);
}
#[test]
fn lift_preserves_products_and_rejects_a_stale_supplier() {
    let p = seed();
    let t = Trace::new(&p).unwrap();
    let c = lift::Settings {
        debt: 16,
        ..Default::default()
    };
    let offers = lift::proposals(&t, c).unwrap();
    let mut m = offers[0];
    m.supply[1] = t.mul[0].at + crate::N;
    let mut n = lift::Counts::default();
    assert!(lift::attempt(&t, c, m, &mut n).is_err());
    assert_eq!(n.staged, 0);
    for m in offers.into_iter().take(50) {
        let Some(q) = lift::attempt(&t, c, m, &mut n).unwrap() else {
            continue;
        };
        assert_eq!(q.change.details["symbol"], m.symbol);
        assert_eq!(
            p.score() as i32 - q.change.gain,
            q.change.program.score() as i32
        );
        roundtrip(&q.change.program);
        return;
    }
    panic!("no feasible lift");
}

#[test]
fn every_short_residual_cycle_pays_exactly_the_computed_price() {
    let p = seed();
    let t = Trace::new(&p).unwrap();
    let mut tried = 0;
    for z in 2..12 {
        let mut counts = force::Counts::default();
        let c = force::Settings {
            tiers: [z, z + 1],
            debt: 2,
            branch: 1,
            ..Default::default()
        };
        for cycle in force::cycles(&t, c, &mut counts)
            .unwrap()
            .into_iter()
            .take(6)
        {
            let mut q = p.clone();
            for id in cycle.changed {
                q.tiers[id] = 2 * z + 1 - q.tiers[id];
            }
            assert_eq!(q.verify().unwrap(), p.score() + cycle.cost);
            roundtrip(&q);
            tried += 1;
        }
        if tried >= 8 {
            break;
        }
    }
    assert!(tried > 0)
}

#[test]
fn repacking_preserves_valid_prices_and_checks_the_ceiling() {
    let mut p = seed();
    let start = p.score();
    let report = high::repack(&mut p, 14).unwrap();
    assert_eq!(report.peak, report.weights.iter().sum::<usize>());
    assert!(p.score() <= start);
    roundtrip(&p);
    let mut n = high::Counts::default();
    let t = Trace::new(&p).unwrap();
    let bad = high::Settings {
        peak: 1,
        ..Default::default()
    };
    assert!(high::attempt(&t, bad, high::Exchange::default(), &mut n)
        .unwrap()
        .is_none());
    assert_eq!(n.blocked, 1);
    let bad = high::Exchange {
        prices: vec![[p.ops.len(), 1]],
        ..Default::default()
    };
    assert!(high::attempt(&t, high::Settings::default(), bad, &mut n).is_err());
}
