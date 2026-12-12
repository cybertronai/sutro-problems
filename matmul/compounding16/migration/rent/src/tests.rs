use super::*;
use sutro16::Code;

fn seed() -> (Program, Prices) {
    let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
    let r = Prices::parse(
        &p,
        &sha256(include_str!("../../../seeds/best_62036.ir")),
        include_str!("../../../seeds/best_62036.certificate.json"),
    )
    .unwrap();
    r.check(&p).unwrap();
    (p, r)
}

fn config() -> Config {
    Config {
        integer: true,
        native: true,
        near: true,
        pad: 4,
        long: usize::MAX,
        limit: 3,
        span: 4,
        slack: 3.,
        nodes: 250,
        ..Config::default()
    }
}

#[test]
fn dual_is_tied_to_its_parent() {
    let (mut p, r) = seed();
    assert_eq!(p.verify().unwrap(), 62036);
    p.ops[1].a = p.ops[1].b;
    assert!(Prices::parse(
        &p,
        &sha256(&p.emit().unwrap()),
        include_str!("../../../seeds/best_62036.certificate.json")
    )
    .is_err());
    let mut broken = r;
    broken.prefix.last_mut().unwrap()[31] += 99.;
    assert!(broken
        .check(&Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap())
        .is_err());
}

#[test]
fn contraction_inverts_insertion() {
    let (p, r) = seed();
    let i = 3;
    let k = i + 1;
    let (q, _) = mutate::stage(&p, i, k).unwrap();
    assert_eq!(q.verify().unwrap(), 62037);
    let (mut restored, _) = mutate::drop_copy(&q, k).unwrap();
    restored.tiers[N + i] = p.tiers[N + i];
    assert_eq!(restored, p);
    for f in [0., 0.25, 1.] {
        assert_eq!(r.split(k, f).merge(k).prefix, r.prefix);
    }
    assert!(mutate::stage(&p, usize::MAX, k).is_err());
    assert!(mutate::drop_copy(&p, 2).is_err());
}

#[test]
fn immutable_edges_and_topology() {
    let (p, _) = seed();
    let (q, _) = mutate::shift(&p, 1, 1, 1).unwrap();
    assert_eq!(q.verify().unwrap(), p.score());
    assert_eq!(mutate::shift(&q, 1, 1, 1).unwrap().0, p);
    assert!(mutate::shift(&p, 1, 1, 2).is_err());
    assert!(mutate::shift(&p, usize::MAX, 2, 1).is_err());
}

#[test]
fn long_packets_preserve_the_output_and_all_charges() {
    let (p, r) = seed();
    let c = Config {
        paths: true,
        jump_kind: 2,
        margin: 2,
        ..config()
    };
    let index = jump::Index::new(&p).unwrap();
    let list = index.candidates(&p, &r, &c);
    assert!(list.len() > 16);
    for item in list.iter().take(16) {
        let t = item
            .split(',')
            .skip(1)
            .map(|s| s.parse().unwrap())
            .collect::<Vec<usize>>();
        let (q, windows, r2) = index.apply(&p, &r, t[0], t[1], t[2], &c).unwrap();
        q.tags().unwrap();
        assert_eq!(q.ops.len(), p.ops.len());
        assert_eq!(r.prefix.len(), r2.prefix.len());
        assert_eq!(r.prefix.last(), r2.prefix.last());
        assert_eq!(windows.len(), 2);
        assert!(q.lives().iter().all(|l| l.2 > 0));
    }
}

fn solve(c: &Config, windows: &[Bounds]) -> (Option<Program>, Value) {
    let (p, r) = seed();
    let m = model::Model::new(&p, &r, windows, c, true, p.score()).unwrap();
    let (q, info) = m.solve(&p, c).unwrap();
    if let Some(q) = &q {
        let text = q.emit().unwrap();
        assert_eq!(Program::parse(&text).unwrap().verify().unwrap(), q.score());
    }
    (q, info)
}

#[test]
fn path_and_prefix_models_agree_on_small_windows() {
    let a = Config {
        span: 32,
        ..config()
    };
    let b = Config {
        paths: true,
        span: 32,
        ..config()
    };
    for window in [(0, 5), (10, 15), (60, 65)] {
        let (q, x) = solve(&a, &[window]);
        let (r, y) = solve(&b, &[window]);
        assert_eq!(x["status"], "Optimal");
        assert_eq!(y["status"], "Optimal");
        assert_eq!(q.unwrap().score(), r.unwrap().score());
    }
}

#[test]
fn simultaneous_and_conditional_search_validate_results() {
    let c = Config {
        paths: true,
        regroup: true,
        rebind: true,
        tie: -1e-4,
        ..config()
    };
    let (q, info) = solve(&c, &[(0, 7), (10, 16)]);
    assert!(q.unwrap().score() <= 62036);
    assert_eq!(info["orders"].as_array().unwrap().len(), 2);
    let c = Config {
        paths: true,
        span: 0,
        gain: Some(1),
        ..config()
    };
    let (q, info) = solve(&c, &[(11, 17)]);
    assert!(q.is_none());
    assert_eq!(info["status"], "Infeasible");
}

#[test]
fn reassociation_uses_every_leaf_once() {
    let (p, _) = seed();
    let start = p
        .ops
        .windows(2)
        .position(|w| w.iter().all(|op| op.code == Code::Add))
        .unwrap();
    let c = Config {
        paths: true,
        regroup: true,
        rebind: true,
        tie: -1e-4,
        ..config()
    };
    let (q, _) = solve(&c, &[(start.saturating_sub(2), start + 4)]);
    assert!(q.unwrap().score() <= 62036);
}

#[test]
fn screening_reports_only_legal_programs() {
    let c = Config {
        paths: true,
        screen: true,
        native: false,
        span: 0,
        ..config()
    };
    let (q, stats) = solve(&c, &[(1, 6)]);
    assert!(stats["reduced"].as_f64().unwrap().abs() < 1e-6);
    assert_eq!(q.unwrap().score(), 62036);
    let (mut p, _) = seed();
    assert_eq!(screen::overloads(&p)["cuts"], 0);
    p.tiers[0] = 1;
    p.tiers[1] = 1;
    assert!(screen::overloads(&p)["cuts"].as_u64().unwrap() > 0);
}

#[test]
fn reject_invalid_configurations() {
    for s in [
        "--parent aaa",
        "--parent x --probe base,3 --phase nan",
        "--parent x --probe base,3 --span 33",
        "--parent x --jumps 1",
        "--parent x --drops --expect x",
    ] {
        assert!(parse(s.split_whitespace().map(str::to_string)).is_err());
    }
}

#[test]
fn exchanges_close_both_vacated_regions() {
    let (p, r) = seed();
    let c = Config {
        paths: true,
        exchange: true,
        margin: 2,
        minimum: 7,
        ..config()
    };
    let index = jump::Index::new(&p).unwrap();
    let choices = index.candidates(&p, &r, &c);
    assert!(choices.len() > 8);
    for item in choices.iter().take(8) {
        let t = item
            .split(',')
            .skip(1)
            .map(|s| s.parse().unwrap())
            .collect::<Vec<usize>>();
        let (q, w) = index.exchange(&p, t[0], t[1], t[2], &c).unwrap();
        q.verify().unwrap();
        assert_eq!(q.ops.len(), p.ops.len());
        assert!(!w.is_empty());
    }
}

#[test]
fn pressure_is_a_secondary_objective() {
    let c = Config {
        paths: true,
        walk: 1,
        pressure: 0.35,
        rebind: true,
        regroup: true,
        gain: Some(0),
        tie: -0.0001,
        ..config()
    };
    let (q, stats) = solve(&c, &[(10, 17)]);
    assert!(q.unwrap().score() <= 62036);
    assert!(stats["released"].as_f64().unwrap().is_finite());
}

#[test]
fn revival_crosses_a_retirement_and_preserves_every_raw_read() {
    let (p, r) = seed();
    let index = jump::Index::new(&p).unwrap();
    let c = Config {
        minimum: 2,
        reach: 160,
        paths: true,
        margin: 2,
        per_site: 2,
        ..config()
    };
    let cases = index.revives(&r, &c);
    assert!(cases.len() > 10);
    let old = p.lives();
    for probe in cases.iter().take(24) {
        let t = probe
            .split(',')
            .skip(1)
            .map(|s| s.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        let (src, dst) = (t[0], t[1]);
        let (q, w) = index.revive(&p, src, dst, (t[2], t[3]), &c).unwrap();
        q.verify().unwrap();
        let new = q.lives();
        assert_eq!(new[dst].1, t[3] + 1);
        assert!(new[dst].1 > old[dst].1 && new[dst].2 > old[dst].2);
        assert_eq!(new[dst].2 + new[src].2, old[dst].2 + old[src].2);
        assert!(new[src].2 > 0);
        assert!(w.windows(2).all(|p| p[0].1 + 2 * c.margin < p[1].0));
    }
    assert!(index.revive(&p, 0, 1, (0, 1), &c).is_err());
    assert!(index.revive(&p, 0, 0, (0, 1), &c).is_err());
}

fn adaptive_config() -> Config {
    Config {
        paths: true,
        regroup: true,
        rebind: true,
        elastic: 100,
        rotate: true,
        rotate_credit: 0.03,
        gain: Some(0),
        prune: true,
        trim: 0.01,
        span: 0,
        detail: true,
        ..config()
    }
}
#[test]
fn raw_retirement_follows_the_last_mandatory_use() {
    let (p, _) = seed();
    let w = [(0, 2), (4, 8)];
    let fixed = elastic::mandatory(&p, &w);
    assert_eq!(fixed[49], 0);
    assert!(p.lives()[49].1 > 0);
    assert_eq!(fixed[256], p.lives()[256].1);
    let (q, stats) = solve(&adaptive_config(), &w);
    assert!(stats["terminals"].as_u64().unwrap() >= stats["aliases"].as_u64().unwrap());
    assert!(q.unwrap().score() <= 62036);
}
#[test]
fn contractions_can_cross_windows_with_fixed_orders() {
    let mut c = adaptive_config();
    c.prune = false;
    let (q, stats) = solve(&c, &[(0, 2), (2, 5)]);
    let q = q.unwrap();
    assert_eq!(stats["roles"], 2);
    assert_eq!(stats["rotations"], json!([[1, 2], [2, 1]]));
    assert_ne!(q.ops[1].a, seed().0.ops[1].a);
    assert!(q.score() <= 62036);
}
#[test]
fn dormant_copies_can_disappear_without_a_charge() {
    let (p, r) = seed();
    let c = Config {
        extra: 1,
        offer: vec![256],
        rotate: false,
        ..adaptive_config()
    };
    let mut w = [(0, 4), (12, 17)];
    let t = supplies::prepare(&p, &r, &mut w, &c).unwrap();
    assert_eq!(t.requests.len(), 4);
    assert_eq!(t.p.ops.len(), p.ops.len() + 4);
    let mut idle = vec![false; t.p.ops.len()];
    for &(i, _) in &t.requests {
        idle[i] = true;
    }
    let mut restored = t.p.clone();
    supplies::remove(&mut restored, &idle).unwrap();
    assert_eq!(p, restored);
    let model = model::Model::new(&t.p, &t.prices, &w, &c, true, p.score()).unwrap();
    let (q, info) = model.solve(&t.p, &c).unwrap();
    let q = q.unwrap();
    assert!(q.score() <= p.score());
    assert_eq!(info["removed"], t.p.ops.len() - q.ops.len());
    q.addresses().unwrap();
    q.verify().unwrap();
}
#[test]
fn mandatory_copy_and_arithmetic_cannot_be_removed() {
    let (mut p, _) = seed();
    let mut idle = vec![false; p.ops.len()];
    idle[1] = true;
    assert_eq!(
        supplies::remove(&mut p, &idle).unwrap_err(),
        "attempt to remove arithmetic"
    );
    idle[1] = false;
    idle[0] = true;
    assert_eq!(
        supplies::remove(&mut p, &idle).unwrap_err(),
        "disabled source still in use"
    );
}

#[test]
fn arithmetic_switch_returns_to_original_when_disabled() {
    let (p, r) = seed();
    let mut windows = [(2, 7)];
    let c = Config {
        carriers: 2,
        transfers: true,
        rotate: false,
        rotate_credit: 0.,
        carrier_credit: -0.05,
        ..adaptive_config()
    };
    let t = supplies::prepare(&p, &r, &mut windows, &c).unwrap();
    assert!(!t.requests.is_empty());
    let mut restored = t.p.clone();
    let mut idle = vec![false; t.p.ops.len()];
    for &(i, key) in &t.requests {
        assert!(key >= N);
        idle[i] = true;
    }
    carriers::reconnect(&mut restored, &idle);
    supplies::remove(&mut restored, &idle).unwrap();
    assert_eq!(restored, p);
    let m = model::Model::new(&t.p, &t.prices, &windows, &c, true, p.score()).unwrap();
    let (q, k) = m.solve(&t.p, &c).unwrap();
    assert_eq!(k["transfer_choices"], t.requests.len());
    assert_eq!(k["transfers"], 0);
    assert_eq!(q.unwrap().score(), 62036);
}
#[test]
fn changing_order_copies_and_arithmetic_share_capacity() {
    let (p, r) = seed();
    let c = Config {
        carriers: 1,
        transfers: true,
        extra: 1,
        span: 1,
        ..adaptive_config()
    };
    let mut w = [(0, 5), (12, 17)];
    let t = supplies::prepare(&p, &r, &mut w, &c).unwrap();
    assert!(t.requests.iter().any(|&(_, v)| v < N));
    assert!(t.requests.iter().any(|&(_, v)| v >= N));
    let m = model::Model::new(&t.p, &t.prices, &w, &c, true, p.score()).unwrap();
    let (q, k) = m.solve(&t.p, &c).unwrap();
    let q = q.unwrap();
    let text = q.emit().unwrap();
    assert_eq!(q.verify(), Program::parse(&text).unwrap().verify());
    assert_eq!(k["removed"], t.p.ops.len() - q.ops.len());
}
