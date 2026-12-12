use super::*;
use std::collections::{BTreeMap, BTreeSet};
use sutro16::Code;
use trace::{Patch, N, STEP};

const IR: &str = include_str!("../../seeds/best_62036.ir");
const CERT: &str = include_str!("../../seeds/best_62036.certificate.json");

fn seed() -> Trace {
    Trace::new(Program::parse(IR).unwrap()).unwrap()
}
fn prices(f: &Trace) -> Prices {
    Prices::from_certificate(f, &f.p, &sha256(IR), CERT, STEP).unwrap()
}
fn check_emit(p: &Program) {
    let body = p.emit().unwrap();
    let reread = Program::parse(&body).unwrap();
    assert_eq!(reread.verify().unwrap(), p.score());
    assert_eq!(&reread, p);
}
fn realize(f: &Trace, patches: &[&Patch]) -> Program {
    // Use a large empty tier for all changed lifetimes. This exercises
    // reconstruction without making the test depend on LP tie-breaking.
    let z = patches
        .iter()
        .flat_map(|p| p.create.iter().map(|&q| (q, 300)))
        .collect();
    f.build(patches, &z).unwrap()
}

#[test]
fn seed_rent_and_timeline() {
    let f = seed();
    assert_eq!(f.p.verify().unwrap(), 62_036);
    assert_eq!(f.build(&[], &BTreeMap::new()).unwrap(), f.p);
    let p = prices(&f);
    assert!(Prices::from_certificate(&f, &f.p, "wrong digest", CERT, STEP).is_err());
    let mut total = 0.;
    let mut rent = 0.;
    for q in &f.lives {
        let z = f.p.tiers[q.v];
        let fee = p.fee(*q, z);
        assert!((fee - p.best(*q)).abs() < 1e-6);
        total += fee
    }
    for z in 1..=f.k {
        rent += p.paid[z][f.exit] * (2 * z - 1) as f64
    }
    assert!((total - rent - 62_036.).abs() < 1e-6);
    for phase in 0..STEP {
        let other = Prices::from_certificate(&f, &f.p, &sha256(IR), CERT, phase).unwrap();
        for &q in &f.lives {
            let z = f.p.tiers[q.v];
            assert!((other.fee(q, z) - p.fee(q, z)).abs() < 1e-6);
        }
    }
}

#[test]
fn graph_substitutions_preserve_integer_polynomials() {
    let f = seed();
    let p = prices(&f);
    let mut sample = BTreeMap::new();
    let cfg = Config {
        moves: "rfswacmdhblpjkxq".into(),
        first: 1,
        stop: 94,
        distance: 10,
        limit: 150.,
        keep: 36,
        ..Config::default()
    };
    offers::generate(&f, &p, &cfg, |patch| {
        sample.entry(patch.kind).or_insert(patch);
    });
    let roots = Config {
        moves: "y".into(),
        ..Config::default()
    };
    offers::generate(&f, &p, &roots, |patch| {
        sample.entry(patch.kind).or_insert(patch);
    });
    assert!(sample.contains_key("root-graft"));
    let mut kinds = BTreeSet::new();
    for (&name, patch) in &sample {
        let changed = realize(&f, &[patch]);
        assert!(changed.verify().is_ok(), "{name}");
        kinds.insert(name);
    }
    for kind in [
        "earlier", "later", "graft", "rotate", "relay", "reduce", "split", "collapse",
    ] {
        assert!(kinds.contains(kind), "missing {kind} in {kinds:?}");
    }
    let one = sample.get("graft").unwrap();
    let two = sample
        .values()
        .find(|p| p.locks.iter().all(|i| !one.locks.contains(i)))
        .unwrap();
    check_emit(&realize(&f, &[one, two]));
    let tiers = one.create.iter().map(|&q| (q, 300)).collect();
    assert!(f.build(&[one, one], &tiers).is_err());
}

#[test]
fn sparse_and_whole_tile_permutations_are_semantic() {
    let f = seed();
    let p = prices(&f);
    let mut examples = BTreeMap::new();
    let mut save = |patch: Patch| {
        examples.entry(patch.kind).or_insert(patch);
    };
    let mut cfg = Config {
        moves: "iovzt".into(),
        mask: 10,
        length: 3,
        limit: 5000.,
        keep: 2,
        ..Config::default()
    };
    panels::generate(&f, &p, &cfg, &mut save);
    cfg.moves = "u".into();
    cfg.limit = -1.;
    cfg.both = true;
    panels::generate(&f, &p, &cfg, &mut save);
    for kind in ["row", "column", "contract", "cycle", "cells", "tuple"] {
        let patch = examples
            .get(kind)
            .unwrap_or_else(|| panic!("no {kind} trial"));
        let changed = realize(&f, &[patch]);
        check_emit(&changed);
        assert_eq!(changed.ops.len(), f.p.ops.len());
        assert!(changed
            .ops
            .iter()
            .zip(&f.p.ops)
            .all(|(a, b)| a.code == b.code));
    }
}

#[test]
fn prices_and_deferred_cuts_allow_real_improvement() {
    let mut f = seed();
    let t = f.p.ops.iter().position(|op| op.code == Code::Mul).unwrap();
    f.p.tiers[N + t] = 30;
    let f = Trace::new(f.p).unwrap();
    let p = prices(&f);
    for inventory in [0, 1] {
        let cfg = Config {
            inventory,
            first: t + 1,
            stop: t + 2,
            moves: String::new(),
            radius: 31,
            cuts: 4,
            shift: true,
            rounding: 40,
            seconds: 10.,
            ..Config::default()
        };
        let (after, _) = model::search(&f, &p, &cfg).unwrap();
        assert!(after.score() < f.p.score());
        check_emit(&after);
    }
}

#[test]
fn donor_fragments_reconnect_unchanged_exterior() {
    let f = seed();
    let p = prices(&f);
    let mut cfg = Config {
        moves: "m".into(),
        stop: 100,
        width: 2,
        ..Config::default()
    };
    let mut first = None;
    offers::generate(&f, &p, &cfg, |patch| {
        first.get_or_insert(patch);
    });
    let patch = first.unwrap();
    let tiers = patch.create.iter().map(|&q| (q, 30)).collect();
    let donor = f.build(&[&patch], &tiers).unwrap();
    cfg.donors = vec![donor.clone()];
    for (align, aggregate) in [(false, false), (true, false), (true, true)] {
        cfg.align = align;
        cfg.aggregate = aggregate;
        let mut recovered = false;
        donor::generate(&f, &cfg, &mut |part| {
            let trial = realize(&f, &[&part]);
            recovered |= trial.ops == donor.ops;
        });
        assert!(recovered);
    }
}

#[test]
fn bounded_order_controls_produce_physical_programs() {
    let f = seed();
    let p = prices(&f);
    let mut cfg = Config {
        block: 6,
        first: 1,
        stop: 50,
        flex: 2,
        nodes: 1000,
        rounding: 4,
        ..Config::default()
    };
    let (trial, _) = blocks::search(&f, &p, &cfg).unwrap();
    assert!(trial.score() <= f.p.score());
    check_emit(&trial);
    cfg.block = 0;
    cfg.repair = 7;
    cfg.samples = 50;
    let (trial, _) = blocks::repair::search(&f, &p, &cfg).unwrap();
    assert!(trial.score() <= f.p.score());
    check_emit(&trial);
}
