use super::*;
const SEED: &str = include_str!("../../seeds/best_62036.ir");
fn reference() -> Program {
    Program::parse(SEED).unwrap()
}
fn proposal() -> Args {
    Args {
        arm: "donor".into(),
        route: "cycle".into(),
        width: 10,
        count: 1,
        tries: 3,
        from: 555,
        to: 556,
        distance: 96,
        cfg: Settings {
            beam: 64,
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
#[test]
fn distant_pattern_saves_two_on_seed() {
    let p = reference();
    let args = proposal();
    let x = sweep(&p, &args).unwrap();
    assert_eq!(x.edits.len(), 1);
    assert_eq!(x.edits[0].details["pattern"], 2891);
    assert_eq!(x.q.score(), 62034);
    assert_eq!(x.data["search"]["queries"], 3);
    assert_eq!(
        sha256(&x.q.emit().unwrap()),
        "1c066d3b0eb594b40637e10280ca93fbad962d79d7427f2b66db24959a7c41a7"
    );
}
#[test]
fn absorb_carrier_and_price_outside_read() {
    let p = reference();
    let mut args = proposal();
    args.arm = "free".into();
    args.width = 6;
    args.tries = 7;
    args.from = 2294;
    args.to = 2295;
    args.cfg.beam = 95;
    args.cfg.seed = 420;
    args.cfg.extra = 0;
    args.contracts = 63;
    let r = sweep(&p, &args).unwrap();
    assert_eq!(r.edits.len(), 1);
    assert_eq!(r.edits[0].details["external"], -2);
    assert_eq!(r.edits[0].details["before"], 70);
    assert_eq!(r.edits[0].details["after"], 67);
    assert_eq!(r.q.score(), 62035);
    assert_eq!(
        sha256(&r.q.emit().unwrap()),
        "d4a6c1c0530b294e5234bdb7ce9650934b36801b1f33127e898554c83bf745b8"
    );
    args.contracts = 0;
    let control = sweep(&p, &args).unwrap();
    assert_eq!(control.q.score(), 62036);
}
#[test]
fn split_or_advance_alias_and_replay_cut() {
    let p = reference();
    let mut a = proposal();
    a.arm = "free".into();
    a.width = 6;
    a.tries = 7;
    a.cfg.beam = 95;
    a.cfg.seed = 420;
    a.cfg.extra = 0;
    for (at, mask, kind) in [(13, 63, "Split"), (2232, 16, "Prefetch")] {
        a.from = at;
        a.to = at + 1;
        a.contracts = mask;
        let r = sweep(&p, &a).unwrap();
        assert_eq!(r.edits.len(), 1);
        assert_eq!(r.edits[0].details["contracts"][0]["kind"], kind);
        assert_eq!(
            Program::parse(&r.q.emit().unwrap())
                .unwrap()
                .verify()
                .unwrap(),
            62036
        );
    }
}
#[test]
fn reduction_symmetries_with_fixed_and_flexible_timing() {
    let p = reference();
    for (outputs, block, timing, matching, rectangle) in [
        (2, false, 0, 0, false),
        (2, false, 3, 0, false),
        (2, true, 3, 0, false),
        (2, true, 7, 5, false),
        (3, false, 3, 0, false),
        (4, false, 3, 0, false),
        (4, true, 3, 0, false),
        (2, true, 3, 0, true),
        (4, true, 3, 0, true),
    ] {
        let q = twins::search(
            &p,
            twins::Config {
                axes: 1,
                limit: if outputs > 2 { 24 } else { 12 },
                span: if rectangle { 1200 } else { 48 },
                beam: 64,
                choices: 3,
                seed: 420,
                strict: false,
                aliases: true,
                exchange: true,
                flexible: true,
                jitter: 22,
                pressure: 30,
                guide: 1200,
                timing,
                block,
                guests: 4,
                matching,
                alias_depth: if matching > 0 { 2 } else { 0 },
                move_copy: if matching > 0 { 4 } else { 0 },
                copy_tier: if matching > 0 || outputs == 4 && block {
                    7
                } else {
                    0
                },
                home: if outputs > 2 { 2500 } else { 0 },
                outputs,
                rectangle,
            },
        )
        .unwrap();
        if outputs < 4 {
            assert!(!q.changes.is_empty());
        }
        if matching > 0 {
            assert!(q
                .changes
                .iter()
                .any(|e| !e["shifted"].as_array().unwrap().is_empty()));
        }
        assert!(q.q.score() <= p.score());
        assert_eq!(
            Program::parse(&q.q.emit().unwrap())
                .unwrap()
                .verify()
                .unwrap(),
            q.q.score()
        );
    }
}
#[test]
fn cyclic_rebinding_keeps_physical_instruction_slots() {
    let p = reference();
    let x = sym::search(
        &p,
        sym::Options {
            axes: 1,
            min_size: 1,
            max_size: 15,
            arity: 3,
            aliases: true,
            tiers: true,
            identity: false,
            limit: 5,
            budget: 128,
        },
        &mut sweep::Rng(420),
        false,
    )
    .unwrap();
    assert!(!x.changes.is_empty());
    assert_eq!(x.q.ops.len(), p.ops.len());
    assert!(x.q.score() <= p.score());
    assert!(x.q.ops.iter().zip(p.ops).all(|(a, b)| a.code == b.code));
}

fn endpoint(mask: usize, at: usize) -> Args {
    let mut args = proposal();
    args.arm = "free".into();
    args.width = 6;
    args.tries = 8;
    args.contracts = mask;
    args.allowance = 3;
    args.reroute = 100;
    args.cfg.beam = 110;
    args.cfg.seed = 336;
    args.cfg.extra = 0;
    args.from = at;
    args.to = at + 1;
    args
}
#[test]
fn reprice_both_boundaries_and_validate_read_cost() {
    let p = reference();
    for (m, j, side) in [(2048, 17, -1), (4096, 393, -1), (31231, 50, 2)] {
        let r = sweep(&p, &endpoint(m, j)).unwrap();
        assert_eq!(r.edits.len(), 1);
        assert_eq!(r.edits[0].details["external"], side);
        assert_eq!(r.q.score(), 62035);
        assert_eq!(
            Program::parse(&r.q.emit().unwrap())
                .unwrap()
                .verify()
                .unwrap(),
            62035
        );
        if m == 31231 {
            assert_eq!(r.edits[0].details["contracts"].as_array().unwrap().len(), 2);
            assert_eq!(r.edits[0].details["reroute"].as_array().unwrap().len(), 2);
        }
    }
}
#[test]
fn move_additions_across_the_cut() {
    let p = reference();
    for (m, j, want, early, late) in [
        (1081344, 546, 62035, true, false),
        (2686976, 393, 62035, false, true),
        (1703936, 1455, 62036, true, true),
    ] {
        let r = sweep(&p, &endpoint(m, j)).unwrap();
        let op = r.edits[0].retime;
        assert_eq!(op.skip.is_some(), early);
        assert_eq!(op.add.is_some(), late);
        assert_eq!(r.q.score(), want);
        assert_eq!(
            Program::parse(&r.q.emit().unwrap())
                .unwrap()
                .verify()
                .unwrap(),
            want
        );
    }
}
#[test]
fn move_costs_one_and_recovers_two_on_distinct_intervals() {
    let p = reference();
    let mut a = endpoint(4161536, 2455);
    a.cfg.seed = 411;
    a.allowance = 1;
    a.reroute = 0;
    let v = vault::Options {
        debt: 1,
        limit: 1,
        samples: 21,
        low: 6,
        high: 12,
        beam: 145,
        span: 6,
        delay: 1,
        forks: false,
        multi: true,
        endpoints: false,
        baseline: false,
    };
    let x = vault::search(&p, &a, v).unwrap();
    assert_eq!(x.data["follow"], 21);
    assert_eq!(x.data["repairs"].as_array().unwrap().len(), 2);
    assert_eq!(x.bridge.unwrap().verify().unwrap(), 62037);
    assert_eq!(x.q.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&x.q.emit().unwrap()),
        "8fbdc43c06225a71d022fd89b2258c110ff507f5381e003b238a132884670718"
    );
    let direct = vault::search(
        &p,
        &a,
        vault::Options {
            baseline: true,
            ..v
        },
    )
    .unwrap();
    assert_eq!(direct.data["follow"], 21);
    assert_eq!(direct.q.score(), 62036);
}
#[test]
fn donor_projection_retains_untouched_values() {
    let p = reference();
    let args = proposal();
    let source = sweep(&p, &args).unwrap().q;
    let label = sha256(&source.emit().unwrap());
    let o = graft::Options {
        min_width: 10,
        trim: true,
        only_direct: false,
        same_keys: false,
    };
    let result = graft::search(&p, &[(label, source)], &args, o).unwrap();
    assert_eq!(result.q.verify().unwrap(), 62034);
    assert_eq!(result.edits.len(), 1);
    let unchanged = graft::search(&p, &[("same".into(), p.clone())], &args, o).unwrap();
    assert!(unchanged.edits.is_empty());
}
