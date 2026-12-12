use serde_json::json;
use sutro16::{sha256, Program};
use sutro_fragment::{apply, pair, ring, seam, solve, Config, Trace};

const SEED: &str = include_str!("../../seeds/best_62036.ir");
fn control() -> Program {
    let p = Program::parse(SEED).unwrap();
    assert_eq!(p.verify().unwrap(), 62036);
    p
}

#[test]
fn two_cycles_repay_an_increase_when_every_single_pair_fails() {
    use sutro_fragment::{reserve, solve_at, timing, triple, VARIED};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let cfg = Config {
        extra: 1,
        width: 16384,
        span: 0,
        seed: 1459012,
        mode: VARIED
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | reserve::JOINT_BOUND
            | timing::sum_relays(1),
        ..Default::default()
    };
    let f = t.extract_with(862, 870, cfg.mode).unwrap();
    let (patch, stats) = solve_at(&f, cfg).unwrap();
    assert_eq!(stats.limited, 0);
    let mut q = apply(&p, vec![&patch.unwrap()]).unwrap();
    assert_eq!(q.verify().unwrap(), 62037);
    assert_eq!(
        sha256(&q.emit().unwrap()),
        "b7e7c0b189664ec2f8ff83563730d7fa6e5e846300415f81ccda8dd7f191a4c4"
    );
    let stats = sutro16::flow::improve(&mut q, 1, 31, 30).unwrap();
    assert_eq!(stats.pairs, 325);
    assert_eq!(stats.savings, 0);
    let opt = triple::Options {
        seed: 1457100,
        ..Default::default()
    };
    let hit = triple::sweep(&Trace::new(&q).unwrap(), opt, &[[5, 4, 6]])
        .unwrap()
        .0
        .unwrap();
    assert_eq!(hit.details["tiers"], json!([6, 4, 5]));
    assert_eq!(hit.details["charge"], 0);
    assert_eq!(hit.details["first"].as_array().unwrap().len(), 10);
    assert_eq!(hit.details["second"].as_array().unwrap().len(), 15);
    assert_eq!(hit.program.verify().unwrap(), p.score());
    assert_eq!(
        sha256(&hit.program.emit().unwrap()),
        "f896ab9ba2722ab1cae9451aaef7e4c09d1da349c659cd23f78e7f80a7fdf4be"
    );
}

#[test]
fn global_repricing_reverts_disconnected_losses_in_one_pass() {
    use sutro_fragment::{reserve, saddle::reprice, timing, VARIED};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let c = reprice::Options {
        width: 6,
        cfg: Config {
            extra: 0,
            width: 290,
            span: 0,
            seed: 1464901,
            mode: VARIED
                | timing::POOL_OUTPUTS
                | timing::BOUNDARY_COPIES
                | reserve::JOINT_BOUND
                | timing::sum_relays(1),
            ..Default::default()
        },
        ..Default::default()
    };
    let ranks = [948, 556, 228, 1000, 0, 12, 21, 21, 32, 54, 75];
    let (result, n) = reprice::batch(&t, c, &ranks, 0).unwrap();
    let result = result.unwrap();
    assert_eq!(result.program.verify().unwrap(), 62036);
    assert_ne!(result.program, p);
    assert!(n.installed > n.retained);
    assert!(n.retained >= 3);
    let kept: Vec<_> = result
        .details
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|d| {
            d["starts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a.as_u64().unwrap() as usize)
        })
        .collect();
    let (isolated, _) = reprice::batch(&t, c, &kept, 0).unwrap();
    assert_eq!(isolated.unwrap().program, result.program);
}

#[test]
fn projected_links_enable_three_new_local_savings() {
    use sutro_fragment::{parity, reserve, timing, VARIED};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    for (flag, score) in [(0, 62036), (parity::LINKS, 62036), (parity::PROJECT, 62034)] {
        let c = parity::Options {
            width: 8,
            mask: 2815 | flag,
            cap: 4,
            length: 128,
            steps: 3,
            slack: 0,
            budget: 6,
            bases: 2,
            reassign: 2,
            delta: 2,
            cfg: Config {
                extra: 0,
                width: 32768,
                span: 0,
                seed: 1487001,
                mode: VARIED
                    | timing::POOL_OUTPUTS
                    | timing::BOUNDARY_COPIES
                    | reserve::JOINT_BOUND
                    | timing::sum_relays(1),
                ..Default::default()
            },
        };
        let (hit, n) = parity::sweep(&t, c, Some(173), 0, 1).unwrap();
        let h = hit.unwrap();
        assert_eq!(n.work.limited, 0);
        assert_eq!(h.program.verify().unwrap(), score);
        if flag == parity::PROJECT {
            assert_eq!(h.details["links"]["count"], 13);
            assert_eq!(h.details["changed"], 8);
            assert_eq!(h.details["restored"], json!([[2, 3, 31, -1]]));
            assert_eq!(
                h.details["repair"],
                json!([[5935, 5960, 1], [6718, 6749, 1], [3685, 3723, 1]])
            );
            assert_eq!(
                sha256(&h.program.emit().unwrap()),
                "bc5d4aee4e38ec8a680a71c4d3b6fe13a4c354f9725c684334cc7e2f2eb3faf2"
            );
        }
    }
}

#[test]
fn flexible_pair_lowers_a_pooled_trial_by_two_points() {
    use sutro_fragment::{
        parity::dots,
        pooled::{Merged, Pair},
        reserve, timing, VARIED,
    };
    let p = control();
    let m = Merged::new(
        &p,
        &[Pair {
            low: 1,
            high: 3,
            expensive: true,
        }],
    )
    .unwrap();
    let t = m
        .trace()
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        extra: 0,
        width: 290,
        span: 0,
        seed: 1512073,
        mode: VARIED
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | reserve::JOINT_BOUND
            | timing::sum_relays(1),
        ..Default::default()
    };
    let f = t.extract_with(2890, 2895, cfg.mode).unwrap();
    let (schedule, n) = solve(&f, cfg).unwrap();
    assert_eq!(n.limited, 0);
    let mut q = m.recover(vec![&schedule.unwrap()], cfg.seed, 0).unwrap();
    assert_eq!(q.verify().unwrap(), 62067);
    let prior = q.ops.clone();
    assert_eq!(
        sha256(&q.emit().unwrap()),
        "b5e13b69f2a4f57bb95ca58f0408cd527b6c671136d4fa98233012ace336ba75"
    );
    dots::assign(&mut q, 1, 3, cfg.seed, 0).unwrap();
    assert_ne!(prior, q.ops);
    assert_eq!(Program::parse(&q.emit().unwrap()).unwrap(), q);
    assert_eq!(q.verify().unwrap(), 62065);
    assert_eq!(
        sha256(&q.emit().unwrap()),
        "8f24a322c2d512676170078c55b2e8d93c888b6d23b76ed3cbfa29ee52e4ef8b"
    );
}

#[test]
fn raw_retirement_assignment_keeps_copy_sources_consistent() {
    use sutro_fragment::{
        parity::{aliases, dots},
        pooled::{Merged, Pair},
        reserve, timing, VARIED,
    };
    let p = control();
    let m = Merged::new(
        &p,
        &[Pair {
            low: 2,
            high: 4,
            expensive: false,
        }],
    )
    .unwrap();
    let t = m
        .trace()
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        extra: 0,
        width: 290,
        span: 0,
        seed: 1512189,
        mode: VARIED
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | reserve::JOINT_BOUND
            | timing::sum_relays(1),
        ..Default::default()
    };
    let f = t.extract_with(3119, 3126, cfg.mode).unwrap();
    let (schedule, n) = solve(&f, cfg).unwrap();
    assert_eq!(n.limited, 0);
    let mut q = m.recover(vec![&schedule.unwrap()], cfg.seed, 0).unwrap();
    assert_eq!(q.verify().unwrap(), 62041);
    let mut fixed = q.clone();
    dots::assign(&mut fixed, 2, 4, cfg.seed, 0).unwrap();
    assert_eq!(fixed.verify().unwrap(), 62041);
    aliases::assign(&mut q, 2, 4, cfg.seed, 0).unwrap();
    assert_eq!(q.verify().unwrap(), 62039);
    let ir = q.emit().unwrap();
    assert_eq!(
        sha256(&ir),
        "7c89efbc1b5460d039784561cc235dfae525fd5ea6129ad879bb407bab43c568"
    );
    assert_eq!(Program::parse(&ir).unwrap(), q);
}

#[test]
fn an_equal_cost_order_unlocks_the_next_window() {
    let p = control();
    let cfg = Config {
        width: 1024,
        span: 0,
        jitter: 0,
        seed: 0,
        mode: sutro_fragment::reserve::JOINT_BOUND,
        ..Default::default()
    };
    let run = |p: &Program, start: usize, cfg: Config| {
        let t = Trace::new(p)
            .unwrap()
            .with_forks(true)
            .with_late_exports(true)
            .with_delay(1);
        let f = t.extract_with(start, start + 5, cfg.mode).unwrap();
        let (e, s) = solve(&f, cfg).unwrap();
        assert_eq!(s.limited, 0);
        (e.map(|e| apply(p, vec![&e]).unwrap()), s)
    };
    let (a, sa) = run(&p, 14, Config { extra: 0, ..cfg });
    let (b, sb) = run(
        &p,
        14,
        Config {
            extra: 0,
            mode: cfg.mode | sutro_fragment::VARIED,
            ..cfg
        },
    );
    let a = a.unwrap();
    let b = b.unwrap();
    assert_eq!(a.verify().unwrap(), 62036);
    assert_eq!(b.verify().unwrap(), 62036);
    assert_ne!(a, b);
    assert_eq!(
        (sa.expanded, sa.generated, sa.completed),
        (sb.expanded, sb.generated, sb.completed)
    );
    assert!(run(&p, 18, cfg).0.is_none());
    assert!(run(&a, 18, cfg).0.is_none());
    let win = run(&b, 18, cfg).0.unwrap();
    assert_eq!(win.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&win.emit().unwrap()),
        "9ef46ae5e3684082f46bf5bad348039af147e53bc1a19a7d47efa127e8fed78c"
    );
}

#[test]
fn opposite_partial_and_input_switches_need_two_repairs() {
    use sutro_fragment::{parity, reserve, timing};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let cfg = Config {
        width: 2400,
        span: 0,
        seed: 1385001,
        mode: reserve::JOINT_BOUND | timing::BOUNDARY_COPIES,
        ..Default::default()
    };
    for (a, b) in [(9668, 9685), (9782, 9797)] {
        let f = t.slice_with(a, b, cfg.mode).unwrap();
        let (p, s) = solve(&f, cfg).unwrap();
        assert!(p.is_none());
        assert_eq!(s.limited, 0);
    }
    let c = parity::Options {
        mask: 63,
        length: 96,
        width: 5,
        bases: 3,
        steps: 2,
        slack: 1,
        cap: 64,
        cfg,
        ..Default::default()
    };
    let (proposal, counts) = parity::sweep(&t, c, Some(3), 0, 1).unwrap();
    let h = proposal.unwrap();
    assert_eq!(counts.work.limited, 0);
    assert_eq!(h.details["changed"], 126);
    assert_eq!(h.details["switches"].as_array().unwrap().len(), 18);
    assert_eq!(
        h.details["repair"]["windows"],
        json!([[9668, 9685, 1], [9782, 9797, 0]])
    );
    assert_eq!(h.program.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&h.program.emit().unwrap()),
        "bae1011d1ac5309d8e4a5313871aa906de048d90320c6679525ae14c1924c048"
    );
}

#[test]
fn inner_swaps_match_both_raw_trees_and_restore_capacity() {
    use sutro_fragment::{parity, reserve, timing};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let cfg = Config {
        width: 2400,
        span: 0,
        seed: 1385001,
        extra: 0,
        mode: reserve::JOINT_BOUND | timing::BOUNDARY_COPIES,
        ..Default::default()
    };
    let c = parity::Options {
        mask: 2172,
        length: 96,
        width: 5,
        bases: 3,
        steps: 2,
        slack: 1,
        cap: 32,
        reassign: 2,
        delta: 1,
        cfg,
        ..Default::default()
    };
    let (proposal, stats) = parity::sweep(&t, c, Some(581), 0, 1).unwrap();
    let h = proposal.unwrap();
    assert!(stats.flows > 0 && stats.restored > 0);
    assert_eq!(h.details["changed"], 2);
    assert_eq!(h.program.verify().unwrap(), 62036);
    assert_eq!(
        sha256(&h.program.emit().unwrap()),
        "76acfc5ab3d249e761b90d4012a9165dfc279f30310d475bf3afcd7d1e30c2da"
    );
}

#[test]
fn disjoint_column_exchanges_and_branch_swaps_preserve_products() {
    use sutro_fragment::{parity, reserve, timing};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let cfg = Config {
        width: 2400,
        span: 0,
        seed: 1385001,
        mode: reserve::JOINT_BOUND | timing::BOUNDARY_COPIES,
        ..Default::default()
    };
    let mut c = parity::Options {
        mask: 126 | parity::FUSE,
        length: 256,
        width: 5,
        bases: 5,
        steps: 2,
        slack: 1,
        cap: 96,
        cfg,
        ..Default::default()
    };
    let check = |c, id, changed, hash: &str| {
        let (h, stats) = parity::sweep(&t, c, Some(id), 0, 1).unwrap();
        let h = h.unwrap();
        assert_eq!(h.details["changed"], changed);
        assert_eq!(h.details["repair"]["windows"], json!([[3100, 3113, 1]]));
        assert_eq!(stats.work.limited, 0);
        assert_eq!(h.program.verify().unwrap(), 62035);
        assert_eq!(sha256(&h.program.emit().unwrap()), hash);
        (h.details, stats)
    };
    let (a, sa) = check(
        c,
        293,
        384,
        "7e6eb33d1a224e1874f95eb4e90aeda9d5048aac3f991ffd11241093066e2dc6",
    );
    assert_eq!(a["partner"], 275);
    assert!(sa.joins >= sa.fused && sa.fused > 0);
    c.mask = 126 | parity::BRANCH_ONLY;
    let (b, sb) = check(
        c,
        325,
        192,
        "e2f6befda9928b32b19627b891ec4ac204f88430676026614c867820b18acd60",
    );
    assert_eq!(b["branches"], json!([7, 9, 11, 13, 15, 19, 21]));
    assert!(sb.branches > 0);
    c.mask = 638 | parity::ORBIT;
    let (d, sd) = check(
        c,
        309,
        288,
        "f439ed2cfedc77a634a37c3fdda2c578aba518d859091d45208e0344c9f6f7af",
    );
    assert_eq!(d["third"], 1);
    assert!(sd.rotations > 0 && sd.triples > 0);
    // Both proposals are valid, but this particular local repair
    // can also save a point with the original input identities.
    let f = t.slice_with(3100, 3113, cfg.mode).unwrap();
    assert_eq!(solve(&f, cfg).unwrap().0.unwrap().gain, 1);
}

#[test]
fn exchanging_coexisting_partials_preserves_products() {
    use sutro_fragment::{parity, reserve, timing};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let c = parity::Options {
        mask: 639 | parity::FOREST_ONLY,
        length: 256,
        width: 5,
        bases: 5,
        steps: 2,
        slack: 1,
        cap: 96,
        cfg: Config {
            width: 2400,
            span: 0,
            seed: 1385001,
            extra: 0,
            mode: reserve::JOINT_BOUND | timing::BOUNDARY_COPIES,
            ..Default::default()
        },
        ..Default::default()
    };
    let (h, stats) = parity::sweep(&t, c, Some(1), 0, 1).unwrap();
    let h = h.unwrap();
    assert_eq!(h.details["changed"], 4);
    assert_eq!(h.details["forests"], json!([0, 1]));
    assert_eq!(h.details["repair"]["windows"], json!([[9055, 9079, 0]]));
    assert_eq!(stats.forests, 24);
    assert_eq!(stats.work.limited, 0);
    assert_eq!(h.program.verify().unwrap(), 62036);
    assert_eq!(
        sha256(&h.program.emit().unwrap()),
        "9d5461e068f5ec8283676faf2c0d260eb5bb6538bda30005379486ff65df8f30"
    );
    assert!(parity::sweep(
        &t,
        parity::Options {
            mask: c.mask | parity::ORBIT,
            ..c
        },
        Some(1),
        0,
        1
    )
    .is_err());
}

#[test]
fn selected_read_sets_change_inner_indices_or_column_labels() {
    use sutro_fragment::{parity, reserve, timing};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let mut c = parity::Options {
        mask: 2687 | parity::PICK_ONLY,
        width: 5,
        steps: 2,
        length: 256,
        slack: 1,
        cap: 32,
        bases: 3,
        budget: 7,
        cfg: Config {
            width: 2400,
            span: 0,
            seed: 1385001,
            extra: 0,
            mode: reserve::JOINT_BOUND | timing::BOUNDARY_COPIES,
            ..Default::default()
        },
        ..Default::default()
    };
    let (h, n) = parity::sweep(&t, c, Some(513), 0, 1).unwrap();
    let h = h.unwrap();
    assert_eq!(n.work.limited, 0);
    assert_eq!(n.picks, 224);
    assert_eq!(
        h.details["picks"],
        json!([[0, [16, 8]], [1, [24, 24]], [3, [10, 5]]])
    );
    assert_eq!(h.details["changed"], 6);
    assert_eq!(h.program.verify().unwrap(), 62036);
    assert_eq!(
        sha256(&h.program.emit().unwrap()),
        "4d9ca483b6209374655c2ce567d99812d30470f7e1db48d93c33350623eae352"
    );
    c.mask |= parity::FOCUS;
    c.reassign = 3;
    c.delta = 2;
    c.cfg.extra = -1;
    let (h, n) = parity::sweep(&t, c, Some(461), 0, 1).unwrap();
    let h = h.unwrap();
    assert_eq!(n.work.limited, 0);
    assert_eq!(h.details["picks"], json!([[8, [1, 1]]]));
    assert_eq!(h.details["changed"], 40);
    assert_eq!(
        h.details["repair"],
        json!([[8787, 8803, 1], [8757, 8770, 1]])
    );
    assert_eq!(h.program.verify().unwrap(), 62034);
    assert_eq!(
        sha256(&h.program.emit().unwrap()),
        "5ce02b2c3a6a8cbdb09cc69642270413bcd89dbf6f6f0be735325ccb3f6b5989"
    );
}

#[test]
fn global_pair_can_rank_alternatives_without_changing_primary_bill() {
    use sutro_fragment::{parity, walk};
    let p = control();
    let t = Trace::new(&p).unwrap();
    let weights = p
        .tiers
        .iter()
        .map(|&z| if z == 5 { -1 } else { 1 })
        .collect::<Vec<_>>();
    let far = parity::ranked(&t, 5, 7, &[]).unwrap();
    let preferred = parity::ranked(&t, 5, 7, &weights).unwrap();
    let near = parity::ranked(&t, 5, 7, &weights.iter().map(|v| -v).collect::<Vec<_>>()).unwrap();
    assert_eq!(far.edits, preferred.edits);
    assert_eq!(far.savings, near.savings);
    assert!(far.edits.len() > near.edits.len());
    for mask in [walk::REASSIGN, walk::VACANCIES] {
        let c = walk::Options {
            mask: 8 | mask,
            steps: 2,
            targets: 0,
            width: 4,
            ..Default::default()
        };
        let (q, v) = walk::search(&p, c).unwrap();
        assert_eq!(q.verify().unwrap(), v["score"].as_u64().unwrap() as usize);
        assert!(q.score() <= p.score());
        Trace::new(&q).unwrap();
    }
}

#[test]
fn measured_parity_steps_replay_without_changing_the_walk() {
    use sutro_fragment::{reserve, timing, walk};
    let p = control();
    let c = walk::Options {
        cfg: Config {
            width: 160,
            span: 7,
            seed: 1399441,
            pressure: 30,
            mode: reserve::JOINT_BOUND
                | timing::BOUNDARY_COPIES
                | walk::sample(6)
                | sutro_fragment::VARIED
                | walk::CHAIN,
            ..Default::default()
        },
        mask: walk::PARITY | walk::BOTH_SIDES,
        steps: 3,
        width: 6,
        targets: 2,
        polish: 3,
        delay: 1,
        forks: true,
        late: true,
        ..Default::default()
    };
    let (q, v) = walk::search(&p, c).unwrap();
    let mut seen = vec![];
    let (a, b) = walk::study::stream(&p, c, |step, q| {
        seen.push((step, sha256(&q.emit()?)));
        Ok(())
    })
    .unwrap();
    assert_eq!((a, b), (q.clone(), v));
    let study = walk::study::inspect(&p, c, 2).unwrap();
    let measured = study
        .snapshots()
        .map(|(i, _, _, q)| (i, sha256(&q.emit().unwrap())))
        .collect::<Vec<_>>();
    assert!(!measured.is_empty());
    assert_eq!(seen, measured);
    assert_eq!(
        measured.len(),
        study.report["parity_steps"].as_array().unwrap().len()
    );
    assert_eq!(study.program, q);
    assert_eq!(
        study.report["matched"][0]["child"],
        sha256(&q.emit().unwrap())
    );
}

#[test]
fn paired_driver_selects_reproducible_disjoint_edits() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_sutro-fragment"))
        .args([
            "--kind", "pair", "--mask", "63", "--width", "5", "--stride", "4", "--gap", "1",
            "--cap", "7", "--beam", "180", "--span", "5", "--steps", "2",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let row: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(row["score"], 62010);
    assert!(row["child"]
        .as_str()
        .unwrap()
        .starts_with("f70749c34d6cd3a9"));
}

#[test]
fn two_fixed_windows_need_a_joint_exchange() {
    let p = control();
    let t = Trace::new(&p).unwrap();
    let cfg = Config {
        width: 240,
        span: 6,
        ..Config::default()
    };
    for (a, lo, hi) in [(37, 70, 84), (47, 91, 102)] {
        let f = t.extract(a, a + 5).unwrap();
        assert_eq!((f.lo, f.hi), (lo, hi));
        let (patch, stats) = solve(&f, cfg).unwrap();
        assert!(patch.is_none());
        assert_eq!(stats.limited, 0);
    }
    let opts = pair::Options {
        width: 5,
        right: 5,
        gap: 7,
        mask: 8,
        steps: 2,
        ..pair::Options::default()
    };
    let mut counts = pair::Counts::default();
    let hits = pair::search_one(&t, 37, opts, cfg, &mut counts).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(counts.work.limited, 0);
    let hit = &hits[0];
    assert_eq!(hit.details["gains"], json!([1, -1, 1]));
    assert_eq!(
        hit.details["prices"],
        json!([[591, 2, 1, 2], [593, 1, 2, 3]])
    );
    assert_eq!(hit.gain(), 1);
    let q = apply(&p, vec![&hit.r, &hit.l]).unwrap();
    assert_eq!(q.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&q.emit().unwrap()),
        "afa78e7bcd2ed57344b3bced1ca12e37d22f56caca004c1b0f5cecc1d028aa08"
    );
    assert!(apply(&p, vec![&hit.l, &hit.l]).is_err());
}

#[test]
fn nonlocal_cycle_repairs_both_ends() {
    let p = control();
    let t = Trace::new(&p).unwrap();
    let layout = ring::Layout::new(&t, 6, 0);
    let options = ring::Options {
        low: 4,
        high: 5,
        slack: 2,
        feasible: 1,
        retries: 32,
        through: false,
        rotate: 0,
        flow: 0,
        polish: 0,
        cfg: Config {
            width: 256,
            span: 6,
            pressure: 30,
            ..Config::default()
        },
    };
    let (result, s) = ring::search(&t, &layout, options).unwrap();
    let (q, report) = result.unwrap();
    assert_eq!(q.verify().unwrap(), 62034);
    assert_eq!(report["windows"], json!([[8841, 8859, 1], [8948, 8960, 1]]));
    assert_eq!(report["predicted"], report["gain"]);
    assert!(s.cycles > 0 && s.repaired > 0);
}

#[test]
fn rescheduled_export_and_reduction_replay() {
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(2)
        .with_late_exports(true);
    let cfg = Config {
        width: 96,
        span: 5,
        extra: 3,
        ..Config::default()
    };
    let mut covered = 0;
    for a in (0..4090).step_by(107) {
        let Some(f) = t.extract(a, a + 6) else {
            continue;
        };
        let (patch, _) = solve(&f, cfg).unwrap();
        let Some(patch) = patch else { continue };
        let q = apply(&p, vec![&patch]).unwrap();
        assert_eq!(q.verify().unwrap() as i32, 62036 - patch.gain);
        assert!(f.base <= f.bill - patch.gain);
        covered += 1;
    }
    assert!(covered >= 10);
}

#[test]
fn dynamic_inventory_path_allows_costly_intermediate_steps() {
    let p = control();
    let t = Trace::new(&p).unwrap().with_delay(2);
    let opts = seam::Options {
        width: 4,
        offset: 0,
        mask: 28,
        cap: 3,
        max_gap: 1,
        states: 16,
        slack: 4,
        ties: false,
        cfg: Config {
            width: 64,
            span: 4,
            ..Config::default()
        },
    };
    let (result, counts) = seam::search(&t, opts).unwrap();
    let (q, d) = result.unwrap();
    assert!(q.verify().unwrap() < 62036);
    assert!(d["windows"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e[2].as_i64().unwrap() < 0));
    assert!(counts.staged > 0 && counts.dropped > 0);
}

#[test]
fn matched_controls_do_not_change_the_walk() {
    use sutro_fragment::walk;
    let p = control();
    let opts = walk::Options {
        mask: 8,
        steps: 2,
        width: 3,
        targets: 6,
        polish: 4,
        delay: 2,
        forks: true,
        late: true,
        ..walk::Options::default()
    };
    let (a, main) = walk::search(&p, opts).unwrap();
    let (b, measured) = walk::search(&p, walk::Options { audit: 1, ..opts }).unwrap();
    assert_eq!(a, b);
    for k in ["focused", "accepted", "repairs", "score"] {
        assert_eq!(main[k], measured[k]);
    }
    assert!(matches!(measured["audit"]["uniform"].as_array(),Some(e)if e.len()==1));
}

#[test]
fn independently_priced_parts_cover_the_whole_saving() {
    use sutro_fragment::walk;
    let p = control();
    let base = walk::Options::default();
    for mask in [36, 2] {
        let c = walk::Options {
            mask,
            cfg: Config {
                width: 155,
                seed: 13,
                ..base.cfg
            },
            delay: 1,
            late: true,
            forks: true,
            targets: 0,
            ..base
        };
        let (q, report, parts) = walk::search_with_isolated(&p, c).unwrap();
        let mut saved = 0;
        for (i, part) in parts.iter().enumerate() {
            let d = &report["direct"][i];
            assert_eq!(d["isolated"], sha256(&part.emit().unwrap()));
            let gain = p.score() - part.verify().unwrap();
            assert!(gain > 0);
            assert_eq!(d["edit"]["gain"], gain);
            saved += gain;
        }
        assert_eq!(p.score() - q.verify().unwrap(), saved);
        assert!(saved > 0);
    }
}

#[test]
fn two_products_can_move_across_untouched_instructions() {
    let p = control();
    let t = Trace::new(&p).unwrap();
    let cfg = Config {
        width: 180,
        span: 5,
        ..Config::default()
    };
    let c = pair::Options {
        width: 5,
        right: 5,
        gap: 1,
        mask: 16,
        steps: 2,
        ..pair::Options::default()
    };
    let mut counts = pair::Counts::default();
    let hits = pair::search_one(&t, 2640, c, cfg, &mut counts).unwrap();
    let moved = hits
        .iter()
        .find(|h| h.details["products"] == json!([6798, 6800]) && h.gain() == 2)
        .unwrap();
    assert_eq!(
        moved.details["windows"],
        json!([[6798, 6808], [6810, 6825]])
    );
    assert_eq!(moved.details["gains"], json!([21, 0, -19]));
    let child = apply(&p, vec![&moved.l, &moved.r]).unwrap();
    assert_eq!(child.verify().unwrap(), 62034);
}

#[test]
fn malformed_or_empty_windows_are_not_searched() {
    let p = control();
    let t = Trace::new(&p).unwrap();
    assert!(t.regions("run", 0, 1).is_empty());
    assert!(t.regions("run", 8, 0).is_empty());
    assert!(t.regions("run", 4097, 1).is_empty());
    assert!(t.extract(10, 9).is_none());
    assert!(t.extract(4, 37).is_none());
    assert!(t.slice(10, 10).is_none());
    assert!(t.slice(0, p.ops.len() + 1).is_none());
}

#[test]
fn tier_one_bounds_preserve_untrimmed_minima() {
    use sutro_fragment::reserve::{bounds, joint, JOINT_BOUND, OCCUPIED, RESERVE};
    let p = control();
    let mut cases = 0;
    let mut before = 0;
    let mut after = 0;
    for level in 0..4 {
        let t = Trace::new(&p)
            .unwrap()
            .with_late_exports(true)
            .with_forks(true)
            .with_delay(level);
        for a in (level as usize..4090).step_by(31) {
            let Some(f) = t.extract(a, a + 5) else {
                continue;
            };
            let (x, y) = bounds(&f);
            assert!(joint(&f) >= x.max(y));
            let cfg = Config {
                width: 128,
                span: 0,
                extra: 0,
                ..Default::default()
            };
            let (plain, s) = solve(&f, cfg).unwrap();
            if s.limited != 0 {
                continue;
            }
            before += s.expanded;
            for mode in [RESERVE, JOINT_BOUND, OCCUPIED] {
                let (alt, other) = solve(&f, Config { mode, ..cfg }).unwrap();
                if mode == JOINT_BOUND {
                    after += other.expanded
                }
                if other.limited != 0 {
                    continue;
                }
                assert_eq!(
                    plain.as_ref().map(|q| q.gain),
                    alt.as_ref().map(|q| q.gain),
                    "level {level}, start {a}, mode {mode}"
                );
                cases += 1;
            }
        }
    }
    assert!(cases > 250);
    assert!(after < before);
}

#[test]
fn an_export_can_follow_its_final_product() {
    use sutro_fragment::{
        reserve::JOINT_BOUND,
        timing::{exports, BOUNDARY_COPIES},
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let f = t.extract(2739, 2743).unwrap();
    assert_eq!((f.lo, f.hi), (7062, 7073));
    let cfg = Config {
        width: 500,
        span: 0,
        seed: 223,
        mode: JOINT_BOUND,
        ..Default::default()
    };
    let (a, s) = solve(&f, cfg).unwrap();
    assert!(a.is_none());
    assert_eq!(s.limited, 0);
    let adjusted = Config {
        mode: cfg.mode | exports(12),
        ..cfg
    };
    let (patch, work) = solve(&f, adjusted).unwrap();
    let patch = patch.unwrap();
    assert_eq!(work.limited, 0);
    assert_eq!(patch.gain, 1);
    let q = apply(&p, vec![&patch]).unwrap();
    assert_eq!(q.verify().unwrap(), 62035);
    assert_eq!(q.ops[7073].code, sutro16::Code::Copy);
    assert_eq!(q.tiers[512 + 7073], 6);
    assert_eq!(q.tags().unwrap()[512 + 7073] & 511, 256 + 14);
    let full = t.extract_with(2739, 2743, BOUNDARY_COPIES).unwrap();
    assert_eq!((full.lo, full.hi), (7062, 7074));
    let aux = solve(&full, adjusted).unwrap().0.unwrap();
    assert_eq!(apply(&p, vec![&aux]).unwrap().verify().unwrap(), 62035);
}

#[test]
fn independent_event_bounds_and_replay_agree() {
    use sutro_fragment::{
        reserve::OCCUPIED,
        timing::{exports, partials, relays, BOUNDARY_COPIES},
    };
    let p = control();
    let mut compared = 0;
    let mut verified = 0;
    for level in 0..4 {
        let t = Trace::new(&p)
            .unwrap()
            .with_late_exports(true)
            .with_forks(true)
            .with_delay(level);
        for a in (level as usize..4090).step_by(59) {
            let mode = exports(4) | partials(2) | relays(level as usize) | BOUNDARY_COPIES;
            let Some(f) = t.extract_with(a, a + 5, mode) else {
                continue;
            };
            let cfg = Config {
                mode,
                width: 160,
                span: 0,
                extra: 0,
                ..Default::default()
            };
            let (a, s) = solve(&f, cfg).unwrap();
            let (b, t) = solve(
                &f,
                Config {
                    mode: mode | OCCUPIED,
                    ..cfg
                },
            )
            .unwrap();
            if s.limited == 0 && t.limited == 0 {
                assert_eq!(a.as_ref().map(|q| q.gain), b.as_ref().map(|q| q.gain));
                compared += 1;
            }
            if let Some(q) = b.filter(|_| verified < 20) {
                let new = apply(&p, vec![&q]).unwrap();
                assert_eq!(new.verify().unwrap() as i32, 62036 - q.gain);
                verified += 1
            }
        }
    }
    assert!(compared > 50);
    assert_eq!(verified, 20);
}

#[test]
fn an_add_can_precede_the_next_product_of_its_output() {
    use sutro_fragment::{reserve::JOINT_BOUND, timing::partials};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let f = t.extract(2649, 2653).unwrap();
    assert_eq!((f.lo, f.hi), (6818, 6830));
    let cfg = Config {
        width: 900,
        span: 0,
        seed: 223,
        mode: JOINT_BOUND,
        ..Default::default()
    };
    let (a, s) = solve(&f, cfg).unwrap();
    assert!(a.is_none());
    assert_eq!(s.limited, 0);
    let (b, s) = solve(
        &f,
        Config {
            mode: cfg.mode | partials(1),
            ..cfg
        },
    )
    .unwrap();
    assert_eq!(s.limited, 0);
    let q = apply(&p, vec![&b.unwrap()]).unwrap();
    assert_eq!(q.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&q.emit().unwrap()),
        "b35110f6a56265222ccf35e878ba8b8eeef2eed2c713e6b37e3b7908997f65dd"
    );
}

#[test]
fn moving_a_copy_across_twenty_exterior_instructions() {
    use sutro_fragment::{reserve::JOINT_BOUND, transfer};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let f = t.extract(2272, 2278).unwrap();
    assert_eq!((f.lo, f.hi), (5792, 5810));
    let cfg = Config {
        width: 900,
        span: 0,
        seed: 223,
        mode: JOINT_BOUND | transfer::PREFETCH,
        ..Default::default()
    };
    let (a, s) = solve(&f, cfg).unwrap();
    assert!(a.is_none());
    assert_eq!(s.limited, 0);
    let opts = transfer::Options {
        cfg,
        ..Default::default()
    };
    for jobs in [1, 2] {
        let (hits, c) = transfer::sweep(&t, opts, &[2272], jobs).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(c.work.limited, 0);
        let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
        assert_eq!(edit[0]["ids"], json!([6315, 6342, 13, 2]));
        assert_eq!(edit[0]["until"], 5831);
        assert_eq!(q.verify().unwrap(), 62035);
        assert_eq!(
            sha256(&q.emit().unwrap()),
            "db57a473e4d54592bfa85d4aa9ce3daa0a43ddb7829f598a9978dcdb1975e498"
        );
    }
}

#[test]
fn splice_selects_prices_from_both_donors() {
    use sutro_fragment::{
        reserve::JOINT_BOUND,
        splice,
        timing::{exports, partials},
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let improve = |a, flags| {
        let f = t.extract(a, a + 4).unwrap();
        let cfg = Config {
            width: 900,
            span: 0,
            seed: 223,
            mode: JOINT_BOUND | flags,
            ..Default::default()
        };
        let patch = solve(&f, cfg).unwrap().0.unwrap();
        apply(&p, vec![&patch]).unwrap()
    };
    let mut left = improve(2649, partials(1));
    let mut right = improve(2739, exports(12));
    let live = p.lives();
    let mut inputs = (0..512).filter(|&v| live[v].1 > 8000);
    let a = inputs.next().unwrap();
    let b = inputs.next().unwrap();
    left.tiers[a] = 31;
    right.tiers[b] = 31;
    let left = splice::Frame::new(left).unwrap();
    let right = splice::Frame::new(right).unwrap();
    let (result, s) = splice::search(&left, &right, splice::Options::default()).unwrap();
    assert!(s.compatible > 1000);
    let (q, edit) = result.unwrap();
    assert_eq!(q.verify().unwrap(), 62034);
    assert_eq!(q.tiers[a], p.tiers[a]);
    assert_eq!(q.tiers[b], p.tiers[b]);
    assert!(!edit["reverse"].as_bool().unwrap());
    assert_eq!(edit["prices"].as_array().unwrap().len(), 2);
}

#[test]
fn two_products_move_through_a_frozen_gap() {
    use sutro_fragment::{reserve::JOINT_BOUND, timing::BOUNDARY_COPIES};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        mode: JOINT_BOUND | BOUNDARY_COPIES,
        span: 0,
        width: 900,
        seed: 223,
        ..Default::default()
    };
    for (a, l, h) in [(1261, 3194, 3202), (1267, 3207, 3218)] {
        let f = t.extract_with(a, a + 3, cfg.mode).unwrap();
        assert_eq!((f.lo, f.hi), (l, h));
        let (q, s) = solve(&f, cfg).unwrap();
        assert_eq!(s.limited, 0);
        assert!(q.is_none());
    }
    let f = t.disjoint(1261, 3, 3, 3, 3, cfg.mode).unwrap();
    assert_eq!(f.fixed_region(), Some((3202, 3207)));
    let (q, s) = solve(&f, cfg).unwrap();
    assert_eq!(s.limited, 0);
    let q = q.unwrap();
    assert_eq!(
        q.order,
        vec![3196, 3202, 3204, 3206, 3208, 3200, 3211, 3198, 3215]
    );
    let q = apply(&p, vec![&q]).unwrap();
    assert_eq!(q.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&q.emit().unwrap()),
        "c0afaeaf7bc6804d4d73b340650a2ef8d5d5faf3b7f90e57e4cf7e5a67dae70b"
    );
}

#[test]
fn unary_arithmetic_links_collapse_inside_a_fragment() {
    use sutro16::{Code, Op};
    let mut p = control();
    let at = p.ops.iter().position(|op| op.code == Code::Mul).unwrap();
    let v = 512 + at;
    for op in &mut p.ops[at + 1..] {
        op.a += usize::from(op.a >= v);
        op.b += usize::from(op.b >= v);
    }
    for u in &mut p.outputs {
        *u += usize::from(*u >= v);
    }
    p.ops.insert(
        at + 1,
        Op {
            code: Code::Copy,
            a: v,
            b: v,
        },
    );
    p.tiers.insert(v + 1, p.tiers[v]);
    let bill = p.verify().unwrap();
    assert_eq!(bill, 62036 + p.tiers[v]);
    let t = Trace::new(&p).unwrap();
    let f = t.slice(at, at + 2).unwrap();
    let (q, s) = solve(&f, Config::default()).unwrap();
    assert_eq!(s.limited, 0);
    let q = q.unwrap();
    assert_eq!(q.operations(), 1);
    assert_eq!(q.gain, p.tiers[v] as i32);
    assert_eq!(apply(&p, vec![&q]).unwrap().verify().unwrap(), 62036);
}

#[test]
fn independently_priced_sum_relays_and_exterior_slots() {
    use sutro_fragment::{
        ports,
        reserve::JOINT_BOUND,
        timing::{sum_relays, BOUNDARY_COPIES},
        transfer,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    for moves in [0, 7] {
        let cfg = Config {
            mode: JOINT_BOUND | BOUNDARY_COPIES | sum_relays(moves),
            span: 0,
            width: 18500,
            seed: 223,
            ..Default::default()
        };
        for start in [82, 2902] {
            let f = t.extract_with(start, start + 7, cfg.mode).unwrap();
            let (q, s) = solve(&f, cfg).unwrap();
            assert_eq!(s.limited, 0);
            if start == 82 && moves == 7 {
                let q = apply(&p, vec![&q.unwrap()]).unwrap();
                assert_eq!(q.verify().unwrap(), 62035);
                assert_eq!(
                    sha256(&q.emit().unwrap()),
                    "6a8d21a275046f43e7adbde79cd93ef8a36af3287adc297b6a739abab242f048"
                );
            } else {
                assert!(q.is_none());
            }
        }
        let c = ports::Options {
            width: 7,
            alternatives: 3,
            cfg,
            ..Default::default()
        };
        let (hits, s) = ports::sweep(&t, c, &[2902], 1).unwrap();
        assert_eq!(s.work.limited, 0);
        let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
        assert_eq!(edit[0]["ports"], json!([[7962, 13, 8, 7839]]));
        let (score, hash) = if moves == 0 {
            (
                62035,
                "7f2132c5ef7a84852acfce187a9b91c4b5d6824eee6b2ab2d5fb30fb07ff6848",
            )
        } else {
            (
                62034,
                "b2f9d27f013ad4ed125a903c88f982159b5685a607f0289a7b21e89d994ff5d6",
            )
        };
        assert_eq!(q.verify().unwrap(), score);
        assert_eq!(sha256(&q.emit().unwrap()), hash);
    }
}

#[test]
fn joint_entry_and_exit_assignment() {
    use sutro_fragment::{
        ports,
        reserve::JOINT_BOUND,
        timing::{sum_relays, BOUNDARY_COPIES},
        transfer,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    for choices in [0, 6] {
        let cfg = Config {
            mode: JOINT_BOUND | BOUNDARY_COPIES | sum_relays(7),
            span: 0,
            width: 18500,
            seed: 223,
            ..Default::default()
        };
        let c = ports::Options {
            width: 3,
            alternatives: 3,
            incoming: ports::Incoming {
                choices,
                radius: 3,
                ..Default::default()
            },
            cfg,
            ..Default::default()
        };
        let (hits, s) = ports::sweep(&t, c, &[2740], 1).unwrap();
        assert_eq!(s.work.limited, 0);
        if choices == 0 {
            assert!(hits.is_empty());
            continue;
        }
        let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
        assert_eq!(
            edit[0]["incoming"],
            json!([[7453, 7, 6], [7457, 6, 7], [7574, 2, 1], [7575, 1, 2]])
        );
        assert_eq!(
            edit[0]["ports"],
            json!([[7576, 19, 17, 10502], [7580, 17, 19, 10502]])
        );
        assert_eq!(q.verify().unwrap(), 62035);
        assert_eq!(
            sha256(&q.emit().unwrap()),
            "2a1d81e65e2499a9cfaf8636e46f2c8d9cf992c0d8875d7975c97bb5723919c9"
        );
    }
}

#[test]
fn exterior_route_can_pay_for_a_more_expensive_window() {
    use sutro_fragment::{
        reserve::JOINT_BOUND,
        routes,
        timing::{sum_relays, BOUNDARY_COPIES},
        transfer,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        width: 2400,
        span: 0,
        seed: 223,
        mode: JOINT_BOUND | BOUNDARY_COPIES | sum_relays(1),
        ..Default::default()
    };
    let c = routes::Options {
        width: 6,
        last: 17,
        delta: 2,
        budget: 160,
        singles: 32,
        doubles: 20,
        cfg,
        ..Default::default()
    };
    for jobs in [1, 2] {
        let (hits, n) = routes::sweep(&t, c, &[585], jobs).unwrap();
        assert_eq!(n.work.limited, 0);
        let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
        assert_eq!(
            edit[0]["routes"][0]["flips"],
            json!([2001, 2002, 2004, 2006, 2008])
        );
        assert_eq!(edit[0]["window"], json!([1497, 1516]));
        assert_eq!(edit[0]["old_gain"], 2);
        assert_eq!(edit[0]["local"], -1);
        assert_eq!(q.verify().unwrap(), 62035);
        assert_eq!(
            sha256(&q.emit().unwrap()),
            "88d91d15a2c20873cc2a6f506ce7bd1ead9832607cea4918edaa04eded9ff194"
        );
    }
}

#[test]
fn temporary_increase_pays_for_a_shifted_second_solve() {
    use sutro_fragment::{
        reserve::JOINT_BOUND,
        saddle, solve_at,
        timing::{sum_relays, BOUNDARY_COPIES, POOL_OUTPUTS},
        VARIED,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        width: 16384,
        span: 0,
        seed: 1443000,
        mode: VARIED | JOINT_BOUND | BOUNDARY_COPIES | sum_relays(1) | POOL_OUTPUTS,
        ..Default::default()
    };
    let c = saddle::Options {
        width: 5,
        right: 7,
        debt: 1,
        steps: 8,
        gap: 6,
        cfg,
    };
    let solve_original = |lo, hi| {
        let f = t.extract_with(lo, hi, cfg.mode).unwrap();
        let (p, s) = solve(&f, cfg).unwrap();
        assert_eq!(s.limited, 0);
        p.map_or(0, |p| p.gain)
    };
    assert_eq!(solve_original(48, 53), 0);
    assert_eq!(solve_original(51, 58), 0);
    assert_eq!(solve_original(48, 58), 1);
    let f = t.extract_with(48, 53, cfg.mode).unwrap();
    let first = solve_at(&f, Config { extra: 1, ..cfg }).unwrap().0.unwrap();
    assert_eq!(first.gain, -1);
    let middle = apply(&p, vec![&first]).unwrap();
    assert_eq!(middle.verify().unwrap(), 62037);
    let (h, n) = saddle::sweep(&t, c, &[48]).unwrap();
    let h = h.unwrap();
    assert_eq!(n.first.limited + n.second.limited, 0);
    assert_eq!(n.trials, 8);
    assert_eq!(h.details[0]["next"], 51);
    assert_eq!(h.details[0]["repaid"], 2);
    assert_eq!(h.isolated.len(), 1);
    assert!(h.program == h.isolated[0].1);
    assert_eq!(h.program.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&h.program.emit().unwrap()),
        "fd6aa5a7e9fca49d7b7835c5a22beffba39e92107a010494db7f3fd438f4c071"
    );
}

#[test]
fn two_disjoint_increases_can_share_a_repayment() {
    use sutro_fragment::{
        reserve::JOINT_BOUND,
        saddle,
        timing::{sum_relays, BOUNDARY_COPIES, POOL_OUTPUTS},
        VARIED,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        width: 16384,
        span: 0,
        seed: 1443000,
        mode: VARIED | JOINT_BOUND | BOUNDARY_COPIES | sum_relays(1) | POOL_OUTPUTS,
        ..Default::default()
    };
    let c = saddle::Options {
        width: 5,
        right: 7,
        debt: 1,
        steps: 8,
        gap: 1,
        cfg,
    };
    for (a, w, gain) in [(2292, 5, 0), (2298, 5, 0), (2294, 7, 0), (2292, 11, 1)] {
        let (p, s) = solve(&t.extract_with(a, a + w, cfg.mode).unwrap(), cfg).unwrap();
        assert_eq!(s.limited, 0);
        assert_eq!(p.map_or(0, |p| p.gain), gain);
    }
    let starts = (2292..2299).collect::<Vec<_>>();
    let (alone, prior) = saddle::pack(&t, c, &starts, 1).unwrap();
    assert!(alone.is_none());
    assert_eq!(prior.first.limited + prior.second.limited, 0);
    let (h, n) = saddle::pack(&t, c, &starts, 2).unwrap();
    let h = h.unwrap();
    assert_eq!(n.first.limited + n.second.limited, 0);
    assert_eq!(n.first.expanded + n.second.expanded, 2936);
    assert_eq!((n.installed, n.trials, n.retained, n.strict), (2, 3, 2, 1));
    assert_eq!(h.details[0]["next"], 2294);
    assert_eq!(h.details[0]["repaid"], 3);
    assert_eq!(h.program.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&h.program.emit().unwrap()),
        "1d9283067114e7238fac5df9bc122dafcc8ea76306681f4c0291fce03b116a9b"
    );
}

#[test]
fn persistent_operand_needs_both_exterior_paths() {
    use sutro_fragment::{
        reserve::JOINT_BOUND,
        routes,
        timing::{sum_relays, BOUNDARY_COPIES, POOL_OUTPUTS},
        transfer,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        width: 16384,
        span: 0,
        seed: 1425126,
        mode: JOINT_BOUND | BOUNDARY_COPIES | sum_relays(1) | POOL_OUTPUTS,
        ..Default::default()
    };
    let c = routes::Options {
        width: 6,
        first: 1,
        last: 7,
        delta: 3,
        budget: 16000,
        singles: 256,
        cfg,
        ..Default::default()
    };
    let f = t.extract_with(3475, 3481, cfg.mode).unwrap();
    let (unchanged, work) = solve(&f, cfg).unwrap();
    assert!(unchanged.is_none());
    assert_eq!(work.limited, 0);
    let (prior, n) = routes::sweep(&t, c, &[3475], 1).unwrap();
    assert!(prior.is_empty());
    assert_eq!(n.limited + n.work.limited, 0);
    assert_eq!(n.trials, [34, 0]);
    for jobs in [1, 2] {
        let (hits, n) = routes::carriers(&t, c, &[3475], jobs).unwrap();
        assert_eq!(n.limited + n.work.limited, 0);
        assert_eq!(n.trials, [6, 0]);
        let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
        assert_eq!(edit[0]["routes"][0]["flips"], json!([9419, 9433]));
        assert_eq!(edit[0]["routes"][0]["tiers"], json!([3, 4]));
        assert_eq!(edit[0]["window"], json!([8949, 8961]));
        assert_eq!(edit[0]["old_gain"], 0);
        assert_eq!(q.verify().unwrap(), 62035);
        assert_eq!(
            sha256(&q.emit().unwrap()),
            "55e01926ca5b49d8db165cb781b2dc2405dbd757ff2212d413b25babe935e0fb"
        );
    }
}

#[test]
fn one_storage_cycle_needs_two_noncontiguous_repairs() {
    use sutro_fragment::{
        ports,
        reserve::JOINT_BOUND,
        routes::{self, unlock},
        timing::{sum_relays, BOUNDARY_COPIES},
        transfer,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        width: 2400,
        span: 0,
        seed: 1232021,
        mode: JOINT_BOUND | BOUNDARY_COPIES | sum_relays(1),
        ..Default::default()
    };
    for (a, l, h) in [(71, 142, 157), (86, 196, 214)] {
        let f = t.extract_with(a, a + 4, cfg.mode).unwrap();
        assert_eq!((f.lo, f.hi), (l, h));
        let (q, s) = solve(&f, cfg).unwrap();
        assert_eq!(s.limited, 0);
        assert!(q.is_none());
        let c = ports::Options {
            width: 4,
            cfg,
            ..Default::default()
        };
        let (hits, s) = ports::sweep(&t, c, &[a], 1).unwrap();
        assert_eq!(s.work.limited, 0);
        assert!(hits.is_empty());
        let c = routes::Options {
            width: 4,
            last: 17,
            delta: 2,
            budget: 128,
            singles: 32,
            doubles: 2,
            policy: 2,
            cfg,
            ..Default::default()
        };
        let (hits, s) = routes::sweep(&t, c, &[a], 1).unwrap();
        assert_eq!(s.work.limited, 0);
        assert!(hits.is_empty());
    }
    let c = unlock::Options {
        width: 4,
        last: 17,
        delta: 2,
        separation: 8,
        hops: 4,
        length: 36,
        steps: 2,
        mask: 2,
        cfg,
        ..Default::default()
    };
    let (hits, n) = unlock::sweep(&t, c, Some(656), 0, usize::MAX, 1).unwrap();
    assert_eq!(n.work.limited, 0);
    let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
    assert_eq!(edit[0]["bad"], json!([[145, 153, 3], [199, 208, 3]]));
    assert_eq!(edit[0]["flips"], json!([656, 666, 673, 680, 698, 704]));
    assert_eq!(edit[0]["old_gain"], 4);
    assert_eq!(edit[0]["windows"], json!([[142, 157, -2], [196, 214, -1]]));
    assert_eq!(q.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&q.emit().unwrap()),
        "93d13ce651bd45c788967b32407488fe822954feb2051ce396e89aab7e1171d8"
    );
}

#[test]
fn swap_two_reduction_groups_and_pool_their_destinations() {
    use sutro_fragment::{exchange, reserve::JOINT_BOUND, timing, transfer};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        width: 900,
        span: 0,
        seed: 223,
        mode: JOINT_BOUND | timing::BOUNDARY_COPIES | timing::sum_relays(1),
        ..Default::default()
    };
    for a in [612, 616] {
        let f = t.extract_with(a, a + 3, cfg.mode).unwrap();
        let (q, s) = solve(&f, cfg).unwrap();
        assert_eq!(s.limited, 0);
        assert!(q.is_none());
    }
    for (mask, gain, digest) in [
        (
            exchange::SWAP,
            [5, -4],
            "c7c77188ba2e1b9816bc3d3dc2ea1e9819aaffd03e946b160380a87cbb3456c7",
        ),
        (
            exchange::POOL,
            [0, 1],
            "b15e3cdfc6ac3a5ac60cde06c9ce81d83f98d2260d5d9190df2cc949e17d16be",
        ),
    ] {
        let c = exchange::Options {
            width: 3,
            right: 3,
            mask,
            cap: 24,
            cfg,
            ..Default::default()
        };
        let (hits, n) = exchange::sweep(&t, c, &[612], 1).unwrap();
        assert_eq!(n.work.limited, 0);
        let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
        assert_eq!(edit[0]["sent"], json!([[1571, 1573], [1579, 1581]]));
        assert_eq!(
            edit[0]["windows"],
            json!([[1568, 1577, gain[0]], [1578, 1587, gain[1]]])
        );
        assert_eq!(q.verify().unwrap(), 62035);
        assert_eq!(sha256(&q.emit().unwrap()), digest);
    }
}

#[test]
fn consume_an_old_partial_and_replace_its_later_use_with_a_product() {
    use sutro_fragment::{partition, ports, reserve::JOINT_BOUND, timing, transfer};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        width: 6500,
        span: 0,
        seed: 223,
        mode: JOINT_BOUND | timing::BOUNDARY_COPIES | timing::sum_relays(1),
        ..Default::default()
    };
    let f = t.extract_with(2426, 2431, cfg.mode).unwrap();
    assert_eq!((f.lo, f.hi), (6193, 6205));
    let (a, s) = solve(&f, cfg).unwrap();
    assert!(a.is_none());
    assert_eq!(s.limited, 0);
    let port = ports::Options {
        width: 5,
        alternatives: 3,
        cfg,
        ..Default::default()
    };
    let (h, n) = ports::sweep(&t, port, &[2426], 1).unwrap();
    assert!(h.is_empty());
    assert_eq!(n.work.limited, 0);
    let single = transfer::Options {
        width: 5,
        gap: 0,
        alternatives: 3,
        cfg: Config {
            mode: cfg.mode | transfer::MODES,
            ..cfg
        },
        ..Default::default()
    };
    let (h, n) = transfer::sweep(&t, single, &[2426], 1).unwrap();
    assert_eq!(n.work.limited, 0);
    assert!(h.is_empty());
    let c = partition::Options {
        width: 5,
        cap: 24,
        mask: partition::ACROSS,
        cfg,
        ..Default::default()
    };
    let (h, n) = partition::sweep(&t, c, &[2426], 1).unwrap();
    assert_eq!(n.work.limited, 0);
    assert!(h.is_empty());
    let c = partition::Options {
        mask: c.mask | partition::REPRICE,
        ..c
    };
    let (h, n) = partition::sweep(&t, c, &[2426], 2).unwrap();
    assert_eq!(n.work.limited, 0);
    let (q, edit) = transfer::pack(&p, h).unwrap().unwrap();
    assert_eq!(edit[0]["ends"], json!([6711, 6225]));
    assert_eq!(edit[0]["outgoing"], json!([[6225, 8, 3, 6232]]));
    let tags = q.tags().unwrap();
    assert_eq!(tags[512 + 6198], (0xc8 << 16) | 0xfe00);
    assert_eq!(tags[512 + 6204], (0xc8 << 16) | 0x0100);
    assert_eq!(q.verify().unwrap(), 62035);
    assert_eq!(
        sha256(&q.emit().unwrap()),
        "1afde799acf991cd3614e1496a69dde2d9cd266a40d4d6f78e78cd2af83ca110"
    );
}

#[test]
fn displacing_one_variable_to_a_third_tier_changes_both_repairs() {
    use sutro_fragment::{
        ports,
        reserve::JOINT_BOUND,
        routes::{displace, unlock},
        timing, transfer,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let cfg = Config {
        width: 6800,
        span: 0,
        seed: 1335007,
        mode: JOINT_BOUND | timing::BOUNDARY_COPIES | timing::sum_relays(1),
        ..Default::default()
    };
    for (a, l, h) in [(71, 142, 154), (86, 196, 210)] {
        let f = t.extract_with(a, a + 3, cfg.mode).unwrap();
        assert_eq!((f.lo, f.hi), (l, h));
        let (q, s) = solve(&f, cfg).unwrap();
        assert!(q.is_none());
        assert_eq!(s.limited, 0);
        let port = ports::Options {
            width: 3,
            cfg,
            ..Default::default()
        };
        let (hits, n) = ports::sweep(&t, port, &[a], 1).unwrap();
        assert_eq!(n.work.limited, 0);
        assert!(hits.is_empty());
    }
    let anchor = unlock::Options {
        width: 3,
        last: 12,
        delta: 3,
        hops: 4,
        mask: 3 | displace::DIRECT,
        steps: 2,
        budget: 80,
        cfg,
        ..Default::default()
    };
    let (hits, n) = unlock::sweep(&t, anchor, Some(656), 0, usize::MAX, 1).unwrap();
    assert_eq!(n.work.limited, 0);
    let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
    assert_eq!(edit[0]["windows"], json!([[142, 154, -2], [196, 210, -1]]));
    assert_eq!(edit[0]["old_gain"], 4);
    assert_eq!(q.verify().unwrap(), 62035);
    let c = displace::Options {
        anchor,
        cap: 8,
        ..Default::default()
    };
    for jobs in [1, 2] {
        let (hits, n) = displace::sweep(&t, c, Some(656), 0, usize::MAX, jobs).unwrap();
        assert_eq!(n.work.limited, 0);
        let (q, edit) = transfer::pack(&p, hits).unwrap().unwrap();
        assert_eq!(
            edit[0]["prices"],
            json!([
                [656, 2, 4],
                [666, 3, 2],
                [673, 3, 2],
                [680, 3, 2],
                [698, 3, 2],
                [704, 3, 2]
            ])
        );
        assert_eq!(edit[0]["bad"], json!([[145, 149, 4], [201, 205, 4]]));
        assert_eq!(edit[0]["windows"], json!([[142, 154, -2], [196, 210, 3]]));
        assert_eq!(edit[0]["old_gain"], 3);
        assert_eq!(q.verify().unwrap(), 62032);
        assert_eq!(
            sha256(&q.emit().unwrap()),
            "8e01cb38a0626aca2501fa7bb78cefbb1f19d9f052c9d067e5a201dff8abd7b2"
        );
    }
}

#[test]
fn adaptive_cuts_cover_eight_deficits_with_three_arms() {
    use sutro_fragment::{reroute, reserve::JOINT_BOUND, timing};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let c = reroute::Options {
        width: 4,
        mask: reroute::MERGE | reroute::TRANSFER | reroute::SEPARATED,
        cap: 8,
        steps: 3,
        cfg: Config {
            width: 6800,
            span: 0,
            seed: 1366028,
            mode: JOINT_BOUND | timing::BOUNDARY_COPIES | timing::sum_relays(1),
            ..Default::default()
        },
        ..Default::default()
    };
    let (a, n) = reroute::sweep(&t, c, Some(3704), 0, usize::MAX, 1).unwrap();
    assert_eq!(n.work.limited, 0);
    assert!(a.is_none());
    let c = reroute::Options {
        mask: c.mask | reroute::ADAPTIVE,
        ..c
    };
    for jobs in [1, 2] {
        let (h, n) = reroute::sweep(&t, c, Some(3704), 0, usize::MAX, jobs).unwrap();
        let q = h.unwrap();
        assert_eq!(n.work.limited, 0);
        assert_eq!(q.details["erased"], json!([3704]));
        assert_eq!(q.details["via"], 545);
        assert_eq!(q.details["old_gain"], 6);
        assert_eq!(q.details["repair"]["bad"].as_array().unwrap().len(), 8);
        assert_eq!(
            q.details["repair"]["windows"],
            json!([[3187, 3198, -1], [3198, 3206, -4], [3206, 3218, 0]])
        );
        assert_eq!(q.program.verify().unwrap(), 62035);
        assert_eq!(
            sha256(&q.program.emit().unwrap()),
            "941b065eac856524a2e9eebf3c4ccda1f947ddb1791ab2e1353b56d99e48a57d"
        );
    }
}

#[test]
fn padded_completion_comparison_recovers_a_cost_increase() {
    use sutro_fragment::{
        parity::marginal::{Options, Prices},
        reserve::JOINT_BOUND,
        timing, VARIED,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let prices = Prices::new(&p, 1, 2).unwrap();
    let c = Options {
        width: 4,
        slack: 1,
        scale: -12,
        mask: 8,
        completions: 48,
        radius: 12,
        cfg: Config {
            span: 0,
            width: 2200,
            extra: 1,
            seed: 1553229,
            mode: VARIED
                | timing::POOL_OUTPUTS
                | timing::BOUNDARY_COPIES
                | JOINT_BOUND
                | timing::sum_relays(1),
            ..Default::default()
        },
    };
    let (list, s) = prices.alternatives(&t, 485, c).unwrap();
    assert_eq!(s.limited, 0);
    assert_eq!(list.len(), 12);
    assert_eq!(prices.local_gain(&t, &list[0], 12), Some(-1));
    assert_eq!(prices.local_gain(&t, &list[3], 12), Some(0));
    assert_eq!(
        prices
            .recover(&p, vec![&list[0]], c)
            .unwrap()
            .verify()
            .unwrap(),
        62037
    );
    let (hit, n) = prices
        .sweep(&t, Options { radius: 0, ..c }, &[485], true)
        .unwrap();
    assert_eq!(n.local.limited, 0);
    assert!(hit.is_none());
    let (hit, n) = prices.sweep(&t, c, &[485], true).unwrap();
    assert_eq!(n.local.limited, 0);
    let hit = hit.unwrap();
    assert_eq!(hit.details["nominal"], -1);
    assert_eq!(hit.details["gain"], 0);
    assert_eq!(hit.program.verify().unwrap(), 62036);
    assert_eq!(
        sha256(&hit.program.emit().unwrap()),
        "91fcad5e1d0d42d126a87ef31c7effcc12b237ee478eb6dbe0810e20cc0e87cb"
    );
}

#[test]
fn chronological_raw_paths_combine_with_projected_equations() {
    use sutro_fragment::{parity, reserve::JOINT_BOUND, timing, VARIED};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let cfg = Config {
        width: 32768,
        span: 0,
        seed: 1579011,
        mode: VARIED
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | JOINT_BOUND
            | timing::sum_relays(1),
        extra: 0,
        ..Default::default()
    };
    let c = parity::Options {
        mask: 2815,
        width: 6,
        cap: 6,
        length: 128,
        bases: 2,
        budget: 12,
        slack: 0,
        steps: 2,
        cfg,
        ..Default::default()
    };
    for (flags, score) in [
        (0, 62034),
        (parity::PROJECT, 62036),
        (parity::UNSEEN, 62036),
        (parity::PROJECT | parity::UNSEEN, 62033),
    ] {
        let (hit, n) = parity::sweep(
            &t,
            parity::Options {
                mask: c.mask | flags,
                ..c
            },
            Some(513),
            0,
            1,
        )
        .unwrap();
        let h = hit.unwrap();
        assert_eq!(h.program.verify().unwrap(), score);
        assert_eq!(n.work.limited, 0);
        if score == 62033 {
            assert_eq!(h.details["changed"], 16);
            assert_eq!(h.details["links"]["count"], 55);
            assert_eq!(h.details["strands"][0]["mask"], 213);
            assert_eq!(h.details["strands"][0]["novel"], true);
            assert_eq!(
                sha256(&h.program.emit().unwrap()),
                "25d0c1b6a52227bf7c226f5d0ac797e3cd70f729cc368ea19256cf7745e4ce44"
            );
        }
    }
}

#[test]
fn chronological_cross_tier_retirements_and_finite_mask_domains() {
    use sutro_fragment::{parity, reserve::JOINT_BOUND, timing, VARIED};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let common = Config {
        width: 32768,
        span: 0,
        extra: 0,
        mode: VARIED
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | JOINT_BOUND
            | timing::sum_relays(1),
        ..Default::default()
    };
    let c = parity::Options {
        mask: 2815 | parity::UNSEEN,
        width: 6,
        cap: 6,
        length: 128,
        bases: 2,
        budget: 12,
        slack: 0,
        steps: 2,
        reassign: 2,
        delta: 2,
        cfg: Config {
            seed: 1579011,
            ..common
        },
    };
    let (a, n) = parity::sweep(
        &t,
        parity::Options {
            mask: c.mask | parity::RETIRE,
            ..c
        },
        Some(513),
        0,
        1,
    )
    .unwrap();
    let a = a.unwrap();
    assert_eq!(n.work.limited, 0);
    assert_eq!(a.details["changed"], 10);
    assert_eq!(
        a.details["strands"][0]["interval"],
        json!([7011, 7016, 14, 15])
    );
    assert_eq!(a.program.verify().unwrap(), 62034);
    assert_eq!(
        sha256(&a.program.emit().unwrap()),
        "52d115ffb4074498d300908f889a7d6e17d2f8801e3df0abc5804836a33dfa88"
    );
    let (b, n) = parity::sweep(
        &t,
        parity::Options {
            mask: c.mask | parity::MATRIX | parity::PROJECT,
            budget: 8,
            cap: 4,
            cfg: Config {
                seed: 1593013,
                ..common
            },
            ..c
        },
        Some(513),
        0,
        1,
    )
    .unwrap();
    let b = b.unwrap();
    assert_eq!(n.work.limited, 0);
    assert!(n.mask_nodes > 0);
    assert_eq!(n.mask_limits, 1);
    assert_eq!(b.details["changed"], 60);
    assert_eq!(b.details["links"]["count"], 188);
    assert_eq!(b.program.verify().unwrap(), 62033);
    assert_eq!(
        sha256(&b.program.emit().unwrap()),
        "8def9f17036bf34f671df0d92843f7b424978240b7189f02951e97955d300489"
    );
}

#[test]
fn two_incoming_aliases_keep_disjoint_users_and_existing_exports() {
    use sutro_fragment::{reserve::JOINT_BOUND, timing, VARIED};
    let p = control();
    let trace = || {
        Trace::new(&p)
            .unwrap()
            .with_forks(true)
            .with_delay(1)
            .with_late_exports(true)
    };
    let cfg = Config {
        width: 380,
        span: 0,
        seed: 1604996,
        extra: 0,
        mode: VARIED
            | timing::POOL_OUTPUTS
            | timing::BOUNDARY_COPIES
            | JOINT_BOUND
            | timing::sum_relays(1),
        ..Default::default()
    };
    assert!(trace().extract_with(3996, 4012, cfg.mode).is_none());
    for slots in [1, 15] {
        let f = trace()
            .with_alias_slots(slots)
            .extract_with(3996, 4012, cfg.mode)
            .unwrap();
        let (patch, stats) = solve(&f, cfg).unwrap();
        let q = apply(&p, vec![&patch.unwrap()]).unwrap();
        assert_eq!(q.verify().unwrap(), 62035);
        assert!(stats.limited > 0);
        assert_eq!(
            sha256(&q.emit().unwrap()),
            "d721ce16386044db277291bf9cd1481fd88be527eb407977fa44e2dca253f80a"
        );
    }
}

#[test]
fn marginal_controls_keep_the_same_draws_and_winner() {
    use sutro_fragment::walk;
    let p = control();
    let c = walk::Options {
        mask: walk::MARGINAL | walk::SHORTLIST | walk::ALIASES,
        steps: 1,
        targets: 0,
        width: 4,
        cfg: Config {
            width: 80,
            seed: 26628577,
            span: 0,
            mode: walk::sample(16),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut study = walk::study::inspect(&p, c, 0).unwrap();
    let key = sha256(&study.program.emit().unwrap());
    assert_eq!(study.snapshots().count(), 1);
    study.price_study(c, 2).unwrap();
    let prices = &study.report["price_study"];
    let rows = prices["arms"].as_array().unwrap();
    assert_eq!(prices["proposals"][0]["step"], 1);
    assert_eq!(rows.len(), 13);
    assert_eq!(rows[0]["child"], key);
    assert_eq!(rows[1]["score"], p.score());
    assert_eq!(rows[1]["child"], rows[11]["child"]);
    assert_eq!(rows[2]["child"], rows[12]["child"]);
    assert_eq!(sha256(&study.program.emit().unwrap()), key);
}

#[test]
fn packed_follow_ups_compare_overlaps_after_capacity_repairs() {
    use sutro_fragment::{parity, reserve::JOINT_BOUND, timing, VARIED};
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_forks(true)
        .with_late_exports(true)
        .with_delay(1);
    let common = parity::Options {
        mask: 2815 | parity::UNSEEN | parity::PROJECT | parity::MATRIX,
        width: 6,
        cap: 6,
        length: 128,
        bases: 2,
        budget: 12,
        slack: 0,
        steps: 2,
        reassign: 2,
        delta: 2,
        cfg: Config {
            width: 32768,
            span: 0,
            extra: 0,
            seed: 1579011,
            mode: VARIED
                | timing::POOL_OUTPUTS
                | timing::BOUNDARY_COPIES
                | JOINT_BOUND
                | timing::sum_relays(1),
            ..Default::default()
        },
    };
    for (flag, score) in [(0, 62033), (parity::PACK, 62031)] {
        let (h, n) = parity::sweep(
            &t,
            parity::Options {
                mask: common.mask | flag,
                ..common
            },
            Some(513),
            0,
            1,
        )
        .unwrap();
        let h = h.unwrap();
        assert_eq!(n.work.limited, 0);
        assert_eq!(n.mask_limits, 1);
        assert_eq!(h.program.verify().unwrap(), score);
        if flag != 0 {
            assert_eq!(h.details["changed"], 66);
            let kept = h.details["packed"]["kept"].as_array().unwrap();
            assert!(kept
                .windows(2)
                .all(|s| s[0][1].as_u64() <= s[1][0].as_u64()));
            assert_eq!(kept.iter().filter(|v| v[2] == 1).count(), 5);
            assert_eq!(
                sha256(&h.program.emit().unwrap()),
                "505c82ec42ef88f248c92e38e6cddb94954cfd6838fa235d196ad639395fa31e"
            );
        }
    }
}

#[test]
fn frontier_exploits_reader_choices_and_last_use_elision_before_selection() {
    use sutro_fragment::{
        parity::marginal::{Options, Prices},
        reserve, timing, VARIED,
    };
    let p = control();
    let t = Trace::new(&p)
        .unwrap()
        .with_delay(1)
        .with_forks(true)
        .with_late_exports(true);
    let options = Options {
        width: 6,
        scale: 15,
        slack: 1,
        completions: 8,
        radius: 0,
        mask: 8,
        cfg: Config {
            width: 131072,
            span: 0,
            extra: 2,
            seed: 1635401,
            mode: VARIED
                | timing::POOL_OUTPUTS
                | timing::BOUNDARY_COPIES
                | reserve::JOINT_BOUND
                | timing::sum_relays(1),
            ..Default::default()
        },
    };
    for (a, b, at, mask, bases) in [(1, 4, 594, 8, 2), (2, 3, 715, 0, 1)] {
        let prices = Prices::new(&p, a, b).unwrap();
        let c = Options { mask, ..options };
        let (baseline, stats) = prices.frontier_with(&t, c, &[at], false, bases).unwrap();
        assert_eq!(stats.work.limited, 0);
        assert!(baseline.is_none());
        let flags = if mask == 8 { 8 } else { 16 };
        let (hit, stats) = prices
            .frontier_with(&t, c, &[at], false, bases | flags)
            .unwrap();
        let hit = hit.unwrap();
        assert_eq!(stats.work.limited, 0);
        assert_eq!(
            hit.details["fixed_cost"],
            if mask == 8 { 62038 } else { 62037 }
        );
        if mask == 0 {
            assert_eq!(hit.details["transfers"]["omitted"], 1);
        }
        assert_eq!(hit.program.verify().unwrap(), 62035);
        assert_eq!(
            Program::parse(&hit.program.emit().unwrap())
                .unwrap()
                .verify()
                .unwrap(),
            62035
        );
    }
    let c = Options {
        mask: 0,
        cfg: Config {
            width: 180,
            ..options.cfg
        },
        ..options
    };
    let prices = Prices::new(&p, 1, 2).unwrap();
    for (bases, plan, final_cost) in [(33, 62036, 62036), (49, 62036, 62035), (65, 62035, 62035)] {
        let (hit, stats) = prices.frontier_with(&t, c, &[1243], true, bases).unwrap();
        assert_eq!(stats.cost, plan);
        assert_eq!(hit.unwrap().program.verify().unwrap(), final_cost);
    }
}

#[test]
fn recorded_repairs_replay_on_the_post_exchange_schedule() {
    use sutro_fragment::walk;
    let p = control();
    let c = walk::Options {
        steps: 6,
        width: 5,
        targets: 48,
        mask: 8,
        focus: 7,
        cfg: Config {
            width: 90,
            seed: 4,
            span: 0,
            mode: walk::CHAIN | walk::sample(6) | sutro_fragment::VARIED,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut study = walk::study::inspect(&p, c, 0).unwrap();
    let mut count = 0;
    for (i, _, _, priced) in study.snapshots() {
        let fixes = study.repairs(i).unwrap();
        count += fixes.len();
        let child = apply(priced, fixes.iter().collect()).unwrap();
        let expected = study
            .snapshots()
            .find(|f| f.0 > i)
            .map_or(&study.program, |f| f.1);
        assert_eq!(&child, expected);
    }
    assert!(count > 0);
    assert!(study.repairs(0).is_none());
    study.probe_window(c, 1, [594, 600], c.cfg, 0).unwrap();
    assert_eq!(
        study.report["probe_study"]["arms"][0]["child"],
        sha256(&study.program.emit().unwrap())
    );
}
