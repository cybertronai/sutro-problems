use super::*;
#[test]
fn released_input_pays_for_a_delayed_input_only_once() {
    let event = Event {
        v: N,
        after: false,
        kind: Kind::Join,
        can_copy: false,
        can_add: true,
        optional: false,
        cap: [0; 32],
        tiers: 0,
        open: 0,
        future: 0,
        spare: 0,
    };
    let cut = Cut {
        event,
        reads: Vec::new(),
        due: 0,
        lock: None,
        pool: None,
        prices: None,
        fence: false,
        restore: None,
        readers: 0,
        siblings: None,
        future_discount: 0,
        required: 0,
        external: 0,
        release: vec![(5, 5, 3, 0)],
        reserve: vec![(2, 2, 3, 0)],
    };
    assert_eq!(cut.adjust(0, 0, None).unwrap().cap[3], 1);
    assert_eq!(cut.adjust(0, 0, None).unwrap().tiers, 8);
    assert_eq!(cut.adjust(2, 0, None).unwrap().cap[3], 0);
    assert_eq!(cut.adjust(2, 0, None).unwrap().tiers, 0);
    assert!(cut.adjust(3, 0, None).is_none());
    assert!(cut.adjust(6, 0, None).is_none());
    let mut pooled = cut;
    pooled.pool = Some([2, 3]);
    pooled.event.cap[2] = 1;
    pooled.event.tiers = 1 << 2;
    assert_eq!(pooled.adjust(6, 0, None).unwrap().tiers, 0);
    assert_eq!(pooled.adjust(2, 0, None).unwrap().tiers, 1 << 2);
}
#[test]
fn line_groups_respect_all_five_slabs() {
    let p = Program::parse(include_str!("../../../../../../seeds/best_62036.ir")).unwrap();
    let problem = Problem::new(p).unwrap();
    let lines = groups(&problem, "lines", false, [0, 4096]).unwrap();
    assert_eq!(lines.len(), 2640);
    assert!(lines.contains(&[0, 1, 2, 7]));
    assert!(!lines.contains(&[0, 1, 2, 8]));
    assert!(lines.contains(&[160, 176, 208, 240]));
    assert!(!lines.contains(&[144, 176, 208, 240]));
    assert_eq!(
        groups(&problem, "lines", true, [0, 4096]).unwrap().len(),
        58240
    );
    let near = groups(&problem, "near", false, [0, 4096]).unwrap();
    assert!(near.iter().all(|ids| ids.windows(2).all(|w| w[0] < w[1])));
    assert!(near.len() <= 4093);
}

fn timed(seed: u64) -> (Problem, joint::Limits, Motion) {
    let p = Program::parse(include_str!("../../../../../../seeds/best_62036.ir")).unwrap();
    let problem = Problem::new(p).unwrap();
    let c = joint::Limits {
        width: 96,
        hold: true,
        seed,
        free: 3,
        sites: 0,
        budget: 0,
        settings: crate::weave::Settings {
            folds: 1,
            relays: true,
            ..Default::default()
        },
    };
    let motion = Motion {
        slide: 6,
        dense: 2,
        either: true,
        ..Default::default()
    };
    (problem, c, motion)
}

#[test]
fn released_slots_and_late_reads_reorder_ten_terms() {
    let ids = [184, 186, 190, 191];
    let split = 6500912 ^ ids.into_iter().fold(0u64, |m, v| m << 8 ^ v as u64);
    let (p, c, m) = timed(split);
    let (q, report) = group(&p, ids, c, m, false).unwrap();
    let q = q.unwrap();
    assert_eq!(report["usage"], json!([4, 6]));
    assert_eq!(report["reordered"], 10);
    assert_eq!(q.verify().unwrap(), 62036);
    let ir = q.emit().unwrap();
    assert_eq!(Program::parse(&ir).unwrap(), q);
    assert_eq!(
        sutro16::sha256(&ir),
        "5ced4ae70215e5a06592f4a4b8521ecf307018aaba667a1b9c97773e645cd9a1"
    );
}

fn fixed_request(first: usize, ids: [usize; 4]) -> contract::Request {
    contract::Request {
        limit: 512,
        cohorts: 1,
        band: [0, 4096],
        carrier: Some(first),
        outputs: Some(ids),
        external: true,
        gap: 0,
        fork: false,
        siblings: false,
        separate: 0,
        birth: 0,
        donor: None,
        trigger: None,
        relay_gap: 0,
        retire: false,
        trade: 0,
        ring: 2,
        firm: false,
        terms: None,
        carry: false,
        supply: 0,
        supplier: None,
        divide: 0,
        reader: None,
        fold_gap: 0,
        join: None,
        fuse: false,
        partner: None,
    }
}

#[test]
fn deleting_a_copy_charges_both_redirected_products_and_retires_the_copy() {
    let ids = [137, 157, 158, 159];
    let split = 6501914 ^ ids.into_iter().fold(8746u64, |m, v| m << 8 ^ v as u64);
    let (p, mut c, m) = timed(split);
    c.budget = 6;
    c.free = 5;
    let selection = contract::candidates(
        &p,
        contract::Request {
            limit: 2,
            external: false,
            ..fixed_request(8746, ids)
        },
    )
    .unwrap();
    assert_eq!(selection.len(), 1);
    let (q, report) = selection[0]
        .search(&p, c, m, contract::Policy::default())
        .unwrap();
    assert_eq!(report["fees"], json!([2, 0, -1]));
    assert_eq!(report["removed"], json!([8746, 8603]));
    assert_eq!(
        report["redirects"],
        json!([[37, 8603, 8729, [3, 0]], [38, 8603, 8749, [3, 0]]])
    );
    let q = q.unwrap();
    assert_eq!(q.verify().unwrap(), 62037);
    let ir = q.emit().unwrap();
    assert_eq!(Program::parse(&ir).unwrap(), q);
    assert_eq!(
        sutro16::sha256(&ir),
        "1a7367bce899360404991efc61c6e0d1a0d1b54e8f295d758377f9190f771c0c"
    );
    let (pooled, comparison) = selection[0]
        .search(
            &p,
            c,
            m,
            contract::Policy {
                pool: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(comparison["fixed"]["feasible"], true);
    if let Some(q) = pooled {
        let change = q.verify().unwrap() as i32 - 62036;
        assert_eq!(comparison["delta"], change);
        assert!(change <= c.budget);
    }
}

/// Reproduce the CLI's direct split without going through the archive.
fn capture_case(
    outputs: [usize; 4],
    first: usize,
    second: Option<usize>,
    fork: bool,
    forward: bool,
    seed: u64,
    width: usize,
) -> (Program, Value) {
    let split = seed
        ^ outputs
            .into_iter()
            .fold(first as u64, |a, b| a << 8 ^ b as u64)
        ^ ((second.unwrap_or(0) as u64) << 48);
    let (p, mut c, mut m) = timed(split);
    c.width = width;
    c.free = 5;
    m.slide = 8;
    m.dense = 3;
    m.corridor = 16;
    let selection = contract::candidates(
        &p,
        contract::Request {
            gap: if second.is_some() { 12 } else { 0 },
            partner: second,
            fork,
            ..fixed_request(first, outputs)
        },
    )
    .unwrap();
    assert_eq!(selection.len(), 1);
    let (q, report) = selection[0]
        .search(
            &p,
            c,
            m,
            contract::Policy {
                capture: 5,
                forward,
                ..Default::default()
            },
        )
        .unwrap();
    let q = q.unwrap();
    assert_eq!(
        q.verify().unwrap() as i64,
        62036 + report["delta"].as_i64().unwrap()
    );
    assert_eq!(Program::parse(&q.emit().unwrap()).unwrap(), q);
    (q, report)
}

#[test]
fn one_capture_moves_earlier_and_keeps_four_external_readers() {
    let (q, r) = capture_case([164, 195, 196, 211], 3858, None, false, false, 7501104, 144);
    assert_eq!(r["capture"], json!([3346, 3345, 1, 1, 2]));
    assert_eq!(r["outside_users"], 4);
    assert_eq!(r["reordered"], 6);
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "36e0d422aa2f0a66a96c24fd264eae1d430b916f8b0badaedcca58f5b1e6792f"
    );
}

#[test]
fn two_independent_inputs_move_before_their_old_cuts() {
    let (q, r) = capture_case(
        [29, 61, 77, 184],
        10735,
        Some(10738),
        false,
        false,
        7501112,
        96,
    );
    assert_eq!(r["capture"], json!([10223, 10221, 2, 2, 3]));
    assert_eq!(r["second_capture"], json!([10226, 10223, 1, 1, 2]));
    assert_eq!(r["outside_users"], 2);
    assert_eq!(r["second_outside_users"], 1);
    assert_eq!(r["reordered"], 4);
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "313cedc874b49275fd70224762d74d900730ee4a011c0c531427b7a66de6ada8"
    );
}

#[test]
fn linked_copy_reads_the_earlier_new_location() {
    let (q, r) = capture_case(
        [13, 29, 45, 61],
        10875,
        Some(10876),
        true,
        false,
        7501104,
        144,
    );
    assert_eq!(r["capture"], json!([10363, 10361, 1, 1, 4]));
    assert_eq!(r["second_capture"], json!([10364, 10362, 2, 2, 3]));
    assert_eq!(r["outside_users"], 0);
    assert_eq!(r["second_outside_users"], 1);
    assert_eq!(r["reordered"], 4);
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "0d49edae8e15551a7a529c1cd806a5970b20ac6526d91a65906899a8cda82001"
    );
}

#[test]
fn forwarding_retires_the_second_capture_with_an_external_reader() {
    let (q, r) = capture_case(
        [98, 114, 130, 146],
        2854,
        Some(2857),
        true,
        true,
        7501104,
        144,
    );
    assert_eq!(r["capture"], json!([2342, 2340, 1, 2, 4]));
    assert!(r.get("second_capture").is_none());
    assert_eq!(r["forwarded"], json!([[2857, 2873, 11013, 0]]));
    assert_eq!(r["fees"], json!([0, 1, -1]));
    assert_eq!(q.score(), 62036);
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "e17bcf35f4315e734d795da349fd991093724944d8cd7bb607f9d36d2734b0b5"
    );
}

#[test]
fn three_product_cycle_and_later_read_save_one_on_the_seed() {
    let outputs = [168, 172, 188, 248];
    let (q, r) = capture_case(outputs, 7643, None, false, true, 7501104, 144);
    let (control, other) = capture_case(outputs, 7643, None, false, false, 7501104, 144);
    assert_eq!(q.score(), 62035);
    assert_eq!(control.score(), 62036);
    let seed = Program::parse(include_str!("../../../../../../seeds/best_62036.ir")).unwrap();
    let charges = |p: &Program| {
        p.ops[7126..7139]
            .iter()
            .filter(|o| o.code == sutro16::Code::Add)
            .map(|o| p.tiers[o.a] + p.tiers[o.b])
            .collect::<Vec<_>>()
    };
    assert_eq!(charges(&seed), vec![6, 4, 8, 4]);
    assert_eq!(charges(&q), vec![8, 3, 6, 4]);
    assert_eq!(r["fees"], json!([0, 0, -1]));
    assert_eq!(r["order"], json!([[56, 57], [57, 58], [58, 56]]));
    assert_eq!(
        r["shifts"],
        json!([[7132, 7130], [7126, 7131], [7136, 7137]])
    );
    assert_eq!(r["capture"], json!([7131, 7129, 5, 5, 0]));
    assert_eq!(r["forwarded"], json!([]));
    assert_eq!(other["order"], r["order"]);
    assert_eq!(other["capture"], r["capture"]);
    assert_eq!(other["shifts"], json!([[7132, 7130], [7126, 7131]]));
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "52cc5ed039f9a9936eaf478ff22bc1b52d7d7bb4848d6b6b1442320b6d6c8df2"
    );
    assert_eq!(
        sutro16::sha256(&control.emit().unwrap()),
        "b957772bdca417190885099dedee56ca88a37b481e6bd6379167e0196d8a11ef"
    );
}

#[test]
fn shared_predecessor_supplies_two_distant_captures() {
    let outputs = [64usize, 65, 78, 79];
    let (a, b) = (943, 10432);
    let split =
        7501151 ^ outputs.into_iter().fold(a as u64, |m, v| m << 8 ^ v as u64) ^ ((b as u64) << 48);
    let (p, mut c, mut m) = timed(split);
    c.width = 128;
    c.free = 5;
    m.slide = 8;
    m.dense = 3;
    m.corridor = 16;
    let request = contract::Request {
        gap: 12000,
        partner: Some(b),
        siblings: true,
        separate: 128,
        ..fixed_request(a, outputs)
    };
    let selection = contract::candidates(&p, request).unwrap();
    assert_eq!(selection.len(), 1);
    let (q, r) = selection[0]
        .search(
            &p,
            c,
            m,
            contract::Policy {
                capture: 5,
                forward: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(r["ranks"], json!([169, 3865]));
    assert_eq!(r["removed"], json!([943, 69]));
    assert_eq!(r["partner"], json!([10432, 69]));
    assert_eq!(r["capture"], json!([431, 430, 1, 1, 2]));
    assert_eq!(r["second_capture"], json!([9920, 9919, 1, 1, 2]));
    let q = q.unwrap();
    assert_eq!(q.verify().unwrap(), 62036);
    let ir = q.emit().unwrap();
    assert_eq!(Program::parse(&ir).unwrap(), q);
    assert_eq!(
        sutro16::sha256(&ir),
        "93d168bc26044cb2cd2e2ac9841e4e77ac0ec481c1092f375bf28ac357cdcc20"
    );
    assert!(contract::candidates(
        &p,
        contract::Request {
            separate: 3697,
            ..request
        }
    )
    .unwrap()
    .is_empty());
}

#[test]
fn selected_terms_fuse_before_old_partial_is_read() {
    let outputs = [168, 172, 188, 248];
    let split = 7501104 ^ outputs.into_iter().fold(7643u64, |m, v| m << 8 ^ v as u64);
    let (p, mut c, mut motion) = timed(split);
    c.width = 144;
    c.free = 5;
    motion.slide = 8;
    motion.dense = 3;
    motion.corridor = 16;
    let request = contract::Request {
        fold_gap: 8,
        join: Some(7639),
        fuse: true,
        ..fixed_request(7643, outputs)
    };
    let keys = contract::candidates(&p, request).unwrap();
    assert_eq!(keys.len(), 1);
    let (q, r) = keys[0]
        .search(
            &p,
            c,
            motion,
            contract::Policy {
                capture: 5,
                forward: true,
                ..Default::default()
            },
        )
        .unwrap();
    let q = q.unwrap();
    assert_eq!(q.verify().unwrap(), 62035);
    assert_eq!(r["fold"], json!([7638, 7639, 7641, 2]));
    assert_eq!(r["fusion"], json!([7644, 1, 1]));
    assert_eq!(
        q.tags().unwrap()[7644],
        p.groups.tags[7638] | p.groups.tags[7641]
    );
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "52cc5ed039f9a9936eaf478ff22bc1b52d7d7bb4848d6b6b1442320b6d6c8df2"
    );
    for excluded in [
        contract::Request {
            fold_gap: 3,
            ..request
        },
        contract::Request {
            join: Some(7640),
            ..request
        },
        contract::Request {
            outputs: Some([168, 172, 189, 248]),
            ..request
        },
    ] {
        assert!(contract::candidates(&p, excluded).unwrap().is_empty());
    }
}

#[test]
fn ten_outside_intervals_move_during_the_three_product_cycle() {
    let outputs = [95, 111, 173, 189];
    let split = 7501104 ^ outputs.into_iter().fold(6403u64, |m, v| m << 8 ^ v as u64);
    let (p, mut c, mut motion) = timed(split);
    c.width = 144;
    c.free = 5;
    motion.slide = 8;
    motion.dense = 3;
    motion.corridor = 16;
    let request = contract::Request {
        fold_gap: 8,
        join: Some(6397),
        fuse: true,
        ..fixed_request(6403, outputs)
    };
    let keys = contract::candidates(&p, request).unwrap();
    assert_eq!(keys.len(), 1);
    let (q, r) = keys[0]
        .search(
            &p,
            c,
            motion,
            contract::Policy {
                capture: 5,
                forward: true,
                resident: Some([1, 2, 0]),
                ..Default::default()
            },
        )
        .unwrap();
    let q = q.unwrap();
    assert_eq!(q.verify().unwrap(), 62036);
    assert_eq!(r["residents"], 15);
    assert_eq!(r["exchanges"].as_array().unwrap().len(), 10);
    assert_eq!(r["order"], json!([[8, 10], [9, 8], [10, 9]]));
    assert_eq!(r["fusion"], json!([6400, 1, 1]));
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "b24d1833659dc966aac0deb7eef118e2d72315dcccfb7c668d8330558ebc6c4a"
    );
}

#[test]
fn shift_a_reader_between_linked_captures() {
    let outputs = [175, 191, 239, 255];
    let split =
        7501104 ^ outputs.into_iter().fold(5922u64, |m, v| m << 8 ^ v as u64) ^ (5934u64 << 48);
    let (p, mut c, mut motion) = timed(split);
    c.width = 144;
    c.free = 5;
    motion.slide = 8;
    motion.dense = 3;
    motion.corridor = 16;
    let request = contract::Request {
        gap: 12,
        partner: Some(5934),
        fork: true,
        divide: 2,
        reader: Some(5936),
        ..fixed_request(5922, outputs)
    };
    let keys = contract::candidates(&p, request).unwrap();
    assert_eq!(keys.len(), 1);
    let (q, r) = keys[0]
        .search(
            &p,
            c,
            motion,
            contract::Policy {
                capture: 5,
                forward: true,
                ..Default::default()
            },
        )
        .unwrap();
    let q = q.unwrap();
    assert_eq!(q.verify().unwrap(), 62036);
    assert_eq!(r["division"], json!([5936, 1]));
    assert_eq!(r["outside_users"], 2);
    assert_eq!(r["second_outside_users"], 1);
    assert_eq!(r["order"], json!([[2, 5], [5, 7], [6, 2], [7, 6]]));
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "abbbf469a60c73830a91900e7a0f4a01ce3b6fbde0d253c2287a121bcefc16b9"
    );
}

/// A deterministic endpoint-aware run matching the capture sweeps.
fn routed(req: contract::Request, budget: i32, refetch: bool) -> (Program, Value) {
    let split = 7501104
        ^ req
            .outputs
            .unwrap()
            .into_iter()
            .fold(req.carrier.unwrap() as u64, |m, v| m << 8 ^ v as u64)
        ^ ((req.partner.unwrap_or_default() as u64) << 48);
    let (p, mut c, mut motion) = timed(split);
    c.width = 144;
    c.budget = budget;
    c.free = 5;
    motion.slide = 8;
    motion.dense = 3;
    motion.corridor = 16;
    let keys = contract::candidates(&p, req).unwrap();
    assert_eq!(keys.len(), 1);
    let (q, r) = keys[0]
        .search(
            &p,
            c,
            motion,
            contract::Policy {
                capture: 5,
                refetch,
                forward: true,
                restore: true,
                ..Default::default()
            },
        )
        .unwrap();
    let q = q.unwrap();
    q.addresses().unwrap();
    q.verify().unwrap();
    (q, r)
}

#[test]
fn three_readers_rotate_their_sources_and_time_windows() {
    let outputs = [4, 20, 36, 68];
    let request = contract::Request {
        trade: 32,
        ring: 3,
        carry: true,
        firm: true,
        terms: Some([596, 592, 605, 0]),
        ..fixed_request(591, outputs)
    };
    let (q, r) = routed(request, 0, false);
    assert_eq!(q.score(), 62036);
    assert_eq!(r["aim"], json!([0, 1, 1]));
    assert_eq!(r["delivery"], json!([[0, 592], [1, 597], [1, 604]]));
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "7d0091089cab941d4c1284b5f7ba914d790db497374f6cdbeace263e4d6ed4b3"
    );

    let (p, _, _) = timed(0);
    for invalid in [
        contract::Request {
            trade: 12,
            ..request
        },
        contract::Request {
            terms: Some([596, 596, 605, 0]),
            ..request
        },
        // Each cycle starts on the first capture's earliest selected reader.
        contract::Request {
            terms: Some([605, 596, 592, 0]),
            ..request
        },
    ] {
        assert!(contract::candidates(&p, invalid).unwrap().is_empty());
    }
}

#[test]
fn two_independent_aliases_exchange_readers_at_the_same_cost() {
    let req = contract::Request {
        gap: 32,
        partner: Some(8501),
        trade: 64,
        carry: true,
        firm: true,
        terms: Some([8484, 8478, 8508, 8502]),
        ..fixed_request(8477, [107, 122, 123, 138])
    };
    let (q, r) = routed(req, 6, true);
    assert_eq!(q.score(), 62036);
    assert_eq!(r["aim"], json!([0, 1, 0, 2]));
    assert_eq!(
        r["delivery"],
        json!([[0, 8478], [1, 8482], [0, 8502], [2, 8506]])
    );
    assert_eq!(r["fees"], json!([0, 0, 0]));
    assert_eq!(r["products"], 8);
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "2fdf7d343da60dff7c3177a01029e8fa40f577f24d5275f7c03dc9c7b994e5d4"
    );

    let (p, _, _) = timed(0);
    let at = contract::Request {
        carrier: None,
        partner: None,
        outputs: None,
        ..req
    };
    let all = contract::candidates(&p, at).unwrap();
    assert_eq!(all.len(), 1);
    assert!(all[0].outputs.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn three_tiers_save_one_point_when_each_pair_ties() {
    let ids = [87, 98, 101, 103];
    let request = contract::Request {
        fold_gap: 8,
        join: Some(2306),
        fuse: true,
        ..fixed_request(2308, ids)
    };
    let split = 7501104 ^ ids.into_iter().fold(2308u64, |m, v| m << 8 ^ v as u64);
    let (p, mut c, mut motion) = timed(split);
    c.width = 144;
    c.free = 5;
    motion.slide = 8;
    motion.dense = 3;
    motion.corridor = 16;
    let key = contract::candidates(&p, request).unwrap()[0];
    let run = |p: &Problem, resident| {
        let (q, report) = key
            .search(
                p,
                c,
                motion,
                contract::Policy {
                    capture: 5,
                    forward: true,
                    restore: true,
                    resident,
                    ..Default::default()
                },
            )
            .unwrap();
        (q.unwrap(), report)
    };
    for choice in [None, Some([1, 2, 0]), Some([1, 3, 0]), Some([2, 3, 0])] {
        let q = run(&p, choice).0;
        assert_eq!(q.verify().unwrap(), 62036);
    }
    let (q, r) = run(&p, Some([1, 2, 3]));
    assert_eq!(q.verify().unwrap(), 62035);
    assert_eq!(
        r["exchanges"],
        json!([
            [2293, 3, 2, 1],
            [2294, 2, 3, 1],
            [2295, 3, 2, 1],
            [2302, 2, 1, 1]
        ])
    );
    assert_eq!(r["fees"], json!([0, 0, -1]));
    assert_eq!(
        sutro16::sha256(&q.emit().unwrap()),
        "4eca05f1e30e33a4c517bf8dc1dc3e5f70bd226d90400b47f7acce8644ff1598"
    );
}

#[test]
fn exclude_a_redundant_sum_transfer() {
    let (seed, mut c, mut motion) = timed(42);
    let mut p = seed.trace.p;
    let old = 7639;
    let tier = p.tiers[old];
    // Insert a redundant copy in the same tier after the old sum.
    // The two contiguous lifetimes can share the original address.
    for op in &mut p.ops[old + 1 - N..] {
        op.a += usize::from(op.a >= old);
        op.b += usize::from(op.b >= old);
    }
    for v in &mut p.outputs {
        *v += usize::from(*v >= old);
    }
    p.ops.insert(
        old + 1 - N,
        Op {
            code: sutro16::Code::Copy,
            a: old,
            b: old,
        },
    );
    p.tiers.insert(old + 1, tier);
    p.addresses().unwrap();
    assert_eq!(p.verify().unwrap(), 62036 + tier);
    let p = Problem::new(p).unwrap();
    let request = contract::Request {
        relay_gap: 8,
        retire: true,
        ..fixed_request(7644, [168, 172, 188, 248])
    };
    c.width = 144;
    c.free = 5;
    motion.slide = 8;
    motion.dense = 3;
    motion.corridor = 16;
    let keys = contract::candidates(&p, request).unwrap();
    assert_eq!(keys.len(), 1);
    let (q, r) = keys[0]
        .search(
            &p,
            c,
            motion,
            contract::Policy {
                capture: 5,
                forward: true,
                restore: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(r["relays"][0][0], old + 1);
    assert_eq!(r["remaining_relays"], json!([]));
    let q = q.unwrap();
    q.addresses().unwrap();
    assert!(q.verify().unwrap() <= 62036);
}
