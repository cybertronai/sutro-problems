use super::*;
fn seed() -> Program {
    Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap()
}
fn window(first: usize, last: usize) -> Window {
    Window {
        first,
        last,
        remove: vec![],
        birth: None,
        rotate: None,
        outside: vec![],
        readers: None,
        second: None,
        tree: None,
        trade: None,
        forest: None,
        pool: false,
        carry: 0,
        require_carry: false,
    }
}
fn exact() -> Limits {
    Limits {
        levels: 15,
        lag: 63,
        keep: 0,
        beam: 0,
        ..Limits::default()
    }
}

#[test]
fn label_fields_do_not_leak() {
    let mut labels = Labels::default();
    for i in 0..63 {
        labels.set(i, i % 15 + 1)
    }
    for i in (0..63).step_by(2) {
        labels.set(i, 0)
    }
    for i in 0..63 {
        assert_eq!(labels.get(i), if i % 2 == 0 { 0 } else { i % 15 + 1 })
    }
}

// Independent raw enumeration of a small graph. Recount all values
// with unissued readers on every cut. This does not use Group or State.
fn enumerate(p: &mut Program, issued: u64, lag: usize) -> Option<usize> {
    let pending = (!issued) & ((1 << p.ops.len()) - 1);
    let known = |v: usize| v < N || issued & (1 << (v - N)) != 0;
    let mut usage = [0usize; 5];
    for v in (0..4).chain(N..p.tiers.len()) {
        if !known(v) {
            continue;
        }
        let live = p.outputs.contains(&v)
            || p.ops
                .iter()
                .enumerate()
                .any(|(i, op)| pending & (1 << i) != 0 && (op.a == v || op.b == v));
        if live {
            let z = p.tiers[v];
            usage[z] += 1;
            if usage[z] > 2 * z - 1 {
                return None;
            }
        }
    }
    if pending == 0 {
        return Some(p.score());
    }
    let mut answer = None;
    let stop = p.ops.len().min(pending.trailing_zeros() as usize + lag + 1);
    for j in 0..stop {
        let op = p.ops[j];
        if pending & (1 << j) == 0 || !known(op.a) || !known(op.b) {
            continue;
        }
        let fixed = p.outputs.contains(&(N + j));
        let old = p.tiers[N + j];
        for z in if fixed { old..=old } else { 1..=3 } {
            p.tiers[N + j] = z;
            if let Some(cost) = enumerate(p, issued | (1 << j), lag) {
                answer = Some(answer.map_or(cost, |v: usize| v.min(cost)));
            }
        }
        p.tiers[N + j] = old;
    }
    answer
}

#[test]
fn scheduler_agrees_with_all_orders_and_assignments_on_a_small_graph() {
    let mut tiers = vec![4; N + 7];
    tiers[..4].copy_from_slice(&[1, 2, 2, 2]);
    tiers[N + 6] = 1;
    let ops = [
        (Code::Copy, 0, 0),
        (Code::Copy, 1, 1),
        (Code::Mul, N, N + 1),
        (Code::Mul, N, 2),
        (Code::Mul, 3, N + 1),
        (Code::Add, N + 2, N + 3),
        (Code::Add, N + 5, N + 4),
    ]
    .into_iter()
    .map(|(code, a, b)| Op { code, a, b })
    .collect();
    let mut prepared = Prepared {
        p: Program {
            ops,
            tiers,
            outputs: vec![N + 6],
        },
        first: N,
        origin: (N..N + 7).collect(),
    };
    for lag in [0, 1, 2, 6] {
        let expected = enumerate(&mut prepared.p, 0, lag).unwrap() as i32;
        let mut g = prepared.graph(lag).unwrap();
        for seed in [0, 43] {
            let cfg = Limits {
                lag,
                seed,
                levels: 3,
                ..exact()
            };
            let mut s = Stats::default();
            let route = g.solve(expected, cfg, &mut s).unwrap();
            assert!(s.floor <= expected);
            assert_eq!(s.clipped, 0);
            let actual = g.base
                + route
                    .iter()
                    .map(|b| (b.tier as i32 - 1) * g.nodes[b.id as usize].weight)
                    .sum::<i32>();
            assert_eq!(actual, expected);
            assert!(g.solve(expected - 1, cfg, &mut Stats::default()).is_none());
        }
    }
}

#[test]
fn eliminating_a_synthetic_sum_copy_recovers_the_original() {
    let p = seed();
    let v = 7639;
    assert_eq!(p.ops[v - N].code, Code::Add);
    let mut q = p.clone();
    remap(&mut q, |j| j + usize::from(j >= v));
    q.ops.insert(
        v + 1 - N,
        Op {
            code: Code::Copy,
            a: v,
            b: v,
        },
    );
    q.tiers.insert(v + 1, p.tiers[v]);
    q.addresses().unwrap();
    assert_eq!(q.verify().unwrap(), p.score() + p.tiers[v]);
    let mut w = window(v, v + 1);
    w.remove.push(v + 1);
    let (answer, _) = search(
        &q,
        &w,
        Limits {
            budget: -1,
            ..exact()
        },
    )
    .unwrap();
    assert_eq!(answer.unwrap(), p);
}
#[test]
fn splitting_and_bypassing_the_last_reader_is_reversible() {
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let donor = (0..p.tiers.len())
        .find(|&v| tags[v] >> 31 != 0 && lives[v].2 > 1)
        .unwrap();
    let reader = lives[donor].1 + N - 1;
    let mut w = window(reader, reader);
    w.birth = Some([donor, reader]);
    let q = w.prepare(&p).unwrap().p;
    assert_eq!(q.verify().unwrap(), p.score() + p.tiers[donor]);
    let mut undo = window(reader, reader + 1);
    undo.remove.push(reader);
    assert_eq!(undo.prepare(&q).unwrap().p, p);
}
#[test]
fn independent_tree_rotations_recover_both_arithmetic_gains() {
    let p = seed();
    for (first, join) in [(2280, 2306), (7612, 7639)] {
        let mut w = window(first, first + 33);
        w.rotate = Some([join, 0]);
        let (q, s) = search(
            &p,
            &w,
            Limits {
                lag: 10,
                budget: -1,
                ..exact()
            },
        )
        .unwrap();
        assert_eq!(s["discarded"], 0);
        let q = q.unwrap();
        assert_eq!(q.verify().unwrap(), 62035);
        assert_eq!(Program::parse(&q.emit().unwrap()).unwrap(), q);
    }
}
#[test]
fn exterior_changes_enforce_every_outside_cut_and_can_save_a_second_point() {
    let p = seed();
    let options = outside::Options {
        highest: 8,
        gap: 3,
        margin: 1,
        visits: 0,
        couple: false,
        limit: 0,
    };
    let [first, last] = [10977, 11012];
    let entries = outside::collect(&p, &[[first, last]], options)
        .unwrap()
        .pop()
        .unwrap();
    let mut w = window(first, last);
    let cfg = Limits {
        lag: 10,
        budget: -1,
        ..exact()
    };
    assert_eq!(search(&p, &w, cfg).unwrap().0.unwrap().score(), 62035);
    let lives = p.lives();
    let mut found = false;
    for changes in entries {
        let c = &changes[0];
        let mut q = p.clone();
        c.apply(&mut q).unwrap();
        assert_eq!(q.score() as i32 - p.score() as i32, c.cost);
        for z in c.pair {
            let mut cuts = vec![0i32; p.ops.len() + 2];
            for (v, &tier) in q.tiers.iter().enumerate() {
                if z == tier {
                    let (a, b, _) = lives[v];
                    cuts[a] += 1;
                    cuts[b] -= 1;
                }
            }
            let mut count = 0;
            for (t, x) in cuts.into_iter().enumerate() {
                count += x;
                if t <= first - N || t > last - N {
                    assert!((0..2 * z as i32).contains(&count))
                }
            }
        }
        if c.flips == [11004] && c.pair == [2, 3] {
            w.outside = changes;
            let q = search(&p, &w, cfg).unwrap().0.unwrap();
            assert_eq!(q.score(), 62034);
            found = true;
        }
    }
    assert!(found);
}
#[cfg(feature = "repair")]
#[test]
fn walks_repeat_under_the_same_seed_and_zero_stages_preserve_the_control() {
    let p = seed();
    let mut c = drift::Settings {
        stages: 0,
        post: 0,
        ..Default::default()
    };
    let control = drift::run(&p, c, 69).unwrap();
    assert_eq!(control.1["accepted"], 0);
    c.stages = 4;
    let run = drift::run(&p, c, 69).unwrap();
    assert!(run.1["accepted"].as_u64().unwrap() > 0);
    assert_eq!(run, drift::run(&p, c, 69).unwrap());
    assert!(run.0.score() <= p.score());
}

#[test]
fn product_subsets_can_capture_early_or_use_a_later_alias() {
    let p = seed();
    let cfg = Limits {
        lag: 10,
        budget: -1,
        ..exact()
    };
    for (first, source, other, products, hash) in [
        (519, 1, None, vec![544, 551], "a574ce6389c53960"),
        (1478, 1495, Some(1499), vec![1496], "cb03078fbd4e9524"),
    ] {
        let last = first + 33;
        let mut w = window(first, last);
        w.readers = routing::catalog(&p, &p.tags().unwrap(), &p.lives(), [first, last], 5, 5)
            .into_iter()
            .find(|r| r.source == source && r.other == other && r.products == products);
        assert!(w.readers.is_some());
        let (q, s) = search(&p, &w, cfg).unwrap();
        let q = q.unwrap();
        assert_eq!(q.verify().unwrap(), 62035);
        assert_eq!(s["discarded"], 0);
        assert!(sutro16::sha256(&q.emit().unwrap()).starts_with(hash));
        if other.is_some() {
            let modified = w.prepare(&p).unwrap();
            let index = |v: usize| modified.origin.iter().position(|&x| x == v).unwrap();
            assert!(index(1499) < index(1496));
        }
    }
}

#[test]
fn malformed_edits_are_rejected_before_solving() {
    let p = seed();
    let mut w = window(519, 552);
    for ids in [vec![544, 544], vec![551, 544], vec![0], vec![usize::MAX]] {
        w.readers = Some(routing::Readers {
            source: 1,
            other: None,
            products: ids,
        });
        assert!(w.prepare(&p).is_err());
    }
    w.readers = Some(routing::Readers {
        source: 1,
        other: Some(usize::MAX),
        products: vec![544],
    });
    assert!(w.prepare(&p).is_err());
    w.readers = None;
    w.birth = Some([usize::MAX, 530]);
    assert!(w.prepare(&p).is_err());
    w.birth = None;
    w.rotate = Some([530, 2]);
    assert!(w.prepare(&p).is_err());
}

#[test]
fn packing_rejects_overlaps_and_renumbers_later_readers() {
    let p = seed();
    let mut capture = window(519, 552);
    capture.readers = Some(routing::Readers {
        source: 1,
        other: None,
        products: vec![544, 551],
    });
    let mut second = window(2280, 2313);
    second.rotate = Some([2306, 0]);
    let mut third = window(7612, 7645);
    third.rotate = Some([7639, 0]);
    let cases = [
        third.clone(),
        capture.clone(),
        window(1480, 1511),
        second,
        capture,
        third,
    ];
    let cfg = Limits {
        lag: 10,
        budget: -1,
        ..exact()
    };
    let (schedule, s) = pack::search(&p, cases.into_iter(), cfg).unwrap();
    let q = schedule.unwrap();
    assert_eq!(s["saved"], 5);
    assert_eq!(s["selected"], 4);
    assert_eq!(s["found"], 6);
    assert_eq!(q.verify().unwrap(), 62031);
    assert_eq!(q.ops.len(), p.ops.len() + 1);
    let r = Program::parse(&q.emit().unwrap()).unwrap();
    assert_eq!(r, q);
}

#[cfg(feature = "repair")]
#[test]
fn bulk_steps_count_disjoint_changes() {
    let p = seed();
    let options = drift::Settings {
        stages: 2,
        span: 21,
        tries: 3,
        post: 0,
        band: [3400, 3460],
        bulk: true,
        readers: 3,
        reshape: true,
        ..Default::default()
    };
    let (q, s) = drift::run(&p, options, 19).unwrap();
    assert!(s["accepted"].as_u64().unwrap() >= 2);
    assert!(s["moved"].as_u64().unwrap() > 0);
    assert!(q.verify().unwrap() <= p.score());
    q.addresses().unwrap();
}

#[test]
fn supplier_forests_match_both_orders_of_a_pair_of_copies() {
    // The donor's last product gets a synthetic A -> B -> C chain.
    // Reversing the definitions is the only acyclic alternative when all
    // three sources must still be used by the local reader or a copy.
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let donor = (0..N)
        .find(|&v| {
            let (_, t, r) = lives[v];
            tags[v] >> 31 != 0 && r > 1 && p.ops[t - 1].code == Code::Mul
        })
        .unwrap();
    let first = lives[donor].1 + N - 1;
    let mut add = window(first, first);
    add.birth = Some([donor, first]);
    let q = add.prepare(&p).unwrap().p;
    let mut add2 = window(first + 1, first + 1);
    add2.birth = Some([first, first + 1]);
    let r = add2.prepare(&q).unwrap().p;
    let target = r.tags().unwrap()[donor];
    let base = window(first, first + 2);
    let list = |n, cap| {
        let tags = r.tags().unwrap();
        trees::catalog(&r, &tags, &r.lives(), &base, n, cap)
            .into_iter()
            .filter(|w| {
                w.tree
                    .as_ref()
                    .unwrap()
                    .arcs
                    .iter()
                    .all(|&[_, u]| tags[u] == target)
            })
            .collect::<Vec<_>>()
    };
    let keep = list(0, 0);
    assert_eq!(keep.len(), 1);
    let changed = keep[0].prepare(&r).unwrap();
    assert_eq!(changed.origin, [first + 1, first, first + 2]);
    assert_eq!(changed.p, r);
    let reduced = list(2, 0);
    assert_eq!(reduced.len(), 3);
    assert_eq!(list(2, 1).len(), 1);
    for w in &reduced {
        assert_eq!(
            w.prepare(&r).unwrap().p,
            if w.remove.len() == 2 {
                p.clone()
            } else {
                q.clone()
            }
        );
    }
    let (schedule, report) = pack::search_with_goal(
        &r,
        reduced.into_iter(),
        exact(),
        pack::Goal {
            shorter: true,
            skip_screen: false,
        },
    )
    .unwrap();
    assert_eq!(schedule.unwrap(), p);
    assert_eq!(report["shorter"], 2);
    assert_eq!(report["saved"], 2 * p.tiers[donor]);
    for arcs in [vec![[first, first + 1]], vec![[first + 2, donor]]] {
        let mut bad = base.clone();
        bad.tree = Some(trees::Tree { arcs });
        assert!(bad.prepare(&r).is_err());
    }
}

#[test]
fn supplier_screen_never_exceeds_the_full_conflict_bound() {
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let mut checked = 0;
    for first in [519, 568, 1478, 2280, 5804, 7156, 9584] {
        for drop in [0, 2] {
            for w in trees::catalog(&p, &tags, &lives, &window(first, first + 33), drop, 12) {
                let cheap = p.score() as i32 + trees::floor(&p, &tags, &lives, &w).unwrap();
                let mut g = w.prepare(&p).unwrap().graph(8).unwrap();
                let full = g.base + g.pressure.lower((1 << g.nodes.len()) - 1, 0);
                assert!(cheap <= full, "{w:?}");
                checked += 1;
            }
        }
    }
    assert!(checked > 100);
}

#[test]
fn supplier_changes_on_both_operands_survive_renumbering() {
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let mut examples = 0;
    for first in (512..p.tiers.len() - 33).step_by(23) {
        let w = window(first, first + 33);
        for plan in trees::paired(&p, &tags, &lives, &w, 2, 6, 6) {
            let arcs = &plan.tree.as_ref().unwrap().arcs;
            let Some(changes) = arcs.windows(2).find(|a| a[0][0] == a[1][0]) else {
                continue;
            };
            let [[id, x], [_, y]] = [changes[0], changes[1]];
            let prepared = plan.prepare(&p).unwrap();
            let original = |u| {
                if u < first {
                    u
                } else {
                    prepared.origin[u - first]
                }
            };
            let pos = prepared.origin.iter().position(|&v| v == id).unwrap();
            let product = prepared.p.ops[first + pos - N];
            assert_eq!(product.code, Code::Mul);
            let mut actual = [original(product.a), original(product.b)];
            actual.sort_unstable();
            assert_eq!(actual, [x, y]);
            let lower = p.score() as i32 + trees::floor(&p, &tags, &lives, &plan).unwrap();
            let mut graph = prepared.graph(10).unwrap();
            let exact = graph.base + graph.pressure.lower((1 << graph.nodes.len()) - 1, 0);
            assert!(lower <= exact);
            examples += 1;
            if examples == 16 {
                return;
            }
        }
    }
    assert!(examples > 0)
}

#[test]
fn supplier_and_term_changes_allow_incoming_partial_sums() {
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let mut incoming = 0;
    let mut cases = 0;
    for first in [519, 568, 1478, 2280, 5804, 7156, 9584] {
        let w = window(first, first + 33);
        let mut plans = trees::catalog(&p, &tags, &lives, &w, 2, 3)
            .into_iter()
            .cycle();
        for [a, b] in terms::catalog(&p, &tags, &lives, &w) {
            let mut plain = w.clone();
            plain.trade = Some([a, b]);
            let result = plain.prepare(&p).unwrap();
            let original = |x: usize| {
                if x < first {
                    x
                } else {
                    result.origin[x - first]
                }
            };
            for (x, y) in [(a, b), (b, a)] {
                let reader = lives[x].1 + N - 1;
                let id = result.origin.iter().position(|&id| id == reader).unwrap();
                let op = result.p.ops[first + id - N];
                assert!([original(op.a), original(op.b)].contains(&y));
                assert!(![original(op.a), original(op.b)].contains(&x));
                incoming += usize::from(x < first);
            }
            if let Some(mut plan) = plans.next() {
                plan.trade = Some([a, b]);
                let cheap = p.score() as i32 + trees::floor(&p, &tags, &lives, &plan).unwrap();
                let mut g = plan.prepare(&p).unwrap().graph(12).unwrap();
                assert!(cheap <= g.base + g.pressure.lower((1 << g.nodes.len()) - 1, 0));
            }
            cases += 1;
        }
    }
    assert!(incoming > 0 && cases > 4);
    let mut w = window(512, 545);
    for pair in [[0, 0], [usize::MAX, 0], [513, 514]] {
        w.trade = Some(pair);
        assert!(w.prepare(&p).is_err());
    }
}

#[test]
fn supplier_screen_covers_paired_reader_changes() {
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let mut cases = 0;
    for first in [519, 568, 1478, 2280, 5804, 7156, 9584] {
        let w = window(first, first + 33);
        let options = routing::catalog(&p, &tags, &lives, [w.first, w.last], 4, 4);
        for (i, u) in options.iter().take(24).enumerate() {
            let other = options[i + 1..]
                .iter()
                .find(|r| tags[r.source] != tags[u.source]);
            let mut item = w.clone();
            item.readers = Some(u.clone());
            item.second = other.cloned();
            let cheap = p.score() as i32 + trees::floor(&p, &tags, &lives, &item).unwrap();
            let mut graph = item.prepare(&p).unwrap().graph(10).unwrap();
            let full = graph.base + graph.pressure.lower((1 << graph.nodes.len()) - 1, 0);
            assert!(cheap <= full, "{item:?}");
            cases += 1;
        }
    }
    assert!(cases > 50);
}

#[test]
fn supplier_screen_and_unfiltered_pack_agree_on_selected_intervals() {
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let mut keys = Vec::new();
    for first in [519, 1478] {
        let w = window(first, first + 33);
        keys.extend(
            routing::catalog(&p, &tags, &lives, [w.first, w.last], 3, 3)
                .into_iter()
                .map(|plan| Window {
                    readers: Some(plan),
                    ..w.clone()
                }),
        );
        keys.extend(trees::catalog(&p, &tags, &lives, &w, 2, 7));
    }
    let solve = |skip_screen| {
        pack::search_with_goal(
            &p,
            keys.clone().into_iter(),
            Limits {
                lag: 10,
                budget: -1,
                ..exact()
            },
            pack::Goal {
                shorter: true,
                skip_screen,
            },
        )
        .unwrap()
    };
    let filtered = solve(false);
    assert!(filtered.0.as_ref().unwrap().score() < p.score());
    assert_eq!(filtered, solve(true));
}

#[test]
fn paired_reader_filters_distinguish_axes_and_adjacent_terms() {
    let raw = 1 << 31;
    assert!(routing::same_line(raw + 16, raw + 31));
    assert!(!routing::same_line(raw + 16, raw + 32));
    assert!(routing::same_line(raw + 456, raw + 472));
    assert!(!routing::same_line(raw + 456, raw + 457));
    assert!(!routing::same_line(raw + 8, raw + 264));
    let p = seed();
    let lives = p.lives();
    let plan = |v| routing::Readers {
        source: 1,
        other: None,
        products: vec![v],
    };
    assert!(routing::shared_sum(&p, &lives, &plan(513), &plan(514)));
    assert!(!routing::shared_sum(&p, &lives, &plan(513), &plan(513)));
    assert!(!routing::shared_sum(&p, &lives, &plan(513), &plan(516)));
}

#[test]
fn four_terms_give_every_forest_with_labeled_exits_once() {
    // All four leaves contribute to C[0,0]. This test uses the local
    // combinatorics only, so the common final sum needn't have 16 terms.
    let mut p = Program {
        ops: (0..4)
            .map(|k| Op {
                code: Code::Mul,
                a: k,
                b: 256 + 16 * k,
            })
            .collect(),
        tiers: vec![2; N + 7],
        outputs: vec![N + 6],
    };
    for (a, b) in [(0, 1), (2, 3), (4, 5)] {
        p.ops.push(Op {
            code: Code::Add,
            a: N + a,
            b: N + b,
        });
    }
    let lives = p.lives();
    let mut tags = (0..N as u32).map(|u| u | 1 << 31).collect::<Vec<_>>();
    tags.extend([1, 2, 4, 8, 3, 12, 15]);
    // With two roots either both are pairs (six ordered assignments)
    // or a singleton accompanies a three-term tree (2*4*3 options).
    for (terms, expected) in [(4, 24), (5, 36), (6, 30), (7, 15)] {
        let w = window(N, N + terms - 1);
        let plans = forest::catalog(&p, &tags, &lives, &w, 4, 0, false);
        assert_eq!(plans.len(), expected - 1); // skip the unmodified graph
        let mut keys = std::collections::BTreeSet::new();
        for f in plans {
            let mut q = Prepared {
                p: p.clone(),
                origin: (N..=w.last).collect(),
                first: N,
            };
            f.apply(&mut q.p, &p, &w).unwrap();
            q.sort_dependencies().unwrap();
            let mut mask = tags[..N].to_vec();
            for op in &q.p.ops {
                mask.push(if op.code == Code::Mul {
                    1 << op.a
                } else {
                    assert_eq!(mask[op.a] & mask[op.b], 0);
                    mask[op.a] | mask[op.b]
                });
            }
            assert_eq!(mask[q.p.outputs[0]], 15);
            let mut joins = mask[N + 4..N + terms].to_vec();
            joins.sort_unstable();
            let mut exits = q.p.ops[terms..]
                .iter()
                .flat_map(|op| [op.a, op.b])
                .filter(|&v| v <= w.last)
                .map(|v| mask[v])
                .collect::<Vec<_>>();
            if terms == 7 {
                exits.push(15);
            }
            assert!(keys.insert((joins, exits)));
        }
        assert_eq!(forest::catalog(&p, &tags, &lives, &w, 4, 2, false).len(), 2);
        assert!(forest::catalog(&p, &tags, &lives, &w, 3, 0, false).is_empty());
    }
    let w = window(N + 1, N + 5);
    assert_eq!(forest::catalog(&p, &tags, &lives, &w, 4, 0, true).len(), 29);
    p.tiers[N] = 3;
    // Six singleton assignments would have to move the incoming sum.
    assert_eq!(forest::catalog(&p, &tags, &lives, &w, 4, 0, true).len(), 23);
}

#[test]
fn forest_screen_preserves_exterior_costs_and_tree_changes() {
    let p = seed();
    let lives = p.lives();
    let tags = p.tags().unwrap();
    let mut checks = 0;
    let mut exported = 0;
    for first in [519, 568, 1478, 2280, 5804, 7156, 9584] {
        let base = window(first, first + 40);
        let mut trees = trees::catalog(&p, &tags, &lives, &base, 2, 3)
            .into_iter()
            .cycle();
        for plan in forest::catalog(&p, &tags, &lives, &base, 6, 9, false) {
            exported += usize::from(!plan.exits.is_empty());
            for mut w in std::iter::once(base.clone()).chain(trees.next()) {
                w.forest = Some(plan.clone());
                let cheap = p.score() as i32 + trees::floor(&p, &tags, &lives, &w).unwrap();
                let mut g = w.prepare(&p).unwrap().graph(12).unwrap();
                let full = g.base + g.pressure.lower((1 << g.nodes.len()) - 1, 0);
                assert!(cheap <= full, "{w:?}");
                checks += 1;
            }
        }
    }
    assert!(checks > 20 && exported > 0);
}

#[test]
fn packed_reduction_forests_can_change_the_outgoing_assignment() {
    let p = seed();
    let lives = p.lives();
    let tags = p.tags().unwrap();
    let mut keys = Vec::new();
    for first in (512..2500).step_by(19) {
        let w = window(first, first + 18);
        for plan in forest::catalog(&p, &tags, &lives, &w, 5, 8, true) {
            keys.push(Window {
                forest: Some(plan),
                ..w.clone()
            });
        }
    }
    assert!(!keys.is_empty());
    let solve = |skip_screen| {
        pack::search_with_goal(
            &p,
            keys.clone().into_iter(),
            Limits { lag: 8, ..exact() },
            pack::Goal {
                shorter: false,
                skip_screen,
            },
        )
        .unwrap()
    };
    let best = solve(false);
    assert!(best.0.as_ref().is_some_and(|q| q.score() <= p.score()));
    assert_eq!(best, solve(true));
}

#[test]
fn forest_pairs_cover_exactly_the_distinct_output_combinations() {
    let p = seed();
    let lives = p.lives();
    let tags = p.tags().unwrap();
    let mut checked = 0;
    for first in [519, 568, 1478, 2280, 5804] {
        let base = window(first, first + 40);
        let keys = forest::catalog(&p, &tags, &lives, &base, 5, 4, false);
        let output = |f: &forest::Forest| {
            let id = f.joins.first().map_or_else(|| f.exits[0][0], |t| t[0]);
            tags[id] >> 16
        };
        for axis in [false, true] {
            let mut expected = 0;
            for (i, key) in keys.iter().enumerate() {
                for prior in &keys[..i] {
                    let (a, b) = (output(key), output(prior));
                    expected +=
                        usize::from(a != b && (!axis || a / 16 == b / 16 || a % 16 == b % 16));
                }
            }
            let mut actual = 0;
            for f in forest::pairs(keys.clone(), &tags, axis) {
                if actual < 5 {
                    let w = Window {
                        forest: Some(f),
                        ..base.clone()
                    };
                    let cheap = p.score() as i32 + trees::floor(&p, &tags, &lives, &w).unwrap();
                    let mut g = w.prepare(&p).unwrap().graph(12).unwrap();
                    assert!(cheap <= g.base + g.pressure.lower((1 << g.nodes.len()) - 1, 0));
                    checked += 1;
                }
                actual += 1;
            }
            assert_eq!(actual, expected);
        }
    }
    assert!(checked > 10);
}

#[test]
fn pooled_costs_match_explicit_combinations_of_forests() {
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    let mut cases = 0;
    for first in (512..2400).step_by(23) {
        let base = window(first, first + 15);
        let mut groups = std::collections::BTreeMap::<u32, Vec<_>>::new();
        for f in forest::catalog(&p, &tags, &lives, &base, 8, 0, false) {
            let id = f.joins.first().map_or_else(|| f.exits[0][0], |r| r[0]);
            groups.entry(tags[id] >> 16).or_default().push(f);
        }
        let count = groups.values().map(|g| g.len() + 1).product::<usize>();
        if !(2..=36).contains(&count) {
            continue;
        }
        let mut options = vec![base.clone()];
        for group in groups.into_values() {
            let previous = options.clone();
            for w in previous {
                for f in &group {
                    let mut w = w.clone();
                    let plan = w.forest.get_or_insert(forest::Forest {
                        joins: Vec::new(),
                        exits: Vec::new(),
                    });
                    plan.joins.extend_from_slice(&f.joins);
                    plan.exits.extend_from_slice(&f.exits);
                    options.push(w);
                }
            }
        }
        assert_eq!(options.len(), count);
        let best = options
            .iter()
            .filter_map(|w| search(&p, w, exact()).unwrap().0)
            .map(|q| q.score())
            .min()
            .unwrap();
        let (q, report) = search(&p, &Window { pool: true, ..base }, exact()).unwrap();
        assert_eq!(q.unwrap().score(), best, "{first}, {report}");
        assert_eq!(report["discarded"], 0);
        cases += 1;
        if cases == 12 {
            break;
        }
    }
    assert!(cases >= 8);
}

#[test]
fn pooled_terms_can_change_the_two_crossing_labels() {
    let p = seed();
    let mut w = window(3511, 3534);
    let unchanged = search(&p, &w, exact()).unwrap().0.unwrap();
    assert_eq!(unchanged.score(), 62036);
    w.pool = true;
    let (q, r) = search(&p, &w, exact()).unwrap();
    assert_eq!(q.as_ref().unwrap().score(), 62035);
    assert_eq!(r["discarded"], 0);
    assert_eq!(r["lagged"], 0);
    let (stitched, _) = pack::search(&p, std::iter::once(w), exact()).unwrap();
    assert_eq!(q, stitched);
}

#[test]
fn pooled_crossing_terms_extend_the_choices_and_stitch_cleanly() {
    let p = seed();
    let tags = p.tags().unwrap();
    let lives = p.lives();
    assert!(spans(&p, &tags, &lives, 3514, 3529));
    let c = Limits {
        lag: 8,
        seed: 1639,
        ..exact()
    };
    let mut keys = Vec::new();
    for first in (512..p.tiers.len() - 15).step_by(13) {
        if !spans(&p, &tags, &lives, first, first + 15) {
            continue;
        }
        let mut w = Window {
            pool: true,
            ..window(first, first + 15)
        };
        let before = search(&p, &w, c).unwrap().0.unwrap();
        w.carry = 8;
        let (after, r) = search(&p, &w, c).unwrap();
        assert!(after.unwrap().score() <= before.score());
        assert!(!r["pool"]["carry"].as_array().unwrap().is_empty());
        keys.push(w);
        if keys.len() == 32 {
            break;
        }
    }
    assert!(keys.len() >= 4);
    let joined = |skip_screen| {
        pack::search_with_goal(
            &p,
            keys.clone().into_iter(),
            c,
            pack::Goal {
                shorter: false,
                skip_screen,
            },
        )
        .unwrap()
    };
    let q = joined(false);
    assert_eq!(q, joined(true));
    assert!(q.0.unwrap().verify().unwrap() <= p.score());
}

#[test]
fn pooled_required_term_receives_a_replacement_at_the_same_tier() {
    // At 3530, term 3128 (tier eight) meets term 3529 (tier one).
    // Forcing 3128 into the preceding addition instead of 3528
    // consumes the earlier value and exports two new values.
    let p = seed();
    let w = Window {
        pool: true,
        carry: 1,
        require_carry: true,
        ..window(3528, 3529)
    };
    let unforced = Window {
        require_carry: false,
        ..w.clone()
    };
    assert_eq!(
        search(&p, &unforced, exact()).unwrap().0.unwrap().score(),
        p.score()
    );
    assert!(search(
        &p,
        &w,
        Limits {
            budget: 6,
            ..exact()
        }
    )
    .unwrap()
    .0
    .is_none());
    let (q, r) = search(
        &p,
        &w,
        Limits {
            budget: 7,
            ..exact()
        },
    )
    .unwrap();
    let q = q.unwrap();
    assert_eq!(q.verify().unwrap(), p.score() + 7);
    assert_eq!(r["pool"]["carry"], json!([3128]));
    assert_eq!(r["pool"]["required"], true);
    assert!(r["pool"]["exits"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e[0] == 3128));
    let end = q.ops[3530 - N];
    assert!(end.a >= 3528 && end.b >= 3528);
    assert_eq!(q.tiers[end.a] + q.tiers[end.b], 9);
    assert_eq!(r["lagged"], 0);
    assert_eq!(r["discarded"], 0);
}
