//! Independent small checks. Enumerate both permutations of two trees
//! and all temporally available alias choices. Use the actual allocator
//! on every resulting program, without the availability screen.
use super::*;

fn alternatives(run: &Run<'_, '_>, ss: &[Site], swap: usize) -> Vec<(usize, usize, Vec<usize>)> {
    let t = run.t;
    let mut out = vec![];
    for (i, dst) in ss.iter().enumerate() {
        let donor = &ss[i ^ swap];
        for (u, r) in dst.ports.iter().zip(&donor.ports) {
            let at = u.at;
            let name = t.tags[r.src] as usize % N;
            let choices = run.aliases[name]
                .iter()
                .copied()
                .filter(|&v| {
                    v < N + at
                        && at < t.lives[v].1 + run.c.align_gap
                        && (at != dst.at || v < N + donor.at)
                        && (v == r.src || t.lives[r.src].2 > 1)
                })
                .collect::<Vec<_>>();
            out.push((at, u.src, choices));
        }
    }
    out
}
fn evaluate(
    p: &Program,
    changes: &[(usize, usize, Vec<usize>)],
    mut id: usize,
    pair: [usize; 2],
) -> Option<i64> {
    let mut q = p.clone();
    for (at, old, choices) in changes {
        let v = choices[id % choices.len()];
        id /= choices.len();
        let o = &mut q.ops[*at];
        if o.code == Code::Copy {
            assert_eq!(o.a, *old);
            o.a = v;
            o.b = v;
        } else if o.a == *old {
            o.a = v;
        } else {
            assert_eq!(o.b, *old);
            o.b = v;
        }
    }
    let [a, b] = pair;
    if a != 0 {
        crate::assign::assign(&mut q, a, b, 0, 0).ok()?;
    }
    q.addresses().ok()?;
    Some(p.score() as i64 - q.verify().unwrap() as i64)
}

#[test]
fn contracted_bounds_cover_exhaustive_two_label_assignments() {
    let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
    let mut count = 0;
    for pair in [[0, 0], [1, 2], [3, 4]] {
        let c = Config {
            axis: 3,
            align: 2,
            align_gap: 32,
            align_cuts: 16,
            align_prune: 8,
            align_pool: pair,
            ..Config::default()
        };
        let mut t = Index::new(&p).unwrap();
        let [a, b] = pair;
        let dual = if a > 0 {
            for free in &mut t.free {
                free[a] += free[b];
            }
            Some(crate::pricing::Prices::new(&p, a, b))
        } else {
            None
        };
        let mut aliases = vec![vec![]; N];
        for (v, &tag) in t.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[tag as usize % N].push(v);
            }
        }
        let mut run = Run {
            t: &t,
            c: &c,
            aliases,
            prior: cut_prices::previous(&t),
            screen: Screen::new(&t, true),
            dual,
            counts: Counts::default(),
            best: None,
            best_move: Value::Null,
            target: 1,
            tie: 0,
        };
        let mut tested = 0;
        'groups: for (key, g) in sites(&t, &c) {
            for ss in g.windows(2) {
                let sets = [alternatives(&run, ss, 0), alternatives(&run, ss, 1)];
                let totals = sets.each_ref().map(|options| {
                    options
                        .iter()
                        .fold(1usize, |x, (_, _, v)| x.saturating_mul(v.len()))
                });
                if totals[0] > 64 || totals[1] == 0 || totals[1] > 64 {
                    continue;
                }
                run.counts = Counts::default();
                run.best = None;
                run.target = 1;
                run.tie = 0;
                run.group(key, ss).unwrap();
                let mut found = i64::MIN;
                for (options, total) in sets.iter().zip(totals) {
                    for id in 0..total {
                        count += 1;
                        if let Some(gain) = evaluate(&p, options, id, pair) {
                            found = found.max(gain);
                        }
                    }
                }
                assert!(found >= 0, "identity available");
                assert!(
                    found <= run.counts.max_bound,
                    "{found} exceeds bound for {key:?}"
                );
                if let Some(q) = &run.best {
                    assert!(q.saving as i64 <= found);
                }
                tested += 1;
                if tested >= 6 {
                    break 'groups;
                }
            }
        }
        assert!(tested >= 2, "{tested} viable groups");
    }
    assert!(count >= 24);
}
