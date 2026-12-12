use crate::{sweep, timeline::Timeline, Config, Stats};
use sutro16::{Code, Program};

fn seed() -> Program {
    let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
    assert_eq!(p.verify().unwrap(), 62036);
    p
}

#[test]
fn unchanged_dense_and_split_ticks() {
    let p = seed();
    for step in [1, 2, 3] {
        let line = Timeline::new(p.clone(), step);
        let mut stats = Stats::default();
        assert_eq!(line.emit(&mut stats), p);
        assert!(stats.anchors.is_empty());
    }
}

#[test]
fn gather_targets_a_nearby_use_before_the_consumer() {
    let line = Timeline::new(seed(), 6);
    let cfg = Config {
        direction: "gather".into(),
        width: 9,
        resolution: 3,
        ..Default::default()
    };
    let offers = line.offers(&cfg);
    assert!(offers.len() > 1000);
    assert!(offers.windows(2).all(|pair| pair[0] < pair[1]));
    for (tick, at) in offers {
        let op = line.p.ops[tick - 1];
        assert_eq!(op.code, Code::Mul);
        assert!(at < line.lives[511 + tick].1 * line.step);
        assert!(at.abs_diff(line.times[tick]) > cfg.resolution);
        assert!([op.a, op.b].iter().any(|&v| {
            line.ports[line.owner[v]].iter().any(|&(u, _)| {
                u != tick
                    && u.abs_diff(tick) <= cfg.width
                    && at.abs_diff(line.times[u]) == cfg.resolution
            })
        }));
    }
}

fn graph(p: &Program) -> Vec<u64> {
    // Ordered expression digest independent of operation times and copy count.
    let mut ids: Vec<u64> = (1..=512).collect();
    for op in &p.ops {
        let a = ids[op.a];
        let b = ids[op.b];
        ids.push(match op.code {
            Code::Copy => a,
            Code::Mul => a * 1024 + b,
            Code::Add => a.wrapping_mul(13835058055282163731).rotate_left(21) ^ b,
        });
    }
    p.outputs.iter().map(|&v| ids[v]).collect()
}

#[test]
fn all_movements_roundtrip() {
    let p = seed();
    let expected = graph(&p);
    for (j, direction) in [
        "end",
        "earlier",
        "later",
        "both",
        "fold",
        "raw",
        "tight",
        "stretch",
        "slide",
        "share",
        "chain",
        "forest",
        "trees",
        "legacy",
        "graft",
        "bridge",
        "local",
        "support",
        "swap",
        "trade",
        "update",
        "shared-update",
        "gather",
    ]
    .into_iter()
    .enumerate()
    {
        let cfg = Config {
            direction: direction.into(),
            seed: 503 + j as u64,
            count: 48,
            neutral: 1.,
            ..Default::default()
        };
        let (q, stats) = sweep(p.clone(), &cfg);
        assert_eq!(q.verify().unwrap() as i32, 62036 - stats.gain);
        assert_eq!(graph(&q), expected, "{direction}");
        assert_eq!(
            Program::parse(&q.emit().unwrap()).unwrap(),
            q,
            "{direction}"
        );
        assert!(stats
            .anchors
            .iter()
            .all(|&a| (512..q.tiers.len()).contains(&a)));
        assert!(stats.tested > 0, "{direction}");
    }
}

#[test]
fn repeated_companions_preserve_temporal_order() {
    let mut p = seed();
    let expected = graph(&p);
    for (j, (direction, resolver, kind, n)) in [
        ("end", "serial", "raw", 1),
        ("earlier", "cbs", "short", 2),
        ("later", "blend", "mixed", 2),
        ("swap", "serial", "cheap", 1),
        ("tight", "blend", "chain", 1),
        ("trade", "cbs", "terms", 2),
        ("update", "serial", "mixed", 2),
        ("shared-update", "blend", "short", 1),
        ("end", "color", "short", 3),
        ("end", "color", "band", 4),
        ("end", "pin", "band", 5),
        ("gather", "pin", "band", 3),
        ("trade", "pin", "terms", 2),
        ("trade", "color", "terms", 2),
        ("shared-update", "color", "short", 2),
    ]
    .into_iter()
    .enumerate()
    {
        let cfg = Config {
            direction: direction.into(),
            resolver: resolver.into(),
            kind: kind.into(),
            blockers: n,
            seed: 710 + j as u64,
            count: 64,
            limit: 8,
            neutral: 1.,
            spend: 1,
            ..Default::default()
        };
        let current = p.score() as i32;
        let (q, stats) = sweep(p, &cfg);
        assert!(stats.tested > 0);
        assert_eq!(current - stats.gain, q.verify().unwrap() as i32);
        assert_eq!(graph(&q), expected);
        p = Program::parse(&q.emit().unwrap()).unwrap();
    }
}
