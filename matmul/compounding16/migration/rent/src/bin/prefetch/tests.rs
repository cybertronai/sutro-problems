use super::model::{bits, Index, Problem};
use super::solve::{solve, Stats};
use super::*;
use std::collections::{BTreeMap, VecDeque};

fn example() -> Program {
    Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap()
}
fn compute(p: &Program, m: &Problem, c: &Config) -> Program {
    let mut stats = Stats::default();
    let answer = solve(m, c, &mut stats).unwrap();
    assert_eq!(
        stats.skipped + stats.clipped + stats.limited,
        0,
        "{stats:?}"
    );
    let q = answer.apply(p, m).unwrap();
    assert_eq!(
        Program::parse(&q.emit().unwrap())
            .unwrap()
            .verify()
            .unwrap(),
        q.score()
    );
    q
}
type Table = BTreeMap<u128, i32>;
fn relax(map: &mut Table, m: u128, cost: i32) -> bool {
    if map.get(&m).is_some_and(|&prior| prior <= cost) {
        false
    } else {
        map.insert(m, cost);
        true
    }
}

/// Independent forward enumeration. All present aliases are allowed to
/// retire at any gap. A copy can retain or consume its source. We permit
/// transfers to every unoccupied tier, including relatively dear ones.
fn forward(t: &Index<'_>, m: &Problem) -> i32 {
    let fixed = m.groups.iter().fold(0, |acc, g| acc | g.fixed);
    let capacity = |cut: usize| {
        let mut free = t.free[cut];
        for &id in &m.names {
            for &v in &t.aliases[id] {
                let (s, e, _) = t.lives[v];
                if s <= cut && cut < e && (m.launch || !(s <= m.lo && m.hi < e)) {
                    free[t.p.tiers[v]] += 1
                }
            }
        }
        move |live: u128| (1..Z).all(|z| (live & m.slot_mask[z]).count_ones() as i16 <= free[z])
    };
    let close = |set: &mut Table, cut: usize| {
        let fits = capacity(cut);
        let mut pending = set.keys().copied().collect::<VecDeque<_>>();
        while let Some(live) = pending.pop_front() {
            let cost = set[&live];
            for x in bits(live | fixed) {
                let drop = live & !(1u128 << x);
                if relax(set, drop, cost) {
                    pending.push_back(drop)
                }
                let fee = cost + m.tier[x] as i32;
                if fee > m.baseline {
                    continue;
                }
                for y in bits(m.groups[m.location[x] as usize].mask & !(live | fixed)) {
                    for prev in [drop, live] {
                        let next = prev | (1u128 << y);
                        if fits(next) && relax(set, next, fee) {
                            pending.push_back(next)
                        }
                    }
                }
            }
        }
    };
    let mut state = Table::new();
    if m.launch {
        let fits = capacity(m.lo);
        state.insert(0, 0);
        for g in &m.groups[..m.names.len()] {
            let prev = std::mem::take(&mut state);
            for &mask in prev.keys() {
                for j in bits(g.input) {
                    let x = mask | (1u128 << j);
                    if fits(x) {
                        state.insert(x, 0);
                    }
                }
            }
        }
    } else {
        state.insert(m.inputs & !fixed, 0);
    }
    close(&mut state, m.lo);
    for step in m.units.iter().flat_map(|u| &u.steps) {
        let o = t.p.ops[step.old];
        let mut next = Table::new();
        let fits = capacity(step.old + 1);
        for (&live, &cost) in &state {
            let mut price = cost;
            if o.code == Code::Mul {
                for v in [o.a, o.b] {
                    let id = t.tags[v] as usize % N;
                    if let Some(g) = m.names.iter().position(|&x| x == id) {
                        price += bits((live | fixed) & m.groups[g].mask)
                            .map(|i| m.tier[i] as i32)
                            .min()
                            .unwrap_or(10000)
                    }
                }
            }
            if price > m.baseline {
                continue;
            }
            let mut mask = live;
            loop {
                if fits(mask) {
                    relax(&mut next, mask, price);
                }
                if mask == 0 {
                    break;
                }
                mask = (mask - 1) & live;
            }
        }
        state = next;
        close(&mut state, step.old + 1);
    }
    state[&m.ending]
}
#[test]
fn reverse_and_forward_agree() {
    let p = example();
    let t = Index::new(&p).unwrap();
    let c = Config {
        local: 0,
        width: 40000,
        tiers: 2,
        ..Default::default()
    };
    let mut scopes = 0;
    for j in (0..4000).step_by(103) {
        let lo = t.products[j].saturating_sub(2);
        let hi = t.products[j + 4] + 1;
        let op = p.ops[t.products[j + 2]];
        let pair = [op.a, op.b].map(|v| t.tags[v] as usize % N);
        for n in 1..=2 {
            let Some(m) = Problem::build(&t, &c, lo, hi, &pair[..n], None) else {
                continue;
            };
            if m.raw.count_ones() > 10 {
                continue;
            }
            let q = compute(&p, &m, &c);
            assert_eq!(
                m.baseline + q.score() as i32 - p.score() as i32,
                forward(&t, &m),
                "cuts {lo}..{hi}"
            );
            scopes += 1;
        }
    }
    assert!(scopes >= 70);
}
#[test]
fn every_returned_order_and_partial_assignment_is_physical() {
    let p = example();
    let t = Index::new(&p).unwrap();
    let c = Config {
        width: 4096,
        paths: 4096,
        tiers: 3,
        local: 3,
        dots: 2,
        relay: 2,
        length: 2,
        drift: 2,
        ..Default::default()
    };
    let mut paid = 0;
    for j in (7..4050).step_by(143) {
        let lo = t.products[j];
        let hi = t.products[j + 4] + 1;
        let name = t.tags[p.ops[lo].a] as usize % N;
        let m = Problem::build(&t, &c, lo, hi, &[name], None).unwrap();
        let q = compute(&p, &m, &c);
        let force = Config {
            mode: 1,
            ..c.clone()
        };
        let r = compute(&p, &m, &force);
        assert_eq!(q.score(), r.score());
        assert!(q.score() <= p.score());
        paid += m.removed;
    }
    assert!(paid > 0);
}
#[test]
fn parser_rejects_malformed_scopes() {
    for s in [
        "--parent a --movers 13",
        "--parent a --span 65",
        "--parent a --symbols 512",
        "--parent a --cuts 120 118",
        "--parent a --plant 5 550 1",
        "--parent a --relay 3 --dots 2",
        "--parent a --risk 3 --debt 2",
        "--parent a --share 1",
        "--parent a --repair 3",
        "--ir x --submit",
        "--parent x --pin 1 4",
        "--parent x --provisional bad.json",
        "--parent x --permit 4 c --resolve 1 --pin 1 7 --zone 2 3",
        "--parent x --inverse f --bank 0,1",
        "--parent x --inverse f --bank 2 --rounds 2",
    ] {
        assert!(
            parse(s.split_whitespace().map(str::to_owned)).is_err(),
            "{s}"
        )
    }
}

#[test]
fn extended_transfers_match_forward_and_permute_the_core_only() {
    let p = example();
    let t = Index::new(&p).unwrap();
    let mut scans = 0;
    for j in (20..4000).step_by(221) {
        let lo = t.products[j];
        let hi = t.products[j + 4];
        let name = t.tags[p.ops[lo].b] as usize % N;
        let mut c = Config {
            local: 0,
            tiers: 2,
            width: 4096,
            paths: 4096,
            reach: 90,
            ..Default::default()
        };
        let m = Problem::build(&t, &c, lo, hi, &[name], None).unwrap();
        assert_eq!(m.pinned.count_ones(), 2);
        let q = compute(&p, &m, &c);
        assert_eq!(
            m.baseline + q.score() as i32 - p.score() as i32,
            forward(&t, &m)
        );
        c.drift = 2;
        c.local = 2;
        c.dots = 1;
        c.relay = 1;
        c.mode = 1024;
        let m = Problem::build(&t, &c, lo, hi, &[name], None).unwrap();
        let r = compute(&p, &m, &c);
        assert!(r.score() <= p.score());
        let products = |q: &Program| {
            let tags = q.tags().unwrap();
            q.ops
                .iter()
                .enumerate()
                .filter(|(_, o)| o.code == Code::Mul)
                .map(|(i, _)| tags[N + i])
                .collect::<Vec<_>>()
        };
        let old = products(&p);
        let new = products(&r);
        assert_eq!(&old[..j], &new[..j]);
        assert_eq!(&old[j + 4..], &new[j + 4..]);
        scans += 1;
    }
    assert!(scans > 16);
}

#[test]
fn anchored_transfers_cover_the_unexpanded_forests() {
    let p = example();
    let t = Index::new(&p).unwrap();
    let mut anchors = [0usize; 2];
    for j in (20..4000).step_by(113) {
        let lo = t.products[j];
        let hi = t.products[j + 4];
        let name = t.tags[p.ops[lo].b] as usize % N;
        let mut c = Config {
            local: 3,
            tiers: 2,
            width: 4096,
            paths: 4096,
            dots: 2,
            relay: 2,
            length: 2,
            drift: 2,
            mode: 16384,
            ..Default::default()
        };
        let m = Problem::build(&t, &c, lo, hi, &[name], None).unwrap();
        let q = compute(&p, &m, &c);
        c.reach = 90;
        let m = Problem::build(&t, &c, lo, hi, &[name], None).unwrap();
        for step in m.units.iter().flat_map(|u| &u.steps) {
            anchors[0] += usize::from(step.gate.is_some());
            anchors[1] += step
                .beta
                .iter()
                .filter(|x| matches!(x, model::Read::Gate(_)))
                .count();
        }
        let r = compute(&p, &m, &c);
        assert!(r.score() <= q.score());
    }
    assert!(anchors.iter().all(|&x| x > 5), "{anchors:?}");
}

#[test]
fn free_start_tiers_match_independent_forward_paths() {
    let p = example();
    let t = Index::new(&p).unwrap();
    let c = Config {
        launch: 5,
        local: 0,
        tiers: 2,
        width: 65536,
        paths: 1,
        ..Default::default()
    };
    let mut scans = 0;
    for &at in &t.products[..8] {
        let op = p.ops[at];
        let pair = [op.a, op.b].map(|v| t.tags[v] as usize % N);
        let m = Problem::build(&t, &c, 0, at + 1, &pair, None).unwrap();
        if m.raw.count_ones() > 10 {
            continue;
        }
        let q = compute(&p, &m, &c);
        assert!(q.score() <= p.score());
        assert_eq!(
            m.baseline + q.score() as i32 - p.score() as i32,
            forward(&t, &m)
        );
        scans += 1;
    }
    assert!(scans > 0);
}
#[test]
fn free_final_tiers_are_materialized_on_terminal_reads() {
    let p = example();
    let t = Index::new(&p).unwrap();
    let mut c = Config {
        local: 2,
        tiers: 2,
        width: 15000,
        paths: 3000,
        dots: 2,
        drift: 2,
        length: 2,
        ..Default::default()
    };
    let start = t.products[4093];
    let x = t.tags[p.ops[start].b] as usize % N;
    let m = Problem::build(&t, &c, start, p.ops.len(), &[x], None).unwrap();
    let q = compute(&p, &m, &c);
    c.dock = 25;
    let m = Problem::build(&t, &c, start, p.ops.len(), &[x], None).unwrap();
    assert!(!m.dock.is_empty());
    let r = compute(&p, &m, &c);
    assert!(r.score() <= q.score());
}

#[test]
fn remote_packets_cross_the_actual_intervening_products() {
    let p = example();
    let t = Index::new(&p).unwrap();
    let products = |q: &Program| {
        let tags = q.tags().unwrap();
        q.ops
            .iter()
            .enumerate()
            .filter(|(_, o)| o.code == Code::Mul)
            .map(|(i, _)| tags[N + i])
            .collect::<Vec<_>>()
    };
    let before = products(&p);
    let mut cases = 0;
    for rank in (8..4000).step_by(71) {
        let size = 3;
        let a = rank + size;
        let b = a + 3 + rank % 11;
        let end = b + size;
        let mut c = Config {
            local: 3,
            tiers: 3,
            width: 300,
            paths: 160,
            dots: 2,
            drift: 4,
            length: 2,
            mode: 1024 | 16384,
            reach: 12,
            debt: 3,
            cross: true,
            floating: true,
            seam: Some([t.products[a], t.products[b]]),
            ..Default::default()
        };
        let name = t.tags[p.ops[t.products[rank + 1]].a] as usize % N;
        let m = Problem::build(&t, &c, t.products[rank], t.products[end], &[name], None).unwrap();
        let Some(x) = solve(&m, &c, &mut Stats::default()) else {
            continue;
        };
        let q = x.apply(&p, &m).unwrap();
        let after = products(&q);
        let at = after.iter().position(|&x| x == before[a]).unwrap();
        assert_eq!(&after[at..at + b - a], &before[a..b]);
        let right = before[rank..a]
            .iter()
            .filter(|v| after[at + b - a..].contains(v))
            .count();
        let left = before[b..end]
            .iter()
            .filter(|v| after[..at].contains(v))
            .count();
        assert!(right + left > 0);
        assert_eq!(x.crossed as usize, right + left);
        c.mode |= 65536;
        assert!(solve(&m, &c, &mut Stats::default()).is_none());
        cases += 1;
    }
    assert!(cases > 2, "only {cases} accepted remote moves");
}
