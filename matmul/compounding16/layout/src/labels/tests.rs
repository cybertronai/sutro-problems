//! Tiny truth-table checks for the encoding. These tests avoid a Z3
//! dependency and do not open the search archive.
use super::formula::yes;
use super::partition::BASE;
use super::*;

/// Exhaust a small gate network with one concrete set of inputs.
/// Unit propagation fixes intermediate gate variables first.
fn witness(f: &Cnf, units: &[Lit]) -> Option<Vec<bool>> {
    let mut assignment = vec![None; f.n + 1];
    for &v in units {
        assignment[v.unsigned_abs() as usize] = Some(v > 0);
    }
    fn visit(f: &Cnf, mut a: Vec<Option<bool>>) -> Option<Vec<bool>> {
        loop {
            let mut changed = false;
            'clauses: for clause in &f.clauses {
                let mut missing = None;
                for &literal in clause {
                    match a[literal.unsigned_abs() as usize] {
                        Some(b) if b == (literal > 0) => continue 'clauses,
                        Some(_) => (),
                        None if missing.is_some() => continue 'clauses,
                        None => missing = Some(literal),
                    }
                }
                let unit = missing?;
                a[unit.unsigned_abs() as usize] = Some(unit > 0);
                changed = true;
            }
            if !changed {
                break;
            }
        }
        if let Some(i) = (1..a.len()).find(|&i| a[i].is_none()) {
            for b in [false, true] {
                a[i] = Some(b);
                if let Some(values) = visit(f, a.clone()) {
                    return Some(values);
                }
            }
            return None;
        }
        Some(a.into_iter().map(Option::unwrap_or_default).collect())
    }
    visit(f, assignment)
}

#[test]
fn cardinality_and_one_hot_truth_tables() {
    for size in [1, 3, 7, 9] {
        let mut f = Cnf::new();
        let vars = (0..size).map(|_| f.var()).collect::<Vec<_>>();
        let count = f.counts(&vars, 4);
        let mut exactly = Cnf::new();
        let copy = (0..size).map(|_| exactly.var()).collect::<Vec<_>>();
        exactly.one(&copy);
        for mask in 0u32..1 << size {
            let forced = vars
                .iter()
                .enumerate()
                .map(|(i, &v)| if mask >> i & 1 == 1 { v } else { -v })
                .collect::<Vec<_>>();
            let model = witness(&f, &forced).unwrap();
            let n = mask.count_ones() as usize;
            for (i, &v) in count.iter().enumerate() {
                assert_eq!(yes(&model, v), n > i);
            }
            assert_eq!(witness(&exactly, &forced).is_some(), n == 1);
        }
    }
}

#[test]
fn stock_counts_multiple_aliases_and_vacancies() {
    let mut f = Cnf::new();
    let mut stock = Stock::default();
    let x = f.color(2, true);
    let y = f.color(2, true);
    stock.push(&x, &mut f);
    stock.push(&y, &mut f);
    let before = stock.clone();
    let removed = f.color(2, true);
    stock.pop(&removed, &mut f);
    for (a, &xbit) in x.iter().enumerate() {
        for (b, &ybit) in y.iter().enumerate() {
            for (c, &gone) in removed.iter().enumerate() {
                let model = witness(&f, &[xbit, ybit, gone]);
                assert_eq!(model.is_some(), c == a || c == b);
                if let Some(values) = model {
                    for j in 0..3 {
                        assert_eq!(yes(&values, before.0[1][j]), j == a && j == b);
                        assert_eq!(
                            yes(&values, stock.first(j)),
                            j == if c == a { b } else { a }
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn repeated_charges_respect_the_total_debt() {
    // Serve two reads originally priced at two each. A cheaper
    // occurrence permits one unit of debt in neutral mode only.
    for debt in 0..3 {
        for neutral in [false, true] {
            let mut f = Cnf::new();
            let mut slots = vec![Stock::default(); TIERS];
            for (tier, color) in [(1, 0), (3, 1)] {
                let mut y = [F; 3];
                y[color] = T;
                slots[tier].push(&y, &mut f)
            }
            let mut ledger = Ledger {
                debt,
                ..Default::default()
            };
            let a = f.color(2, true);
            let b = f.color(2, true);
            ledger.charge(&mut f, &slots, &a, 2);
            ledger.charge(&mut f, &slots, &b, 2);
            ledger.constrain(&mut f, neutral);
            for (i, x) in [1usize, 3, 0].into_iter().enumerate() {
                for (j, y) in [1usize, 3, 0].into_iter().enumerate() {
                    let cost = x.saturating_sub(2) + y.saturating_sub(2);
                    let ok = cost <= debt && x + y + usize::from(!neutral) <= 4;
                    assert_eq!(witness(&f, &[a[i], b[j]]).is_some(), ok);
                }
            }
        }
    }
}

#[test]
fn product_classes_project_to_both_inputs_and_the_output() {
    for shape in [0, 8, 88, 708, 788] {
        let bins = Bins::new(Partition::pairs(shape, 13064056694815268185).unwrap());
        for v in BASE..BASE + 4096 {
            for role in 0..3 {
                let input = Bins::point(v, role);
                let mut projected = bins
                    .list(v)
                    .iter()
                    .map(|&x| Bins::point(x, role))
                    .collect::<Vec<_>>();
                projected.sort_unstable();
                projected.dedup();
                assert_eq!(projected, bins.list(input));
            }
        }
    }
    assert!(Partition::pairs(888, 0).is_err());
    assert!(Partition::sets([u16::MAX; 3]).is_err());
}

#[test]
fn singleton_model_reconstructs_the_complete_bundled_seed() {
    let ir = include_str!("../../../seeds/best_62036.ir");
    let p = Program::parse(ir).unwrap();
    let opts = Limits {
        neutral: true,
        ..Default::default()
    };
    let singleton = Partition::sets([0, 0, 0]).unwrap();
    let model = Model::new(&p, singleton, opts).unwrap();
    let solution = witness(&model.f, &[]).unwrap();
    let (q, report) = model.emit(&solution).unwrap();
    assert_eq!(q.verify().unwrap(), 62036);
    assert_eq!(report["diff"], json!([0, 0, 0]));
    assert_eq!(q.emit().unwrap(), p.emit().unwrap());
    let strict = Model::new(&p, singleton, Limits::default()).unwrap();
    assert!(witness(&strict.f, &[]).is_none());
}
