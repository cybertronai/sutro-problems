//! Keep exact storage constraints at the local path cover. Relax other
//! cuts with their dual rents. A negative result is an invitation to
//! check the omitted constraints, never by itself an improvement.
use crate::model::Event;
use crate::{Bounds, Z};
use highs::RowProblem;
use serde_json::{json, Value};
use sutro16::{Code, Program};

pub fn capacity(
    db: &mut RowProblem,
    e: &[Event],
    base: &[i32],
    (lo, _): Bounds,
) -> Result<(), String> {
    let cut = lo + 1;
    let mut row = e
        .iter()
        .filter(|x| x.t <= cut)
        .map(|x| (x.col, x.delta))
        .collect::<Vec<_>>();
    row.sort_by_key(|x| x.0.index());
    row.dedup_by(|a, b| {
        let same = a.0.index() == b.0.index();
        if same {
            b.1 += a.1;
        }
        same
    });
    row.retain(|x| x.1 != 0.);
    if row.is_empty() {
        if base[cut] < 0 {
            return Err("unrepairable exterior overload".into());
        }
    } else {
        db.add_row(..=base[cut], row);
    }
    Ok(())
}

pub fn overloads(p: &Program) -> Value {
    let n = p.ops.len() + 1;
    let mut occ = vec![vec![0i32; n + 1]; Z];
    let mut rank = vec![0; n];
    for (i, op) in p.ops.iter().enumerate() {
        rank[i + 1] = rank[i] + usize::from(op.code == Code::Mul);
    }
    for (v, (a, b, _)) in p.lives().into_iter().enumerate() {
        let z = p.tiers[v];
        occ[z][a] += 1;
        occ[z][b] -= 1;
    }
    let mut runs = vec![];
    let mut cuts = 0;
    for (z, line) in occ.iter().enumerate().skip(1) {
        let mut excess = 1 - 2 * z as i32;
        let mut start = None;
        let mut peak = 0;
        for (t, &delta) in line.iter().enumerate() {
            excess += delta;
            if excess > 0 {
                start.get_or_insert(t);
                peak = peak.max(excess);
                cuts += 1;
            } else if let Some(first) = start.take() {
                runs.push((
                    z,
                    first,
                    t,
                    peak,
                    rank[first].max(1),
                    rank[t.min(n - 1)].max(1),
                ));
                peak = 0;
            }
        }
    }
    json!({"cuts":cuts,"runs":runs})
}
