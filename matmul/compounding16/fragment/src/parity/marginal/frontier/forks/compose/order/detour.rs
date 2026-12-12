//! Within one executed set and carrier state any retained path has
//! exactly the same continuations. A strictly more expensive prefix
//! can matter only if it improves the secondary objective. Any cost
//! excess above the entire final allowance already loses, even if
//! all future movements are free.
use super::{Counts, Frontier, Node, INF, UNSET};

fn prune(rows: &mut Vec<&mut Node>, slack: i32, work: &mut Counts) -> Result<(), String> {
    if rows.len() < 2 {
        rows.clear();
        return Ok(());
    }
    let first = &rows[0];
    let mut minimum = first.row.prices.clone();
    for r in &rows[1..] {
        if r.row.live != first.row.live || r.row.raw != first.row.raw || r.free != first.free {
            return Err("inconsistent live set across order rewards".into());
        }
        for (price, &v) in minimum.iter_mut().zip(&r.row.prices) {
            *price = (*price).min(v);
        }
    }
    let mut seen = vec![INF; minimum.len()];
    let mut kept = 0;
    for r in rows.iter_mut().rev() {
        let mut any = false;
        for (i, p) in r.row.prices.iter_mut().enumerate() {
            if *p == INF {
                continue;
            }
            if *p >= seen[i] || *p - minimum[i] > slack {
                *p = INF;
                r.row.path[i] = UNSET;
                work.discarded_prices += 1;
            } else {
                seen[i] = *p;
                any = true;
            }
        }
        kept += usize::from(any);
    }
    work.peak_ranks = work.peak_ranks.max(kept);
    rows.clear();
    Ok(())
}

pub(super) fn pareto(next: &mut Frontier, slack: usize, work: &mut Counts) -> Result<(), String> {
    let delta = i32::try_from(slack).map_err(|_| "order allowance too large")?;
    let mut last = None;
    let mut rows = vec![];
    for (&(bits, pending, debt, raw, layout, _rank), node) in next.iter_mut() {
        let key = (bits, pending, debt, raw, layout);
        if last != Some(key) {
            prune(&mut rows, delta, work)?;
            last = Some(key);
        }
        rows.push(node);
    }
    prune(&mut rows, delta, work)?;
    next.retain(|_, r| r.row.prices.iter().any(|&v| v != INF));
    Ok(())
}
