//! Neutral perturbations chosen by how far the products move. Product
//! identities come directly from the raw matrix coordinates, independently
//! of the changed storage and reduction tree.
use crate::{native::Patch, rng::Rng};
use std::collections::BTreeSet;
use sutro16::{Code, Program};

fn key(x: usize, y: usize) -> usize {
    let a = x.min(y);
    let b = x.max(y);
    debug_assert!(a < 256 && (256..512).contains(&b));
    debug_assert_eq!(a % 16, (b - 256) / 16);
    16 * a + b % 16
}
fn block(k: usize) -> usize {
    (k / 32) % 8
}
fn inputs(k: usize) -> [usize; 2] {
    [k / 16, 256 + k % 256]
}

// Each raw input is used in 16 products. Product ranks ignore all copied
// values and additions, so adjacent disjoint edits preserve the coordinates.
struct RawOrder {
    rank: Vec<usize>,
    uses: Vec<Vec<usize>>,
}

impl RawOrder {
    fn new(trace: &[(usize, usize)]) -> Self {
        let mut rank = vec![0; 4096];
        let mut uses = (0..512).map(|_| Vec::with_capacity(16)).collect::<Vec<_>>();
        for (i, &(k, _)) in trace.iter().enumerate() {
            rank[k] = i;
            for v in inputs(k) {
                uses[v].push(i);
            }
        }
        Self { rank, uses }
    }

    // Measure positive reductions in reuse distance across the patch
    // boundaries. A gap larger than sixteen products is outside the usual
    // footprint of a repair, so only its last sixteen ranks are charged.
    fn reduction(&self, before: &[usize], after: &[usize]) -> usize {
        let Some(&first) = before.first() else {
            return 0;
        };
        let start = self.rank[first];
        let stop = start + before.len();
        let mut seen = [false; 512];
        let mut total = 0;
        for v in before.iter().copied().flat_map(inputs) {
            if std::mem::replace(&mut seen[v], true) {
                continue;
            }
            let uses = &self.uses[v];
            let left = uses.partition_point(|&i| i < start);
            let right = uses.partition_point(|&i| i < stop);
            let is_use = |&k: &usize| inputs(k).contains(&v);
            if left > 0 {
                let old = uses[left] - uses[left - 1];
                let new = start + after.iter().position(is_use).unwrap() - uses[left - 1];
                total += old.min(16).saturating_sub(new);
            }
            if right < uses.len() {
                let old = uses[right] - uses[right - 1];
                let new = uses[right] - (start + after.iter().rposition(is_use).unwrap());
                total += old.min(16).saturating_sub(new);
            }
        }
        total
    }
}
fn fees(p: &Program, raw: &[usize], x: usize, y: usize) -> [usize; 2] {
    if raw[x] < 256 {
        [p.tiers[x], p.tiers[y]]
    } else {
        [p.tiers[y], p.tiers[x]]
    }
}
fn roots(p: &Program) -> Vec<usize> {
    let mut roots = (0..p.tiers.len()).collect::<Vec<_>>();
    for (i, op) in p.ops.iter().enumerate() {
        if op.code == Code::Copy {
            roots[i + 512] = roots[op.a];
        }
    }
    roots
}

fn products(p: &Program) -> Vec<(usize, usize)> {
    let raw = roots(p);
    p.ops
        .iter()
        .enumerate()
        .filter(|(_, op)| op.code == Code::Mul)
        .map(|(i, op)| (key(raw[op.a], raw[op.b]), i + 512))
        .collect()
}

pub(super) fn charges(p: &Program) -> Vec<[usize; 2]> {
    let raw = roots(p);
    let mut bill = vec![[0; 2]; 4096];
    for op in &p.ops {
        if op.code == Code::Mul {
            bill[key(raw[op.a], raw[op.b])] = fees(p, &raw, op.a, op.b);
        }
    }
    bill
}

fn movement(p: &Program, raw: &[usize], q: &Patch, kind: &str, order: Option<&RawOrder>) -> i64 {
    let before = p.ops[q.lo - 512..q.hi - 512]
        .iter()
        .filter(|op| op.code == Code::Mul)
        .map(|op| key(raw[op.a], raw[op.b]))
        .collect::<Vec<_>>();
    let n = raw.len();
    let mut temp = [usize::MAX; 512];
    let mut after = Vec::with_capacity(before.len());
    let mut repriced = Vec::new();
    for &[dest, opcode, x, y, _] in &q.ops {
        let resolve = |v: usize| if v < n { raw[v] } else { temp[(v - n) % 512] };
        if opcode == 0 && dest as usize >= n {
            temp[(dest as usize - n) % 512] = resolve(x as usize);
        } else if opcode == 1 {
            after.push(key(resolve(x as usize), resolve(y as usize)));
            if kind == "fees" {
                let price = |v: i32| -> usize {
                    if (v as usize) < q.lo {
                        q.incoming
                            .iter()
                            .find(|(i, _)| *i == v as usize)
                            .map(|x| x.1)
                            .unwrap_or(p.tiers[v as usize])
                    } else {
                        q.ops
                            .iter()
                            .find(|op| op[0] == v)
                            .expect("missing input copy")[4] as usize
                    }
                };
                repriced.push(if resolve(x as usize) < 256 {
                    [price(x), price(y)]
                } else {
                    [price(y), price(x)]
                });
            }
        }
    }
    debug_assert_eq!(before.len(), after.len());
    if let Some(order) = order {
        return order.reduction(&before, &after) as i64;
    }
    let mut changed = 0;
    let mut pairs = 0;
    let mut shifts = 0;
    let mut crossings = 0;
    let mut bill = 0;
    let mut edges = 0;
    for (j, &k) in after.iter().enumerate() {
        let i = before
            .iter()
            .position(|&x| x == k)
            .expect("product not in parent window");
        if kind == "fees" {
            let old = p.ops[q.lo - 512..q.hi - 512]
                .iter()
                .filter(|op| op.code == Code::Mul)
                .nth(i)
                .unwrap();
            let previous = fees(p, raw, old.a, old.b);
            for (a, b) in previous.into_iter().zip(repriced[j]) {
                bill += a.abs_diff(b) + usize::from(a != b);
            }
        }
        if kind == "edges" {
            let left = if j == 0 { None } else { Some(after[j - 1]) };
            let old = if i == 0 { None } else { Some(before[i - 1]) };
            if left != old {
                edges += 3 + usize::from(left.is_none() || old.is_none());
            }
        }
        if i == j {
            continue;
        }
        changed += 1;
        shifts += j.abs_diff(i);
        pairs += usize::from(block(k) != block(before[j]));
        if j < i {
            crossings += before[j..i]
                .iter()
                .filter(|&&other| block(other) != block(k))
                .count();
        }
    }
    let distance = match kind {
        "pairs" => 16 * pairs + 5 * crossings,
        "order" | "dense" => 2 * changed + shifts,
        "fees" => bill,
        "edges" => edges,
        "boundary" => {
            2 * q.incoming.len()
                + q.ops
                    .iter()
                    .filter(|op| (op[0] as usize) < n && op[4] as usize != p.tiers[op[0] as usize])
                    .count()
        }
        _ => 4 * changed + shifts + 11 * pairs + 5 * crossings,
    };
    distance as i64
}

pub(super) fn select<'a>(
    p: &Program,
    offers: &'a [Patch],
    plan: &super::Plan,
    rng: &mut Rng,
    points: &[Vec<usize>],
) -> Vec<&'a Patch> {
    let raw = roots(p);
    let order = (plan.kind == "cluster").then(|| RawOrder::new(&products(p)));
    let mut ranked = Vec::new();
    let limit = plan.limit;
    for q in offers {
        if q.saved() == 0 && plan.uphill_only {
            continue;
        }
        let movement = if plan.kind == "remote" {
            // Count faraway endpoints and favor the requested flow tiers
            // so that long-lived replacements meet a different assignment.
            let mut weight = 1;
            if let Some((lo, hi, _)) = plan.flow {
                let affected = |v: usize, tier: usize| {
                    v < p.tiers.len()
                        && p.tiers[v] != tier
                        && ((lo..=hi).contains(&p.tiers[v]) || (lo..=hi).contains(&tier))
                };
                weight += q.incoming.iter().filter(|&&(v, k)| affected(v, k)).count();
                weight += q
                    .ops
                    .iter()
                    .filter(|op| affected(op[0] as usize, op[4] as usize))
                    .count();
            }
            (weight * points[q.lo].len()) as i64
        } else {
            movement(p, &raw, q, &plan.kind, order.as_ref())
        };
        if q.saved() <= 0 && movement == 0 {
            continue;
        }
        let score = i64::from(q.saved().max(0)) * 1_000_000_000_000
            + movement * (30 + rng.below(171) as i64) / (1 + i64::from((-q.saved()).max(0)));
        ranked.push((q, score));
    }
    ranked.sort_by_key(|(q, _)| q.hi);
    // Weighted interval packing. The optional count limit is applied
    // afterwards, keeping the strongest disjoint changes and strict gains.
    let mut best = vec![0; ranked.len() + 1];
    let mut prev = vec![None; ranked.len()];
    for (i, (q, w)) in ranked.iter().enumerate() {
        let j = ranked[..i].partition_point(|(x, _)| x.hi <= q.lo);
        let score = best[j] + w;
        best[i + 1] = best[i].max(score);
        if score > best[i] {
            prev[i] = Some(j);
        }
    }
    let mut chosen = Vec::new();
    let mut i = ranked.len();
    while i > 0 {
        i -= 1;
        if let Some(j) = prev[i] {
            chosen.push(ranked[i]);
            i = j;
        }
    }
    if limit > 0 {
        chosen.sort_by_key(|(_, s)| -*s);
        let gains = chosen.iter().take_while(|(q, _)| q.saved() > 0).count();
        chosen.truncate(gains.saturating_add(limit));
    }
    chosen.sort_by_key(|(q, _)| q.lo);
    chosen.into_iter().map(|(q, _)| q).collect()
}

// The repaired trace can gain or lose copies. Preserve exact product
// identities while comparing predecessor and successor changes.
pub(super) fn anchors(p: &Program, q: &Program, kind: &str) -> (BTreeSet<usize>, usize, usize) {
    let before = products(p);
    let after = products(q);
    let mut anchors = BTreeSet::new();
    let mut changed = 0;
    let mut pairs = 0;
    for ((x, _), (y, t)) in before.iter().zip(&after) {
        if x != y {
            changed += 1;
            let cross = block(*x) != block(*y);
            pairs += usize::from(cross);
            if !matches!(kind, "fees" | "edges" | "cluster") && (kind != "pairs" || cross) {
                anchors.insert(*t);
            }
        }
    }
    if kind == "cluster" {
        let old = RawOrder::new(&before);
        let new = RawOrder::new(&after);
        for (old, new) in old.uses.iter().zip(new.uses) {
            for (prev, curr) in old.windows(2).zip(new.windows(2)) {
                if curr[1] - curr[0] < (prev[1] - prev[0]).min(16) {
                    anchors.insert(after[curr[0]].1);
                    anchors.insert(after[curr[1]].1);
                }
            }
        }
    }
    if kind == "fees" {
        let child = roots(q);
        let charges = charges(p);
        for &(k, t) in &after {
            let op = q.ops[t - 512];
            if charges[k] != fees(q, &child, op.a, op.b) {
                anchors.insert(t);
            }
        }
    }
    if kind == "edges" {
        let mut previous = [usize::MAX; 4096];
        for pair in before.windows(2) {
            previous[pair[1].0] = pair[0].0;
        }
        for pair in after.windows(2) {
            if previous[pair[1].0] != pair[0].0 {
                anchors.insert(pair[0].1);
                anchors.insert(pair[1].1);
            }
        }
    }
    (anchors, changed, pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{native, pack};

    #[test]
    fn neutral_changes_match_emitted_product_identities() {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let windows = (530..4100)
            .step_by(13)
            .map(|i| (i, i + 18))
            .collect::<Vec<_>>();
        let cfg = native::Settings {
            budget: 20000,
            extra: 0,
            jitter: 2,
            seed: 217,
            policy: super::super::UP.replace("SPAN", "15"),
        };
        let (offers, _) = native::search(&p, &windows, &cfg, 1).unwrap();
        let raw = roots(&p);
        let mut counts = [0usize; 5];
        for q in offers.iter().filter(|q| q.saved() == 0).take(100) {
            let changed = ["order", "pairs", "fees", "edges", "boundary"]
                .map(|kind| movement(&p, &raw, q, kind, None) > 0);
            let (new, _) = pack::compatible(&p, vec![q]).unwrap();
            let child = &new.program;
            let (charged, n, paired) = anchors(&p, child, "fees");
            assert_eq!(n > 0, changed[0]);
            assert_eq!(paired > 0, changed[1]);
            assert_eq!(!anchors(&p, child, "edges").0.is_empty(), changed[3]);
            if changed[2] {
                assert!(!charged.is_empty());
            }
            for (counter, change) in counts.iter_mut().zip(changed) {
                *counter += usize::from(change);
            }
        }
        assert!(counts[0] > 10 && counts[2] > 0 && counts[3] > 10 && counts[4] > 0);
    }

    #[test]
    fn shorter_across_both_patch_boundaries() {
        // The middle two products can be swapped to cluster reads of
        // rows 0 and 1 while leaving all right input identities unique.
        let trace = [(0, 512), (257, 513), (2, 514), (259, 515)];
        let order = RawOrder::new(&trace);
        assert_eq!(order.reduction(&[257, 2], &[2, 257]), 2);
        assert_eq!(order.reduction(&[257, 2], &[257, 2]), 0);
        let reverse = [(0, 512), (2, 513), (257, 514), (259, 515)];
        assert_eq!(RawOrder::new(&reverse).reduction(&[2, 257], &[257, 2]), 0);
    }
}
