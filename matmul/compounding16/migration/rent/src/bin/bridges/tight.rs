//! Compress the distance between two products using the same new copy.
//! Within the original pair, move the second product's ancestors before
//! the copy and the first product's descendants after it. Other operations
//! can move to either side of this block. A direct add of the first
//! product may stay between the products, so its slot can be released.
use super::{Code, Op, N, W};

pub(crate) fn orders(
    graph: &[Op],
    order: &[usize],
    lo: usize,
    alias: usize,
    limit: usize,
) -> Vec<Vec<usize>> {
    if limit == 0 {
        return vec![];
    }
    let copy = order.iter().position(|&id| id == alias).unwrap();
    let a = order[copy + 1];
    let reads = |id: usize| {
        let o = graph[id];
        o.a == N + alias || o.b == N + alias
    };
    let last = order.iter().rposition(|&id| reads(id)).unwrap();
    let b = order[last];
    debug_assert!(reads(a) && a != b && last > copy + 1);
    let mid = &order[copy + 2..last];
    let bit = |i: usize| 1u64 << (i - lo);
    let inputs = |i: usize| {
        let o = graph[i];
        let value = |x: usize| if x >= N + lo { bit(x - N) } else { 0 };
        value(o.a) | value(o.b)
    };
    let mut follow = bit(a);
    let mut need = inputs(b);
    let mut all = 0;
    for &i in mid {
        all |= bit(i);
        if inputs(i) & follow != 0 {
            follow |= bit(i);
        }
    }
    for &i in mid.iter().rev() {
        if bit(i) & need != 0 {
            need |= inputs(i);
        }
    }
    if need & follow != 0 {
        return vec![];
    }
    need &= all;
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut visited = [0u64; W];
    let mut count = 0;
    for k in 0..=mid.len() {
        // Try the extremes first. A full prefix can delay the copy,
        // whereas an empty one usually advances the second product.
        let cut = if k & 1 == 0 { k / 2 } else { mid.len() - k / 2 };
        let before = mid[..cut]
            .iter()
            .fold(need, |mask, &i| mask | (bit(i) & !follow));
        if visited[..count].contains(&before) {
            continue;
        }
        visited[count] = before;
        count += 1;
        let after = all & !before;
        let next = mid.iter().copied().find(|&i| {
            bit(i) & after != 0
                && inputs(i) & after == 0
                && inputs(i) & bit(a) != 0
                && graph[i].code == Code::Add
        });
        for (u, v, add) in [(a, b, None), (b, a, None), (a, b, next)] {
            let mut list = Vec::with_capacity(order.len());
            list.extend_from_slice(&order[..copy]);
            list.extend(mid.iter().copied().filter(|&i| before & bit(i) != 0));
            list.extend([alias, u]);
            list.extend(add);
            list.push(v);
            list.extend(
                mid.iter()
                    .copied()
                    .filter(|&i| after & bit(i) != 0 && Some(i) != add),
            );
            list.extend_from_slice(&order[last + 1..]);
            if list != order && !out.contains(&list) {
                out.push(list);
                if out.len() >= limit {
                    return out;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_order_respects_predecessors_and_followers() {
        let plain = Op {
            code: Code::Copy,
            a: 0,
            b: 0,
        };
        let graph = [
            Op {
                code: Code::Mul,
                a: N + 5,
                b: 1,
            },
            Op {
                code: Code::Add,
                a: N,
                b: 2,
            },
            plain,
            plain,
            Op {
                code: Code::Mul,
                a: N + 5,
                b: N + 3,
            },
            plain,
        ];
        let original = [5, 0, 1, 2, 3, 4];
        let list = orders(&graph, &original, 0, 5, 12);
        assert!(list.contains(&vec![3, 5, 0, 4, 1, 2]));
        assert!(list.contains(&vec![2, 3, 5, 0, 1, 4]));
        assert_eq!(list.len(), 6);
        for row in list {
            let mut mask = 0u64;
            for id in row {
                let op = graph[id];
                for v in [op.a, op.b] {
                    assert!(v < N || mask >> (v - N) & 1 != 0);
                }
                mask |= 1u64 << id;
            }
            assert_eq!(mask, 63);
        }
    }
}
