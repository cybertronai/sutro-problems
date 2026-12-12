//! Exchange two disjoint contributions to one output. Their unique
//! readers can be anywhere inside the interval. The terms may come
//! from earlier strips and can each contain several inner indices.
use super::{Window, N};
use sutro16::{Code, Op, Program};
type Life = (usize, usize, usize);

fn compatible(a: u32, b: u32) -> bool {
    a >> 31 == 0 && a >> 16 == b >> 16 && a & b & 0xffff == 0
}

pub fn catalog(p: &Program, tags: &[u32], lives: &[Life], w: &Window) -> Vec<[usize; 2]> {
    let mut previous = Vec::new();
    let mut out = Vec::new();
    for op in &p.ops[w.first - N..=w.last - N] {
        if op.code != Code::Add {
            continue;
        }
        for u in [op.a, op.b] {
            if lives[u].2 != 1 {
                continue;
            }
            for &v in &previous {
                if compatible(tags[u], tags[v]) {
                    out.push([v, u]);
                }
            }
        }
        previous.extend([op.a, op.b].into_iter().filter(|&v| lives[v].2 == 1));
    }
    out
}

/// Return the affected additions in the original numbering. A rotation
/// is the special case where one add consumes the other.
pub(super) fn replacements(
    p: &Program,
    tags: &[u32],
    lives: &[Life],
    w: &Window,
) -> Option<[(usize, Op); 2]> {
    let add = |id: usize| {
        if !(w.first..=w.last).contains(&id) {
            return None;
        }
        let op = p.ops[id - N];
        (op.code == Code::Add).then_some(op)
    };
    let parent = |u: usize| {
        let &(_, end, n) = lives.get(u)?;
        let at = end + N - 1;
        let op = add(at)?;
        (n == 1 && (op.a == u || op.b == u)).then_some((at, op))
    };
    if let Some([i, side]) = w.rotate {
        let x = add(i)?;
        let (j, y) = parent(i)?;
        let sib = if y.a == i { y.b } else { y.a };
        let [a, b] = match side {
            0 => [x.a, x.b],
            1 => [x.b, x.a],
            _ => return None,
        };
        return Some([
            (
                i,
                Op {
                    code: Code::Add,
                    a: b,
                    b: sib,
                },
            ),
            (
                j,
                Op {
                    code: Code::Add,
                    a: i,
                    b: a,
                },
            ),
        ]);
    }
    let [a, b] = w.trade?;
    let (i, mut x) = parent(a)?;
    let (j, mut y) = parent(b)?;
    if i == j || !compatible(tags[a], tags[b]) {
        return None;
    }
    if x.a == a {
        x.a = b
    } else {
        x.b = b
    }
    if y.a == b {
        y.a = a
    } else {
        y.b = a
    }
    Some([(i, x), (j, y)])
}
