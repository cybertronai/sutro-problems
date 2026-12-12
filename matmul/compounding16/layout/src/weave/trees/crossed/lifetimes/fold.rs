//! Two nearby products A and B normally enter one output as
//! ((prefix + A) + B). Try adding (A + B) first while retiming
//! one of the raw captures feeding these products.
use super::{Step, N, SKIP};
use sutro16::{Code, Program};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Pattern {
    pub first: usize,
    pub join: usize,
    pub second: usize,
    pub level: usize,
}

impl Pattern {
    pub fn fields(self) -> [usize; 4] {
        [self.first, self.join, self.second, self.level]
    }
}

/// Index patterns by captures that feed a term or share its raw source.
/// The two products are at most gap operations apart. Include delayed
/// reads of the second term while limiting the extent of the old chain.
pub(super) fn catalog(
    p: &Program,
    lives: &[(usize, usize, usize)],
    gap: usize,
) -> Vec<Vec<Pattern>> {
    let n = p.tiers.len();
    let mut keys = vec![Vec::new(); n];
    let mut captures = vec![Vec::new(); n];
    for (i, op) in p.ops.iter().enumerate() {
        if op.code == Code::Copy {
            captures[op.a].push(i + N);
            captures[i + N].push(i + N);
        }
    }
    let product = |v: usize| v >= N && p.ops[v - N].code == Code::Mul;
    for (i, a) in p.ops.iter().enumerate() {
        let join = i + N;
        let level = p.tiers[join];
        if level <= 1 || a.code != Code::Add {
            continue;
        }
        let last = lives[join].1 + N - 1;
        if last >= n || p.ops[last - N].code != Code::Add {
            continue;
        }
        let b = p.ops[last - N];
        let second = if b.a == join { b.b } else { b.a };
        if second <= join || !product(second) {
            continue;
        }
        let Some(first) = [a.a, a.b].into_iter().filter(|&v| product(v)).max() else {
            continue;
        };
        if second - first > gap || last - first > 2 * gap {
            continue;
        }
        let pattern = Pattern {
            first,
            join,
            second,
            level,
        };
        for v in [first, second] {
            let op = p.ops[v - N];
            for &id in captures[op.a].iter().chain(&captures[op.b]) {
                if id.abs_diff(join) <= gap {
                    keys[id].push(pattern);
                }
            }
        }
    }
    keys
}

/// Mirror Step::apply on a bit per live slot. A marked individual term
/// may move or be copied, but it can only merge with its marked mate
/// and must then occupy a cheaper tier than the old intermediate.
pub(super) fn advance(marks: u32, term: bool, step: Step<u128>, limit: i32) -> Option<u32> {
    let insert = step.inserted;
    if insert == SKIP {
        return Some(marks);
    }
    let remove = |m: u32, i: usize| (m & ((1 << i) - 1)) | ((m >> (i + 1)) << i);
    let mut m = marks;
    let mut flag = term;
    if step.left != SKIP {
        flag = marks & (1 << step.left) != 0;
        if step.right != SKIP {
            let other = marks & (1 << step.right) != 0;
            if flag != other || flag && step.cost >= limit {
                return None;
            }
            flag = false;
            m = remove(m, step.right);
        }
        m = remove(m, step.left);
    }
    Some((m & ((1 << insert) - 1)) | ((m >> insert) << (insert + 1)) | ((flag as u32) << insert))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn marks_follow_insertions_and_only_join_each_other_in_a_cheaper_tier() {
        let step = |left, right, inserted, cost| Step {
            live: 0,
            mask: 0,
            left,
            right,
            inserted,
            cost,
        };
        let update = |m, s| advance(m, false, s, 2);
        let one = advance(0, true, step(SKIP, SKIP, 0, 3), 2).unwrap();
        assert_eq!(one, 1);
        assert_eq!(update(one, step(SKIP, SKIP, 0, 4)), Some(2));
        let two = advance(2, true, step(SKIP, SKIP, 0, 1), 2).unwrap();
        assert_eq!(two, 5);
        assert_eq!(update(two, step(0, SKIP, 1, 4)), Some(6));
        assert_eq!(update(two, step(0, 1, 0, 1)), None);
        assert_eq!(update(two, step(1, 2, 0, 1)), None);
        assert_eq!(update(two, step(0, 2, 0, 2)), None);
        assert_eq!(update(two, step(0, 2, 1, 1)), Some(0));
        assert_eq!(update(0b1101, step(2, 3, 1, 1)), Some(1));
    }
}
