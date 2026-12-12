//! Align complete schedules by a weighted common subsequence of operations.
//! Each program embeds monotonically. Distinct slots for one product triple
//! are alternatives, and unmatched copies need not exist in both schedules.
use super::{Symbol, END, N};
use sutro16::{Code, Program};

pub struct Axis {
    pub symbols: Vec<Symbol>,
    pub positions: Vec<Vec<usize>>,
}
fn script(p: &Program) -> Result<Vec<Symbol>, String> {
    let tags = p.tags()?;
    let owner = |v: usize| {
        let t = tags[v];
        if t >> 31 != 0 {
            (t & 511) as usize
        } else {
            N + (t >> 16) as usize
        }
    };
    let mut list = Vec::with_capacity(p.ops.len());
    for (i, op) in p.ops.iter().enumerate() {
        let g = owner(i + N);
        list.push(match op.code {
            Code::Copy => Symbol::Copy(g),
            Code::Mul => {
                if owner(op.a) >= 256 || owner(op.b) < 256 || owner(op.b) >= N {
                    return Err("operands of product must be A then B".into());
                }
                Symbol::Mul((g - N) * 16 + owner(op.a) % 16)
            }
            Code::Add => Symbol::Add(g - N),
        });
    }
    Ok(list)
}

fn weight(s: Symbol, shape: usize) -> usize {
    let [mul, add, copy] = [[15, 4, 2], [4, 4, 4], [12, 3, 7], [32, 2, 1]][shape % 4];
    match s {
        Symbol::Mul(_) => mul,
        Symbol::Add(_) => add,
        Symbol::Copy(_) => copy,
        _ => 0,
    }
}
/// Sparse weighted LCS. Visit matches of one symbol in descending order so
/// a chain can never use the same donor event twice. Ties are deterministic.
fn anchors(a: &[Symbol], b: &[Symbol], shape: usize) -> Vec<(usize, usize)> {
    let mut sites = vec![vec![]; 5120];
    for (j, key) in b.iter().enumerate() {
        sites[key.id()].push(j);
    }
    let mut tree = vec![(0usize, 0usize); b.len() + 1];
    let mut back = vec![(0, 0, 0)];
    let mut best = (0, 0);
    for (i, &key) in a.iter().enumerate() {
        for &j in sites[key.id()].iter().rev() {
            let mut k = j;
            let mut high = (0, 0);
            while k > 0 {
                high = high.max(tree[k]);
                k &= k - 1;
            }
            let now = (high.0 + weight(key, shape), back.len());
            best = best.max(now);
            back.push((i, j, high.1));
            k = j + 1;
            while k < tree.len() {
                tree[k] = tree[k].max(now);
                k += k & k.wrapping_neg();
            }
        }
    }
    let mut out = vec![];
    let mut id = best.1;
    while id != 0 {
        let (i, j, next) = back[id];
        out.push((i, j));
        id = next;
    }
    out.reverse();
    out
}
impl Axis {
    pub fn new(list: &[Program], shape: usize) -> Result<Self, String> {
        let mut a = vec![];
        let mut positions = Vec::<Vec<usize>>::new();
        for p in list {
            let b = script(p)?;
            let mut out = Vec::with_capacity(a.len().max(b.len()));
            let mut old = vec![END; a.len()];
            let mut new = vec![END; b.len()];
            let (mut i, mut j) = (0, 0);
            for (u, v) in anchors(&a, &b, shape)
                .into_iter()
                .chain([(a.len(), b.len())])
            {
                let (l, r) = (i, j);
                while i < u || j < v {
                    let left_first = match (shape / 4) % 4 {
                        0 => true,
                        1 => false,
                        2 => (i - l + 1) * (v - r + 1) <= (j - r + 1) * (u - l + 1),
                        _ => (i - l + 1) * (v - r + 1) < (j - r + 1) * (u - l + 1),
                    };
                    if i < u && (j == v || left_first) {
                        old[i] = out.len();
                        out.push(a[i]);
                        i += 1;
                    } else {
                        new[j] = out.len();
                        out.push(b[j]);
                        j += 1;
                    }
                }
                if i < a.len() {
                    assert_eq!(a[i], b[j]);
                    old[i] = out.len();
                    new[j] = out.len();
                    out.push(a[i]);
                    i += 1;
                    j += 1;
                }
            }
            for previous in &mut positions {
                for at in previous.iter_mut() {
                    *at = old[*at];
                }
            }
            positions.push(new);
            a = out;
        }
        let symbols = (0..N).map(Symbol::Input).chain(a).collect();
        for path in &mut positions {
            if path.windows(2).any(|w| w[0] >= w[1]) {
                return Err("nonmonotone alignment".into());
            }
            *path = (0..N).chain(path.iter().map(|n| n + N)).collect();
        }
        Ok(Self { symbols, positions })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exhaustive_reference() {
        let mut seed = 5678428u32;
        let mut sample = |m: usize| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as usize >> 10) % m
        };
        let vocab = [
            Symbol::Mul(3),
            Symbol::Mul(4),
            Symbol::Copy(1),
            Symbol::Copy(0),
            Symbol::Add(6),
        ];
        for i in 0..500 {
            let shape = i % 4;
            let a = (0..sample(23))
                .map(|_| vocab[sample(vocab.len())])
                .collect::<Vec<_>>();
            let b = (0..sample(25))
                .map(|_| vocab[sample(vocab.len())])
                .collect::<Vec<_>>();
            let mut f = vec![vec![0; b.len() + 1]; a.len() + 1];
            for (j, &x) in a.iter().enumerate() {
                for (k, &y) in b.iter().enumerate() {
                    f[j + 1][k + 1] = f[j][k + 1].max(f[j + 1][k]);
                    if x == y {
                        f[j + 1][k + 1] = f[j + 1][k + 1].max(f[j][k] + weight(x, shape));
                    }
                }
            }
            let path = anchors(&a, &b, shape);
            assert!(path.windows(2).all(|p| p[0].0 < p[1].0 && p[0].1 < p[1].1));
            assert_eq!(
                path.iter()
                    .map(|&(i, j)| {
                        assert_eq!(a[i], b[j]);
                        weight(a[i], shape)
                    })
                    .sum::<usize>(),
                f[a.len()][b.len()]
            );
        }
    }
}
