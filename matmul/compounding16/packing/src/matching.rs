//! An integer dual for the assignment of terms to later uses.
pub struct Assignment {
    pub cost: i128,
    pub row: Vec<usize>,
    pub left: Vec<i128>,
    pub right: Vec<i128>,
}
pub const INF: i128 = 1i128 << 100;
pub fn optimal(cost: &[Vec<i128>]) -> Result<Assignment, String> {
    let n = cost.len();
    if cost.iter().any(|r| r.len() != n) {
        return Err("non-square assignment".into());
    }
    let mut u = vec![0; n + 1];
    let mut v = vec![0; n + 1];
    let mut p = vec![0; n + 1];
    let mut prev = vec![0; n + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut seen = vec![false; n + 1];
        let mut min = vec![INF; n + 1];
        loop {
            seen[j0] = true;
            let row = p[j0];
            let mut best = INF;
            let mut next = 0;
            for j in 1..=n {
                if seen[j] {
                    continue;
                }
                let c = cost[row - 1][j - 1];
                if c < INF && c - u[row] - v[j] < min[j] {
                    min[j] = c - u[row] - v[j];
                    prev[j] = j0;
                }
                if min[j] < best {
                    best = min[j];
                    next = j
                }
            }
            if next == 0 || best >= INF / 2 {
                return Err("no feasible dot assignment".into());
            }
            for j in 0..=n {
                if seen[j] {
                    u[p[j]] += best;
                    v[j] -= best
                } else if min[j] < INF {
                    min[j] -= best
                }
            }
            j0 = next;
            if p[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            let t = prev[j0];
            p[j0] = p[t];
            j0 = t
        }
    }
    let primal = (1..=n).map(|j| cost[p[j] - 1][j - 1]).sum::<i128>();
    let dual = u[1..].iter().chain(v[1..].iter()).sum::<i128>();
    if primal != dual
        || primal >= INF
        || (1..=n).any(|i| (1..=n).any(|j| u[i] + v[j] > cost[i - 1][j - 1]))
    {
        return Err("invalid assignment dual".into());
    }
    Ok(Assignment {
        cost: primal,
        row: p[1..].iter().map(|j| j - 1).collect(),
        left: u[1..].to_vec(),
        right: v[1..].to_vec(),
    })
}
