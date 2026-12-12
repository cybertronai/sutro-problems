//! Order the permuted rectangle while protecting the old boundary.
//! Incoming values should retire before their old last use and outgoing
//! values should begin after their old birth. These dates are preferences.
//! The exact local placement rechecks all actual lifetimes afterward.
use super::{Code, Index, N, W};
use sutro16::Op;

pub struct State {
    before: [u64; W],
    release: [usize; W],
    deadline: [usize; W],
    rank: [usize; W],
    count: usize,
    lo: usize,
}
impl State {
    pub fn new(t: &Index<'_>, ops: &[Op], order: &[usize], lo: usize, hi: usize) -> Self {
        let n = order.len();
        let mut r = Self {
            before: [0; W],
            release: [0; W],
            deadline: [W; W],
            rank: [0; W],
            count: n,
            lo,
        };
        for (i, &id) in order.iter().enumerate().rev() {
            let v = id - lo;
            if id < hi && t.lives[N + id].1 > hi {
                r.release[v] = id - lo;
            }
            r.rank[v] = i;
            let o = ops[id];
            for x in [o.a, o.b]
                .into_iter()
                .take(if o.code == Code::Copy { 1 } else { 2 })
            {
                if x < N + lo {
                    let (_, last, _) = t.lives[x];
                    if last <= hi {
                        r.deadline[v] = r.deadline[v].min(last - lo - 1);
                    }
                }
            }
            for x in [o.a, o.b] {
                if x >= N + lo {
                    let y = x - N - lo;
                    r.before[v] |= 1u64 << y;
                    let due = r.deadline[v];
                    if due < W {
                        r.deadline[y] = r.deadline[y].min(due.saturating_sub(1))
                    }
                }
            }
        }
        r
    }
    pub fn choose(&self, mode: usize, out: &mut [usize]) {
        let mut remaining = if self.count == W {
            u64::MAX
        } else {
            (1u64 << self.count) - 1
        };
        for (k, current) in out[..self.count].iter_mut().enumerate() {
            let mut queue = remaining;
            let mut best = (u32::MAX, 0usize);
            while queue != 0 {
                let a = queue.trailing_zeros() as usize;
                queue &= queue - 1;
                if self.before[a] & remaining != 0 {
                    continue;
                }
                let early = self.release[a].saturating_sub(k);
                let due = self.deadline[a];
                let prior = self.rank[a];
                let urgent = usize::from(due > k + mode / 4);
                let (primary, secondary) = match mode % 4 {
                    0 => (due, prior),
                    1 => (urgent, prior),
                    2 => (urgent, a),
                    _ => (due, a),
                };
                let guard = if mode & 4 != 0 {
                    usize::from(early > 0)
                } else {
                    early
                };
                let key = ((guard * 128 + primary) * 128 + secondary) as u32;
                best = best.min((key, a));
            }
            debug_assert_ne!(best.0, u32::MAX);
            *current = self.lo + best.1;
            remaining ^= 1u64 << best.1;
        }
    }
}
