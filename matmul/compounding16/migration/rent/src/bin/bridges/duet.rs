//! Merge the second input tree while exchanging contracted indices.
//! A preceding two-use crossing may reverse which neighboring product
//! occupies its cheap slot. A trailing crossing can bring the next
//! column's first reduction before this column's last product.
use super::{Code, Link, Plan, Run, N, W};
use crate::collapse::{Body, Choice};
impl Run<'_, '_> {
    pub(super) fn merged(
        &mut self,
        mut plan: Plan,
        span: (usize, usize),
        entry: usize,
        flips: &[Link],
    ) {
        let (start, stop) = span;
        let t = self.t;
        let p = t.p;
        let Some(g) = Body::locate(t, entry, self.c) else {
            return;
        };
        if g.skips.len() > 1 || g.ready.is_empty() {
            return;
        }
        let lo = start.min(g.lo);
        let mut hi = g.hi;
        for i in g.hi..stop {
            if self.g[i] != p.ops[i] {
                hi = i + 1
            }
        }
        if hi - lo > W {
            return;
        }
        if lo < start {
            self.g[lo..start].copy_from_slice(&p.ops[lo..start])
        }
        if hi > stop {
            self.g[stop..hi].copy_from_slice(&p.ops[stop..hi])
        }
        g.rebind(&mut self.g);
        let mut prefix = (lo..g.lo).collect::<Vec<_>>();
        let mut changed = false;
        for f in flips {
            let u = f.u;
            let w = f.w.unwrap();
            if u < g.lo && w < g.lo {
                prefix.swap(u - lo, w - lo);
                changed = true
            }
        }
        let mut prefixes = vec![prefix];
        if changed {
            prefixes.push((lo..g.lo).collect());
        }
        let alias = g.skips.first().copied();
        let mut ends = vec![g.hi];
        if let Some(id) = alias {
            let mut first = g.hi;
            let max = stop.min(lo + W);
            for k in g.hi..max {
                let op = self.g[k];
                if op.a == N + id || op.b == N + id {
                    first = k + 1;
                    break;
                }
            }
            if first > g.hi {
                let mut end = first;
                if end < max
                    && self.g[end].code == Code::Add
                    && [self.g[end].a, self.g[end].b].contains(&(N + end - 1))
                {
                    end += 1
                }
                ends.insert(0, end);
                if first != end {
                    ends.push(first)
                }
                hi = hi.max(end);
            }
        }
        let n = g.paired.len();
        plan.split = 128 + plan.split % 4 + 4 * usize::from(!flips.is_empty());
        let mut body = Vec::with_capacity(W);
        let mut list = Vec::with_capacity(W);
        let mut count = 0;
        for style in [0, 1, 16, 2, 32, 17, 18, 3, 4, 8, 12, 48] {
            let all = (1usize << n) - 1;
            for k in 0..=all {
                let mask = if k == 0 { all } else { k - 1 };
                for leader in 0..=n {
                    if k > 0 && mask >> leader & 1 != 0 {
                        continue;
                    }
                    let late = mask & !(1 << leader);
                    if style & 32 != 0 && late.count_ones() < 2 {
                        continue;
                    }
                    for pivot in 0..g.ready.len() {
                        g.order(
                            Choice {
                                leader,
                                late,
                                pivot,
                                style,
                            },
                            &mut self.g,
                            &mut body,
                        );
                        let cut = alias
                            .and_then(|id| {
                                body.iter()
                                    .position(|&i| [self.g[i].a, self.g[i].b].contains(&(N + id)))
                            })
                            .unwrap_or(body.len());
                        for prefix in &prefixes {
                            for &end in &ends {
                                list.clear();
                                list.extend_from_slice(prefix);
                                list.extend_from_slice(&body[..cut]);
                                list.extend(alias);
                                list.extend(g.hi..end);
                                list.extend_from_slice(&body[cut..]);
                                list.extend(end..hi);
                                self.price(plan, lo, hi, &list);
                                count += 1;
                                if count == self.c.inner_merge {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
