//! Separate an exterior copy from the products of the same symbol.
//! For every possible number of products left, compute routes first
//! with the copy already made, then with the copy still outstanding.
//! A product reduces the number of products. A copy changes from the
//! second case to the first, so this is a finite acyclic recurrence.
use super::{Raw, Route, T};
use std::sync::Arc;
const INF: i32 = 1 << 25;
const STATES: usize = 2 * T;
const WAIT: u8 = T as u8;

fn price(routes: &mut [Route], best: i32) {
    for q in routes.iter_mut() {
        q.extra -= best
    }
    routes.sort_by_key(|q| (q.extra, q.stage));
}

impl Raw {
    /// Record a scratch read with the option to preserve its alias
    /// after the product. A pending export is an additional future use.
    fn consume(&self, n: usize, code: u8, prior: &[i32; STATES], moves: &mut Vec<Route>) {
        let pending = code >= WAIT;
        let m = code % WAIT;
        let through = self.permanent(pending);
        let source = if m == 0 { through } else { m };
        if source == 0 {
            return;
        }
        let flag = if pending { WAIT } else { 0 };
        let more = n > 1 || pending;
        for stage in 0..=2 {
            if stage != 0 && (!more || (stage >= source && !(stage == 2 && source == 1))) {
                continue;
            }
            let active = if stage == 0 { m } else { stage };
            let unit = if active == 0 { through } else { active };
            let fee = unit as i32 + if stage == 0 { 0 } else { source as i32 };
            let take = if stage == 0 { 0 } else { m };
            let mut offer = |carry: u8, fork: bool| {
                let next = carry + flag;
                let suffix = prior[next as usize];
                if suffix == INF {
                    return;
                }
                let fee = fee + i32::from(fork);
                moves.push(Route {
                    stage,
                    take,
                    fee,
                    fork,
                    next,
                    extra: fee + suffix,
                    release: if carry == 0 || fork { active } else { 0 },
                    ..Route::default()
                });
            };
            if more && active != 0 && (through == 0 || active < through) {
                offer(active, false)
            }
            if more && self.forks && active == 1 && (through == 0 || through > 2) {
                offer(2, true)
            }
            if !more || through != 0 {
                offer(0, false)
            }
        }
    }

    /// The required write can be placed before all products, in the
    /// middle of their schedule, or after the last one. A second alias
    /// can use the first write if that is cheaper than the input.
    fn write_export(&self, n: usize, m: u8, after: &[i32; STATES], moves: &mut Vec<Route>) {
        let source = if m == 0 { self.fixed } else { m };
        if source == 0 {
            return;
        }
        let through = self.permanent(false);
        for stage in 0..=2 {
            if stage != 0 && (stage >= source || stage >= self.out || n == 0 && self.second == 0) {
                continue;
            }
            let active = if stage == 0 { m } else { stage };
            let unit = if active == 0 { self.fixed } else { active };
            let use_write = self.out < unit;
            let fee = (if stage == 0 { 0 } else { source as i32 })
                + unit as i32
                + if self.second == 0 {
                    0
                } else {
                    self.out.min(unit) as i32
                };
            for keep in [false, true] {
                if keep && (n == 0 || active == 0 || active >= through) {
                    continue;
                }
                let next = if keep { active } else { 0 };
                let suffix = after[next as usize];
                if suffix == INF {
                    continue;
                }
                // The original slot may be reused at its final read.
                // With two exports both reading the original, hold it
                // until both have been placed.
                let take = if stage != 0 || !keep && (self.second == 0 || use_write) {
                    m
                } else {
                    0
                };
                let release = if keep || stage == 0 && take != 0 {
                    0
                } else {
                    active
                };
                moves.push(Route {
                    stage,
                    take,
                    release,
                    write: self.out,
                    second: self.second,
                    fee,
                    use_write,
                    next,
                    extra: fee + suffix,
                    ..Route::default()
                });
            }
        }
    }

    pub(crate) fn exported(&self, n: usize, code: u8) -> &[Route] {
        &self.exports.as_ref().unwrap()[n * T + (code % WAIT) as usize]
    }
    pub(super) fn independent(&mut self, entry: u8) {
        debug_assert!(entry < WAIT && self.out > 0);
        let d = self.jobs.count_ones() as usize;
        let mut products = vec![vec![]; d * STATES];
        let mut exports = vec![vec![]; (d + 1) * T];
        let mut previous = [INF; STATES];
        for n in 0..=d {
            let mut costs = [INF; STATES];
            if n == 0 {
                costs[0] = 0
            }
            for pending in [false, true] {
                for m in 0..WAIT {
                    if m > 2 && m != entry {
                        continue;
                    }
                    if !pending && n == 0 {
                        continue;
                    }
                    let code = m + if pending { WAIT } else { 0 };
                    let mut best = INF;
                    if n > 0 {
                        let moves = &mut products[(n - 1) * STATES + code as usize];
                        self.consume(n, code, &previous, moves);
                        if let Some(x) = moves.iter().map(|q| q.extra).min() {
                            best = x
                        }
                    }
                    if pending {
                        let writes = &mut exports[n * T + m as usize];
                        self.write_export(n, m, &costs, writes);
                        if let Some(x) = writes.iter().map(|q| q.extra).min() {
                            best = best.min(x)
                        }
                        price(writes, best);
                    }
                    if n > 0 {
                        price(&mut products[(n - 1) * STATES + code as usize], best)
                    }
                    costs[code as usize] = best;
                }
            }
            previous = costs;
        }
        self.cache = Arc::new(super::Routes {
            products,
            ..Default::default()
        });
        self.exports = Some(Arc::new(exports));
        self.minimum = previous[(entry + WAIT) as usize];
    }
}
