use crate::{Mask, Slots, NIL, T};
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};
mod exports;

type Table = Vec<Vec<Route>>;
#[derive(Default)]
struct Routes {
    products: Table,
    credits: [OnceLock<Box<[i32]>>; 5],
    totals: Vec<i32>,
}
#[derive(Clone)]
struct Prepared {
    key: u64,
    cache: Arc<Routes>,
    exports: Option<Arc<Table>>,
    minimum: i32,
}
const CACHE_BITS: u32 = 10;
thread_local! {
    // Values depend on tiers and counts only. Avoid carrying symbol
    // identifiers, the parent graph, or references between calls.
    static TABLES: RefCell<Vec<Option<Prepared>>> = RefCell::new(vec![None; 1 << CACHE_BITS]);
}

/// The only mobile copy may replace its source. A source also used
/// after the fragment remains live independently of this mobile copy.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Route {
    /// Optional scratch copy before this product.
    pub stage: u8,
    /// Optional write to the required exterior tier.
    pub write: u8,
    pub second: u8,
    /// Save a second-tier alias but still read the first tier now.
    pub fork: bool,
    /// The new exterior alias supplies this product.
    pub use_write: bool,
    pub next: u8,
    pub take: u8,
    pub release: u8,
    pub fee: i32,
    pub extra: i32,
}
impl Route {
    #[inline(always)]
    pub fn load(self, free: &mut Slots) -> bool {
        free[self.take as usize] += 1;
        if self.stage != 0 {
            let z = &mut free[self.stage as usize];
            if *z <= 0 {
                return false;
            }
            *z -= 1;
        }
        if self.write != 0 {
            let z = &mut free[self.write as usize];
            if *z <= 0 {
                return false;
            }
            *z -= 1;
        }
        if self.second != 0 {
            let z = &mut free[self.second as usize];
            if *z <= 0 {
                return false;
            }
            *z -= 1;
        }
        if self.fork {
            if free[2] <= 0 {
                return false;
            }
            free[2] -= 1;
        }
        true
    }
}
#[derive(Clone)]
pub(crate) struct Raw {
    pub late: bool,
    pub forks: bool,
    pub origin: usize,
    pub secondary: usize,
    pub second: u8,
    pub exit: usize,
    pub fixed: u8,
    pub out: u8,
    pub jobs: Mask,
    pub bill: i32,
    pub minimum: i32,
    cache: Arc<Routes>,
    pub(crate) exports: Option<Arc<Table>>,
}
impl Raw {
    pub fn new(origin: usize, exit: usize, fixed: u8, out: u8, bill: i32) -> Self {
        Self {
            late: false,
            forks: false,
            origin,
            exit,
            secondary: NIL,
            second: 0,
            fixed,
            out,
            jobs: 0,
            bill,
            minimum: 0,
            cache: Default::default(),
            exports: None,
        }
    }
    pub fn permanent(&self, first: bool) -> u8 {
        if first || self.out == 0 {
            self.fixed
        } else if self.fixed == 0 {
            self.out
        } else {
            self.fixed.min(self.out)
        }
    }
    pub fn permanent_id(&self, first: bool) -> usize {
        if first || self.out == 0 || self.fixed != 0 && self.fixed < self.out {
            if self.fixed != 0 {
                self.origin
            } else {
                NIL
            }
        } else {
            self.exit
        }
    }
    #[inline]
    pub fn options(&self, n: usize, m: u8) -> &[Route] {
        &self.cache.products[(n - 1) * T * 2 + m as usize]
    }
    pub(crate) fn prices(&self, kind: usize, init: impl FnOnce() -> Box<[i32]>) -> &[i32] {
        self.cache.credits[kind].get_or_init(init)
    }
    fn memo(&mut self, entry: u8, detached: bool, relay: bool) -> i32 {
        let key = u64::from_le_bytes([
            self.jobs.count_ones() as u8,
            entry,
            self.fixed,
            self.out,
            self.second,
            self.late as u8,
            self.forks as u8,
            detached as u8 | ((relay as u8) << 1),
        ]);
        let key = key ^ (key >> 31);
        let slot = (key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - CACHE_BITS)) as usize;
        let found = TABLES.with_borrow(|all| all[slot].as_ref().filter(|v| v.key == key).cloned());
        if let Some(v) = found {
            self.minimum = v.minimum;
            self.exports = v.exports;
            self.cache = v.cache;
        } else {
            self.exports = None;
            if detached {
                self.independent(entry);
            } else {
                self.bundled(entry, relay);
            }
            TABLES.with_borrow_mut(|all| {
                all[slot] = Some(Prepared {
                    key,
                    cache: self.cache.clone(),
                    exports: self.exports.clone(),
                    minimum: self.minimum,
                })
            });
        }
        self.minimum
    }
    pub fn prepare(&mut self, entry: u8) -> i32 {
        self.memo(entry, false, false)
    }
    pub(crate) fn detach(&mut self, entry: u8) -> i32 {
        self.memo(entry, true, false)
    }
    pub(crate) fn enable_relay(&mut self, entry: u8) {
        let min = self.minimum;
        self.memo(entry, false, true);
        debug_assert_eq!(min, self.minimum)
    }
    pub(crate) fn reusable(&self) -> bool {
        !self.cache.totals.is_empty()
    }
    /// Move the mobile alias independently of the next multiplication.
    /// The difference in continuation prices leaves the path charge
    /// exactly equal to the cost of the new read at the end.
    pub(crate) fn relay(&self, n: usize, code: u8, z: u8) -> Option<Route> {
        let m = code % T as u8;
        let source = if m != 0 {
            m
        } else {
            self.permanent(n == self.jobs.count_ones() as usize || code >= T as u8)
        };
        if source == z || m == 0 && z > source {
            return None;
        }
        let next = code - m + z;
        let row = &self.cache.totals[(n - 1) * 2 * T..];
        let fee = i32::from(source);
        let extra = fee + row[next as usize] - row[code as usize];
        Some(Route {
            stage: z,
            take: m,
            next,
            fee,
            extra,
            ..Default::default()
        })
    }
    /// Tabulate every permitted transition in increasing number of
    /// remaining reads. Relaxing the slot budget yields an independent
    /// input estimate and a nonnegative surcharge on each transition.
    fn bundled(&mut self, entry: u8, relay: bool) {
        let d = self.jobs.count_ones() as usize;
        let mut cache = vec![vec![]; 2 * d * T];
        let mut totals = Vec::new();
        let mut future = [0i32; 2 * T];
        for n in 1..=d {
            let first = n == d;
            let flexible = self.late && self.out != 0;
            let states = if flexible && !first { 2 * T } else { T };
            let mut prices = [i32::MAX / 4; 2 * T];
            // Bit five of a mobile tier records a still-unpaid export.
            // The first use also owes that export, implicitly.
            for code in 0..states {
                let m = (code % T) as u8;
                let pending = first || code >= T;
                let through = self.permanent(pending);
                if m != entry && (m > 3 || first && !relay) {
                    continue;
                }
                let c = if m > 0 { m } else { through };
                if c == 0 {
                    continue;
                }
                let mut options = Vec::new();
                for wait in [false, true] {
                    if wait && (!flexible || !pending || n == 1) {
                        continue;
                    }
                    let dst = if pending && !wait { self.out } else { 0 };
                    let later = self.permanent(wait);
                    let second = if pending && !wait { self.second } else { 0 };
                    for stage in 0..=2 {
                        if stage != 0 {
                            if (dst > 0 && dst <= stage) || (n == 1 && dst == 0) {
                                continue;
                            }
                            if stage >= c && !(c == 1 && stage == 2 && n >= 2) {
                                continue;
                            }
                            if !wait
                                && through != 0
                                && dst == 0
                                && stage < c
                                && n * ((c - stage) as usize) < c as usize
                            {
                                continue;
                            }
                        }
                        let active = if stage > 0 { stage } else { m };
                        let unit = if active > 0 { active } else { through };
                        let use_write = dst != 0 && dst < unit;
                        let price = if use_write { dst } else { unit };
                        let take = if stage > 0 || use_write { m } else { 0 };
                        let fee = (if stage > 0 { c as i32 } else { 0 })
                            + (if dst > 0 { unit as i32 } else { 0 })
                            + price as i32 * (1 + i32::from(second != 0));
                        let now = if use_write { 0 } else { active };
                        let keep = n > 1 && now != 0 && (later == 0 || now < later);
                        let discard = n == 1 || later != 0;
                        if self.forks && now == 1 && n > 1 && (later == 0 || later > 2) {
                            // Reserve the relay while its source is still live.
                            // The current product is the last read at tier one.
                            let next = 2 + if wait { T as u8 } else { 0 };
                            let extra = fee + 1 + future[next as usize];
                            prices[code] = prices[code].min(extra);
                            options.push(Route {
                                stage,
                                write: dst,
                                second,
                                fork: true,
                                use_write,
                                next,
                                take,
                                release: 1,
                                fee: fee + 1,
                                extra,
                            });
                        }
                        for retain in [false, true] {
                            if (retain && !keep) || (!retain && !discard) {
                                continue;
                            }
                            let next =
                                (if retain { now } else { 0 }) + if wait { T as u8 } else { 0 };
                            let release = if retain { 0 } else { now };
                            let extra = fee + future[next as usize];
                            prices[code] = prices[code].min(extra);
                            options.push(Route {
                                stage,
                                write: dst,
                                fork: false,
                                second,
                                use_write,
                                next,
                                take,
                                release,
                                fee,
                                extra,
                            });
                        }
                    }
                }
                let best = prices[code];
                for v in &mut options {
                    v.extra -= best
                }
                options.sort_by_key(|v| (v.extra, v.stage));
                cache[(n - 1) * 2 * T + code] = options;
            }
            future = prices;
            if relay {
                totals.extend_from_slice(&prices);
            }
        }
        self.cache = Arc::new(Routes {
            products: cache,
            totals,
            ..Default::default()
        });
        self.minimum = future[entry as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reserve_relay_before_releasing_its_source() {
        let mut r = Raw::new(0, NIL, 0, 0, 0);
        r.jobs = 3;
        r.forks = true;
        r.prepare(1);
        let a = *r.options(2, 1).iter().find(|x| x.fork).unwrap();
        assert_eq!((a.fee, a.next, a.release), (2, 2, 1));
        let mut free = [0i8; T];
        assert!(!a.load(&mut free));
        free[2] = 1;
        assert!(a.load(&mut free));
        assert_eq!(free[2], 0);
    }
    #[test]
    fn postpone_a_required_export_while_using_scratch() {
        let mut r = Raw::new(0, 512, 0, 8, 0);
        r.jobs = 7;
        r.late = true;
        assert_eq!(r.prepare(4), 8);
        let code = (T + 1) as u8;
        let a = r
            .options(3, 4)
            .iter()
            .find(|x| x.next == code && x.stage == 1)
            .unwrap();
        assert_eq!((a.write, a.fee, a.extra), (0, 5, 0));
        let b = r
            .options(2, code)
            .iter()
            .find(|x| x.next == code && x.stage == 0)
            .unwrap();
        assert_eq!((b.write, b.fee, b.extra), (0, 1, 0));
        let c = r.options(1, code)[0];
        assert_eq!((c.write, c.fee, c.extra), (8, 2, 0));
        assert_eq!(a.fee + b.fee + c.fee, r.minimum);
    }
}
