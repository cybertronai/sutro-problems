//! Once an immutable value occupies the only tier-one address for the
//! rest of a window, every future transient result must cost at least
//! two and no new tier-one alias can be created. Recompute just that
//! relaxed suffix, using the same normalized transition charges.
use super::{Credit, STRIDE};
use crate::{
    input::{Raw, Route},
    Fragment, State, T,
};

const INF: i32 = 1 << 20;
fn writes_first(v: &Route) -> bool {
    v.stage == 1 || v.write == 1 || v.second == 1
}

fn table(r: &Raw) -> Box<[i32]> {
    let count = r.jobs.count_ones() as usize;
    let mut prices = vec![INF; count * STRIDE].into_boxed_slice();
    for n in 1..=count {
        let base = (n - 1) * STRIDE;
        // Pending exports have the high bit of the mobile tier set.
        // Their post-export states on this same row have lower codes.
        for code in 0..STRIDE {
            let mut best = INF;
            if code >= T && r.exports.is_some() {
                for v in r.exported(n, code as u8) {
                    if !writes_first(v) {
                        best = best.min(v.extra + prices[base + v.next as usize])
                    }
                }
            }
            for v in r.options(n, code as u8) {
                if v.extra >= best {
                    break;
                }
                if !writes_first(v) {
                    let after = if n == 1 {
                        0
                    } else {
                        prices[base - STRIDE + v.next as usize]
                    };
                    best = best.min(v.extra + after);
                }
            }
            prices[base + code] = best;
        }
    }
    prices
}

impl Credit {
    /// Delta above the chosen credit. If a live temporary can release
    /// tier one, this bound is not applicable.
    pub(crate) fn locked(&self, f: &Fragment, k: &State) -> i32 {
        if !f.moves.is_empty()
            || f.groups.iter().any(|g| g.jobs == 0 && g.inputs.len() == 1)
            || !f.relays.is_empty()
            || k.parts.contains(&1)
            || k.mobile.iter().any(|m| m % T as u8 == 1)
        {
            return 0;
        }
        let mut delta = (self.premium & k.todo).count_ones() as i32;
        for (i, r) in f.raw.iter().enumerate() {
            let n = (r.jobs & k.todo).count_ones() as usize;
            if n == 0 {
                continue;
            }
            let mobile = k.mobile[i];
            let prices = r.prices(4, || table(r));
            delta += prices[(n - 1) * STRIDE + mobile as usize] - self.at(i, n, mobile);
        }
        // A group with n pending products and m live partials emits n
        // multiplies and n+m-1 additions. All but the final result are
        // transients. Remove the old continuation credit before charging
        // for them. There cannot be a tier-one partial in this state.
        let mut transients =
            2 * k.todo.count_ones() as i32 + k.parts.iter().filter(|&&v| v > 0).count() as i32;
        for (i, g) in f.groups.iter().enumerate() {
            let jobs = g.jobs & k.todo;
            if jobs != 0 || k.tails & (1 << i) != 0 {
                transients -= 2;
                delta -= (jobs & self.hard).count_ones().saturating_sub(1) as i32;
            }
        }
        debug_assert!(transients >= 0);
        (delta + transients).max(0)
    }
}
