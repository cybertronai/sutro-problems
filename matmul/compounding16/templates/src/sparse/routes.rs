//! Balance an endpoint price change with a path of compensating changes
//! to other lifetimes. The path can cross either boundary. Only values
//! whose old identity survives the sparse update can carry such a change.
use super::*;
use crate::outside::{Cut, Router};
use profile::Profile;
struct Open<'a> {
    window: &'a Window,
    stable: &'a [usize],
    except: usize,
    open: bool,
}
impl Cut for Open<'_> {
    fn bounds(&self) -> (usize, usize) {
        (self.window.lo, self.window.hi)
    }
    fn allows(&self, t: &Trace<'_>, v: usize) -> bool {
        if v == self.except {
            return false;
        }
        let (a, b, _) = t.live[v];
        let (lo, hi) = self.bounds();
        a > hi || b <= lo || (a <= lo && b > hi) || self.stable.binary_search(&v).is_ok()
    }
    fn slack(&self) -> bool {
        self.open
    }
}
impl Window {
    pub(super) fn routes(
        &self,
        t: &Trace<'_>,
        c: &Options,
        seed: u64,
        router: &mut Router,
    ) -> Vec<Profile> {
        if router.budget == 0 || c.bridges == 0 || !c.profile.manual.is_empty() {
            return vec![];
        }
        let stable = self.offers(t, 31);
        let mut r = Rng(seed ^ 0xb2bcb8bfbdb22a35);
        let mut choices = vec![];
        for v in self.offers(t, c.profile.mask) {
            let (a, b, n) = t.live[v];
            let z = t.p.tiers[v];
            if a >= self.lo && b <= self.hi || z > 16 {
                continue;
            }
            let left = if a < self.lo { a } else { self.hi };
            let right = if b > self.hi { b } else { self.lo };
            if left >= right {
                continue;
            }
            for dst in z.saturating_sub(c.profile.step).max(1)..=(z + c.profile.step).min(16) {
                if z == dst || z.abs_diff(dst) > 2 {
                    continue;
                }
                let score = r.draw(70) as i32 - 2 * z.min(dst) as i32;
                choices.push((std::cmp::Reverse(score), v, left, right, n, z, dst));
            }
        }
        choices.sort_unstable();
        let mut out = vec![];
        for (_, v, a, b, n, z, dst) in choices.into_iter().take(6 * c.bridges + 4) {
            let cut = Open {
                window: self,
                stable: &stable,
                except: v,
                open: match c.crossing {
                    0 => false,
                    1 => true,
                    _ => r.draw(2) != 0,
                },
            };
            let Some(answer) = router.price(t, &cut, (a, b), (z, dst), false) else {
                continue;
            };
            if answer.moves.is_empty() {
                continue;
            }
            let penalty = (dst as i32 - z as i32) * n as i32 - answer.gain;
            if penalty > c.profile.price {
                continue;
            }
            let mut moves = answer.moves;
            moves.push((v, dst));
            moves.sort_unstable();
            if out.iter().any(|m: &Profile| m.moves == moves) {
                continue;
            }
            out.push(Profile {
                moves,
                penalty,
                aliases: vec![],
            });
        }
        out.sort_by_key(|s| s.penalty);
        out.truncate(c.bridges);
        out
    }
}
