//! Combine one changed endpoint with several overlapping lifetimes.
//! Ignore the interior capacities while choosing the outside assignment.
//! The sparse scheduler has to provide the corresponding legal interior.
use super::{Coloring, Endpoint, Params, Stats};
use crate::sparse::{profile::Profile, Options as Config, Rng, Trace, Window, K, N};
use serde_json::{json, Value};
use std::cmp::Reverse;
#[derive(Clone, Debug)]
pub struct Options {
    pub count: usize,
    pub width: usize,
    pub states: usize,
    pub price: i32,
    pub reach: usize,
    pub role: usize,
    pub only_release: bool,
    pub pin: Vec<usize>,
    pub extend: usize,
    pub focus: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            count: 0,
            width: 13,
            states: 120,
            price: -1,
            reach: 5,
            role: 3,
            only_release: false,
            pin: vec![],
            extend: 0,
            focus: false,
        }
    }
}
impl Options {
    pub(crate) fn valid(&self) -> bool {
        self.count <= 1024
            && (1..=90).contains(&self.width)
            && self.states > 0
            && self.reach < K
            && self.extend <= 4096
            && self.role < 16
            && (self.pin.is_empty() || self.pin.len() == 2 && (1..K).contains(&self.pin[1]))
    }
}
pub(in crate::sparse) struct Pool {
    color: Option<Coloring>,
    stats: Stats,
}
impl Pool {
    pub fn new(t: &Trace<'_>, p: &Options) -> Self {
        Self {
            color: (p.count > 0).then(|| Coloring::new(t)),
            stats: Stats::default(),
        }
    }
    pub fn data(&self) -> Value {
        let q = &self.stats;
        json!({"anchors":q.offered,"priced":q.attempts,"nodes":q.nodes,"limited":q.limited,"options":q.viable})
    }
    pub fn variants(
        &mut self,
        w: &Window,
        t: &Trace<'_>,
        c: &Config,
        seed: u64,
        focus: Option<(usize, usize)>,
    ) -> Vec<Profile> {
        let Some(color) = self.color.as_mut() else {
            return vec![];
        };
        let p = &c.pool;
        if !c.profile.manual.is_empty() {
            return vec![];
        }
        let mut r = Rng(seed ^ 0x5d0d5f725df33031);
        let mut choices = vec![];
        let mut values = vec![];
        for g in &w.groups {
            if p.role & 1 != 0 {
                values.push(g.end)
            }
            if p.role & 2 != 0 {
                values.extend_from_slice(&g.from)
            }
        }
        if p.role & 4 != 0 {
            values.extend(w.offers(t, 8))
        }
        if p.role & 8 != 0 {
            values.extend(w.offers(t, 20))
        }
        values.sort_unstable();
        values.dedup();
        for v in values {
            let (a, b, _) = t.live[v];
            let out = a > w.lo && b > w.hi;
            if !out && !(a <= w.lo && b <= w.hi) {
                continue;
            }
            let z = t.p.tiers[v];
            let (from, to) = if out {
                (a, w.hi)
            } else {
                (w.lo, b.saturating_sub(1))
            };
            if from > to {
                continue;
            }
            for dst in z.saturating_sub(p.reach).max(1)..=(z + p.reach).min(K - 1) {
                if z == dst
                    || !p.pin.is_empty() && p.pin != [v, dst]
                    || p.focus && focus.is_some_and(|x| x != (v, dst))
                {
                    continue;
                }
                let release = if out {
                    t.room[from][dst] == 0 && t.room[to][dst] > 0
                } else {
                    t.room[from][dst] > 0 && t.room[to][dst] == 0
                };
                if p.only_release && !release {
                    continue;
                }
                let score = r.draw(26) as i32 + 18 * i32::from(release)
                    - 3 * z.abs_diff(dst) as i32
                    + 4 * i32::from(t.tags[v] >> 31 == 0);
                choices.push((Reverse(score), v, dst, if out { w.hi } else { w.lo }))
            }
        }
        self.stats.offered += choices.len();
        if choices.is_empty() {
            return vec![];
        }
        choices.sort_unstable();
        let stable = w.offers(t, 31);
        let mut live = vec![];
        for (u, &(a, b, _)) in t.live.iter().enumerate() {
            if a > w.hi + p.extend {
                break;
            }
            if b.saturating_add(p.extend) <= w.lo {
                continue;
            }
            if a > w.hi || b <= w.lo || (a <= w.lo && b > w.hi) || stable.binary_search(&u).is_ok()
            {
                live.push(u)
            }
        }
        let mut outputs = vec![];
        let policy = Params {
            states: p.states,
            swing: c.switches.swing,
            open: true,
            ..Params::default()
        };
        for j in 0..p.count {
            let (_, v, dst, cut) = choices[j % choices.len()];
            let z = t.p.tiers[v];
            let (a, b, n) = t.live[v];
            let mut list = vec![];
            let style = r.draw(4);
            for &u in &live {
                let (l, h, reads) = t.live[u];
                if u == v || l > cut + p.extend || cut >= h.saturating_add(p.extend) {
                    continue;
                }
                let level = t.p.tiers[u];
                let dist = l.abs_diff(a) + h.abs_diff(b);
                let rate = if level > z && reads == 1 { 14 } else { 0 };
                let direct = if level > z
                    && reads == 1
                    && (l >= a || color.room(l, a)[z] > 0)
                    && (h <= b || color.room(b, h)[z] > 0)
                {
                    30
                } else {
                    0
                };
                let raw = t.tags[u] >> 31 != 0;
                let near = level.abs_diff(z).min(level.abs_diff(dst));
                let cost = match style {
                    0 => 2 * (dist + 1).ilog2() as usize + near,
                    1 => (dist + 1).ilog2() as usize + 4 * near,
                    2 => dist.min(70) / 2 + near,
                    _ => near + 6 * usize::from(raw),
                };
                let penalty = if l > cut || cut >= h { 10 } else { 0 };
                let priority =
                    rate + direct + (u >= N) as i32 + r.draw(25) as i32 - cost as i32 - penalty;
                list.push((Reverse(priority), u));
            }
            list.sort_unstable();
            let mut items = vec![Endpoint {
                v,
                other: v,
                weight: n as i32,
            }];
            items.extend(list.into_iter().take(p.width - 1).map(|(_, u)| Endpoint {
                v: u,
                other: u,
                weight: t.live[u].2 as i32,
            }));
            self.stats.attempts += 1;
            let Some(solution) = color.solve(
                t,
                cut,
                &items,
                &policy,
                &mut r,
                p.price,
                &mut self.stats,
                Some((w.lo, w.hi, dst)),
                None,
            ) else {
                continue;
            };
            let mut moves = solution.flips;
            let gain = solution.gain;
            moves.sort_unstable();
            if outputs.iter().any(|q: &Profile| q.moves == moves) {
                continue;
            }
            self.stats.viable += 1;
            outputs.push(Profile {
                moves,
                penalty: -gain,
                ..Profile::default()
            });
        }
        outputs
    }
}
