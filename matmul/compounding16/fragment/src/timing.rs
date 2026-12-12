//! Optional copy events that carry a value out of a fragment. Each
//! export event can run independently of its symbol's products.
use crate::{Config, Fragment, M, NIL, T};
const SHIFT: usize = 10;
const MASK: usize = 15 << SHIFT;
const MERGE: usize = 15 << 15;
const RELAY: usize = 15 << 58;
const SUM: usize = 7 << 5;
/// Final outputs have a common retirement time. Allow their storage
/// tiers to be reassigned among the outputs produced in this fragment.
pub const POOL_OUTPUTS: usize = 1 << 62;
/// Include exterior copies that have no matching product in the slice.
pub const BOUNDARY_COPIES: usize = 1 << 14;
pub(crate) const MODES: usize = MASK | BOUNDARY_COPIES | MERGE | RELAY | SUM | POOL_OUTPUTS;
/// Choose up to 15 input symbols per fragment whose exterior copy
/// can be scheduled independently. OR the result into `Config.mode`.
pub fn exports(count: usize) -> usize {
    count.min(15) << SHIFT
}
/// Allow one optional independent addition per selected output group.
pub fn partials(count: usize) -> usize {
    count.min(15) << 15
}
/// Allow one optional independent move to a scratch tier per selected input.
pub fn relays(count: usize) -> usize {
    count.min(15) << 58
}
/// Allow one independently scheduled arithmetic copy for each selected
/// output or partial-sum group.
pub fn sum_relays(count: usize) -> usize {
    count.min(7) << 5
}

impl Fragment {
    pub(crate) fn timed(&self, cfg: Config) -> Option<Self> {
        let limit = (cfg.mode & MASK) >> SHIFT;
        let partials = (cfg.mode & MERGE) >> 15;
        let relays = (cfg.mode & RELAY) >> 58;
        let moves = (cfg.mode & SUM) >> 5;
        let available = M - usize::from(self.frozen.is_some());
        if limit + partials + relays + moves == 0
            || self.groups.len() + self.events.len() >= available
        {
            return None;
        }
        let mut items = Vec::new();
        for (i, x) in self.raw.iter().enumerate() {
            if x.exit == NIL || x.jobs == 0 {
                continue;
            }
            let mut key = cfg.seed ^ (x.origin as u64).wrapping_mul(0x9e3779b97f4a7c15);
            key = (key ^ (key >> 29)).wrapping_mul(0x94d049bb133111eb);
            items.push((key, i))
        }
        if (items.is_empty() || limit == 0) && partials + relays + moves == 0 {
            return None;
        }
        items.sort_unstable();
        let mut f = self.clone();
        let slots = available - f.groups.len() - f.events.len();
        for (_, i) in items.into_iter().take(limit.min(slots)) {
            let v = &mut f.raw[i];
            f.base -= v.minimum;
            f.base += v.detach(f.initial.mobile[i]);
            f.initial.mobile[i] += T as u8;
            f.events.push(i);
        }
        if partials > 0 {
            let slots = available - f.groups.len() - f.events.len();
            let mut rows = Vec::new();
            for (i, g) in f.groups.iter().enumerate() {
                if g.jobs == 0 || g.inputs.len() + (g.jobs.count_ones() as usize) < 3 {
                    continue;
                }
                let key = (g.end as u64 ^ cfg.seed).wrapping_mul(0x9e3779b97f4a7c15);
                rows.push((g.inputs.len() < 2, key, i))
            }
            rows.sort_unstable();
            f.partials.extend(
                rows.into_iter()
                    .take(slots.min(partials))
                    .map(|(_, _, i)| i),
            )
        }
        if relays > 0 {
            let slots = available - f.groups.len() - f.events.len() - f.partials.len();
            let mut rows = Vec::new();
            for (i, r) in f.raw.iter().enumerate() {
                if r.jobs == 0 || r.exports.is_some() {
                    continue;
                }
                let key = (r.origin as u64 ^ cfg.seed).wrapping_mul(0x9e3779b97f4a7c15);
                rows.push((r.jobs.count_ones() == 1, r.out == 0, key, i));
            }
            rows.sort_unstable();
            for (_, _, _, i) in rows.into_iter().take(slots.min(relays)) {
                f.raw[i].enable_relay(f.initial.mobile[i]);
                f.relays.push(i);
            }
        }
        if moves > 0 {
            let start = f.move_start();
            let mut rows = Vec::new();
            for (i, g) in f.groups.iter().enumerate() {
                let key = (g.end as u64 ^ cfg.seed).wrapping_mul(0x9e3779b97f4a7c15);
                let price = f.destinations.as_ref().map_or(2, |d| d.priority(i, g.tier));
                rows.push((price, !g.copied, f.free[g.tier as usize] != 0, key, i));
            }
            rows.sort_unstable();
            for (_, _, _, _, i) in rows.into_iter().take(moves.min(available - start)) {
                f.groups[i].relay = 1 << (start + f.moves.len());
                f.moves.push(i);
            }
        }
        Some(f)
    }
}
