//! In addition to mobile carriers, a producer can choose a second
//! exterior tier. Its position remains fixed until the actual last
//! read, which may change under raw and arithmetic rebindings.
//! The sorted subset of changed live values identifies these choices.
use super::{cover, holding, jumps::Clock, Flexibility, Options, Trace, N, T};
use crate::parity::search::mix;
use sutro16::Code;

const OPEN: usize = 65_140;
pub(super) fn destination(variant: usize) -> Option<usize> {
    (OPEN..OPEN + T).contains(&variant).then(|| variant - OPEN)
}

#[derive(Clone, Copy, Debug)]
pub struct Exterior {
    pub tiers: [usize; 2],
    /// Maximum concurrent redirects. Zero disables the policy.
    pub width: usize,
    /// 1 raw copies, 2 products, 4 sums, 8 arithmetic copies.
    /// 16 restrict to selected raw covers. 32 restrict to values
    /// with a producer or consumer receiving sparse placements.
    /// 64 or 128 require a producer or user in a selected band.
    /// 256 also admit all intervening exterior tiers. 512 allow
    /// final outputs and 1024 select these outputs exclusively.
    pub mask: usize,
    /// Keep a seeded 1/sample fraction of eligible producers.
    pub sample: usize,
}
impl Default for Exterior {
    fn default() -> Self {
        Self {
            tiers: [3, 4],
            width: 0,
            mask: 1,
            sample: 1,
        }
    }
}
/// Old instruction neighborhoods on the collapsed clock.
#[derive(Clone, Copy, Debug, Default)]
pub struct CopyBands {
    /// Include this many positions before and after the trigger.
    pub radius: usize,
    /// 1 exterior destination, 2 exterior source, 4 product reading the tier.
    pub mask: usize,
    /// Expose all arithmetic ancestors of adds in each neighborhood enlarged
    /// by this radius. Zero disables backward propagation.
    pub trail: usize,
    /// Restrict to a seeded subset of triggers. Zero keeps all.
    pub limit: usize,
}
impl Exterior {
    /// Reorder only neighborhoods of exterior transfers or products.
    /// Optional singleton bands expose the preceding sum producers
    /// without granting any new movement to their instructions.
    pub fn copy_bands(
        self,
        t: &Trace<'_>,
        pool: [usize; 2],
        settings: Options,
        selection: CopyBands,
    ) -> Result<Vec<[usize; 2]>, String> {
        let CopyBands {
            radius,
            mask,
            trail,
            limit,
        } = selection;
        let [a, b] = self.tiers;
        let selected = |z| z == a || z == b || self.mask & 256 != 0 && (a..=b).contains(&z);
        if a == 0
            || a >= b
            || b >= T
            || pool[0] == 0
            || pool[0] >= pool[1]
            || pool[1] >= T
            || mask == 0
            || mask > 7
        {
            return Err("invalid transfer neighborhood".into());
        }
        let p = super::collapse(t, &pool);
        let lo = settings.lo;
        let hi = settings.hi.min(p.ops.len());
        let mut centers = vec![];
        for i in lo..hi {
            let op = p.ops[i];
            let hit = match op.code {
                Code::Copy => {
                    mask & 1 != 0 && selected(p.tiers[N + i])
                        || mask & 2 != 0 && selected(p.tiers[op.a])
                }
                Code::Mul => mask & 4 != 0 && (selected(p.tiers[op.a]) || selected(p.tiers[op.b])),
                _ => false,
            };
            if hit {
                centers.push(i);
            }
        }
        if settings.seed != 0 {
            centers.sort_unstable_by_key(|&i| mix(settings.seed ^ (i as u64)));
        }
        if limit > 0 {
            centers.truncate(limit);
        }
        let mut active = vec![false; p.ops.len()];
        let mut selected_sums = vec![false; p.ops.len()];
        for i in centers {
            let left = i.saturating_sub(radius).max(lo);
            let right = i.saturating_add(radius).saturating_add(1).min(hi);
            active[left..right].fill(true);
            if trail > 0 {
                let start = left.saturating_sub(trail).max(lo);
                let end = right.saturating_add(trail).min(hi);
                for (j, selected) in selected_sums.iter_mut().enumerate().take(end).skip(start) {
                    if p.ops[j].code == Code::Add {
                        *selected = true;
                    }
                }
            }
        }
        if trail > 0 {
            for j in (0..hi).rev() {
                if !selected_sums[j] {
                    continue;
                }
                for x in super::sources(p.ops[j]) {
                    if x >= N && x - N >= lo && p.ops[x - N].code == Code::Add {
                        selected_sums[x - N] = true;
                    }
                }
            }
        }
        let mut result = vec![];
        let mut i = lo;
        while i < hi {
            let start = i;
            if active[i] {
                while i < hi && active[i] {
                    i += 1;
                }
                result.push([start, i]);
            } else {
                if selected_sums[i] && selected(p.tiers[N + i]) {
                    result.push([i, i + 1]);
                }
                i += 1;
            }
        }
        Ok(result)
    }

    pub fn parse(arg: &str, width: usize, mask: usize, sample: usize) -> Result<Self, String> {
        if arg.is_empty() {
            return Ok(Self::default());
        }
        let (a, b) = arg.split_once(',').ok_or("expected two exterior tiers")?;
        let tier = |s: &str| s.parse::<usize>().map_err(|_| "invalid exterior tier");
        Ok(Self {
            tiers: [tier(a)?, tier(b)?],
            width,
            mask,
            sample,
        })
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Active([u32; 4]);

impl Active {
    // All producer ids are >= N. The zero sentinel is distinct
    // from every stored (value, physical tier) pair.
    pub fn release(&mut self, v: usize) {
        if v >= N && self.0[0] != 0 {
            if let Some(i) = self.0.iter().position(|&x| (x >> 5) as usize == v) {
                self.0.copy_within(i + 1.., i);
                self.0[3] = 0;
            }
        }
    }
    pub fn assign(&mut self, v: usize, tier: usize, width: usize) -> bool {
        debug_assert!(v >= N && v <= u16::MAX as usize && tier < T);
        if self.0[width - 1] != 0 {
            return false;
        }
        let id = ((v << 5) | tier) as u32;
        let i = self.0.partition_point(|&x| x != 0 && x < id);
        self.0.copy_within(i..3, i + 1);
        self.0[i] = id;
        true
    }
    pub fn price(self, v: usize, z: usize) -> usize {
        if v >= N && self.0[0] != 0 {
            if let Some(&x) = self.0.iter().find(|&&x| (x >> 5) as usize == v) {
                return x as usize & 31;
            }
        }
        z
    }
    /// The ordinary terminal cost still uses the original exterior
    /// output tier. Adjust it for any shifted terminal reads.
    pub fn terminal(self, t: &Trace<'_>) -> Option<isize> {
        let mut delta = 0;
        for x in self.0 {
            if x == 0 {
                break;
            }
            let v = (x >> 5) as usize;
            if !t.p.outputs.contains(&v) {
                return None;
            }
            delta += (x & 31) as isize - t.p.tiers[v] as isize;
        }
        Some(delta)
    }
}

pub(super) struct Policy(Vec<u32>);
impl Policy {
    pub fn new(
        t: &Trace<'_>,
        mobile: &[bool; T],
        cfg: Flexibility,
        clock: &Clock,
        cover: &cover::Policy,
        options: Options,
        bands: &[[usize; 2]],
    ) -> Result<Self, String> {
        let Exterior {
            tiers: [a, b],
            width,
            mask,
            sample,
        } = cfg.exterior;
        if width == 0 {
            return Ok(Self(vec![]));
        }
        if a == 0
            || a >= b
            || b >= T
            || mobile[a]
            || mobile[b]
            || width > 4
            || sample == 0
            || mask > 2047
            || t.tags.len() > 65536
        {
            return Err("select two distinct ordered exterior tiers and width 1..4".into());
        }
        if cfg.raw_swaps != 0
            || cfg.handoff_gap != 0
            || cfg.share_gap != 0
            || cfg.alias_reads
            || cfg.bridges
            || cfg.bypass
            || cfg.raw_hold_gap != 0
            || cfg.hold_gap != 0
            || cfg.pivot_gap != 0
            || cfg.redirect_gap != 0
        {
            return Err("exterior assignment supports raw covers and term groups only".into());
        }
        let n = t.p.ops.len();
        let seed = options.seed;
        let mut eligible = vec![0; n];
        let mut tiers = 0u32;
        for (z, &free) in mobile.iter().enumerate().take(b + 1).skip(a) {
            if !free && (mask & 256 != 0 || z == a || z == b) {
                tiers |= 1 << z;
            }
        }
        let mut focused = vec![false; n];
        if mask & 192 != 0 {
            for &[lo, hi] in bands {
                let x = lo.max(options.lo);
                let y = hi.min(options.hi).min(n);
                if x < y {
                    focused[x..y].fill(true);
                }
            }
        }
        let mut selected = vec![false; t.tags.len()];
        if mask & 16 != 0 {
            cover.participants(&mut selected);
        }
        let mut linked = vec![false; t.tags.len()];
        if mask & 32 != 0 {
            for &[_, id] in &clock.links {
                linked[N + id] = true;
                let op = t.p.ops[id];
                linked[op.a] = true;
                linked[op.b] = true;
            }
        }
        for (i, &op) in t.p.ops.iter().enumerate() {
            let v = N + i;
            let z = t.p.tiers[v];
            let terminal = t.reads[v].is_empty();
            if tiers & (1 << z) == 0
                || terminal && mask & 1536 == 0
                || !terminal && mask & 1024 != 0
                || mask & 192 != 0
                    && !(mask & 64 != 0 && focused[i]
                        || mask & 128 != 0 && t.reads[v].iter().any(|&u| focused[u]))
                || mask & 16 != 0 && !selected[v]
                || mask & 32 != 0 && !linked[v]
            {
                continue;
            }
            let ty = match op.code {
                Code::Mul => 2,
                Code::Add => 4,
                Code::Copy => {
                    if t.tags[v] >> 31 != 0 {
                        1
                    } else {
                        8
                    }
                }
            };
            if mask & ty != 0
                && (sample == 1 || (mix(seed ^ (v as u64)) as usize).is_multiple_of(sample))
            {
                eligible[i] = tiers ^ (1 << z);
            }
        }
        Ok(Self(eligible))
    }
    pub fn choices(
        &self,
        id: usize,
        m: holding::Move,
    ) -> impl Iterator<Item = (holding::Move, usize, usize)> {
        let mut alt = if m.variant == 0 {
            self.0.get(id).copied().unwrap_or(0)
        } else {
            0
        };
        std::iter::once((m, m.birth, m.variant)).chain(std::iter::from_fn(move || {
            if alt == 0 {
                return None;
            }
            let z = alt.trailing_zeros() as usize;
            alt &= alt - 1;
            Some((m, z, OPEN + z))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn input_zero_is_never_an_empty_slot() {
        let c = Exterior {
            width: 3,
            ..Default::default()
        };
        let mut a = Active::default();
        for v in [N + 43, N + 99, N + 3] {
            assert!(a.assign(v, 3, c.width));
            assert_eq!(a.price(0, 3), 3);
            assert_eq!(a.price(0, 19), 19);
            assert_eq!(a.price(v, 4), 3);
            let b = a;
            a.release(0);
            assert!(a == b);
        }
        assert!(!a.assign(N + 16, 4, c.width));
        a.release(N + 43);
        assert!(a.assign(N + 16, 4, c.width));
        assert_eq!(a.0.map(|x| x >> 5), [515, 528, 611, 0]);
        assert_eq!(a.price(528, 7), 4);
        for v in [N + 3, N + 99, N + 16] {
            a.release(v);
        }
        assert!(a == Active::default());
    }
}
