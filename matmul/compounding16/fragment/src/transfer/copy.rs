//! Move a required export across an exterior stretch, or use one
//! freshly staged copy for a prefix of exterior reads.
use super::{Search, BYPASS, POSTPONE, PREFETCH, STAGE};
use crate::{Fragment, Patch, N, NIL, T};
use sutro16::Code;

impl Search<'_, '_> {
    /// Update the required aliases, then rebuild the exact relaxed
    /// input budget. No reservations inside the window are reused.
    fn change(
        &self,
        i: usize,
        remove: usize,
        pin: usize,
        add: Option<(usize, usize)>,
    ) -> Option<Fragment> {
        let mut f = self.f.clone();
        let raw = &mut f.raw[i];
        let mut list = [(NIL, 0u8); 2];
        let mut n = 0;
        for (u, z) in [(raw.exit, raw.out), (raw.secondary, raw.second)] {
            if u != NIL && u != remove {
                list[n] = (u, z);
                n += 1;
            }
        }
        if let Some((id, z)) = add {
            if n == 2 {
                return None;
            }
            list[n] = (id, z as u8);
            if n == 1 && list[1].1 < list[0].1 {
                list.swap(0, 1);
            }
        }
        (raw.exit, raw.out) = list[0];
        (raw.secondary, raw.second) = list[1];
        if remove == raw.origin {
            raw.fixed = 0;
            f.initial.mobile[i] = self.t.p.tiers[raw.origin] as u8;
        }
        if pin == raw.origin {
            raw.fixed = self.t.p.tiers[raw.origin] as u8;
            f.initial.mobile[i] = 0;
        }
        f.base -= raw.minimum;
        f.base += raw.prepare(f.initial.mobile[i]);
        Some(f)
    }

    /// Build a copy here in place of its original definition later.
    /// The original source may expire at a different intervening read.
    fn prefetch(&mut self, i: usize, u: usize, v: usize) -> Result<(), String> {
        let t = self.t;
        let price = &t.p.tiers;
        let (birth, end, uses) = t.live[v];
        let remaining = t.reads[u]
            .iter()
            .rev()
            .copied()
            .find(|&r| r != v - N)
            .map_or(0, |r| r + 1);
        let discard = if remaining <= self.f.hi { u } else { NIL };
        let mut tried = 0;
        for z in 1..T {
            if !(self.f.hi..birth).all(|k| t.free[k][z] > 0 || z == price[u] && k >= remaining)
                || !(birth..end).all(|k| z == price[v] || t.free[k][z] > 0)
            {
                continue;
            }
            let Some(mut f) = self.change(i, discard, NIL, Some((v, z))) else {
                break;
            };
            let delta = price[u] as i32 + uses as i32 * (price[v] as i32 - z as i32);
            f.bill += delta;
            let until = if z == price[v] { birth } else { end };
            self.attempt(
                f,
                3,
                [u, v, price[v], uses],
                z,
                until,
                vec![Patch::erase(v)],
            )?;
            tried += 1;
            if tried >= self.c.alternatives {
                break;
            }
        }
        Ok(())
    }

    /// Read a live source until a required export's first user. Either
    /// insert one copy then, or redirect every consumer to that source.
    fn defer(&mut self, i: usize, u: usize, v: usize, bypass: bool) -> Result<(), String> {
        let t = self.t;
        let p = t.p;
        let reads = &t.reads[v];
        let reads = &reads[reads.partition_point(|&k| k < self.f.hi)..];
        let first = reads[0];
        let old = p.tiers[v];
        let unit = p.tiers[u];
        let end = t.live[v].1;
        let uses = reads.len();
        let stop = if bypass { end } else { first + 1 };
        if !self.allowed(stop + N - 1) {
            return Ok(());
        }
        if old != unit && (self.f.hi.max(t.live[u].1)..stop).any(|k| t.free[k][unit] == 0) {
            return Ok(());
        }
        let Some(mut f) = self.change(i, v, u, None) else {
            return Ok(());
        };
        let (z, until, edits, kind) = if bypass {
            let edits = reads
                .iter()
                .map(|&k| Patch::substitute(p, k, v, u))
                .collect();
            (unit, end, edits, 5)
        } else {
            // At the cut just before the old consumer, the newly
            // inserted copy releases U if it has no more users.
            let z = (1..=old)
                .find(|&z| z == old || (first..end).all(|k| t.free[k][z] > 0))
                .unwrap();
            f.bill -= unit as i32;
            let until = if z == old { first + 1 } else { end };
            (z, until, vec![Patch::copy_before(p, first, u, v, z)], 4)
        };
        f.bill += uses as i32 * (old as i32 - z as i32);
        self.attempt(f, kind, [u, v, old, uses], z, until, edits)
    }

    /// Keep a cheaper alias for the longest feasible prefix of later
    /// reads. Also try retaining the old carrier for the final demand.
    fn stage(&mut self, i: usize, u: usize) -> Result<(), String> {
        let t = self.t;
        let p = t.p;
        let hi = self.f.hi;
        let reads = &t.reads[u];
        let reads = &reads[reads.partition_point(|&k| k < hi)..];
        if reads.is_empty() {
            return Ok(());
        }
        let old = p.tiers[u];
        let id = p.tiers.len() + u;
        for z in 1..old.min(5) {
            let stop = (hi..=reads[reads.len() - 1])
                .find(|&k| t.free[k][z] == 0)
                .unwrap_or(t.live[u].1);
            let n = reads.partition_point(|&k| k < stop);
            for count in [n, if n == reads.len() { n - 1 } else { 0 }] {
                if count == 0 || !self.allowed(reads[count - 1] + N) {
                    continue;
                }
                let drop = if count == reads.len() { u } else { NIL };
                let Some(mut f) = self.change(i, drop, NIL, Some((id, z))) else {
                    continue;
                };
                f.bill += (count * (old - z)) as i32;
                let edits = reads[..count]
                    .iter()
                    .map(|&k| Patch::substitute(p, k, u, id))
                    .collect();
                self.attempt(
                    f,
                    6,
                    [u, reads[0] + N, old, count],
                    z,
                    reads[count - 1] + 1,
                    edits,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn copies(&mut self) -> Result<(), String> {
        let t = self.t;
        let mode = self.c.cfg.mode;
        for (i, r) in self.f.raw.iter().enumerate() {
            if r.jobs == 0 {
                continue;
            }
            for u in [r.origin, r.exit, r.secondary] {
                if u == NIL {
                    continue;
                }
                if mode & PREFETCH != 0 {
                    for &k in &t.reads[u] {
                        if k >= self.f.hi && t.p.ops[k].code == Code::Copy && self.allowed(k + N) {
                            self.prefetch(i, u, k + N)?;
                        }
                    }
                }
                if mode & STAGE != 0 {
                    self.stage(i, u)?;
                }
                for v in [r.exit, r.secondary] {
                    if v == NIL || v == u {
                        continue;
                    }
                    if mode & POSTPONE != 0 {
                        self.defer(i, u, v, false)?;
                    }
                    if mode & BYPASS != 0 {
                        self.defer(i, u, v, true)?;
                    }
                }
            }
        }
        Ok(())
    }
}
