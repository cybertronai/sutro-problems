//! An identity-free description for sampling similar product windows.
//!
//! The key ignores absolute operation numbers, seed-dependent tie breaks
//! and named values. It is intentionally a *sampling* key, not an equality
//! proof. Never use it to apply a saved patch or certify impossibility.
//! Even identical motifs may admit different profitable beam searches.
use crate::{Fragment, T};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone, Copy)]
pub struct Motif {
    pub key: u64,
    /// Ignoring occupancy, how many reads could staging one multiply
    /// operand in tier one save on each side? Does not charge for aliases
    /// already present in the old program. A ranking feature only.
    pub reuse: [i32; 2],
    /// Local charge to both input and output operands above their
    /// baseline, before adding any capacity credits.
    pub excess: i32,
}
pub fn motif(f: &Fragment) -> Motif {
    let mut h = DefaultHasher::new();
    let excess = f.bill - f.base;
    (
        excess,
        f.delay,
        f.initial,
        f.free,
        &f.events,
        &f.partials,
        &f.relays,
        &f.moves,
    )
        .hash(&mut h);
    let mut left = 0u32;
    for p in &f.products {
        (p.x, p.y, p.g).hash(&mut h);
        left |= 1u32 << p.x;
    }
    for g in &f.groups {
        (
            g.start,
            g.inputs.len(),
            g.tier,
            g.jobs,
            g.output,
            g.copied,
            g.relay,
        )
            .hash(&mut h);
    }
    let mut reuse = [0; 2];
    for (i, r) in f.raw.iter().enumerate() {
        (r.second, r.fixed, r.out, r.jobs, r.minimum, r.late, r.forks).hash(&mut h);
        let k = usize::from(left & (1u32 << i) == 0);
        let z = if r.fixed == 0 {
            f.initial.mobile[i] % T as u8
        } else {
            r.fixed
        } as i32;
        let n = r.jobs.count_ones() as i32;
        reuse[k] = reuse[k].max((z - 1) * n - z);
    }
    Motif {
        key: h.finish(),
        reuse,
        excess,
    }
}

/// A product-order invariant fingerprint. Color raw inputs and partials
/// by their boundary information, then refine twice on the incidence graph
/// of multiplications. Clipping tiers creates a coarser comparison group.
/// This is only used for deciding which windows to solve from scratch.
pub fn signature(f: &Fragment, cap: u8) -> u64 {
    fn stir(mut a: u64) -> u64 {
        a = (a ^ (a >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        a = (a ^ (a >> 27)).wrapping_mul(0x94d049bb133111eb);
        a ^ (a >> 31)
    }
    let z = |v: u8| v.min(cap) as u64;
    let mut color = [0u64; 64];
    let mut side = 0;
    for p in &f.products {
        side |= 1u32 << p.x
    }
    for (i, r) in f.raw.iter().enumerate() {
        color[i] = stir(
            (1 << 40)
                | (z(r.second) << 32)
                | (z(r.out) << 24)
                | (z(r.fixed) << 16)
                | (z(f.initial.mobile[i] % T as u8) << 8)
                | ((r.jobs.count_ones() as u64) << 1)
                | ((side >> i) & 1) as u64,
        );
    }
    for (i, g) in f.groups.iter().enumerate() {
        let mut a = stir(
            (2 << 40)
                | (z(g.tier) << 32)
                | ((g.jobs.count_ones() as u64) << 16)
                | ((g.copied as u64) << 8)
                | ((g.output as u64) << 7)
                | g.inputs.len() as u64,
        );
        for &v in &f.initial.parts[g.start..g.start + g.inputs.len()] {
            a = stir(a ^ z(v));
        }
        color[i + 32] = a;
    }
    for _ in 0..2 {
        let mut update = [0u64; 64];
        for p in &f.products {
            let at = [p.x, p.y, p.g + 32];
            let h = stir(color[p.x] ^ color[p.y].rotate_left(21) ^ color[p.g + 32].rotate_left(42));
            for u in at {
                update[u] = update[u].wrapping_add(h)
            }
        }
        for i in 0..64 {
            if color[i] != 0 {
                color[i] = stir(color[i] ^ update[i]);
            }
        }
    }
    let mut sum = 0u64;
    for h in color {
        sum = sum.wrapping_add(h);
    }
    for &v in f.free.iter().take(1 + (cap as usize).min(T - 1)).skip(1) {
        sum = stir(sum ^ v as u64);
    }
    sum
}

/// Histogram for choosing new probes near successful historical windows.
/// Absolute value IDs, program positions and the direction of the walk
/// are omitted. Use this only to rank requests for full local solves.
pub fn profile(f: &Fragment) -> [u8; 96] {
    fn tier(t: u8) -> usize {
        match t {
            0..=2 => t as usize,
            3..=4 => 3,
            5..=8 => 4,
            _ => 5,
        }
    }
    let mut features = [0u8; 96];
    let mut a = 0u32;
    for p in &f.products {
        a |= 1 << p.x;
        let x = f.raw[p.x].jobs.count_ones().min(4) as usize;
        let y = f.raw[p.y].jobs.count_ones().min(4) as usize;
        features[68 + (x - 1) * 4 + y - 1] += 1;
    }
    for (i, r) in f.raw.iter().enumerate() {
        let base = if (a >> i) & 1 != 0 { 0 } else { 24 };
        let uses = r.jobs.count_ones().min(5) as usize;
        let mobile = f.initial.mobile[i] % T as u8;
        let level = match (r.fixed, mobile) {
            (0, x) | (x, 0) => x,
            (x, y) => x.min(y),
        };
        features[base + uses] += 1;
        features[base + 6 + tier(level)] += 1;
        features[base + 12 + tier(r.out)] += 1;
        features[base + 18] += u8::from(mobile != 0);
        features[base + 19] += u8::from(r.second != 0);
        features[base + 20] += u8::from(r.exports.is_some());
        features[base + 21] += u8::from(uses > 1 && level > 2);
        features[base + 22] += u8::from(r.bill > r.minimum);
        features[base + 23] =
            features[base + 23].saturating_add((r.bill - r.minimum).clamp(0, 30) as u8);
    }
    for g in &f.groups {
        features[48 + g.jobs.count_ones().min(5) as usize] += 1;
        features[54 + tier(g.tier)] += 1;
        features[60 + g.inputs.len().min(3)] += 1;
        features[64] += u8::from(g.output);
        features[65] += u8::from(g.copied);
        for &z in &f.initial.parts[g.start..g.start + g.inputs.len()] {
            features[66] += u8::from(z == 1);
            features[67] += u8::from(z == 2);
        }
    }
    for t in 1..=4 {
        features[83 + t] = f.free[t].max(0) as u8;
    }
    let slack = f.bill - f.base;
    features[88] = slack.clamp(0, 60) as u8;
    features[89] = (slack - crate::reserve::joint(f)).clamp(0, 60) as u8;
    features[90] = f.size() as u8;
    features[91] = (f.hi - f.lo).min(255) as u8;
    features[92] = f.events.len() as u8;
    features[93] = f.groups.len() as u8;
    features[94] = f.raw.len() as u8;
    features[95] = f.free[5..=8].iter().map(|&x| x.max(0) as u8).sum();
    features
}
