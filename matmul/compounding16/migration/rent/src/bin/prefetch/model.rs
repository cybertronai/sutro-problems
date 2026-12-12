//! An old copy of a mobile name vanishes. All consumers inside the
//! interval can use any carrier of that name. Exports retain their old
//! tier and enter the reverse search as demands. A pre-existing carrier
//! with a fixed exterior reader is always available and already charged
//! to the capacity profile.
use super::{Code, Config, Program, MAX_NAMES, N, NA, Z};

pub struct Index<'a> {
    pub p: &'a Program,
    pub pricing: Option<&'a crate::rates::Rates>,
    pub tags: Vec<u32>,
    pub lives: Vec<(usize, usize, usize)>,
    pub free: Vec<[i16; Z]>,
    pub aliases: Vec<Vec<usize>>,
    pub products: Vec<usize>,
}
impl<'a> Index<'a> {
    pub fn new(p: &'a Program) -> Result<Self, String> {
        let t = Self::inspect(p)?;
        if t.free.iter().flatten().any(|&v| v < 0) {
            return Err("invalid parent capacity".into());
        }
        Ok(t)
    }
    pub fn inspect(p: &'a Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let lives = p.lives();
        let mut free = vec![[0i16; Z]; p.ops.len() + 2];
        for (z, item) in free[0].iter_mut().enumerate().skip(1) {
            *item = (2 * z - 1) as i16
        }
        let mut aliases = vec![vec![]; N];
        for (v, &(s, e, r)) in lives.iter().enumerate() {
            let z = p.tiers[v];
            if z >= Z {
                return Err("unsupported tier".into());
            }
            if tags[v] >> 31 != 0 {
                aliases[tags[v] as usize % N].push(v)
            }
            if r != 0 {
                free[s][z] -= 1;
                free[e][z] += 1;
            }
        }
        for i in 1..free.len() {
            let prev = free[i - 1];
            for (dst, x) in free[i].iter_mut().zip(prev) {
                *dst += x;
            }
        }
        let products = p
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, o)| (o.code == Code::Mul).then_some(i))
            .collect();
        Ok(Self {
            p,
            pricing: None,
            tags,
            lives,
            free,
            aliases,
            products,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Site {
    pub mask: u128,
    pub fixed: u128,
    pub input: u128,
    pub min: i32,
}
#[derive(Clone, Copy, Debug)]
pub enum Read {
    Skip,
    Fixed { tier: usize, later: u64 },
    Raw(usize),
    Wire(usize),
    Dot(usize),
    Gate(usize),
}
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub old: usize,
    pub beta: [Read; 2],
    pub wire: Option<usize>,
    pub dot: Option<usize>,
    pub gate: Option<usize>,
    pub free: usize,
    pub product: bool,
    pub arithmetic: bool,
    pub linked: bool,
}
#[derive(Clone, Debug)]
pub struct Unit {
    pub steps: Vec<Step>,
    pub uses: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct World {
    pub done: u64,
    pub free: [i16; Z],
    pub raw: [u8; MAX_NAMES],
    pub wire: i32,
    pub pending: [u8; 16],
    pub rank: usize,
    pub serial: usize,
    pub linked: u8,
    pub relays_open: bool,
}
/// One group of interchangeable pending arithmetic terms. Slots for
/// the same tier occupy successive bits, filled from low to high.
#[derive(Clone, Copy, Debug, Default)]
pub struct Dot {
    pub output: usize,
    pub mask: u128,
    pub first: u128,
    pub last: u128,
    pub required: u128,
    pub relay: bool,
}
pub const PLANT: u128 = 1u128 << 127;
#[derive(Clone, Copy, Debug, Default)]
pub struct Link {
    pub group: usize,
    pub pair: [usize; 2],
    pub units: u64,
    pub live: u128,
}
pub struct Problem {
    pub lo: usize,
    pub hi: usize,
    pub core: [usize; 2],
    pub pinned: u64,
    pub middle: Option<usize>,
    pub seam: Option<[usize; 2]>,
    pub cross: bool,
    pub anchored: bool,
    pub launch: bool,
    pub dock: Vec<(usize, u128)>,
    pub units: Vec<Unit>,
    pub names: Vec<usize>,
    pub groups: Vec<Site>,
    pub location: [u8; 128],
    pub tier: [u8; 128],
    pub slot_mask: [u128; Z],
    pub raw: u128,
    pub terms: u128,
    pub dots: Vec<Dot>,
    pub source: [usize; 128],
    pub exports: Vec<(usize, usize)>,
    pub inputs: u128,
    pub ending: u128,
    pub initial: World,
    pub weights: Vec<Vec<(usize, i32, i16)>>,
    pub spill: Vec<(usize, i16)>,
    pub pulse: Option<([usize; 2], [i16; Z])>,
    pub baseline: i32,
    pub removed: usize,
    pub products: u64,
    pub link: Option<Link>,
    pub forbid: Vec<u128>,
    pub goal: Option<[usize; 3]>,
    pub target: u128,
    pub target_rank: usize,
}

#[inline]
pub fn bits(mut x: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            None
        } else {
            let j = x.trailing_zeros() as usize;
            x &= x - 1;
            Some(j)
        }
    })
}
impl Problem {
    pub fn build(
        t: &Index<'_>,
        c: &Config,
        lo: usize,
        hi: usize,
        names: &[usize],
        goal: Option<[usize; 3]>,
    ) -> Option<Self> {
        let p = t.p;
        if hi > p.ops.len()
            || hi <= lo
            || c.seam.is_some_and(|[a, b]| a <= lo || a >= b || b >= hi)
            || hi - lo - c.seam.map_or(0, |[a, b]| b - a) > 240
            || names.is_empty()
            || names.len() > MAX_NAMES
        {
            return None;
        }
        // Keep the exterior order fixed while the same raw names may
        // travel and fork at any gap in the expanded region.
        let core = [lo, hi];
        let band = |i: usize| (core[0]..core[1]).contains(&i);
        let zone = |i: usize| -> u8 {
            if i < core[0] {
                0
            } else if i >= core[1] {
                4
            } else if let Some([a, b]) = c.seam {
                if i < a {
                    1
                } else if i < b {
                    2
                } else {
                    3
                }
            } else {
                1
            }
        };
        let inside = |i: usize| zone(i) % 2 == 1;
        let lo = lo.saturating_sub(c.reach);
        let hi = (hi + c.reach).min(p.ops.len());
        let mut map = [NA; N];
        let mut rank = 0usize;
        let mut copies = vec![];
        let mut old_slot = vec![NA; hi - lo];
        let mut charge = 0i32;
        let mut removed = 0;
        let mut counts = [0u8; MAX_NAMES];
        let mut wires = 0;
        let mut free = t.free[hi];
        let mut tiers = vec![(1u32 << (c.tiers + 1)) - 2; names.len()];
        let mut source = [usize::MAX; 128];
        let mut location = [NA; 128];
        let mut tier = [NA; 128];
        let mut slot_mask = [0u128; Z];
        let mut groups = vec![];
        let mut exports = vec![];
        let mut inputs = 0u128;
        let mut ending = 0u128;
        let mut nslots = 0usize;
        // A selected root that reaches cut zero may be born on any
        // permitted tier. An old use beyond hi becomes a demand at the
        // original tier, so no change leaks into the fixed suffix.
        let launch = c.launch > 0 && lo == 0;
        let mut initial_choices = 0u32;
        let mut dock = vec![];
        if launch {
            let mut available = t.free[0];
            for &id in names {
                available[p.tiers[id]] += 1;
            }
            for (z, &n) in available.iter().enumerate().take(c.launch + 1).skip(1) {
                if n > 0 {
                    initial_choices |= 1u32 << z;
                }
            }
        }
        for (g, &id) in names.iter().enumerate() {
            tiers[g] |= initial_choices;
            if let Some([_, v, z]) = goal {
                if v == id && z > 0 {
                    tiers[g] |= 1 << z
                }
            }
            if map[id] != NA {
                return None;
            }
            map[id] = g as u8;
            for &v in &t.aliases[id] {
                let (a, b, _) = t.lives[v];
                if a <= hi && b > lo {
                    tiers[g] |= 1 << p.tiers[v];
                }
            }
            let mut site = Site {
                min: 100,
                ..Site::default()
            };
            for z in bits(tiers[g] as u128) {
                if nslots >= 128 {
                    return None;
                }
                let bit = 1u128 << nslots;
                let mut exported = false;
                for &v in &t.aliases[id] {
                    if p.tiers[v] != z {
                        continue;
                    }
                    let (a, b, _) = t.lives[v];
                    if a > hi || b <= lo {
                        continue;
                    }
                    if a <= lo && !launch {
                        if b > hi {
                            site.fixed |= bit;
                        }
                        if site.fixed & bit == 0 || b > hi {
                            source[nslots] = v;
                        }
                        site.input |= bit;
                        site.min = site.min.min(z as i32);
                    } else if b > hi {
                        exports.push((v, nslots));
                        exported = true;
                        free[z] += 1;
                    }
                }
                if launch && (initial_choices & (1u32 << z) != 0 || p.tiers[id] == z) {
                    source[nslots] = id;
                    site.input |= bit;
                    site.min = site.min.min(z as i32);
                }
                if exported && site.fixed & bit == 0 {
                    ending |= bit
                }
                location[nslots] = g as u8;
                tier[nslots] = z as u8;
                slot_mask[z] |= bit;
                site.mask |= bit;
                nslots += 1;
            }
            if site.input == 0 {
                return None;
            }
            inputs |= site.input;
            groups.push(site);
        }
        let raw = if nslots == 128 {
            u128::MAX
        } else {
            (1u128 << nslots) - 1
        };
        let selected = |v: usize| {
            let id = t.tags[v];
            if id >> 31 == 0 {
                NA
            } else {
                map[id as usize % N]
            }
        };
        let mut pieces: Vec<Vec<usize>> = vec![];
        for i in lo..hi {
            let o = p.ops[i];
            if o.code == Code::Copy && selected(o.a) != NA {
                charge += p.tiers[o.a] as i32;
                if inside(i) || c.mode & 512 != 0 {
                    copies.push((selected(o.a) as usize, rank, i));
                }
                removed += 1;
                continue;
            }
            rank += usize::from(o.code == Code::Mul);
            let label = t.tags[N + i] >> 16;
            let fresh = pieces.last().is_none_or(|u| {
                zone(i) != zone(u[0])
                    || inside(i)
                        && (u.len() >= c.length || t.tags[N + u[0]] >> 16 != label || label >= 256)
            });
            if fresh {
                pieces.push(vec![])
            }
            let packet = pieces.len() - 1;
            if packet >= 64 {
                return None;
            }
            pieces[packet].push(i);
            old_slot[i - lo] = packet as u8;
        }
        let mut dots = vec![];
        let mut terms = 0u128;
        let mut pending = [0u8; 16];
        let mut dot_of = [NA; 256];
        // With an anchored core, a prefix birth feeds its old tier into
        // the core, and a suffix reader drains one slot at its old tier.
        // Neither one constrains which internal term it must match.
        let anchored = c.mode & 16384 != 0 && c.reach > 0;
        let [first, last] = if anchored { core } else { [lo, hi] };
        let mut births = vec![NA; hi - lo];
        let mut drains = vec![NA; hi - lo];
        // Each selected output can reassociate its entire local forest.
        // Every interior producer and incoming term must have exactly
        // one use. The count of terms at the left boundary is fixed.
        if c.dots > 0 {
            let mut selected_outputs = std::collections::BTreeMap::<usize, Vec<usize>>::new();
            for i in first..last {
                let tag = t.tags[N + i];
                if tag >> 31 == 0 {
                    selected_outputs
                        .entry((tag >> 16) as usize)
                        .or_default()
                        .push(i);
                }
            }
            let mut candidates = selected_outputs.into_iter().collect::<Vec<_>>();
            candidates.sort_unstable_by_key(|(out, ops)| {
                std::cmp::Reverse((
                    c.seam.is_some()
                        && ops.iter().any(|&i| zone(i) == 1)
                        && ops.iter().any(|&i| zone(i) == 3),
                    c.relay > 0 && ops.iter().any(|&i| p.ops[i].code == Code::Copy),
                    ops.len(),
                    super::scramble(*out as u64 ^ c.seed),
                ))
            });
            let mut possible = t.free[hi];
            let finish = c.dock > 0 && hi == p.ops.len();
            if finish {
                for (id, ops) in &candidates {
                    if ops.contains(&(p.outputs[*id] - N)) {
                        possible[p.tiers[p.outputs[*id]]] += 1;
                    }
                }
            }
            for (output, ops) in candidates {
                if !ops.iter().any(|&i| inside(i))
                    && !(c.mode & 2097152 != 0 && c.outputs.contains(&output))
                    || (c.mode & 1024 == 0 && ops.iter().any(|&i| !inside(i)))
                {
                    continue;
                }
                let relay = dots.len() < c.relay;
                if !c.outputs.is_empty() && !c.outputs.contains(&output) {
                    continue;
                }
                if dots.len() == c.dots {
                    break;
                }
                let mut visits = vec![];
                let mut outgoing = vec![];
                let mut inventory = [0usize; Z];
                let mut mobile = 0usize;
                let mut old_copies = 0;
                let mut proper = true;
                for i in ops {
                    let v = N + i;
                    if t.lives[v].2 != 1 {
                        proper = false;
                        break;
                    }
                    inventory[p.tiers[v]] += 1;
                    if t.lives[v].1 > last {
                        outgoing.push(v)
                    }
                    let op = p.ops[i];
                    if op.code == Code::Mul {
                        continue;
                    }
                    old_copies += usize::from(op.code == Code::Copy);
                    for x in std::iter::once(op.a).chain((op.code == Code::Add).then_some(op.b)) {
                        mobile += 1;
                        if x < N + first {
                            if t.lives[x].2 != 1 {
                                proper = false;
                                break;
                            }
                            visits.push(x);
                            inventory[p.tiers[x]] += 1;
                        }
                    }
                }
                if !proper
                    || mobile == 0 && !relay && (c.mode & 2097152 == 0 || outgoing.len() < 2)
                    || mobile > 254
                {
                    continue;
                }
                let mut mult = inventory;
                for (z, v) in mult.iter_mut().enumerate().take(c.local + 1).skip(1) {
                    *v = (2 * z - 1).min(outgoing.len() + mobile);
                }
                let docked = finish && outgoing.as_slice() == [p.outputs[output]];
                if docked {
                    for (z, &n) in possible.iter().enumerate().take(c.dock + 1).skip(1) {
                        if n > 0 {
                            mult[z] = mult[z].max(1);
                        }
                    }
                }
                if nslots + mult.iter().sum::<usize>() > 128 {
                    continue;
                }
                let mut d = Dot {
                    output,
                    relay,
                    ..Dot::default()
                };
                for (z, n) in mult.into_iter().enumerate() {
                    if n == 0 {
                        continue;
                    }
                    d.first |= 1u128 << nslots;
                    d.last |= 1u128 << (nslots + n - 1);
                    for _ in 0..n {
                        tier[nslots] = z as u8;
                        slot_mask[z] |= 1u128 << nslots;
                        d.mask |= 1u128 << nslots;
                        nslots += 1;
                    }
                    let base = nslots - n;
                    for (k, &v) in visits.iter().filter(|&&v| p.tiers[v] == z).enumerate() {
                        if k >= n {
                            return None;
                        }
                        if v < N + lo {
                            d.required |= 1u128 << (base + k);
                            source[base + k] = v;
                        } else {
                            births[v - N - lo] = (base + k) as u8;
                        }
                    }
                    for (k, &v) in outgoing.iter().filter(|&&v| p.tiers[v] == z).enumerate() {
                        if k >= n {
                            return None;
                        }
                        if t.lives[v].1 > hi {
                            ending |= 1u128 << (base + k);
                            exports.push((v, base + k));
                            free[z] += 1;
                        } else {
                            drains[v - N - lo] = (base + k) as u8;
                        }
                    }
                }
                if docked {
                    let old = (ending & d.mask).trailing_zeros() as usize;
                    if old >= 128 {
                        return None;
                    }
                    charge += tier[old] as i32;
                    let mut choices = 1u128 << old;
                    for i in bits(d.first) {
                        if tier[i] as usize <= c.dock && possible[tier[i] as usize] > 0 {
                            choices |= 1u128 << i;
                        }
                    }
                    dock.push((old, choices));
                }
                inputs |= d.required;
                terms |= d.mask;
                pending[dots.len()] = (mobile - if relay { old_copies } else { 0 }) as u8;
                dot_of[output] = dots.len() as u8;
                dots.push(d);
            }
        }
        let drain = |v: usize| if v >= N + lo { drains[v - N - lo] } else { NA };
        let dot = |v: usize, i: usize| {
            let tag = t.tags[v];
            if tag >> 31 != 0 || (anchored && !band(i)) {
                None
            } else {
                let d = dot_of[(tag >> 16) as usize];
                (d != NA).then_some(d as usize)
            }
        };
        // A selected unary arithmetic copy is replaced by a transfer
        // inside a cut. Its old charge and exported demand remain.
        if c.relay > 0 {
            for packet in &mut pieces {
                packet.retain(|&i| {
                    let op = p.ops[i];
                    if op.code == Code::Copy && dot(N + i, i).is_some_and(|g| dots[g].relay) {
                        charge += p.tiers[op.a] as i32;
                        removed += 1;
                        false
                    } else {
                        true
                    }
                });
            }
            pieces.retain(|x| !x.is_empty());
            for (j, packet) in pieces.iter().enumerate() {
                for &i in packet {
                    old_slot[i - lo] = j as u8;
                }
            }
        }
        // Split just the output groups whose reductions are free.
        // Leave the other arithmetic runs intact as moveable packets.
        if c.mode & 64 != 0 {
            let mut split = vec![];
            for packet in pieces {
                if inside(packet[0]) && dot(N + packet[0], packet[0]).is_some() {
                    split.extend(packet.into_iter().map(|i| vec![i]));
                } else {
                    split.push(packet)
                }
            }
            if split.len() > 64 {
                return None;
            }
            pieces = split;
            for (j, packet) in pieces.iter().enumerate() {
                for &i in packet {
                    old_slot[i - lo] = j as u8;
                }
            }
        }
        let mut forbid = vec![0u128; rank + 1];
        if c.evict > 0 {
            let &(root, _, _) = copies
                .iter()
                .max_by_key(|&&(_, _, i)| super::scramble(c.seed ^ i as u64))?;
            for (g, r, _) in copies {
                if root == g || c.mode & 4 != 0 {
                    for (at, bits) in forbid.iter_mut().enumerate() {
                        if at.abs_diff(r) < c.evict {
                            *bits |= groups[g].mask;
                        }
                    }
                }
            }
        }
        let mut target = 0;
        let mut target_rank = 0;
        if let Some([at, id, z]) = goal {
            if at < lo || at > hi || map[id] == NA {
                return None;
            }
            target = groups[map[id] as usize].mask;
            if z > 0 {
                target &= slot_mask[z];
            }
            if target == 0 {
                return None;
            }
            target_rank = p.ops[lo..at].iter().filter(|o| o.code == Code::Mul).count();
        }
        let mut products = 0u64;
        let mut requests = vec![vec![]; names.len()];
        for (j, packet) in pieces.iter().enumerate() {
            for &i in packet {
                let o = p.ops[i];
                if o.code == Code::Mul {
                    products |= 1u64 << j;
                    if c.link > 0 && inside(i) {
                        for v in [o.a, o.b] {
                            let g = selected(v);
                            if g != NA {
                                requests[g as usize].push((i, j, v));
                            }
                        }
                    }
                }
            }
        }
        let mut link = None;
        if c.link > 0 {
            let mut grade = None;
            for (g, list) in requests.iter().enumerate() {
                for (k, &(i, a, v)) in list.iter().enumerate() {
                    for &(j, b, w) in &list[k + 1..] {
                        if a == b || b - a > c.link {
                            continue;
                        }
                        let inside = products & ((1u64 << b) - 1) & !((1u64 << a) - 1);
                        if inside.count_ones() < 2 {
                            continue;
                        }
                        let salt = super::scramble(c.seed ^ ((i as u64) << 32) ^ j as u64);
                        let value = 3 * (p.tiers[v].min(6) + p.tiers[w].min(6))
                            + 6 * usize::from(v != w)
                            + (salt % 19) as usize;
                        if grade.is_none_or(|old| value > old) {
                            link = Some(Link {
                                group: g,
                                pair: [i, j],
                                units: (1u64 << a) | (1u64 << b),
                                live: groups[g].mask,
                            });
                            grade = Some(value);
                        }
                    }
                }
            }
            link?;
        }
        let mut later = vec![0u64; hi - lo];
        let mut external = std::collections::BTreeMap::<usize, u64>::new();
        let mut used = vec![0u64; pieces.len()];
        for (j, piece) in pieces.iter().enumerate() {
            for &i in piece {
                let o = p.ops[i];
                for v in std::iter::once(o.a).chain((o.code != Code::Copy).then_some(o.b)) {
                    if selected(v) != NA || dot(v, i).is_some() || drain(v) != NA {
                        continue;
                    }
                    let bit = 1u64 << j;
                    if v < N + lo {
                        *external.entry(v).or_default() |= bit;
                    } else {
                        let k = old_slot[v - N - lo] as usize;
                        if k != j {
                            used[k] |= bit
                        }
                        later[v - N - lo] |= bit;
                    }
                }
            }
        }
        let mut local = vec![NA; hi - lo];
        let mut max_wires = 0;
        if c.local > 0 {
            for (j, piece) in pieces.iter().enumerate() {
                let mut next = 0;
                for &i in piece {
                    let v = N + i;
                    if inside(i)
                        && t.tags[v] >> 31 == 0
                        && dot(v, i).is_none()
                        && p.tiers[v] <= c.local
                        && t.lives[v].2 == 1
                        && t.lives[v].1 <= hi
                        && later[i - lo] == 1 << j
                    {
                        local[i - lo] = (names.len() + next) as u8;
                        next += 1;
                    }
                }
                max_wires = max_wires.max(next);
            }
        }
        for _ in 0..max_wires {
            let mut site = Site::default();
            for (z, mask) in slot_mask.iter_mut().enumerate().take(c.local + 1).skip(1) {
                if nslots >= 128 {
                    return None;
                }
                let bit = 1u128 << nslots;
                location[nslots] = groups.len() as u8;
                tier[nslots] = z as u8;
                *mask |= bit;
                site.mask |= bit;
                nslots += 1;
            }
            groups.push(site);
        }
        let mut units = Vec::with_capacity(pieces.len());
        let mut pinned = 0u64;
        let mut middle = None;
        let mut last_read = vec![0; N + hi];
        for (j, piece) in pieces.iter().enumerate() {
            if zone(piece[0]) == 2 {
                middle = Some(j);
                if !c.floating {
                    pinned |= 1u64 << j;
                }
            } else if !inside(piece[0]) {
                pinned |= 1u64 << j;
            }
            // Rebuilding this table per piece makes the bookends linear,
            // even for a horizon spanning all 4,096 products.
            for &i in piece {
                let op = p.ops[i];
                last_read[op.a] = i;
                if op.code != Code::Copy {
                    last_read[op.b] = i;
                }
            }
            let mut steps = Vec::with_capacity(piece.len());
            for &i in piece {
                let o = p.ops[i];
                let mut read = |v: usize| {
                    let z = p.tiers[v];
                    if drain(v) != NA {
                        return Read::Gate(drain(v) as usize);
                    }
                    if let Some(d) = dot(v, i) {
                        charge += z as i32;
                        wires += 1;
                        return Read::Dot(d);
                    }
                    let g = selected(v);
                    if g != NA {
                        counts[g as usize] += 1;
                        charge += z as i32;
                        return Read::Raw(g as usize);
                    }
                    if v >= N + lo && local[v - N - lo] != NA {
                        charge += z as i32;
                        wires += 1;
                        return Read::Wire(local[v - N - lo] as usize);
                    }
                    if t.lives[v].1 > hi || last_read[v] > i {
                        return Read::Skip;
                    }
                    let uses = if v < N + lo {
                        external[&v]
                    } else {
                        later[v - N - lo]
                    };
                    Read::Fixed {
                        tier: z,
                        later: uses & !(1u64 << j),
                    }
                };
                let beta = [
                    read(o.a),
                    if o.code == Code::Copy {
                        Read::Skip
                    } else {
                        read(o.b)
                    },
                ];
                let wire = (local[i - lo] != NA).then_some(local[i - lo] as usize);
                let d = dot(N + i, i);
                let gate = (births[i - lo] != NA).then_some(births[i - lo] as usize);
                let free =
                    if t.lives[N + i].2 > 0 && wire.is_none() && d.is_none() && gate.is_none() {
                        p.tiers[N + i]
                    } else {
                        0
                    };
                steps.push(Step {
                    old: i,
                    beta,
                    wire,
                    dot: d,
                    gate,
                    product: o.code == Code::Mul,
                    arithmetic: o.code != Code::Copy,
                    linked: link.is_some_and(|x| x.pair.contains(&i)),
                    free,
                });
            }
            units.push(Unit {
                steps,
                uses: used[j],
            });
        }
        let initial = World {
            done: 0,
            relays_open: !anchored || units.last().is_none_or(|u| u.steps[0].old < core[1]),
            free,
            raw: counts,
            wire: wires,
            pending,
            rank,
            serial: 0,
            linked: if link.is_some() { 2 } else { 0 },
        };
        if c.seam.is_some() && middle.is_none() {
            return None;
        }
        if target != 0 || c.cross {
            if nslots == 128 {
                return None;
            }
            ending |= PLANT;
        }
        let mut delta = [0i16; Z];
        for &z in &c.bank {
            delta[z] += 1;
        }
        for &z in &c.charge {
            delta[z] -= 1;
        }
        let mut initial = initial;
        let pulse = if let Some([a, b]) = c.pulse {
            let offset = t.products.partition_point(|&v| v < core[0])
                - t.products.partition_point(|&v| v < lo);
            Some(([a + offset, b + offset], delta))
        } else {
            for (p, d) in initial.free.iter_mut().zip(delta) {
                *p += d
            }
            None
        };
        // Group the old slot prices by the next arithmetic operation.
        // Price the entire entering cut of each new arithmetic step, then
        // discard these search weights before evaluating the real graph.
        let mut weights = vec![];
        let mut spill = vec![];
        if c.slope != 0 || c.spill != 0 {
            let r = t.pricing?;
            let shift = if pulse.is_some() { [0i16; Z] } else { delta };
            let mut first = lo;
            for i in lo..hi {
                if p.ops[i].code == Code::Copy {
                    continue;
                }
                let mut row = vec![];
                if c.slope != 0 {
                    for (z, &d) in shift.iter().enumerate().skip(1) {
                        let weight = (r.total(first, i + 1, z) * c.slope as f64).round() as i32;
                        if weight != 0 {
                            row.push((z, weight, d))
                        }
                    }
                }
                weights.push(row);
                first = i + 1;
            }
            initial.serial = weights.len();
            if c.spill > 0 {
                for (z, &d) in shift.iter().enumerate().skip(1) {
                    if delta[z] > 0 {
                        spill.push((z, d))
                    }
                }
            }
        }
        Some(Self {
            pulse,
            weights,
            spill,
            lo,
            hi,
            units,
            core,
            pinned,
            middle,
            seam: c.seam,
            cross: c.cross,
            anchored,
            launch,
            dock,
            names: names.to_vec(),
            groups,
            location,
            tier,
            slot_mask,
            raw,
            terms,
            dots,
            source,
            exports,
            inputs,
            ending,
            initial,
            baseline: charge,
            removed,
            products,
            link,
            forbid,
            goal,
            target,
            target_rank,
        })
    }

    /// Ignore capacity for a suffix bound. Each demanded tier not among
    /// the original inputs needs a copy. The first copy must read an input.
    /// Additional copies and unread products can share the cheapest result,
    /// or use one extra temporary at tier one.
    #[inline]
    pub fn bound(&self, w: &World, live: u128) -> i32 {
        let mut result = w.wire;
        for (i, d) in self.dots.iter().enumerate() {
            let miss = d.required & !live;
            if miss.count_ones() > w.pending[i] as u32 {
                if !d.relay {
                    return i32::MAX / 4;
                }
                result += miss.count_ones() as i32 - w.pending[i] as i32;
            }
            for j in bits(miss) {
                result += self.tier[j] as i32 - 1
            }
        }
        for (g, x) in self.groups[..self.names.len()].iter().enumerate() {
            let target = live & x.mask & !x.input;
            let j = target.count_ones() as i32;
            let r = w.raw[g] as i32;
            let low = x.min;
            if j == 0 {
                result += (r * low).min(low + r);
            } else {
                let new = self.tier[target.trailing_zeros() as usize] as i32;
                result += low + ((j - 1 + r) * new.min(low)).min(j + r);
            }
        }
        result
    }
}
