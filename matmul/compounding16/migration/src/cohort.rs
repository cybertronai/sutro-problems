//! Combine several two-product updates of one column at a single gap.
//! Optional transposition groups columns sharing two left inputs instead.
//! At each row boundary the remaining
//! room depends only on the completed row set and the two active relays.
//! This permits a subset DP with exact costs for atomic row updates.
mod bypass;
mod defer;
mod flex;
mod fork;
mod packing;
mod paths;
mod relay;
mod routes;
mod shift;
mod slide;
mod tiles;
mod tree;
mod vacancy;
use crate::{
    stitch::Packet,
    trace::{Trace, N, TIERS, X},
};
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use sutro16::{Code, Op, Program};
use sutro_copy_search::Mt;

#[derive(Clone, Debug)]
pub struct Settings {
    pub groups: usize,
    pub band: Option<(usize, usize)>,
    pub min: usize,
    pub max: usize,
    pub hot: usize,
    pub pause: usize,
    pub pending: usize,
    pub obstacles: usize,
    pub left: usize,
    pub flex: usize,
    pub reserve: bool,
    pub short: bool,
    pub bias: i32,
    pub capture: usize,
    pub duo: usize,
    pub defer: bool,
    pub chain: bool,
    pub fork: usize,
    pub shift: usize,
    pub cross: usize,
    pub relay: usize,
    pub pivot: i32,
    pub sites: Vec<usize>,
    pub slide: usize,
    pub paths: usize,
    pub bypass: usize,
    pub tiles: usize,
    pub debt: usize,
    pub ports: bool,
    pub tree: bool,
    pub internal: bool,
    pub pack: bool,
    pub across: bool,
    pub keep: usize,
    pub spend: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            groups: 0,
            band: None,
            min: 2,
            max: 6,
            hot: 3,
            pause: 0,
            pending: 1,
            obstacles: 0,
            left: 0,
            flex: 0,
            reserve: false,
            short: false,
            bias: 0,
            capture: 0,
            duo: 0,
            defer: false,
            chain: false,
            fork: 0,
            shift: 0,
            cross: 0,
            relay: 0,
            pivot: 0,
            sites: vec![],
            slide: 0,
            paths: 0,
            bypass: 0,
            tiles: 0,
            debt: 0,
            ports: false,
            tree: false,
            internal: false,
            pack: false,
            across: false,
            keep: 32,
            spend: 0,
        }
    }
}
#[derive(Default)]
struct Counts {
    groups: usize,
    frames: usize,
    gaps: usize,
    states: usize,
    edges: usize,
    feasible: usize,
    improving: usize,
}
type Free = [i8; TIERS];
type Line = (usize, Op, usize);
const SENT: u8 = 8;
const OUT: u8 = 7;
const STATES: usize = 64 * 256;
#[derive(Clone, Copy, Debug, Default)]
struct Channel {
    input: usize,
    z: usize,
    drop: bool,
    output: usize,
    terminal: usize,
}
impl Channel {
    fn tier(self, active: u8) -> usize {
        match active & 7 {
            0 => self.z,
            OUT => self.terminal,
            x => x as usize,
        }
    }
    fn release(self, active: u8) -> bool {
        match active & 7 {
            0 => self.drop,
            OUT => false,
            _ => true,
        }
    }
    fn needs(self, active: u8) -> bool {
        self.output != X && active & SENT == 0
    }
}
#[derive(Clone, Debug)]
struct Row {
    dots: [usize; 2],
    left: [usize; 2],
    release: [usize; 2],
    release2: [usize; 2],
    arrival: [usize; 2],
    hold: [usize; 2],
    entry: usize,
    dependency: usize,
    ready: usize,
    exit: usize,
    src: usize,
    dest: usize,
    mid: usize,
}
#[derive(Clone)]
struct Gap {
    paired: bool,
    slide: usize,
    path: Vec<(usize, usize)>,
    bypass: Option<(usize, usize)>,
    locked: Vec<tiles::Locked>,
    channels: Option<[Channel; 2]>,
    cut: usize,
    room: Free,
    after: Free,
    rows: Vec<Row>,
    fixed: Vec<Resident>,
    delta: i32,
}
/// Instructions that cannot move out of an envelope retain their relative
/// order. A cursor in the DP can advance one while a row is partly done.
#[derive(Clone, Copy)]
struct Resident {
    line: Line,
    release: [usize; 2],
    wait: [Option<(usize, usize)>; 2],
    users: [u16; 2],
    dependencies: usize,
}
impl Resident {
    fn place(self, mut room: Free, mask: usize, a: Pending, done: u16) -> Option<Free> {
        if self.dependencies & !mask != 0 {
            return None;
        }
        for j in 0..2 {
            if self.release[j] == 0 || self.users[j] & !done != 0 {
                continue;
            }
            if let Some((r, k)) = self.wait[j] {
                if mask & (1 << r) == 0 && !a.consumed(r, k) {
                    continue;
                }
            }
            room[self.release[j]] += 1;
        }
        let z = self.line.2;
        room[z] -= 1;
        (room[z] >= 0).then_some(room)
    }
}
impl Row {
    fn ready(&self, pass: usize, mask: usize) -> bool {
        self.ready <= pass && self.dependency & !mask == 0
    }
    fn at(&self, pass: usize, lock: Option<&tiles::Locked>, done: u16) -> Self {
        let mut r = self.clone();
        for j in 0..2 {
            if let Some(lock) = lock {
                if lock.left_users[j] & !done != 0 {
                    r.release[j] = 0;
                }
                if lock.hold[j] <= pass && lock.right_users[j] & !done == 0 {
                    r.release2[j] = lock.release[j];
                }
            }
            if r.hold[j] > pass {
                r.release[j] = 0
            }
        }
        r
    }
}
struct Frame {
    across: bool,
    lo: usize,
    hi: usize,
    removed: Vec<usize>,
    channels: [Channel; 2],
    gaps: Vec<Gap>,
    old: i32,
}
fn collect(t: &Trace<'_>, s: &Settings) -> Vec<Vec<Packet>> {
    if s.tiles > 0 {
        return tiles::families(t, s);
    }
    if s.tree {
        return tree::families(t, s);
    }
    let mut families = BTreeMap::<(usize, usize, u32), Vec<Packet>>::new();
    for g in 0..256 {
        for j in 0..15 {
            let Some(p) = Packet::extract(t, g, j, 2) else {
                continue;
            };
            let mask = p
                .products
                .iter()
                .fold(0u32, |mask, &v| mask | (t.tags[v] & 65535));
            let line = if s.across {
                (0, g / 16, mask)
            } else {
                ((g / 80).min(2), g % 16, mask)
            };
            families.entry(line).or_default().push(p)
        }
    }
    let mut out = vec![];
    for mut rows in families.into_values() {
        rows.sort_unstable_by_key(|r| r.products[0]);
        for n in s.min..=s.max.min(rows.len()) {
            for c in rows.windows(n) {
                out.push(c.to_vec())
            }
        }
    }
    out
}
fn adjust(free: &mut [Free], z: usize, a: usize, b: usize, lo: usize, delta: i8) {
    let hi = lo + free.len();
    if b <= lo || a >= hi || a >= b {
        return;
    }
    for v in &mut free[a.max(lo) - lo..b.min(hi) - lo] {
        v[z] += delta
    }
}
fn feasible(row: &Free) -> bool {
    row.iter().all(|&x| x >= 0)
}
impl Frame {
    /// Keep a single incoming right-hand value and at most one export
    /// per contraction index. All unselected operations stay in place.
    fn extract(t: &Trace<'_>, packets: &[Packet], second: &[usize], s: &Settings) -> Option<Self> {
        let p = t.p;
        if s.tiles > 0 {
            return tiles::extract(t, packets, s);
        }
        let (obstacles, left, across) = (s.obstacles, s.left, s.across);
        let mut removed = packets
            .iter()
            .flat_map(|x| x.all.iter().copied())
            .collect::<Vec<_>>();
        let mut lo = *removed.iter().min()? - N;
        let mut hi = *removed.iter().max()? - N + 1;
        if hi - lo > 112 {
            return None;
        }
        let mut raws = [0; 2];
        for (i, &v) in packets[0].products.iter().enumerate() {
            let op = p.ops[v - N];
            raws[i] = (t.tags[if across { op.a } else { op.b }] & 511) as usize;
        }
        let channel = |v: usize| {
            let tag = t.tags[v];
            if tag >> 31 == 0 {
                return None;
            }
            raws.iter().position(|&x| x == (tag & 511) as usize)
        };
        let adjacent = |v: usize| {
            if channel(v).is_some() {
                return true;
            }
            if left == 0 || t.tags[v] >> 31 == 0 || (t.tags[v] & 511 >= 256) != across {
                return false;
            }
            packets.iter().flat_map(|x| &x.products).any(|&u| {
                let op = p.ops[u - N];
                t.tags[op.a] == t.tags[v] || t.tags[op.b] == t.tags[v]
            })
        };
        while lo > 0 && adjacent(lo - 1 + N) {
            lo -= 1
        }
        while hi < p.ops.len() && adjacent(hi + N) {
            hi += 1
        }
        let mut channels = [Channel {
            input: X,
            output: X,
            ..Default::default()
        }; 2];
        let mut old = 0;
        for i in lo..hi {
            let v = i + N;
            let op = p.ops[i];
            if op.code == Code::Add {
                continue;
            }
            let Some((j, src)) = [op.a, op.b]
                .into_iter()
                .find_map(|x| channel(x).map(|j| (j, x)))
            else {
                continue;
            };
            old += p.tiers[src] as i32;
            let c = &mut channels[j];
            if t.life[src].0 <= lo {
                if c.input != X && c.input != src {
                    return None;
                }
                c.input = src;
                c.z = p.tiers[src];
                c.drop = t.life[src].1 <= hi;
            }
            if op.code == Code::Mul {
                if !removed.contains(&v) {
                    return None;
                }
            } else {
                removed.push(v);
                if t.life[v].1 > hi {
                    if c.output != X {
                        return None;
                    }
                    c.output = v;
                    c.terminal = p.tiers[v];
                }
            }
        }
        if channels.iter().any(|c| c.input == X) {
            return None;
        }
        let mut free = t.free[lo..=hi].to_vec();
        let mut before = vec![];
        let mut after = vec![];
        let mut earliest = lo;
        let mut latest = hi;
        for &v in &removed {
            let (a, b, _) = t.life[v];
            adjust(&mut free, p.tiers[v], a, b, lo, 1);
            if p.ops[v - N].code != Code::Copy {
                old += p.tiers[v] as i32
            }
        }
        for c in &channels {
            if c.drop {
                adjust(&mut free, c.z, lo, t.life[c.input].1, lo, 1);
                before.push((lo, c.z))
            }
            if c.output != X {
                after.push((hi + 1, c.terminal))
            }
        }
        let mut rows = vec![];
        for packet in packets {
            let mut row = Row {
                dots: [0; 2],
                left: [0; 2],
                release: [0; 2],
                release2: [0; 2],
                arrival: [0; 2],
                hold: [0; 2],
                entry: 0,
                ready: 0,
                dependency: 0,
                exit: p.tiers[packet.dest],
                src: packet.src,
                dest: packet.dest,
                mid: X,
            };
            if row.src != X {
                row.entry = p.tiers[row.src];
                row.mid = packet.sums[0];
                let (a, b, _) = t.life[row.src];
                earliest = earliest.max(a);
                adjust(&mut free, row.entry, a, b, lo, 1);
                before.push((a, row.entry));
            }
            let end = t.life[row.dest].1;
            latest = latest.min(end - 1);
            after.push((end, row.exit));
            for &v in &packet.products {
                let op = p.ops[v - N];
                let (j, x) = if let Some(j) = channel(op.a) {
                    (j, op.b)
                } else {
                    (channel(op.b)?, op.a)
                };
                row.dots[j] = v;
                row.left[j] = x;
                let (a, b, _) = t.life[x];
                earliest = earliest.max(a);
                let until = if t.life[v].0 == b {
                    a.max(second[x])
                } else {
                    b
                };
                adjust(&mut free, p.tiers[x], until, b, lo, 1);
                row.release[j] = until;
                before.push((until, p.tiers[x]));
            }
            rows.push(row)
        }
        let extras = hi - lo - removed.len();
        if extras > 0 && extras <= obstacles {
            if let Some(gaps) = routes::choices(t, lo, hi, &removed, &rows, left, s.internal) {
                return Some(Self {
                    across,
                    lo,
                    hi,
                    removed: (lo + N..hi + N).collect(),
                    channels,
                    gaps,
                    old,
                });
            }
        }
        if earliest > latest {
            return None;
        }
        let mut pre = free.clone();
        let mut post = free;
        for (a, z) in before {
            adjust(&mut pre, z, a, hi + 1, lo, -1)
        }
        for (b, z) in after {
            adjust(&mut post, z, lo, b, lo, -1)
        }
        if let Some(i) = pre.iter().position(|v| !feasible(v)) {
            latest = latest.min((i + lo).checked_sub(1)?)
        }
        if let Some(i) = post.iter().rposition(|v| !feasible(v)) {
            earliest = earliest.max(i + lo + 1)
        }
        let mut gaps = vec![];
        for cut in earliest..=latest {
            if removed.contains(&(cut + N)) {
                continue;
            }
            let mut shifted = rows.clone();
            for row in &mut shifted {
                for j in 0..2 {
                    row.release[j] = if row.release[j] <= cut {
                        p.tiers[row.left[j]]
                    } else {
                        0
                    }
                }
            }
            gaps.push(Gap {
                paired: false,
                slide: 0,
                path: vec![],
                bypass: None,
                locked: vec![],
                channels: None,
                cut,
                room: pre[cut - lo],
                after: post[cut - lo],
                rows: shifted,
                fixed: vec![],
                delta: 0,
            });
        }
        Some(Self {
            across,
            lo,
            hi,
            removed,
            channels,
            gaps,
            old,
        })
    }
}

/// Up to three unfinished rows can cross relay actions, other rows
/// and fixed operations. Each occupies one product or partial tier.
/// Ten bits per row keep the full DP key below 64 bits.
#[derive(Clone, Copy, Debug, Default)]
struct Pending {
    index: usize,
    k: usize,
    fused: bool,
    z: usize,
    pass: usize,
    backup: [u8; 2],
    extra: u32,
}
impl Pending {
    fn token(self) -> usize {
        self.index | (self.k << 3) | ((self.fused as usize) << 4) | (self.z << 5)
    }
    fn slots(self) -> usize {
        self.token() | ((self.extra as usize) << 10)
    }
    fn count(self) -> usize {
        usize::from(self.z > 0) + usize::from(self.extra > 0) + usize::from(self.extra >= 1024)
    }
    fn used(self, j: usize) -> usize {
        let mut n = usize::from(self.z > 0 && self.k == j);
        let mut x = self.extra;
        while x > 0 {
            n += usize::from(((x >> 3) & 1) as usize == j);
            x >>= 10;
        }
        n
    }
    fn paid(self) -> i32 {
        if self.z == 0 {
            return 0;
        }
        let mut n = 0;
        let mut groups = 0usize;
        let mut x = self.slots();
        while x > 0 {
            n += 1;
            if x & 16 != 0 {
                groups |= 1 << (x & 7);
            }
            x >>= 10;
        }
        n + groups.count_ones() as i32
    }
    fn contains(self, bits: usize, filter: usize) -> bool {
        let mut x = self.slots();
        while x > 0 {
            if x & filter == bits {
                return true;
            }
            x >>= 10;
        }
        false
    }
    fn occupies(self, i: usize) -> bool {
        self.contains(i, 7)
    }
    fn completed(self, mask: usize) -> u16 {
        let mut done = 0;
        for i in 0..6 {
            if mask & (1 << i) != 0 {
                done |= 3 << (2 * i);
            }
        }
        let mut rest = self.slots();
        while rest != 0 {
            done |= 1 << (2 * (rest & 7) + ((rest >> 3) & 1));
            rest >>= 10;
        }
        done
    }
    fn consumed(self, i: usize, k: usize) -> bool {
        self.contains(i | (k << 3), 15)
    }
    fn from_slots(slots: usize, pass: usize, backup: [u8; 2]) -> Self {
        Self {
            index: slots & 7,
            k: (slots >> 3) & 1,
            fused: slots & 16 != 0,
            z: (slots >> 5) & 31,
            pass,
            backup,
            extra: (slots >> 10) as u32,
        }
    }
    fn split(self, j: usize) -> (Self, Self) {
        let at = 10 * j;
        let x = self.slots();
        let token = (x >> at) & 1023;
        let others = (x & ((1 << at) - 1)) | ((x >> (at + 10)) << at);
        (
            Self::from_slots(token, self.pass, self.backup),
            Self::from_slots(others, self.pass, self.backup),
        )
    }
    fn code(self) -> usize {
        let mut first = self.token();
        let mut later = self.extra as usize;
        // A newly started row occupies the first slot. Insert it into
        // the canonical order of the already sorted older slots.
        if later != 0 && first > (later & 1023) {
            let item = first;
            first = later & 1023;
            let last = later >> 10;
            later = if last != 0 && last < item {
                last | (item << 10)
            } else {
                item | (last << 10)
            };
        }
        (first
            | (self.pass << 10)
            | ((self.backup[0] as usize) << 18)
            | ((self.backup[1] as usize) << 22)
            | (later << 26))
            << 14
    }
    fn unpack(code: usize) -> Self {
        let x = code >> 14;
        Self::from_slots(
            (x & 1023) | ((x >> 26) << 10),
            (x >> 10) & 255,
            [((x >> 18) & 15) as u8, ((x >> 22) & 15) as u8],
        )
    }
}
fn release_one(room: &mut Free, row: &Row, k: usize, bz: usize, drop: bool) {
    if drop {
        room[bz] += 1
    }
    if row.release2[k] > 0 {
        room[row.release2[k]] += 1;
    }
    if row.release[k] > 0 {
        room[row.release[k]] += 1
    }
}
fn finish(st: &State, row: &Row, a: Pending, bz: usize, drop: bool) -> Option<(i32, Free, Action)> {
    let k = 1 - a.k;
    let mut room = st.room;
    release_one(&mut room, row, k, bz, drop);
    let mut product = cheap(&room);
    let mut via = 0;
    let mut style = 0;
    room[a.z] += 1;
    if row.entry != 0 && !a.fused {
        room[row.entry] += 1;
        via = cheap(&room);
        // Consume whichever pair makes the lowest temporary tier possible.
        style = if via == row.entry { 2 } else { 1 };
        // Also allow the first addition to occur before the second product.
        let mut earlier = st.room;
        earlier[a.z] += 1;
        earlier[row.entry] += 1;
        let prior = cheap(&earlier);
        earlier[prior] -= 1;
        release_one(&mut earlier, row, k, bz, drop);
        let last = cheap(&earlier);
        if prior + last < via + product {
            via = prior;
            product = last;
            style = 3
        }
    }
    room[row.exit] -= 1;
    if room[row.exit] < 0 {
        return None;
    }
    Some((
        (bz + product + via + row.exit) as i32,
        room,
        Action::Finish {
            open: a,
            product,
            via,
            style,
        },
    ))
}

#[derive(Default, Clone, Copy)]
enum Action {
    #[default]
    Start,
    Add {
        dst: usize,
        left: usize,
        right: usize,
        z: usize,
    },
    Next(usize),
    Reserve {
        lane: usize,
        tier: usize,
    },
    Restore(usize),
    Begin {
        open: Pending,
        first: usize,
    },
    Finish {
        open: Pending,
        product: usize,
        via: usize,
        style: u8,
    },
    Row {
        index: usize,
        first: usize,
        z: [usize; 4],
    },
    Copy {
        lane: usize,
        tier: usize,
        export: bool,
        stay: bool,
    },
}
#[derive(Clone, Copy, Default)]
struct State {
    copies: u16,
    stamp: u32,
    previous: usize,
    via: Action,
    room: Free,
    cost: i32,
}
struct Search {
    short: bool,
    table: Vec<State>,
    pending: std::collections::HashMap<usize, State>,
    queue: BinaryHeap<Reverse<(i32, u16, u32, usize)>>,
    stamp: u32,
    salt: u32,
    count: Counts,
}
fn encode(rows: usize, b: [u8; 2]) -> usize {
    (rows << 8) | ((b[0] as usize) << 4) | b[1] as usize
}
fn decode(code: usize) -> (usize, [u8; 2]) {
    (
        (code >> 8) & 63,
        [((code >> 4) & 15) as u8, (code & 15) as u8],
    )
}
fn cheap(room: &Free) -> usize {
    (1..TIERS).find(|&z| room[z] > 0).unwrap()
}
fn update(
    mut room: Free,
    row: &Row,
    index: usize,
    first: usize,
    bz: [usize; 2],
    release: [bool; 2],
) -> Option<(i32, Free, Action)> {
    let mut z = [0; 4];
    let mut acc = row.entry;
    let mut price = bz[0] + bz[1];
    for (i, k) in [first, 1 - first].into_iter().enumerate() {
        if release[k] {
            room[bz[k]] += 1
        }
        if row.release2[k] > 0 {
            room[row.release2[k]] += 1;
        }
        if row.release[k] > 0 {
            room[row.release[k]] += 1
        }
        let product = cheap(&room);
        price += product;
        z[i * 2] = product;
        if acc == 0 {
            acc = product
        } else {
            room[acc] += 1;
            acc = if i == 0 { cheap(&room) } else { row.exit };
            z[i * 2 + 1] = acc;
            price += acc;
        }
        room[acc] -= 1;
        if room[acc] < 0 {
            return None;
        }
    }
    Some((price as i32, room, Action::Row { index, first, z }))
}
struct Bounds {
    channels: [Channel; 2],
    budget: i32,
    n: usize,
    remaining: [i32; 64],
}
impl Bounds {
    fn new(gap: &Gap, f: &Frame, extra: i32) -> Self {
        let n = gap.rows.len();
        let mut remaining = [0; 64];
        for (m, base) in remaining.iter_mut().enumerate().take(1 << n) {
            for (j, row) in gap.rows.iter().enumerate() {
                if m & (1 << j) == 0 {
                    *base += (row.exit + 2 + usize::from(row.entry != 0)) as i32
                }
            }
        }
        Self {
            channels: gap.channels.unwrap_or(f.channels),
            budget: f.old + extra,
            n,
            remaining,
        }
    }
    fn min(&self, mask: usize, status: [u8; 2], open: Pending) -> i32 {
        let left = self.n - mask.count_ones() as usize;
        let mut price = self.remaining[mask];
        price -= open.paid();
        for (j, (c, &a)) in self.channels.iter().zip(&status).enumerate() {
            let count = left + usize::from(c.needs(a)) - open.used(j);
            let z = c.tier(a);
            price += (z * count).min(z + count) as i32
        }
        price
    }
}
impl Search {
    fn new() -> Self {
        Self {
            table: vec![State::default(); STATES],
            pending: std::collections::HashMap::new(),
            queue: BinaryHeap::new(),
            short: false,
            stamp: 0,
            salt: 0,
            count: Counts::default(),
        }
    }
    fn get(&self, code: usize) -> State {
        if code < STATES {
            self.table[code]
        } else {
            self.pending.get(&code).copied().unwrap_or_default()
        }
    }
    fn relax(&mut self, mask: usize, b: [u8; 2], open: Pending, mut state: State, bounds: &Bounds) {
        self.count.edges += 1;
        let code = encode(mask, b) | open.code();
        let old = self.get(code);
        // Every completion adds zero or more copy instructions, so
        // copies already emitted form an admissible secondary bound.
        if self.short && state.previous != X {
            state.copies = self.get(state.previous).copies
                + u16::from(matches!(
                    state.via,
                    Action::Copy { .. } | Action::Reserve { .. }
                ));
        }
        if old.stamp == self.stamp && (old.cost, old.copies) <= (state.cost, state.copies) {
            return;
        }
        let floor = state.cost + bounds.min(mask, b, open);
        if floor > bounds.budget {
            return;
        }
        state.stamp = self.stamp;
        if code < STATES {
            self.table[code] = state
        } else {
            self.pending.insert(code, state);
        }
        let tie = (code as u32 ^ self.salt).wrapping_mul(2654435761);
        self.queue.push(Reverse((floor, state.copies, tie, code)));
    }
    fn solve(&mut self, f: &Frame, g: &Gap, s: &Settings, salt: u32) -> Option<(i32, Vec<Action>)> {
        let bounds = Bounds::new(g, f, s.spend.max(s.debt) as i32);
        self.stamp += 1;
        self.salt = salt;
        self.short = s.short;
        self.queue.clear();
        self.pending.clear();
        self.count.gaps += 1;
        self.relax(
            0,
            [0, 0],
            Pending::default(),
            State {
                previous: X,
                room: g.room,
                cost: g.delta,
                ..Default::default()
            },
            &bounds,
        );
        let n = g.rows.len();
        let all = (1usize << n) - 1;
        while let Some(Reverse((floor, copies, _, code))) = self.queue.pop() {
            let (mask, b) = decode(code);
            let open = Pending::unpack(code);
            let st = self.get(code);
            if copies != st.copies || st.cost + bounds.min(mask, b, open) != floor {
                continue;
            }
            self.count.states += 1;
            if mask == all && open.pass == g.fixed.len() {
                assert_eq!(st.room, g.after);
                let mut actions = vec![];
                let mut at = code;
                while at != 0 {
                    let node = self.get(at);
                    actions.push(node.via);
                    at = node.previous
                }
                actions.reverse();
                return Some((st.cost - f.old, actions));
            }
            let done = if g.locked.is_empty() {
                0
            } else {
                open.completed(mask)
            };
            if let Some(item) = g.fixed.get(open.pass) {
                if let Some(room) = item.place(st.room, mask, open, done) {
                    let via = Action::Next(open.pass);
                    self.relax(
                        mask,
                        b,
                        Pending {
                            pass: open.pass + 1,
                            ..open
                        },
                        State {
                            previous: code,
                            room,
                            via,
                            cost: st.cost,
                            stamp: 0,
                            copies: 0,
                        },
                        &bounds,
                    )
                }
            }
            let bz = std::array::from_fn(|j| bounds.channels[j].tier(b[j]));
            let drop: [bool; 2] = std::array::from_fn(|j| bounds.channels[j].release(b[j]));
            let need: [bool; 2] = std::array::from_fn(|j| bounds.channels[j].needs(b[j]));
            let left = n - mask.count_ones() as usize;
            let todo: [usize; 2] = std::array::from_fn(|j| left - open.used(j));
            let release: [bool; 2] = std::array::from_fn(|j| todo[j] == 1 && drop[j]);
            let ready: [bool; 2] =
                std::array::from_fn(|j| todo[j] > 1 || (!need[j] && open.backup[j] == 0));
            if ready == [true; 2] {
                for (i, row) in g.rows.iter().enumerate() {
                    if mask & (1 << i) != 0 || open.occupies(i) {
                        continue;
                    }
                    if !row.ready(open.pass, mask) || row.arrival.iter().any(|&p| p > open.pass) {
                        continue;
                    }
                    let row = &row.at(open.pass, g.locked.get(i), done);
                    let mut best = None;
                    let flip = (salt as usize >> i) & 1;
                    for first in [flip, 1 - flip] {
                        if let Some((cost, room, via)) = update(st.room, row, i, first, bz, release)
                        {
                            if best
                                .as_ref()
                                .is_none_or(|x: &State| x.cost > st.cost + cost)
                            {
                                best = Some(State {
                                    room,
                                    via,
                                    cost: st.cost + cost,
                                    previous: code,
                                    stamp: 0,
                                    copies: 0,
                                })
                            }
                        }
                    }
                    if let Some(next) = best {
                        self.relax(mask | 1 << i, b, open, next, &bounds)
                    }
                }
            }
            if s.defer && open.z > 0 {
                self.delayed(code, st, g, s, &bounds);
            }
            for j in 0..open.count() {
                let (held, others) = open.split(j);
                if s.defer && others.occupies(held.index) {
                    continue;
                }
                let k = 1 - held.k;
                if ready[k]
                    && g.rows[held.index].arrival[k] <= open.pass
                    && g.rows[held.index].ready(open.pass, mask)
                {
                    if let Some((price, room, via)) = finish(
                        &st,
                        &g.rows[held.index].at(open.pass, g.locked.get(held.index), done),
                        held,
                        bz[k],
                        release[k],
                    ) {
                        self.relax(
                            mask | 1 << held.index,
                            b,
                            others,
                            State {
                                room,
                                cost: st.cost + price,
                                previous: code,
                                via,
                                stamp: 0,
                                copies: 0,
                            },
                            &bounds,
                        )
                    }
                }
            }
            if s.pause > 0 && open.count() < s.pending {
                for (index, row) in g.rows.iter().enumerate() {
                    if mask & (1 << index) != 0 || (!s.defer && open.occupies(index)) {
                        continue;
                    }
                    let row = &row.at(open.pass, g.locked.get(index), done);
                    for k in 0..2 {
                        if !ready[k]
                            || row.arrival[k] > open.pass
                            || (s.defer && open.consumed(index, k))
                        {
                            continue;
                        }
                        let mut free = st.room;
                        release_one(&mut free, row, k, bz[k], release[k]);
                        let first = cheap(&free);
                        for fused in [false, true] {
                            if fused
                                && (row.entry == 0
                                    || !row.ready(open.pass, mask)
                                    || (s.defer && open.has_sum(index)))
                            {
                                continue;
                            }
                            if fused {
                                free[row.entry] += 1
                            }
                            let mut choices = 0;
                            for z in first.min(if fused { row.entry } else { first })..TIERS {
                                if free[z] <= 0 {
                                    continue;
                                }
                                let held = Pending {
                                    index,
                                    k,
                                    fused,
                                    z,
                                    pass: open.pass,
                                    backup: open.backup,
                                    extra: open.slots() as u32,
                                };
                                let mut room = free;
                                room[z] -= 1;
                                let via = Action::Begin { open: held, first };
                                let price = bz[k] + z + if fused { first } else { 0 };
                                self.relax(
                                    mask,
                                    b,
                                    held,
                                    State {
                                        room,
                                        cost: st.cost + price as i32,
                                        previous: code,
                                        via,
                                        stamp: 0,
                                        copies: 0,
                                    },
                                    &bounds,
                                );
                                choices += 1;
                                if choices >= s.pause {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if !g.locked.is_empty() {
                continue;
            }
            for j in 0..2 {
                if todo[j] == 0 {
                    continue;
                }
                let c = bounds.channels[j];
                let price = st.cost + bz[j] as i32;
                // Keep the original value while borrowing a lower tier for
                // a run of reads. Returning to the original costs no read.
                if open.backup[j] > 0 {
                    let mut a = open;
                    let mut active = b;
                    active[j] = (b[j] & SENT) | (open.backup[j] - 1);
                    a.backup[j] = 0;
                    let mut room = st.room;
                    room[bz[j]] += 1;
                    self.relax(
                        mask,
                        active,
                        a,
                        State {
                            room,
                            cost: st.cost,
                            previous: code,
                            via: Action::Restore(j),
                            stamp: 0,
                            copies: 0,
                        },
                        &bounds,
                    )
                } else if s.reserve && todo[j] > 1 {
                    for z in 1..=s.hot.min(bz[j] - 1) {
                        if st.room[z] <= 0 {
                            continue;
                        }
                        let mut a = open;
                        a.backup[j] = (b[j] & 7) + 1;
                        let mut active = b;
                        active[j] = (b[j] & SENT) | z as u8;
                        let mut room = st.room;
                        room[z] -= 1;
                        self.relax(
                            mask,
                            active,
                            a,
                            State {
                                room,
                                cost: price,
                                previous: code,
                                via: Action::Reserve { lane: j, tier: z },
                                stamp: 0,
                                copies: 0,
                            },
                            &bounds,
                        )
                    }
                }
                for z in 1..=s.hot {
                    if open.backup[j] != 0 {
                        break;
                    }
                    if st.room[z] <= 0 || z == bz[j] {
                        continue;
                    }
                    let mut active = b;
                    active[j] = (b[j] & SENT) | z as u8;
                    let mut room = st.room;
                    room[z] -= 1;
                    if drop[j] {
                        room[bz[j]] += 1
                    }
                    let via = Action::Copy {
                        lane: j,
                        tier: z,
                        export: false,
                        stay: false,
                    };
                    self.relax(
                        mask,
                        active,
                        open,
                        State {
                            room,
                            cost: price,
                            previous: code,
                            via,
                            stamp: 0,
                            copies: 0,
                        },
                        &bounds,
                    )
                }
                if need[j] {
                    for stay in [false, true] {
                        if !stay && open.backup[j] != 0 {
                            continue;
                        }
                        let mut room = st.room;
                        if !stay && drop[j] {
                            room[bz[j]] += 1
                        }
                        let z = c.terminal;
                        if room[z] <= 0 {
                            continue;
                        }
                        room[z] -= 1;
                        let mut active = b;
                        active[j] = SENT | if stay { b[j] } else { OUT };
                        let via = Action::Copy {
                            lane: j,
                            tier: z,
                            export: true,
                            stay,
                        };
                        self.relax(
                            mask,
                            active,
                            open,
                            State {
                                room,
                                cost: price,
                                previous: code,
                                via,
                                stamp: 0,
                                copies: 0,
                            },
                            &bounds,
                        )
                    }
                }
            }
        }
        None
    }
}

struct Edit {
    pivot: [i32; 4],
    fork: bool,
    crossed: bool,
    relay: bool,
    chains: usize,
    deferred: usize,
    paired: bool,
    vacancy: i32,
    slide: usize,
    path: usize,
    bounds: [usize; 2],
    updates: Vec<(usize, usize)>,
    lo: usize,
    hi: usize,
    at: usize,
    removed: Vec<usize>,
    ops: Vec<Line>,
    cost: i32,
    tie: u32,
    rows: usize,
}
fn emit(p: &Program, f: &Frame, g: &Gap, actions: &[Action]) -> Vec<Line> {
    let mut list = Vec::<Line>::new();
    let right = |i: usize, k: usize, shared| g.locked.get(i).map_or(shared, |lock| lock.right[k]);
    let product_op = |other, shared| {
        let (a, b) = if f.across {
            (shared, other)
        } else {
            (other, shared)
        };
        Op {
            code: Code::Mul,
            a,
            b,
        }
    };
    let mut ids = f.channels.map(|c| c.input);
    let mut backup = [X; 2];
    for &act in actions {
        match act {
            Action::Start => unreachable!(),
            Action::Add {
                dst,
                left,
                right,
                z,
            } => list.push((
                dst,
                Op {
                    code: Code::Add,
                    a: left,
                    b: right,
                },
                z,
            )),
            Action::Restore(j) => {
                ids[j] = backup[j];
                backup[j] = X
            }
            Action::Reserve { lane, tier } => {
                let x = ids[lane];
                let v = p.tiers.len() + list.len();
                backup[lane] = x;
                list.push((
                    v,
                    Op {
                        code: Code::Copy,
                        a: x,
                        b: x,
                    },
                    tier,
                ));
                ids[lane] = v;
            }
            Action::Next(i) => list.push(g.fixed[i].line),
            Action::Copy {
                lane,
                tier,
                export,
                stay,
            } => {
                let v = if export {
                    f.channels[lane].output
                } else {
                    p.tiers.len() + list.len()
                };
                let x = ids[lane];
                list.push((
                    v,
                    Op {
                        code: Code::Copy,
                        a: x,
                        b: x,
                    },
                    tier,
                ));
                if !stay {
                    ids[lane] = v
                }
            }
            Action::Begin { open, first } => {
                let row = &g.rows[open.index];
                let k = open.k;
                let v = row.dots[k];
                list.push((
                    v,
                    product_op(row.left[k], right(open.index, k, ids[k])),
                    if open.fused { first } else { open.z },
                ));
                if open.fused {
                    list.push((
                        row.mid,
                        Op {
                            code: Code::Add,
                            a: v,
                            b: row.src,
                        },
                        open.z,
                    ))
                }
            }
            Action::Finish {
                open,
                product,
                via,
                style,
            } => {
                let row = &g.rows[open.index];
                let k = 1 - open.k;
                let v = row.dots[k];
                let u = if open.fused {
                    row.mid
                } else {
                    row.dots[open.k]
                };
                let add = |a, b| Op {
                    code: Code::Add,
                    a,
                    b,
                };
                if style == 3 {
                    list.push((row.mid, add(u, row.src), via))
                }
                list.push((
                    v,
                    product_op(row.left[k], right(open.index, k, ids[k])),
                    product,
                ));
                let op = match style {
                    1 => {
                        list.push((row.mid, add(u, v), via));
                        add(row.mid, row.src)
                    }
                    2 => {
                        list.push((row.mid, add(v, row.src), via));
                        add(row.mid, u)
                    }
                    3 => add(row.mid, v),
                    _ => add(u, v),
                };
                list.push((row.dest, op, row.exit));
            }
            Action::Row { index, first, z } => {
                let row = &g.rows[index];
                let mut acc = row.src;
                for (i, k) in [first, 1 - first].into_iter().enumerate() {
                    let v = row.dots[k];
                    // A redirected left operand can have a different SSA id.
                    // Keep the symbolic product in A then B order.
                    let op = product_op(row.left[k], right(index, k, ids[k]));
                    list.push((v, op, z[i * 2]));
                    if acc != X {
                        let w = if i == 0 { row.mid } else { row.dest };
                        list.push((
                            w,
                            Op {
                                code: Code::Add,
                                a: v,
                                b: acc,
                            },
                            z[i * 2 + 1],
                        ));
                        acc = w
                    } else {
                        acc = v
                    }
                }
            }
        }
    }
    list
}
fn apply(p: &Program, edits: &[Edit]) -> Result<Program, String> {
    if edits.is_empty() {
        return Ok(p.clone());
    }
    let mut tiers = p.tiers.clone();
    let mut skip = vec![false; p.tiers.len()];
    let max_temps = edits.iter().map(|e| e.ops.len()).max().unwrap();
    let mut ids = vec![X; p.tiers.len() + max_temps];
    for (i, x) in ids[..N].iter_mut().enumerate() {
        *x = i
    }
    for e in edits {
        for &(src, tier) in &e.updates {
            tiers[src] = tier;
        }
        for &v in &e.removed {
            skip[v] = true
        }
    }
    let mut out = Program {
        ops: vec![],
        tiers: tiers[..N].to_vec(),
        outputs: vec![],
    };
    let mut push = |v: usize, mut op: Op, z: usize| -> Result<(), String> {
        op.a = ids[op.a];
        op.b = ids[op.b];
        if op.a == X || op.b == X || z == 0 {
            return Err("invalid inlined row update".into());
        }
        ids[v] = out.tiers.len();
        out.ops.push(op);
        out.tiers.push(z);
        Ok(())
    };
    let mut at = 0;
    for i in 0..=p.ops.len() {
        if at < edits.len() && edits[at].at == i {
            for &(v, op, z) in &edits[at].ops {
                push(v, op, z)?
            }
            at += 1;
        }
        if i < p.ops.len() && !skip[N + i] {
            push(N + i, p.ops[i], tiers[N + i])?
        }
    }
    out.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
    let expected = edits.iter().map(|e| e.cost).sum::<i32>();
    let observed = crate::trace::ordered(&out)? as i32 - p.score() as i32;
    if observed != expected {
        return Err(format!("cohort expected {expected:+}, got {observed:+}"));
    }
    out.addresses()?;
    Ok(out)
}
pub fn sweep(
    p: &Program,
    s: &Settings,
    seed: u32,
    detail: bool,
) -> Result<(Program, Value), String> {
    let t = Trace::new(p)?;
    let mut second = vec![0; t.life.len()];
    for (i, op) in p.ops.iter().enumerate() {
        for v in [op.a, op.b] {
            if i + 1 < t.life[v].1 {
                second[v] = i + 1
            }
        }
    }
    let mut rng = Mt::native(seed ^ 0x653a19a1);
    let mut groups = collect(&t, s);
    if s.band.is_some() {
        let region = t.region(s.band);
        groups.retain(|team| region.contains(&team[team.len() / 2].products[0]));
    }
    rng.shuffle(&mut groups);
    let mut sol = Search::new();
    let mut duo = 0;
    let mut slides = 0;
    let mut rank = vec![0usize; p.ops.len() + 1];
    if detail || s.shift > 0 || s.cross > 0 || s.pivot != 0 {
        for (i, op) in p.ops.iter().enumerate() {
            rank[i + 1] = rank[i] + usize::from(op.code == Code::Mul);
        }
    }
    if s.pivot != 0 {
        groups.retain(|team| {
            team.iter()
                .flat_map(|q| &q.products)
                .any(|&v| s.sites.iter().any(|&r| r.abs_diff(rank[v - N + 1]) <= 16))
        });
    }
    let mut forks = 0;
    let mut shifts = 0;
    let mut cross = 0;
    let mut relays = 0;
    let links = paths::Index::new(&t, s, &groups, &second)?;
    let mut paths = 0;
    let leases = bypass::Index::new(&t, s.bypass);
    let mut bypasses = 0;
    let mut candidates = Vec::new();
    let mut free = ((4..=6).contains(&s.bias) && s.pack).then(|| vacancy::Index::new(&t));
    for family in groups.iter().take(s.groups) {
        sol.count.groups += 1;
        let Some(mut f) = Frame::extract(&t, family, &second, s) else {
            continue;
        };
        sol.count.frames += 1;
        let copies = f.gaps.len();
        flex::expand(&t, &mut f, s.flex, s.ports, &mut rng);
        bypasses += leases.expand(&t, &mut f, s.bypass, &mut rng);
        paths += links.expand(&t, &mut f);
        slides += slide::expand(&mut f, s.slide, &mut rng);
        let before_forks = f.gaps.len();
        forks += fork::expand(&t, &mut f, s.fork);
        let after_forks = f.gaps.len();
        shifts += shift::expand(&t, &mut f, s.shift, &rank, &s.sites, &mut rng);
        let before_cross = f.gaps.len();
        if s.cross > 0 && s.tiles > 0 {
            let mut sources = (1..copies)
                .chain(before_forks..after_forks)
                .collect::<Vec<_>>();
            cross += shift::cross(&t, &mut f, &mut sources, s.cross, &rank, &s.sites, &mut rng);
        }
        let before_relays = f.gaps.len();
        relays += relay::expand(&t, &mut f, s.relay, &mut rng);
        let mut best = None::<Edit>;
        for (index, g) in f.gaps.iter().enumerate() {
            duo += usize::from(g.paired);
            let Some((cost, actions)) = sol.solve(&f, g, s, rng.seed32()) else {
                continue;
            };
            let tie = rng.seed32();
            sol.count.feasible += 1;
            sol.count.improving += usize::from(cost < 0);
            if s.debt > 0 && cost != s.debt as i32 {
                continue;
            }
            if s.pivot == 0
                && best
                    .as_ref()
                    .is_some_and(|b| (b.cost, b.tie) <= (cost, tie))
            {
                continue;
            }
            let ops = emit(p, &f, g, &actions);
            let (bounds, updates) = flex::exterior(&t, &f, g);
            if cost == 0
                && updates.is_empty()
                && f.removed.len() == f.hi - f.lo
                && ops.len() == f.removed.len()
                && ops.iter().enumerate().all(|(i, &(v, op, z))| {
                    let index = i + f.lo;
                    let old = p.ops[index];
                    v == index + N
                        && p.tiers[v] == z
                        && (op == old || op.code == Code::Add && op.a == old.b && op.b == old.a)
                })
            {
                continue;
            }
            let mut edit = Edit {
                pivot: [0; 4],
                crossed: index >= before_cross && index < before_relays,
                relay: index >= before_relays,
                fork: index < before_relays && g.fixed.iter().any(|r| r.line.0 >= p.tiers.len()),
                chains: g.rows.iter().filter(|r| r.dependency != 0).count(),
                deferred: actions
                    .iter()
                    .filter(|x| matches!(x, Action::Add { .. }))
                    .count(),
                paired: g.paired,
                vacancy: 0,
                slide: g.slide,
                path: g.path.len(),
                bounds,
                updates,
                lo: f.lo,
                hi: f.hi,
                at: g.cut,
                removed: f.removed.clone(),
                ops,
                cost,
                tie,
                rows: g.rows.len(),
            };
            if s.pivot != 0 {
                edit.pivot = shift::displacement(&t, &edit, &rank, &s.sites, s.pivot);
                if edit.pivot[3] == 0 && cost >= 0 {
                    continue;
                }
                if best.as_ref().is_some_and(|b| {
                    (b.cost, -b.pivot[3], b.tie) <= (edit.cost, -edit.pivot[3], edit.tie)
                }) {
                    continue;
                }
            }
            if let Some(index) = &mut free {
                edit.vacancy = index.change(&edit);
            }
            if s.pack {
                candidates.push(edit);
            } else {
                best = Some(edit);
            }
        }
        if let Some(e) = best {
            candidates.push(e)
        }
    }
    if s.pack {
        candidates = packing::pack(candidates, s.keep, s.bias);
    }
    if s.pivot != 0 && !s.pack {
        candidates.sort_unstable_by_key(|e| (e.cost, -e.pivot[3], e.tie));
    } else {
        candidates.sort_unstable_by_key(|e| (e.cost, e.tie));
    }
    let mut chosen = Vec::<Edit>::new();
    let mut updates = vec![];
    let mut rows = 0;
    let mut exchanged = 0;
    let mut shifted = 0;
    let mut margin = s.spend.max(s.debt) as i32;
    for e in candidates {
        if e.cost > margin
            || chosen
                .iter()
                .any(|b| e.bounds[0] <= b.bounds[1] && b.bounds[0] <= e.bounds[1])
        {
            continue;
        }
        if detail || e.cost != 0 {
            updates.push(json!({"old":[e.lo,e.hi],"exterior":e.path,"rank":if detail{Some([rank[e.lo],rank[e.hi]])}else{None},"extent":e.bounds,"tiers":e.updates,"cut":e.at,"rows":e.rows,"cost":e.cost,"removed":e.removed.len(),"written":e.ops.len()}))
        }
        rows += e.rows;
        margin -= e.cost.max(0);
        exchanged += e.path;
        shifted += e.slide;
        chosen.push(e);
        if chosen.len() >= s.keep {
            break;
        }
    }
    chosen.sort_unstable_by_key(|e| e.at);
    let q = apply(p, &chosen)?;
    let pivots = chosen
        .iter()
        .map(|e| e.pivot)
        .filter(|a| a[3] > 0)
        .collect::<Vec<_>>();
    let relayed = chosen.iter().filter(|e| e.relay).count();
    let crossed = chosen.iter().filter(|e| e.crossed).count();
    let forked = chosen.iter().filter(|e| e.fork).count();
    let chains = chosen.iter().map(|e| e.chains).sum::<usize>();
    let deferred = chosen.iter().map(|e| e.deferred).sum::<usize>();
    let paired = chosen.iter().filter(|e| e.paired).count();
    let vacancies = chosen.iter().map(|e| e.vacancy).sum::<i32>();
    #[cfg(test)]
    if free.is_some() {
        assert_eq!(
            vacancies,
            vacancy::count(&Trace::new(&q)?) - vacancy::count(&t)
        );
    }
    let z = sol.count;
    let out = json!({"relays":relays,"relayed":relayed,"cross":cross,"crossed":crossed,"pivots":pivots,"shifts":shifts,"forks":forks,"forked":forked,"chains":chains,"deferred":deferred,"duo":duo,"paired":paired,"vacancy":vacancies,"slides":slides,"shifted":shifted,"paths":paths,"exchanged":exchanged,"bypasses":bypasses,"pool":groups.len(),"tried":z.groups,"frames":z.frames,"gaps":z.gaps,"states":z.states,
        "edges":z.edges,"feasible":z.feasible,"improving":z.improving,"accepted":chosen.len(),"rows":rows,"cases":updates,
        "lift":p.score()as i32-q.score()as i32,"removed":p.ops.len()as i32-q.ops.len()as i32});
    Ok((q, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::sha256;
    #[test]
    fn grouped_relay_and_unfinished_row_replay() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        for (pause, obstacles, score, key) in [
            (0, 0, 62036, "25227a8f415b918e"),
            (1, 0, 62035, "cbeb7edc115ff26a"),
            (0, 6, 62036, "337a6bc78c1d686a"),
            (1, 6, 62031, "d6ab61b259d47b01"),
            (2, 6, 62023, "7780c6e1ea035013"),
        ] {
            let s = Settings {
                groups: 9999,
                pause,
                obstacles,
                ..Default::default()
            };
            let (q, stats) = sweep(&p, &s, 65123, false).unwrap();
            let ir = q.emit().unwrap();
            assert!(sha256(&ir).starts_with(key));
            assert_eq!(Program::parse(&ir).unwrap().verify().unwrap(), score);
            assert_eq!(stats["lift"], 62036 - score);
        }
    }
    #[test]
    fn unfinished_rows_have_canonical_keys() {
        let mut code = None;
        for order in [
            [0, 1, 2],
            [1, 2, 0],
            [1, 0, 2],
            [0, 2, 1],
            [2, 1, 0],
            [2, 0, 1],
        ] {
            let mut pending = Pending::default();
            for i in order {
                let next = Pending {
                    index: i,
                    k: i % 2,
                    z: 5 - i,
                    fused: i == 1,
                    pass: 49,
                    backup: [3, 2],
                    extra: pending.slots() as u32,
                };
                pending = Pending::unpack(next.code());
            }
            assert_eq!(pending.code(), *code.get_or_insert(pending.code()));
            assert_eq!(pending.count(), 3);
            assert_eq!(pending.paid(), 4);
            assert_eq!(pending.used(0), 2);
            for j in 0..3 {
                let (selected, others) = pending.split(j);
                assert!(pending.consumed(selected.index, selected.k));
                assert!(!others.occupies(selected.index));
                assert_eq!(others.count(), 2);
                assert_eq!(others.pass, 49);
                assert_eq!(others.backup, [3, 2]);
            }
        }
    }
    #[test]
    fn tree_groups_cover_single_partial_groups() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let s = Settings {
            max: 3,
            ..Default::default()
        };
        let mut keys = std::collections::BTreeSet::new();
        for group in tree::families(&t, &s) {
            let mut owners = std::collections::BTreeSet::new();
            for row in group {
                assert!(owners.insert(row.owner));
                keys.insert((row.owner, row.src, row.dest));
            }
        }
        for group in collect(&t, &s) {
            for row in group {
                assert!(keys.contains(&(row.owner, row.src, row.dest)));
            }
        }
    }
    #[test]
    fn product_vacancies_match_full_rescan() {
        let mut p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        for draw in 0..10 {
            let config = Settings {
                groups: 170,
                pause: 1,
                pending: 1 + draw % 2,
                tree: draw % 3 == 0,
                internal: true,
                pack: true,
                bias: 4 + (draw % 3) as i32,
                tiles: if draw % 3 == 1 { 2 } else { 0 },
                obstacles: if draw % 2 == 0 { 3 } else { 42 },
                across: draw % 2 == 1,
                left: 5,
                flex: 4,
                ports: true,
                paths: 40,
                slide: 2,
                capture: 4,
                duo: 8,
                defer: draw >= 3,
                bypass: 4,
                reserve: true,
                ..Default::default()
            };
            let (q, _) = sweep(&p, &config, 128796 + draw as u32, false).unwrap();
            assert!(q.score() <= p.score());
            p = q;
        }
    }
    #[test]
    fn deferred_products_consume_two_inputs_but_one_sum_slot() {
        let open = Pending::default().with_sum(2, 0, 3).with_sum(2, 1, 3);
        assert!(open.has_sum(2));
        assert_eq!(open.count(), 2);
        assert_eq!(open.completed(0), 3 << 4);
        assert_eq!(open.paid(), 3);
        assert_eq!(open.used(0), 1);
        assert_eq!(open.used(1), 1);
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let config = Settings {
            groups: 400,
            pause: 2,
            pending: 3,
            defer: true,
            tiles: 2,
            obstacles: 28,
            max: 3,
            pack: true,
            ..Default::default()
        };
        let (q, c) = sweep(&p, &config, 12951022, false).unwrap();
        assert!(q.verify().unwrap() <= p.score());
        assert!(c["deferred"].as_u64().unwrap() > 0);
        q.addresses().unwrap();
    }
    #[test]
    fn chained_updates_wait_for_preceding_partial() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let config = Settings {
            groups: 420,
            pause: 1,
            pending: 3,
            defer: true,
            chain: true,
            tiles: 2,
            obstacles: 56,
            capture: 6,
            duo: 6,
            max: 3,
            pack: true,
            bias: 9,
            ..Default::default()
        };
        let (q, c) = sweep(&p, &config, 13131722, false).unwrap();
        assert!(q.verify().unwrap() <= p.score());
        assert!(c["chains"].as_u64().unwrap() > 0, "{c}");
        q.addresses().unwrap();
    }
    #[test]
    fn inserted_fork_survives_repeated_packet_edits() {
        let mut p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let mut accepted = 0;
        for draw in 0..5 {
            let s = Settings {
                groups: 410,
                pause: 2,
                pending: 2,
                max: 3,
                tiles: 3,
                obstacles: 42,
                defer: true,
                chain: draw % 2 == 0,
                pack: true,
                bias: if draw == 4 { 6 } else { 10 },
                fork: 10,
                capture: 4,
                slide: 2,
                paths: 24,
                ports: true,
                flex: 3,
                duo: 4,
                ..Default::default()
            };
            let (q, c) = sweep(&p, &s, 14501722 + draw, false).unwrap();
            assert!(q.verify().unwrap() <= p.score());
            assert!(c["forks"].as_u64().unwrap() > 0);
            accepted += c["forked"].as_u64().unwrap();
            q.addresses().unwrap();
            p = q;
        }
        assert!(accepted > 0);
    }
    #[test]
    fn product_and_sum_shift_rebuilds_last_uses() {
        let mut p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let mut shifted = 0;
        for draw in 0..4 {
            let s = Settings {
                groups: 220,
                pause: 2,
                pending: 2,
                max: 3,
                tiles: 3,
                obstacles: 42,
                defer: true,
                chain: draw % 2 == 0,
                pack: true,
                bias: 3,
                fork: 4,
                shift: 12,
                sites: vec![69, 3548],
                capture: 4,
                paths: 24,
                ports: true,
                flex: 3,
                duo: 4,
                ..Default::default()
            };
            let (q, c) = sweep(&p, &s, 14871722 + draw, false).unwrap();
            assert!(q.verify().unwrap() <= p.score());
            assert!(c["shifts"].as_u64().unwrap() > 0);
            shifted += c["shifted"].as_u64().unwrap();
            q.addresses().unwrap();
            p = q;
        }
        assert!(shifted > 0);
    }
    #[test]
    fn shifted_fixed_pair_and_rewired_input_share_a_frame() {
        let mut p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let mut accepted = 0;
        for draw in 0..4 {
            let s = Settings {
                groups: 260,
                pause: 2,
                pending: 2,
                max: 2,
                tiles: 3,
                obstacles: 42,
                defer: true,
                pack: true,
                bias: 11,
                fork: 8,
                shift: 6,
                capture: 6,
                duo: 4,
                cross: 16,
                sites: vec![69, 3548],
                ..Default::default()
            };
            let (q, c) = sweep(&p, &s, 15401802 + draw, false).unwrap();
            assert!(q.verify().unwrap() <= p.score());
            q.addresses().unwrap();
            assert!(c["cross"].as_u64().unwrap() > 0);
            accepted += c["crossed"].as_u64().unwrap();
            p = q;
        }
        assert!(accepted > 0);
    }
    #[test]
    fn arithmetic_relay_bridges_two_tier_lifetimes() {
        let mut p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let mut accepted = 0;
        for draw in 0..4 {
            let paid = draw == 0;
            let s = Settings {
                groups: 340,
                pause: 2,
                pending: 2,
                max: 2,
                tiles: 3,
                obstacles: 42,
                defer: true,
                pack: !paid,
                debt: usize::from(paid),
                bias: 12,
                relay: 16,
                chain: draw > 1,
                ..Default::default()
            };
            let (q, c) = sweep(&p, &s, 16301912 + draw, false).unwrap();
            assert!(q.verify().unwrap() <= p.score() + usize::from(paid));
            q.addresses().unwrap();
            let t = Trace::new(&q).unwrap();
            assert!(c["relays"].as_u64().unwrap() > 0);
            let added = c["relayed"].as_u64().unwrap() as usize;
            if added > 0 {
                assert!(t.relayed.contains(&true))
            }
            assert_eq!(q.ops.len(), p.ops.len() + added);
            accepted += added;
            p = q;
        }
        assert!(accepted > 0);
    }
    #[test]
    fn arithmetic_pivot_points_in_requested_direction() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let mut count = 0;
        for pivot in [3, -4] {
            let s = Settings {
                groups: 260,
                pause: 2,
                pending: 2,
                max: 2,
                tiles: 3,
                obstacles: 42,
                defer: true,
                pack: true,
                bias: 3,
                pivot,
                shift: 8,
                sites: (50..4096).step_by(50).collect(),
                ..Default::default()
            };
            let (q, c) = sweep(&p, &s, 15101722, false).unwrap();
            assert!(q.verify().unwrap() <= p.score());
            for e in c["pivots"].as_array().unwrap() {
                assert!(
                    e[1].as_i64().unwrap() * pivot as i64 > 0
                        || e[2].as_i64().unwrap() * pivot as i64 > 0
                );
                count += 1;
            }
        }
        assert!(count > 0);
    }
    #[test]
    fn schedule_and_occupancy_survive_repeated_resynthesis() {
        let mut p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        for draw in 0..8 {
            let s = Settings {
                groups: 220,
                pause: 1,
                pending: 1 + draw % 2,
                tree: draw >= 3,
                tiles: if draw == 5 || draw == 6 { 2 } else { 0 },
                internal: draw >= 2,
                obstacles: if draw % 2 == 1 { 45 } else { 2 + draw },
                across: draw % 2 == 1,
                left: 8,
                flex: 4,
                ports: draw > 0,
                short: draw >= 3,
                capture: 4,
                duo: 8,
                defer: draw >= 3,
                slide: 3,
                paths: 50,
                bypass: 4,
                reserve: true,
                hot: 1 + draw % 4,
                spend: 1,
                ..Default::default()
            };
            let (q, _) = sweep(&p, &s, 3 + draw as u32, false).unwrap();
            assert!(q.verify().unwrap() <= p.score() + s.spend);
            q.addresses().unwrap();
            p = q;
        }
    }
}
