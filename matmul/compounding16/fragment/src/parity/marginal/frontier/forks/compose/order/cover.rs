//! Reassign individual raw reads between an exterior source and
//! several mobile copies. Both the choice of carrier and its last
//! actual user are variables. A product can issue before its old
//! copy if a different owner supplies the operand. The copy may
//! then disappear. Only the chosen demand groups are flexible.
use super::{
    jumps::Clock, sources, Engine, Flexibility, Instruction, Op, Options, Row, Trace, N, T, UNSET,
};
use sutro16::Code;

pub(super) const OMIT: usize = 65_180;
pub(super) const CHANGE: usize = OMIT + 1;
pub(super) const RETARGET: usize = 65_185;
const TEMP_OPEN: usize = 65_186;
const TEMP_MOVE: usize = TEMP_OPEN + 2;
const TEMP_USE: usize = TEMP_MOVE + 2;
pub(super) const END: usize = TEMP_USE + 2;
// The interval after the bridge selectors and before the holding
// selectors is free. Pack a pair of three-bit multiplication choices.
// A distinct code is needed even if just the second group changed.
pub(super) const JOIN: usize = 65_020;
pub(super) fn joined(v: usize) -> bool {
    (JOIN..JOIN + 68).contains(&v)
}
pub(super) fn reverse(v: usize) -> bool {
    (JOIN + 64..JOIN + 68).contains(&v)
}
pub(super) fn double(v: usize) -> bool {
    joined(v) && (0..2).all(|p| (TEMP_OPEN..TEMP_USE).contains(&port_code(v, p)))
}
fn pack(v: usize) -> usize {
    match v {
        0 => 0,
        CHANGE..RETARGET => 1 + v - CHANGE,
        RETARGET => unreachable!("a multiply cannot retarget a copy"),
        TEMP_OPEN..END => 5 + (v - TEMP_OPEN) / 2,
        _ => unreachable!("invalid multiplication choice"),
    }
}
pub(super) fn port_code(v: usize, port: usize) -> usize {
    if !joined(v) {
        return v;
    }
    if reverse(v) {
        return TEMP_OPEN + 2 * (((v - JOIN - 64) >> port) & 1) + port;
    }
    let choice = ((v - JOIN) >> (3 * port)) & 7;
    match choice {
        0 => 0,
        1..=4 => CHANGE + choice - 1,
        _ => TEMP_OPEN + 2 * (choice - 5) + port,
    }
}
pub(super) fn edited(v: usize) -> bool {
    (OMIT..END).contains(&v) || joined(v)
}
pub(super) fn both(v: usize) -> bool {
    joined(v) && port_code(v, 0) != 0 && port_code(v, 1) != 0
}
pub(super) fn temp_port(code: usize) -> Option<usize> {
    (TEMP_OPEN..END).contains(&code).then_some(code & 1)
}
pub(super) fn opens(code: usize) -> bool {
    (TEMP_OPEN..TEMP_USE).contains(&code)
        || joined(code) && (0..2).any(|p| (TEMP_OPEN..TEMP_USE).contains(&port_code(code, p)))
}

#[derive(Clone, Copy, Debug)]
pub struct Cover {
    /// Radius around a candidate mobile copy in the collapsed order.
    /// Zero disables grouping.
    pub gap: usize,
    /// Maximum number of groups with intersecting position ranges.
    pub width: usize,
    /// 1 allow omitting a copy, 2 include siblings, 4 include groups
    /// with a single copy and no additional direct product users.
    /// 8 allow another exterior owner with matching output users,
    /// 16 also admit unmatched owners, 32 require a second owner.
    /// 64 allow extra copies at product users, 128 include groups of
    /// direct product reads, 256 use only those direct groups, 512
    /// prioritize sources on tier 3. 1024 restrict to groups with
    /// sparse links, 2048 use consecutive direct product pairs.
    /// 4096 allow independent groups on both ports of one product.
    /// 8192 also allow two temporary copies before that product.
    pub mask: usize,
}
impl Default for Cover {
    fn default() -> Self {
        Self {
            gap: 0,
            width: 2,
            mask: 7,
        }
    }
}

#[derive(Clone, Copy)]
struct Demand {
    id: usize,
    owner: usize,
    port: usize,
    product: bool,
    destination: usize,
}
struct Group {
    owners: Vec<usize>,
    demands: Vec<Demand>,
    cross: bool,
    later: u64,
    slot: usize,
}

#[derive(Default)]
pub(super) struct Policy {
    groups: Vec<Group>,
    index: Vec<Option<(usize, usize)>>,
    second: Vec<Option<(usize, usize)>>,
    optional: bool,
    temporary: bool,
    double: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Route {
    pub op: Op,
    pub variant: usize,
    pub state: u64,
    pub read: usize,
    pub retire: bool,
    pub peer: usize,
    pub peer_retire: bool,
}
impl Route {
    pub fn flip(self) -> Self {
        Self {
            read: self.peer,
            retire: self.peer_retire,
            peer: self.read,
            peer_retire: self.retire,
            ..self
        }
    }
    pub fn opens(self) -> bool {
        opens(self.variant)
    }
    pub fn mobile(self, v: usize) -> bool {
        if joined(self.variant) {
            let port = usize::from(v == self.op.b);
            temp_port(port_code(self.variant, port)).is_some()
        } else {
            v == self.read && temp_port(self.variant).is_some()
        }
    }
    pub fn releases(self) -> bool {
        let port = usize::from(self.read == self.op.b);
        (TEMP_MOVE..TEMP_USE).contains(&port_code(self.variant, port))
    }
    pub fn begin(
        self,
        c: &mut impl Engine,
        t: &Trace<'_>,
        price: usize,
        row: &mut Row,
        visits: &mut usize,
    ) -> Result<(), String> {
        if self.opens() {
            let event = Instruction {
                fixed: price as i32,
                data: [UNSET; 2],
                raw: true,
                result: self.read,
            };
            row.step(c, &event, |_| false, visits)?;
            row.normalize(c, t)?;
        }
        Ok(())
    }
    pub fn skip(self) -> bool {
        self.variant == OMIT
    }
}

fn range(clock: &Clock, cfg: Options, ids: &[usize]) -> (usize, usize) {
    let (mut lo, mut hi) = (usize::MAX, 0);
    for &id in ids {
        let (a, b) = clock.range(id, cfg);
        lo = lo.min(a);
        hi = hi.max(b);
    }
    (lo, hi)
}

/// Prefer other raw labels with several direct product users and
/// matching outputs. Choosing a partner only controls eligibility.
/// The DP still chooses each product source independently.
fn alternate(t: &Trace<'_>, mobile: &[bool; T], id: usize, seed: u64, c: Cover) -> Option<usize> {
    use std::cmp::Reverse;
    if c.mask & 8 == 0 {
        return None;
    }
    let current = t.p.ops[id].a;
    let alias = &t.reads[N + id];
    let shape = |i: usize| t.tags[N + i] >> 16;
    let near = |i: usize| i.abs_diff(id) <= c.gap;
    let mut best = None;
    for i in id.saturating_sub(c.gap)
        ..id.saturating_add(c.gap)
            .saturating_add(1)
            .min(t.p.ops.len())
    {
        let op = t.p.ops[i];
        if op.code != Code::Mul {
            continue;
        }
        for x in sources(op) {
            if mobile[t.p.tiers[x]]
                || t.tags[x] == t.tags[current]
                || (t.tags[x] ^ t.tags[current]) & 256 != 0
            {
                continue;
            }
            let mut matching = 0;
            let mut count = 0;
            for &j in &t.reads[x] {
                if !near(j) || t.p.ops[j].code != Code::Mul {
                    continue;
                }
                count += 1;
                matching += usize::from(alias.iter().any(|&a| shape(a) == shape(j)));
            }
            if matching == 0 && c.mask & 16 == 0 {
                continue;
            }
            let rank = if seed == 0 {
                i.abs_diff(id) as u64
            } else {
                crate::parity::search::mix(seed ^ (x as u64))
            };
            let key = (Reverse(matching), Reverse(count), rank, x);
            if best.is_none_or(|old| key < old) {
                best = Some(key);
            }
        }
    }
    best.map(|p| p.3)
}

impl Policy {
    pub fn new(
        t: &Trace<'_>,
        mobile: &[bool; T],
        clock: &Clock,
        cfg: Options,
        f: Flexibility,
    ) -> Result<Self, String> {
        let Cover { gap, width, mask } = f.cover;
        if gap == 0 {
            return Ok(Self::default());
        }
        let temporary = mask & 64 != 0;
        if !(1..=if temporary { 8 } else { 16 }).contains(&width)
            || mask > 16383
            || mask & 8192 != 0 && mask & 4160 != 4160
            || mask & 384 != 0 && !temporary
        {
            return Err(
                "invalid raw cover width, mask or direct grouping without temporary copies".into(),
            );
        }
        if f.raw_swaps != 0
            || f.handoff_gap != 0
            || f.share_gap != 0
            || f.alias_reads
            || f.bridges
            || f.bypass
            || f.raw_hold_gap != 0
            || f.pivot_gap != 0
            || f.redirect_gap != 0
        {
            return Err("use raw cover on a separate step from other raw edits".into());
        }
        let n = t.p.ops.len();
        let mut policy = Self {
            groups: vec![],
            index: vec![None; n],
            second: if mask & 4096 != 0 {
                vec![None; n]
            } else {
                vec![]
            },
            optional: mask & 1 != 0,
            double: mask & 8192 != 0,
            temporary,
        };
        let candidate = |i: usize, base: usize| {
            let alias = N + i;
            t.p.ops[i].code == Code::Copy
                && mobile[t.p.tiers[alias]]
                && t.tags[alias] >> 31 != 0
                && !t.reads[alias].is_empty()
                && t.reads[alias]
                    .iter()
                    .all(|&u| t.p.ops[u].code == Code::Mul && u.abs_diff(base) <= gap)
        };
        let mut seeds = vec![];
        let mut roots = vec![];
        let mut marked = vec![false; n];
        for &[_, id] in &clock.links {
            marked[id] = true;
        }
        for i in cfg.lo..cfg.hi.min(n) {
            if candidate(i, i) && mask & 256 == 0 {
                roots.push((i, None));
            }
            if mask & 384 != 0 && t.p.ops[i].code == Code::Mul {
                for v in sources(t.p.ops[i]) {
                    if !mobile[t.p.tiers[v]]
                        && t.reads[v]
                            .iter()
                            .any(|&u| u > i && u - i <= gap && t.p.ops[u].code == Code::Mul)
                    {
                        roots.push((i, Some(v)));
                    }
                }
            }
        }
        for (i, direct) in roots {
            let source = direct.unwrap_or(t.p.ops[i].a);
            let pair = if direct.is_some() && mask & 2048 != 0 {
                t.reads[source]
                    .iter()
                    .copied()
                    .find(|&u| u > i && u - i <= gap && t.p.ops[u].code == Code::Mul)
            } else {
                None
            };
            let nearby = |u: usize| pair.map_or(u.abs_diff(i) <= gap, |end| u == i || u == end);
            let partner = if direct.is_some() {
                None
            } else {
                alternate(t, mobile, i, cfg.seed, f.cover)
            };
            if mask & 32 != 0 && partner.is_none() {
                continue;
            }
            let cross = partner.is_some();
            let mut owners = if direct.is_some() {
                vec![source]
            } else {
                vec![source, N + i]
            };
            if let Some(q) = partner {
                owners.push(q);
            }
            let mut ids = vec![i];
            let anchors = std::iter::once(source).chain(partner);
            for root in anchors.clone() {
                for &u in &t.reads[root] {
                    if u == i || !nearby(u) {
                        continue;
                    }
                    if t.p.ops[u].code == Code::Mul {
                        ids.push(u);
                    } else if direct.is_none()
                        && !cross
                        && owners.len() < 4
                        && mask & 2 != 0
                        && candidate(u, i)
                    {
                        owners.push(N + u);
                        ids.push(u);
                    }
                }
            }
            if ids.len() == 1 && mask & 4 == 0 {
                continue;
            }
            let priority = if cross {
                0
            } else if direct.is_some() {
                2
            } else {
                1 + 2 * usize::from(ids.len() == 1)
            } + 4 * usize::from(mask & 512 != 0 && t.p.tiers[source] != 3);
            for &v in &owners[1..] {
                if Some(v) != partner {
                    ids.extend_from_slice(&t.reads[v]);
                }
            }
            let linked = ids.iter().filter(|&&id| marked[id]).count();
            if mask & 1024 != 0 && linked == 0 {
                continue;
            }
            let priority = priority + 8 * usize::from(mask & 1024 != 0 && linked < 2);
            let (mut lo, mut hi) = range(clock, cfg, &ids);
            // Any other original source read which could interleave
            // must participate, even though its operand stays fixed.
            loop {
                let mut extended = false;
                for root in anchors.clone() {
                    for &u in &t.reads[root] {
                        let (a, b) = clock.range(u, cfg);
                        if b < lo || a > hi || ids.contains(&u) {
                            continue;
                        }
                        ids.push(u);
                        lo = lo.min(a);
                        hi = hi.max(b);
                        extended = true;
                    }
                }
                if !extended {
                    break;
                }
            }
            let mut later = 0;
            for root in anchors {
                if t.reads[root].iter().any(|&u| clock.range(u, cfg).0 > hi) {
                    later |= if root == source { 1 } else { 4 };
                }
            }
            let order = if cfg.seed == 0 {
                (hi - lo) as u64
            } else {
                crate::parity::search::mix(cfg.seed ^ i as u64)
            };
            let demands = ids
                .iter()
                .map(|&id| {
                    let op = t.p.ops[id];
                    let port = sources(op).position(|v| owners.contains(&v)).unwrap();
                    let owner = owners
                        .iter()
                        .position(|&x| x == if port == 0 { op.a } else { op.b })
                        .unwrap();
                    Demand {
                        id,
                        port,
                        owner,
                        product: op.code == Code::Mul && nearby(id),
                        destination: owners.iter().position(|&x| x == N + id).unwrap_or(0),
                    }
                })
                .collect();
            seeds.push((
                (priority, order, i),
                lo,
                hi,
                Group {
                    owners,
                    demands,
                    cross,
                    later,
                    slot: 0,
                },
            ));
        }
        seeds.sort_unstable_by_key(|s| s.0);
        let mut pressure = vec![0u32; n];
        let mut busy = vec![Vec::<(usize, usize)>::new(); t.tags.len()];
        for (_, lo, hi, mut group) in seeds {
            if group.demands.iter().any(|d| {
                let Some((g, i)) = policy.index[d.id] else {
                    return false;
                };
                mask & 4096 == 0
                    || t.p.ops[d.id].code != Code::Mul
                    || policy.second[d.id].is_some()
                    || policy.groups[g].demands[i].port == d.port
            }) {
                continue;
            }
            let occupied =
                std::iter::once(group.owners[0]).chain(group.cross.then(|| group.owners[2]));
            if occupied
                .clone()
                .any(|v| busy[v].iter().any(|&(a, b)| b >= lo && a <= hi))
            {
                continue;
            }
            let active = &mut pressure[lo..=hi];
            let used = active.iter().fold(0, |a, b| a | *b);
            let available = !used & ((1 << width) - 1);
            if available == 0 {
                continue;
            }
            let slot = available.trailing_zeros() as usize;
            for v in occupied {
                busy[v].push((lo, hi));
            }
            group.slot = slot * if temporary { 8 } else { 4 };
            for x in active {
                *x |= 1 << slot;
            }
            for (i, d) in group.demands.iter().enumerate() {
                let entry = Some((policy.groups.len(), i));
                if policy.index[d.id].is_some() {
                    policy.second[d.id] = entry;
                } else {
                    policy.index[d.id] = entry;
                }
            }
            policy.groups.push(group);
        }
        Ok(policy)
    }

    pub fn participants(&self, which: &mut [bool]) {
        for group in &self.groups {
            which[group.owners[0]] = true;
            if group.cross {
                which[group.owners[2]] = true;
            }
        }
    }
    pub fn crossings(&self) -> usize {
        self.second.iter().filter(|x| x.is_some()).count()
    }
    pub fn count(&self) -> usize {
        self.groups.len()
    }

    pub fn offers(
        &self,
        id: usize,
        base: (Op, usize),
        state: u64,
        done: impl Fn(usize) -> bool,
    ) -> Choices {
        let Some(pair) = self.second.get(id).copied().flatten() else {
            return self.single(
                id,
                base,
                state,
                &done,
                self.index.get(id).copied().flatten(),
            );
        };
        let first = self.index[id].unwrap();
        let port = self.groups[first.0].demands[first.1].port;
        let mut out = Choices::default();
        for left in self.single(id, base, state, &done, Some(first)) {
            for right in self.single(id, base, state, &done, Some(pair)) {
                let (a, b) = if port == 0 {
                    (left, right)
                } else {
                    (right, left)
                };
                // The two activation orders can free different occupied
                // slots before the first transfer. Price them separately.
                let dual = a.opens() && b.opens();
                if dual && !self.double {
                    continue;
                }
                let code = pack(a.variant) + (pack(b.variant) << 3);
                let (main, peer) = if b.opens() && !dual { (b, a) } else { (a, b) };
                let joint = Route {
                    op: Op {
                        code: Code::Mul,
                        a: a.op.a,
                        b: b.op.b,
                    },
                    variant: if code == 0 { 0 } else { JOIN + code },
                    state: state ^ a.state ^ b.state,
                    read: main.read,
                    retire: main.retire,
                    peer: peer.read,
                    peer_retire: peer.retire,
                };
                if dual {
                    let rev = JOIN + 64 + pack(a.variant) - 5 + 2 * (pack(b.variant) - 5);
                    out.other.push(Route {
                        variant: rev,
                        ..joint.flip()
                    });
                }
                if out.first.is_none() {
                    out.first = Some(joint);
                } else {
                    out.other.push(joint);
                }
            }
        }
        out
    }
    fn single(
        &self,
        id: usize,
        base: (Op, usize),
        state: u64,
        done: &impl Fn(usize) -> bool,
        entry: Option<(usize, usize)>,
    ) -> Choices {
        let (op, variant) = base;
        let normal = Route {
            op,
            variant,
            state,
            read: UNSET,
            retire: false,
            peer: UNSET,
            peer_retire: false,
        };
        let mut out = Choices::default();
        let Some((g, i)) = entry else {
            out.first = Some(normal);
            return out;
        };
        let group = &self.groups[g];
        let d = group.demands[i];
        debug_assert_eq!(variant, 0);
        let source = group.owners[0];
        let exterior = if group.cross { 5 } else { 1 };
        // With a second exterior owner, the fourth bit records which
        // raw label the one live mobile alias carries. In a group with
        // just one exterior owner all four bits can be used as slots.
        let debt = (state >> group.slot) & if self.temporary { 63 } else { 15 };
        let other = state ^ (debt << group.slot);
        let role = |k: usize, binding: u64| {
            if group.cross && (k == 2 || k == 1 && binding != 0) {
                1
            } else {
                0
            }
        };
        let binding = if group.cross { debt & 8 } else { 0 };
        let mut before = group.later;
        let mut after = before;
        let mut products = [0u32; 2];
        let mut copies = 0;
        let mut forced = group.later;
        for m in &group.demands {
            if done(m.id) {
                continue;
            }
            let label = m.owner;
            before |= 1 << label;
            if m.id != id {
                after |= 1 << label;
                if m.product {
                    products[role(label, 0)] += 1;
                } else if m.destination == 0 {
                    forced |= 1 << label;
                } else {
                    copies += 1;
                    if !self.optional && !group.cross {
                        forced |= 1;
                    }
                }
            }
        }
        for (k, &v) in group.owners.iter().enumerate().skip(1) {
            if exterior & (1 << k) == 0 && !done(v - N) {
                before &= !(1 << k);
                if v != N + id {
                    after &= !(1 << k);
                }
            }
        }
        // Unborn exterior owners count as reserved capacity here.
        // The ordinary dependency check still guards any actual read.
        let live = before ^ debt ^ binding;
        let mut issue = |mut route: Route, mask: u64, binding: u64| {
            if forced & !mask != 0 {
                return;
            }
            for (r, &count) in products[..1 + usize::from(group.cross)].iter().enumerate() {
                let origin = 1 << (2 * r);
                let aliases = if binding == 8 * r as u64 {
                    mask & 15 & !exterior
                } else {
                    0
                } | (mask & (16 << r));
                let carriers = aliases | (mask & origin);
                if count > 0 && carriers == 0
                    || aliases.count_ones() > count
                    || forced & origin == 0 && copies == 0 && carriers.count_ones() > count
                {
                    return;
                }
            }
            let actual = if mask & 2 == 0 { mask } else { mask | binding };
            route.state = other | ((actual ^ after) << group.slot);
            if out.first.is_none() {
                out.first = Some(route);
            } else {
                out.other.push(route);
            }
        };
        if d.destination != 0 && self.optional {
            issue(
                Route {
                    variant: OMIT,
                    read: source,
                    ..normal
                },
                live,
                binding,
            );
        }
        for (k, &v) in group.owners.iter().enumerate() {
            let bit = 1 << k;
            if live & bit == 0 {
                continue;
            }
            if d.product {
                if role(k, binding) != role(d.owner, 0) {
                    continue;
                }
            } else if d.destination != 0 {
                if bit & exterior == 0 {
                    continue;
                }
            } else if k != d.owner {
                continue;
            }
            let mut step = Route { read: v, ..normal };
            if k != d.owner {
                step.variant = if op.code == Code::Copy {
                    RETARGET
                } else {
                    CHANGE + k
                };
                if d.port == 0 {
                    step.op.a = v;
                } else {
                    step.op.b = v;
                }
                if step.op.code == Code::Copy {
                    step.op.b = v;
                }
            }
            let (active, owner) = if d.destination == 0 {
                (live, binding)
            } else {
                (live | (1 << d.destination), if k == 2 { 8 } else { 0 })
            };
            issue(step, active, owner);
            issue(
                Route {
                    retire: true,
                    ..step
                },
                active ^ bit,
                owner,
            );
        }
        if d.product && self.temporary {
            let r = role(d.owner, 0);
            let origin = 1 << (2 * r);
            let temp = 16 << r;
            let v = group.owners[2 * r];
            let mut action = Route {
                read: v,
                variant: TEMP_USE + d.port,
                ..normal
            };
            if d.port == 0 {
                action.op.a = v;
            } else {
                action.op.b = v;
            }
            if live & temp != 0 {
                issue(action, live, binding);
                issue(
                    Route {
                        retire: true,
                        ..action
                    },
                    live ^ temp,
                    binding,
                );
            } else if live & origin != 0 {
                // Inserting and immediately retiring an alias at its
                // first product costs at least a direct source read.
                issue(
                    Route {
                        variant: TEMP_OPEN + d.port,
                        ..action
                    },
                    live | temp,
                    binding,
                );
                issue(
                    Route {
                        variant: TEMP_MOVE + d.port,
                        ..action
                    },
                    (live ^ origin) | temp,
                    binding,
                );
            }
        }
        out
    }

    pub fn restore(
        &self,
        ops: &mut [Op],
        edits: &[[usize; 2]],
        selected: &[usize],
    ) -> Result<(usize, usize, usize), String> {
        if self.groups.is_empty() {
            return Ok((0, 0, 0));
        }
        let mut order = (0..ops.len()).collect::<Vec<_>>();
        for &[a, b] in edits {
            order[a] = b;
        }
        let mut changes = 0;
        let mut omitted = 0;
        let mut retargeted = 0;
        for (&code, &id) in selected.iter().zip(&order) {
            if !edited(code) {
                continue;
            }
            let primary = self.index[id].ok_or("lost raw cover owner")?;
            let peer = self.second.get(id).copied().flatten();
            let entries = [Some(primary), if joined(code) { peer } else { None }];
            for (g, i) in entries.into_iter().flatten() {
                let group = &self.groups[g];
                let d = group.demands[i];
                let code = port_code(code, d.port);
                if code == 0 {
                    continue;
                }
                if code == OMIT {
                    if d.destination == 0 {
                        return Err("invalid raw cover omission".into());
                    }
                    omitted += 1;
                    continue;
                }
                if ops[id].code == Code::Copy {
                    retargeted += 1;
                } else {
                    changes += 1;
                }
                let k = if code == RETARGET {
                    2
                } else if temp_port(code).is_some() {
                    if d.owner == 2 && group.cross {
                        2
                    } else {
                        0
                    }
                } else {
                    code - CHANGE
                };
                let v = *group.owners.get(k).ok_or("lost raw cover carrier")?;
                if d.port == 0 {
                    ops[id].a = v;
                    if ops[id].code == Code::Copy {
                        ops[id].b = v;
                    }
                } else {
                    ops[id].b = v;
                }
            }
        }
        Ok((changes, omitted, retargeted))
    }
}
#[derive(Default)]
pub(super) struct Choices {
    first: Option<Route>,
    other: Vec<Route>,
}
impl Iterator for Choices {
    type Item = Route;
    fn next(&mut self) -> Option<Self::Item> {
        self.other.pop().or_else(|| self.first.take())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    // One optional load and four products. The alias can stand for
    // either label. Check every order, including ones where products
    // issue before the load, against direct source enumeration.
    #[test]
    fn actual_retirements_enumerate_every_complete_assignment_once() {
        let homes = [0, N, 0, 1, 1];
        let op = |i: usize| Op {
            code: if i == 0 { Code::Copy } else { Code::Mul },
            a: homes[i],
            b: if i == 0 { 0 } else { 2 },
        };
        let group = Group {
            owners: vec![0, N, 1],
            cross: true,
            later: 0,
            slot: 0,
            demands: [0, 1, 0, 2, 2]
                .into_iter()
                .enumerate()
                .map(|(id, owner)| Demand {
                    id,
                    owner,
                    port: 0,
                    product: id != 0,
                    destination: usize::from(id == 0),
                })
                .collect(),
        };
        let policy = Policy {
            groups: vec![group],
            index: (0..5).map(|id| Some((0, id))).collect(),
            second: vec![],
            optional: true,
            temporary: false,
            double: false,
        };
        let mut count = 0;
        for mut k in 0..5usize.pow(5) {
            let ids: [usize; 5] = std::array::from_fn(|_| {
                let id = k % 5;
                k /= 5;
                id
            });
            if ids.iter().copied().collect::<BTreeSet<_>>().len() != 5 {
                continue;
            }
            count += 1;
            let mut rows = vec![(0, [UNSET; 5])];
            for (at, &id) in ids.iter().enumerate() {
                let mut next = vec![];
                for (state, path) in rows {
                    for choice in policy.offers(id, (op(id), 0), state, |i| ids[..at].contains(&i))
                    {
                        let mut v = path;
                        if !choice.skip() {
                            v[id] = choice.op.a;
                        }
                        next.push((choice.state, v));
                    }
                }
                rows = next;
            }
            let mut expected = BTreeSet::from([[UNSET, 0, 0, 1, 1]]);
            for source in 0..2 {
                let mut v = [source, 0, 0, 1, 1];
                for mask in 1..16 {
                    let mut valid = true;
                    for (x, slot) in v.iter_mut().enumerate().skip(1) {
                        let label = usize::from(x > 2);
                        *slot = label;
                        if mask & (1 << (x - 1)) != 0 {
                            if label != source
                                || ids.iter().position(|&i| i == x)
                                    < ids.iter().position(|&i| i == 0)
                            {
                                valid = false;
                                break;
                            }
                            *slot = N;
                        }
                    }
                    if valid {
                        expected.insert(v);
                    }
                }
            }
            assert!(rows.iter().all(|(state, _)| *state == 0));
            assert_eq!(rows.len(), expected.len(), "order {ids:?}");
            assert_eq!(
                rows.into_iter().map(|(_, v)| v).collect::<BTreeSet<_>>(),
                expected,
                "order {ids:?}"
            );
        }
        assert_eq!(count, 120);
    }

    // Synthetic retirement graph. Each product independently chooses
    // either a direct raw input or its already-issued copy. Every issued
    // copy must have at least one actual reader.
    #[test]
    fn both_ports_match_the_cartesian_product_of_operand_choices() {
        let group = |port: usize| {
            let mut demands = vec![Demand {
                id: port,
                owner: 0,
                port: 0,
                product: false,
                destination: 1,
            }];
            for id in 2..6 {
                demands.push(Demand {
                    id,
                    owner: ((id - 2) >> port) & 1,
                    port,
                    product: true,
                    destination: 0,
                });
            }
            Group {
                owners: vec![port, N + port],
                demands,
                cross: false,
                later: 0,
                slot: 4 * port,
            }
        };
        let policy = Policy {
            groups: vec![group(0), group(1)],
            index: (0..6)
                .map(|id| {
                    if id < 2 {
                        Some((id, 0))
                    } else {
                        Some((0, id - 1))
                    }
                })
                .collect(),
            second: (0..6).map(|id| (id >= 2).then(|| (1, id - 1))).collect(),
            optional: true,
            temporary: false,
            double: false,
        };
        let ops: [Op; 6] = std::array::from_fn(|i| {
            if i < 2 {
                Op {
                    code: Code::Copy,
                    a: i,
                    b: i,
                }
            } else {
                Op {
                    code: Code::Mul,
                    a: N * ((i - 2) & 1),
                    b: 1 + N * ((i - 2) >> 1),
                }
            }
        });
        let mut count = 0;
        for mut k in 0..6usize.pow(6) {
            let ids: [usize; 6] = std::array::from_fn(|_| {
                let x = k % 6;
                k /= 6;
                x
            });
            if ids.iter().copied().collect::<BTreeSet<_>>().len() != 6 {
                continue;
            }
            count += 1;
            let mut legal = 0u32;
            let mut rows = vec![(0u64, 0u32, [0usize; 6])];
            for (at, &id) in ids.iter().enumerate() {
                let done = |i: usize| ids[..at].contains(&i);
                let mut next = vec![];
                if id >= 2 {
                    legal |= (u32::from(done(0)) + 2 * u32::from(done(1))) << (2 * (id - 2));
                }
                for (state, key, path) in rows {
                    for choice in policy.offers(id, (ops[id], 0), state, done) {
                        let mut trace = path;
                        trace[at] = choice.variant;
                        let mut mask = key;
                        if id >= 2 {
                            let a = choice.op.a;
                            let b = choice.op.b;
                            assert!(a == 0 || a == N);
                            assert!(b == 1 || b == N + 1);
                            mask |=
                                (u32::from(a == N) + 2 * u32::from(b == N + 1)) << (2 * (id - 2));
                        }
                        next.push((choice.state, mask, trace));
                    }
                }
                rows = next;
            }
            let mut seen = BTreeSet::new();
            for (state, key, trace) in rows {
                assert_eq!(state, 0);
                assert_eq!(key & !legal, 0);
                assert!(seen.insert(key));
                for (at, &id) in ids.iter().enumerate() {
                    if id < 2 {
                        assert_eq!(trace[at] == OMIT, key & (0x55 << id) == 0);
                    }
                }
            }
            assert_eq!(seen.len(), 1usize << legal.count_ones());
        }
        assert_eq!(count, 720);
    }
}
