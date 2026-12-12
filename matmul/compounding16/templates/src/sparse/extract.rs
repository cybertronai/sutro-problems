use super::*;
use crate::carrier::Shape;
use calendar::before;

struct Channel {
    origin: usize,
    exits: Vec<usize>,
    mask: Mask,
    paid: i32,
}
#[derive(Clone, Copy)]
pub(super) struct Detach {
    pub mode: usize,
    pub wide: bool,
    pub parks: usize,
    pub park_mode: usize,
    pub hold: bool,
    pub focus: usize,
    pub seed: u64,
    pub mobile: usize,
    pub kind: usize,
    pub defer: usize,
    pub late: usize,
    pub freeze: usize,
}
impl Window {
    /// Pin one two-term reduction to the specified gap in the fixed
    /// strand. "owner" is the one-based multiplication event and "gap"
    /// counts original instructions preceding the new location.
    pub(super) fn pin(&mut self, t: &Trace<'_>, gap: usize, owner: usize) -> bool {
        if owner <= self.lo
            || owner >= self.hi
            || gap < self.lo
            || gap > self.hi
            || t.p.ops[owner].code != Code::Add
        {
            return false;
        }
        let Some(mul) = self
            .tasks
            .iter_mut()
            .find(|job| job.op == owner - 1 && job.copy_tier == 0)
        else {
            return false;
        };
        let row = &mut self.groups[mul.g];
        if row.end != N + owner || row.len != 2 {
            return false;
        }
        let tick = self.fixed.partition_point(|&i| i < gap);
        let i = self.grid.position(tick);
        if self.grid.starts.get(i) != Some(&tick) {
            return false;
        }
        let allowed = self.grid.open & (1 << i);
        mul.available &= allowed;
        row.finish = allowed;
        mul.available != 0
    }

    pub(super) fn take(
        tr: &Trace<'_>,
        ix: &Index,
        s: &Selection,
        cache: &mut Cache,
        detach: Detach,
        profile: profile::Profile,
    ) -> Option<Self> {
        if s.stop <= s.start || s.stop > tr.slots.len() {
            return None;
        }
        let p = tr.p;
        let lo = if s.start == 0 {
            0
        } else {
            tr.slots[s.start - 1] + 1
        };
        let hi = tr.slots.get(s.stop).copied().unwrap_or(p.ops.len());
        let rank = |i: usize| (tr.tags[N + i] >> 16) as usize;
        let raw_id = |v: usize| tr.tags[v] as usize & 511;
        let tier = |v: usize| profile.tier(p, v);
        let z = |v: usize| tier(v) as u8;
        let mut draw = Rng(detach.seed ^ 0x1905306f714ca182);
        let mut moving = (lo..hi)
            .map(|i| {
                let op = p.ops[i];
                if tr.tags[N + i] >> 31 != 0 || !s.labels.contains(&rank(i)) {
                    return false;
                }
                if op.code != Code::Mul || detach.freeze == 0 {
                    return true;
                }
                raw_id(op.a) == detach.focus
                    || raw_id(op.b) == detach.focus
                    || draw.draw(100) >= detach.freeze
            })
            .collect::<Vec<_>>();
        let mut components = vec![NONE; hi - lo];
        let mut groups = Vec::<Group>::new();
        let mut count = 0;
        let mut old_relays = 0usize;
        let mut paid = 0;
        for i in (lo..hi).rev() {
            if !moving[i - lo] {
                continue;
            }
            let v = N + i;
            paid += z(v) as i32;
            if p.ops[i].code == Code::Copy {
                old_relays += 1
            } else {
                count += 1
            }
            if tr.live[v].1 > hi {
                components[i - lo] = groups.len();
                groups.push(Group {
                    end: v,
                    finish: !0,
                    z: z(v),
                    from: vec![],
                    mask: 0,
                    start: 0,
                    len: 0,
                    guide: 0,
                })
            }
            let g = components[i - lo];
            if g == NONE {
                return None;
            }
            if v != groups[g].end {
                groups[g].guide += 100 * (z(v) as i32 - 1)
            }
            let op = p.ops[i];
            if op.code != Code::Mul {
                for u in [op.a, op.b] {
                    if u < N + lo {
                        groups[g].from.push(u)
                    } else if moving[u - N - lo] {
                        components[u - N - lo] = g
                    } else {
                        // This immutable product is a term from the fixed
                        // strand. It becomes readable only after its slot.
                        groups[g].from.push(u)
                    }
                    if op.code == Code::Copy {
                        break;
                    }
                }
            }
        }
        // Retiring a raw input and retaining an outward copy can be
        // separated by many unselected products. Move all copies of that
        // input when there is a single source and at most two exports.
        let parks = arches::bridges(tr, ix, lo, hi, &moving, detach);
        let owner = |mut v: usize| {
            if !parks.is_empty() && raw_id(v) == detach.focus {
                while v >= lo + N {
                    if parks.contains(&v) {
                        return v;
                    }
                    debug_assert_eq!(p.ops[v - N].code, Code::Copy);
                    v = p.ops[v - N].a;
                }
            }
            raw_id(v)
        };
        let mut tasks = vec![];
        let mut symbols = vec![];
        for &i in &tr.slots[s.start..s.stop] {
            if !moving[i - lo] {
                continue;
            }
            if tasks.len() == JOBS {
                return None;
            }
            let op = p.ops[i];
            let g = components[i - lo];
            groups[g].mask |= 1 << tasks.len();
            tasks.push(Task {
                op: i,
                g,
                leads: 0,
                prior: (1u16 << tasks.len()) - 1,
                requires: 0,
                copy_tier: 0,
                x: NONE,
                y: NONE,
                available: 0,
                guide: 0,
            });
            for v in [op.a, op.b] {
                let id = owner(v);
                if !symbols.contains(&id) {
                    symbols.push(id)
                }
            }
        }
        if tasks.is_empty() && groups.is_empty() {
            return None;
        }
        let mut channels = Vec::<Channel>::new();
        for &id in &symbols {
            let symbol = if id < N { id } else { raw_id(id) };
            let matches = |v: usize| owner(v) == id;
            let mut selected = vec![];
            let mut origins = vec![];
            for (j, t) in tasks.iter().enumerate() {
                let op = p.ops[t.op];
                for v in [op.a, op.b] {
                    if !matches(v) {
                        continue;
                    }
                    selected.push((j, v));
                    if v < lo + N || v == id && id >= N {
                        origins.push(v)
                    }
                }
            }
            let mut copies = vec![];
            if detach.mode != 0 {
                for i in lo..hi {
                    let op = p.ops[i];
                    if op.code == Code::Copy && tr.tags[N + i] >> 31 != 0 && matches(op.a) {
                        copies.push(i);
                        if op.a < lo + N || op.a == id && id >= N {
                            origins.push(op.a)
                        }
                    }
                }
            }
            origins.sort_unstable();
            origins.dedup();
            let mut exits = copies
                .iter()
                .filter_map(|&i| {
                    (parks.contains(&(i + N))
                        || ix.reads[i + N]
                            .iter()
                            .any(|&j| j >= hi || !moving[j - lo] && p.ops[j].code != Code::Copy))
                    .then_some(i + N)
                })
                .collect::<Vec<_>>();
            exits.sort_by_key(|&v| (z(v), v));
            // If moving a copy would pull the first selected job across
            // an earlier fixed read, the original timing may disappear.
            // Preserve such carriers in selective modes.
            let deadline = || {
                exits
                    .iter()
                    .flat_map(|&v| ix.reads[v].iter().copied())
                    .filter(|&j| j < hi && !moving[j - lo] && p.ops[j].code != Code::Copy)
                    .min()
                    .unwrap_or(NONE)
            };
            let early = tasks[selected[0].0].op;
            let movable = match detach.mode {
                0 => false,
                1 => true,
                2 => deadline() == NONE,
                3 => symbol == detach.focus,
                4 => deadline() >= early,
                5 => symbol == detach.focus || deadline() == NONE,
                6 => symbol == detach.focus || deadline() >= early,
                _ => Rng(detach.seed ^ ((id as u64 + 1) * 357011)).draw(2) == 0,
            };
            let joined = movable
                && !profile
                    .aliases
                    .iter()
                    .any(|&(_, v, u)| matches(v) || matches(u))
                && origins.len() == 1
                && exits.len() <= 2;
            let start = channels.len();
            if joined {
                channels.push(Channel {
                    origin: origins[0],
                    exits,
                    mask: 0,
                    paid: copies.iter().map(|&i| z(p.ops[i].a) as i32).sum(),
                });
                for i in copies {
                    moving[i - lo] = true
                }
            }
            for (j, old) in selected {
                let v = profile.source(tasks[j].op, old);
                let c = if joined {
                    start
                } else {
                    match channels[start..].iter().position(|q| q.origin == v) {
                        Some(k) => start + k,
                        None => {
                            channels.push(Channel {
                                origin: v,
                                exits: vec![],
                                mask: 0,
                                paid: 0,
                            });
                            channels.len() - 1
                        }
                    }
                };
                channels[c].paid += z(old) as i32;
                channels[c].mask |= 1 << j;
                if symbol < 256 {
                    tasks[j].x = c
                } else {
                    tasks[j].y = c
                }
            }
        }
        // Treat selected copies as independent consumers, including ones
        // whose readers are all fixed. The job must precede its earliest
        // fixed consumer and every selected consumer of its new alias.
        let mut created = vec![];
        // A live-out alias can be the last consumer of a temporary,
        // possibly many additions after the last selected multiplication.
        // Price it as one extra read in the same logical raw channel.
        if (detach.defer > 0 || !parks.is_empty()) && tasks.len() < JOBS {
            let mut rng = Rng(detach.seed ^ 0x5650de951aa0df26);
            let mut choices = vec![];
            for (x, c) in channels.iter().enumerate() {
                let latest = tasks
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| c.mask & (1 << j) != 0)
                    .map(|(_, j)| j.op)
                    .max()?;
                for &v in &c.exits {
                    let is_late = v - N > latest;
                    let due = ix.reads[v]
                        .iter()
                        .any(|&i| i < hi && i < latest && !moving[i - lo]);
                    let bridge = parks.contains(&v);
                    if !bridge && ((detach.late == 0 && !is_late) || (detach.late != 2 && due)) {
                        continue;
                    }
                    let rank = usize::from(bridge) * 128
                        + rng.draw(26)
                        + usize::from(raw_id(v) == detach.focus) * 14
                        + usize::from(is_late) * 26;
                    choices.push((std::cmp::Reverse(rank), x, v));
                }
            }
            choices.sort_unstable();
            for (_, x, v) in choices
                .into_iter()
                .take((detach.defer + parks.len()).min(JOBS - tasks.len()))
            {
                channels[x].exits.retain(|&u| u != v);
                let bit = 1u16 << tasks.len();
                channels[x].mask |= bit;
                created.push((v, bit));
                count += 1;
                tasks.push(Task {
                    op: v - N,
                    g: NONE,
                    leads: 0,
                    prior: 0,
                    requires: 0,
                    copy_tier: z(v),
                    x,
                    y: NONE,
                    available: 0,
                    guide: 0,
                });
            }
        }
        if parks
            .iter()
            .any(|&v| moving[v - N - lo] && !created.iter().any(|&(u, _)| u == v))
        {
            return None;
        }
        if detach.mobile > 0 && tasks.len() < JOBS {
            let mut rng = Rng(detach.seed ^ 0x54f87dfe73c676d1);
            let mut opts = vec![];
            for i in lo..hi {
                let op = p.ops[i];
                if op.code != Code::Copy || tr.tags[N + i] >> 31 == 0 || moving[i - lo] {
                    continue;
                }
                let id = raw_id(op.a);
                let kind = if id == detach.focus {
                    1
                } else if symbols.contains(&id) {
                    2
                } else {
                    4
                };
                if kind & detach.kind == 0 {
                    continue;
                }
                let near = tasks.iter().map(|u| u.op.abs_diff(i)).min().unwrap_or(0);
                let rank = 15 * usize::from(kind == 1)
                    + 9 * usize::from(kind == 2)
                    + 6 * usize::from(p.tiers[N + i] <= 2)
                    + rng.draw(28);
                opts.push((near.min(30) + 50 - rank, i))
            }
            opts.sort_unstable();
            for (_, i) in opts.into_iter().take(detach.mobile.min(JOBS - tasks.len())) {
                let v = p.ops[i].a;
                let x = channels
                    .iter()
                    .position(|c| c.origin == v)
                    .unwrap_or_else(|| {
                        channels.push(Channel {
                            origin: v,
                            exits: vec![],
                            mask: 0,
                            paid: 0,
                        });
                        channels.len() - 1
                    });
                let bit = 1u16 << tasks.len();
                channels[x].mask |= bit;
                channels[x].paid += z(v) as i32;
                created.push((N + i, bit));
                moving[i - lo] = true;
                count += 1;
                tasks.push(Task {
                    op: i,
                    g: NONE,
                    leads: 0,
                    prior: 0,
                    requires: 0,
                    copy_tier: z(N + i),
                    x,
                    y: NONE,
                    available: 0,
                    guide: 0,
                });
            }
        }
        if !created.is_empty() {
            for i in 0..tasks.len() {
                let mut prior = 0;
                for (j, u) in tasks.iter().enumerate() {
                    if u.op < tasks[i].op {
                        prior |= 1u16 << j;
                    }
                }
                let mut requires = 0;
                let x = tasks[i].x;
                let y = tasks[i].y;
                for &(v, bit) in &created {
                    if channels[x].origin == v || (y != NONE && channels[y].origin == v) {
                        requires |= bit
                    }
                }
                tasks[i].prior = prior;
                tasks[i].requires = requires;
            }
        }
        let fixed = (lo..hi).filter(|&i| !moving[i - lo]).collect::<Vec<_>>();
        if fixed.len() >= 128 && !detach.wide || channels.len() > PORTS {
            return None;
        }
        let mut prefix = vec![0usize];
        for &x in &moving {
            prefix.push(prefix.last().unwrap() + usize::from(!x));
        }
        // A copy produced in the fixed strand gets an artificial slot at
        // the start. Its real slot is charged by the old producer later.
        let mut free = tr.room[lo];
        for &(v, nz) in &profile.moves {
            let (a, b, _) = tr.live[v];
            if a <= lo && lo < b {
                free[p.tiers[v]] += 1;
                free[nz] -= 1;
            }
        }
        if free.iter().any(|&n| n < 0) {
            return None;
        }
        let mut used = [0i8; K];
        let mut k = Key {
            todo: ((1u32 << tasks.len()) - 1) as u16,
            ..Key::default()
        };
        let mut refunds = vec![];
        let mut due = vec![];
        let mut raw = vec![];
        let mut blocked = vec![];
        let mut lower = 0;
        let fixed_uses = |v: usize| {
            let mut first = NONE;
            let mut end = 0;
            for &i in &ix.reads[v] {
                if i < lo {
                    continue;
                }
                if i >= hi {
                    return (first, fixed.len() + 1);
                }
                if !moving[i - lo] {
                    let b = prefix[i - lo];
                    first = first.min(b);
                    end = b + 1;
                }
            }
            (first, end)
        };
        let mut points = vec![];
        let mut events = vec![];
        if fixed.len() >= 128 {
            for (i, &m) in moving.iter().enumerate() {
                if m {
                    events.push(prefix[i])
                }
            }
            for v in channels
                .iter()
                .flat_map(|x| std::iter::once(x.origin).chain(x.exits.iter().copied()))
                .chain(groups.iter().flat_map(|g| g.from.iter().copied()))
                .chain(created.iter().map(|x| x.0))
            {
                if v >= lo + N {
                    points.push(prefix[v - N - lo + 1]);
                }
                let (first, last) = fixed_uses(v);
                if first != NONE {
                    points.push(first + 1)
                }
                points.push(last);
            }
        }
        let grid = grid::Grid::new(&points, &events, fixed.len() + 1)?;
        for (i, c) in channels.into_iter().enumerate() {
            let v = c.origin;
            let born = created.iter().any(|&(u, _)| u == v);
            let b = if v < lo + N || born {
                0
            } else {
                prefix[v - N - lo + 1]
            };
            let (_, last) = fixed_uses(v);
            let permanent = last > 0 || b > 0 || detach.hold && parks.contains(&v);
            let mut ex = [0; 2];
            if permanent {
                refunds.push((tier(v), c.mask, last.max(b)))
            }
            blocked.push(v);
            for (h, &x) in c.exits.iter().enumerate() {
                let (first, last) = fixed_uses(x);
                if last == 0 {
                    return None;
                }
                if first != NONE {
                    due.push((i, 1 << (h + 5), first))
                }
                refunds.push((tier(x), c.mask, last));
                blocked.push(x);
                ex[h] = z(x)
            }
            let n = c.mask.count_ones();
            let shape = Shape {
                z: z(v),
                fixed: permanent,
                exits: ex,
                jobs: n as u8,
            };
            let policy = cache.policy(shape);
            let guide = (c.paid - policy.minimum) * 100 / n as i32;
            for (j, t) in tasks.iter_mut().enumerate() {
                if c.mask & (1 << j) != 0 {
                    t.guide += guide
                }
            }
            paid += c.paid;
            lower += policy.minimum;
            k.raw[i] = policy.initial;
            if !born {
                free[tier(v)] += 1;
                used[tier(v)] += 1;
            }
            raw.push(Input {
                origin: v,
                mask: c.mask,
                exits: c.exits,
                available: !before(grid.position(b)),
                policy,
            });
        }
        for t in &mut tasks {
            t.available = raw[t.x].available;
            if t.copy_tier == 0 {
                t.available &= raw[t.y].available
            }
        }
        let mut offset = 0;
        let mut future = vec![];
        for (index, g) in groups.iter_mut().enumerate() {
            g.start = offset;
            let n = g.mask.count_ones() as usize;
            g.len = n + g.from.len();
            offset += g.len;
            if g.len > 10 || offset > PARTS || g.len == 0 {
                return None;
            }
            g.from.sort_by_key(|&v| (v >= N + lo, z(v), v));
            for (j, &v) in g.from.iter().enumerate() {
                k.parts[g.start + j] = if v < N + lo {
                    z(v)
                } else {
                    let ix = (K + future.len()) as u8;
                    future.push((tier(v), !before(grid.position(prefix[v - N - lo + 1]))));
                    ix
                };
                free[tier(v)] += 1;
                used[tier(v)] += 1;
            }
            if n == 0 && g.len == 1 {
                // A sole crossing partial without local arithmetic still
                // has a required outgoing name. Retain one explicit copy.
                k.pending |= 1u64 << index;
                count += 1;
                old_relays = old_relays.checked_sub(1)?;
                lower += g.z as i32;
            } else {
                g.guide /= (n + g.len - 1) as i32;
                lower += (n + g.len) as i32 - 2 + g.z as i32;
            }
        }
        let mut limits = vec![];
        for (v, bit) in created {
            let (first, last) = fixed_uses(v);
            if first != NONE {
                limits.push((bit, first))
            }
            if !blocked.contains(&v) {
                if last == 0 {
                    return None;
                }
                blocked.push(v);
                refunds.push((tier(v), 0, last));
            }
        }
        // If a substitution removes the last movable read of an alias,
        // it now dies at its last immutable read, possibly before this cut.
        let mut release = vec![];
        for &(_, v, _) in &profile.aliases {
            if blocked.contains(&v) || release.iter().any(|&(u, _)| u == v) {
                continue;
            }
            let (_, last) = fixed_uses(v);
            release.push((v, last));
            if last == 0 {
                if v >= N + lo {
                    return None;
                }
                free[tier(v)] += 1
            }
        }
        let mut table = vec![free];
        for &i in &fixed {
            let op = p.ops[i];
            for v in [op.a, op.b] {
                if (tr.live[v].1 == i + 1 || release.contains(&(v, prefix[i - lo + 1])))
                    && !blocked.contains(&v)
                {
                    free[tier(v)] += 1
                }
                if op.code == Code::Copy {
                    break;
                }
            }
            free[tier(N + i)] -= 1;
            if free.iter().any(|&x| x < 0) {
                return None;
            }
            table.push(free)
        }
        grid.compress(&mut table);
        for x in &mut refunds {
            x.2 = grid.position(x.2)
        }
        for x in &mut due {
            x.2 = grid.position(x.2 + 1) - 1
        }
        let mut calendar = Calendar::new(&table, refunds, due);
        for (bit, first) in limits {
            calendar.require(bit, grid.position(first + 1) - 1)
        }
        if calendar.legal(&k, &used) & 1 == 0 {
            return None;
        }
        Some(Self {
            lo,
            hi,
            fixed,
            grid,
            tasks,
            raw,
            groups,
            initial: k,
            used,
            calendar,
            future,
            count,
            old_relays,
            paid,
            lower,
            profile,
        })
    }
}
