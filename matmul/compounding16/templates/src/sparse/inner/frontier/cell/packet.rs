//! Jointly reschedule a direct two-product reduction and rebuild all four
//! input trees on the rest of the timeline. At every exposed gap, one or
//! both products may run, a finished pair may be added, and the sum may
//! transfer to its original outgoing tier. Every capacity constraint uses
//! the original fixed operations at that gap.
mod peer;
use super::*;
use peer::{Hold, Peer};
use sutro16::Op;

// A single tier can contain up to four live inputs and two products,
// plus the active endpoint of an additional input transfer.
#[derive(Clone, Copy, Default)]
struct Room {
    raw: Space,
    fifth: TierSet,
    sixth: TierSet,
    seventh: TierSet,
}
impl Room {
    fn add(&mut self, z: usize) {
        let bit = 1 << z;
        self.seventh |= self.sixth & bit;
        self.sixth |= self.fifth & bit;
        self.fifth |= self.raw.four & bit;
        self.raw.add(z);
    }
    // Removing a movable operation makes the outside allocation equal
    // on either side. Both of its adjacent reservations can then be
    // used in the gap where that operation stood.
    fn unite(&mut self, b: Room) {
        self.raw.one |= b.raw.one;
        self.raw.two |= b.raw.two;
        self.raw.three |= b.raw.three;
        self.raw.four |= b.raw.four;
        self.fifth |= b.fifth;
        self.sixth |= b.sixth;
        self.seventh |= b.seventh;
    }
    fn take(&mut self, z: u8) -> bool {
        if z == 0 {
            return true;
        }
        let bit = 1 << z;
        if self.raw.one & bit == 0 {
            return false;
        }
        let advance = |mask: &mut TierSet, next: TierSet| *mask = (*mask & !bit) | (next & bit);
        advance(&mut self.raw.one, self.raw.two);
        advance(&mut self.raw.two, self.raw.three);
        advance(&mut self.raw.three, self.raw.four);
        advance(&mut self.raw.four, self.fifth);
        advance(&mut self.fifth, self.sixth);
        advance(&mut self.sixth, self.seventh);
        self.seventh &= !bit;
        true
    }
}
#[derive(Clone, Copy)]
enum Turn {
    Raw,
    Tick,
    First,
    Second,
    Close,
    Relay,
    Transfer,
    End,
}
#[derive(Clone, Copy)]
struct Cut {
    step: Step,
    room: Room,
    turn: Turn,
    inside: bool,
    guard: Hold,
}
impl Cut {
    fn outer(step: Step) -> Self {
        Self {
            step,
            room: Room {
                raw: step.event.room,
                ..Room::default()
            },
            turn: Turn::Raw,
            inside: false,
            guard: Hold::default(),
        }
    }
    fn gap(at: usize, room: Room, turn: Turn) -> Self {
        Self {
            step: Step {
                event: Port {
                    bit: 0,
                    before: 0,
                    room: room.raw,
                    slots: 0,
                },
                at,
                read: [EMPTY; 2],
                delete: false,
                done: [0; WIDTH],
            },
            room,
            turn,
            inside: true,
            guard: Hold::default(),
        }
    }
}

#[derive(Clone, Copy)]
struct Pair {
    label: usize,
    k: [usize; 2],
    mul: [usize; 2],
    add: usize,
    user: usize,
}
impl Pair {
    fn new(t: &Trace<'_>, at: usize) -> Option<Self> {
        let op = t.p.ops[at];
        if op.code != Code::Add
            || [op.a, op.b]
                .iter()
                .any(|&v| t.p.ops[v - N].code != Code::Mul)
        {
            return None;
        }
        let mut mul = [op.a - N, op.b - N];
        mul.sort_unstable();
        let k = mul.map(|m| t.tags[N + m].trailing_zeros() as usize);
        Some(Self {
            label: (t.tags[N + at] >> 16) as usize,
            k,
            mul,
            add: at,
            user: t.live[N + at].1 - 1,
        })
    }
}
struct Packet {
    base: Board,
    spec: Pair,
    peer: Option<Peer>,
    cuts: Vec<Cut>,
    end: u8,
    paid: i32,
}
impl Packet {
    fn new(
        t: &Trace<'_>,
        ix: &Index,
        spec: Pair,
        peer: Option<Peer>,
        c: &Options,
        free: Option<&Coloring>,
    ) -> Self {
        let p = &c.inner;
        let base = Board::new(
            t,
            ix,
            spec.k,
            spec.label,
            &Params {
                fixed: true,
                ..p.clone()
            },
            free,
        );
        let [first, second] = spec.mul;
        let begin = first.saturating_sub(p.window);
        let end = (spec.add + 1 + p.window).min(spec.user);
        let fee = t.p.tiers[first + N] + t.p.tiers[second + N];
        let paid = base.paid + fee as i32 + peer.map_or(0, Peer::credit);
        let dest = t.p.tiers[spec.add + N];
        let mut cells = vec![];
        for i in base.indices {
            for &v in &ix.aliases[i] {
                cells.push(v)
            }
        }
        let raw = cells.len();
        cells.extend([N + first, N + second, N + spec.add]);
        let available = |a: usize, b: usize, include_pair: bool| {
            let mut room = Room::default();
            let limit = if include_pair { cells.len() } else { raw };
            for &v in &cells[..limit] {
                let (lo, hi, _) = t.live[v];
                if lo <= a && a < hi {
                    room.add(t.p.tiers[v])
                }
            }
            if let Some(q) = peer.filter(|_| include_pair) {
                q.original(&mut room, a)
            }
            if let Some(f) = free {
                let spare = f.room(a, b);
                for (z, &n) in spare.iter().enumerate().take(p.spare + 1).skip(1) {
                    for _ in 0..n.min(7) {
                        room.add(z)
                    }
                }
            }
            room
        };
        let mut cuts = vec![];
        let suffix = base.steps.partition_point(|s| s.at < end);
        let mut inside = base.steps.partition_point(|s| s.at < begin);
        cuts.extend(base.steps[..inside].iter().copied().map(Cut::outer));
        let cheap = TierSet::MAX >> (K - 1 - p.cheap);
        for at in begin..=end {
            let mut here = available(at, at + 1, true);
            if at == first || at == second || at == spec.add || peer.is_some_and(|q| at == q.index)
            {
                here.unite(available(at + 1, at + 2, true))
            }
            for _ in 0..p.slots {
                let mut x = Cut::gap(at, here, Turn::Raw);
                x.step.event.slots = here.raw.one & cheap;
                cuts.push(x)
            }
            let transfer = peer.is_some_and(|q| q.eligible(at));
            if transfer {
                cuts.push(Cut::gap(at, here, Turn::Transfer))
            }
            if !c.lock || at == first {
                cuts.push(Cut::gap(at, here, Turn::First))
            }
            if c.carry
                .map_or(!c.lock || at == second, |(gap, _)| at == gap)
            {
                cuts.push(Cut::gap(at, here, Turn::Second))
            }
            if c.carry
                .map_or(!c.lock || at == spec.add, |(gap, _)| at == gap)
            {
                cuts.push(Cut::gap(at, here, Turn::Close))
            }
            if c.relays > 0 {
                cuts.push(Cut::gap(at, here, Turn::Relay))
            }
            if transfer {
                cuts.push(Cut::gap(at, here, Turn::Transfer))
            }
            if at == end {
                break;
            }
            let after = available(at + 1, at + 2, true);
            let mut tick = Cut::gap(at, after, Turn::Tick);
            while inside < suffix && base.steps[inside].at == at {
                let old = base.steps[inside];
                inside += 1;
                if at == first || at == second {
                    continue;
                }
                if old.delete {
                    tick.step.delete = true;
                    tick.step.event.slots = after.raw.one;
                } else if old.event.bit != 0 {
                    tick.step.read = old.read;
                    tick.step.event.bit = old.event.bit;
                }
            }
            // A tick checks the new gap, including any fixed read of the peer.
            cuts.push(tick)
        }
        // Once the last input event has passed, no raw reservation is
        // needed, even if unrelated tiers are still empty.
        let tail = base
            .steps
            .get(suffix)
            .map_or_else(Room::default, |x| available(end, x.at + 1, false));
        let mut pass = Cut::gap(end, tail, Turn::End);
        pass.inside = false;
        cuts.push(pass);
        cuts.extend(base.steps[suffix..].iter().copied().map(Cut::outer));
        let mut room = cuts[0].step.event.before;
        if room == 0 {
            room = base.start.iter().fold(0, |x, y| x | *y);
        }
        for d in &mut cuts {
            if let Some(q) = peer.filter(|_| d.inside) {
                d.guard = q.guard(d.step.at + usize::from(matches!(d.turn, Turn::Tick)));
            }
            d.step.event.before = room;
            room = d.room.raw.one;
        }
        let mut need = 0;
        for x in cuts.iter_mut().rev() {
            x.step.done = std::array::from_fn(|i| if need & (1 << i) == 0 { DONE } else { 0 });
            need |= x.step.event.bit;
        }
        Self {
            base,
            spec,
            peer,
            cuts,
            end: dest as u8,
            paid,
        }
    }
}

// The first four prices omit the movable product. Each of the next four
// must also serve its input's extra read at some eligible product gap.
// Separate names can each consume all seats and all insertion slots.
type Quote = [i32; 2 * WIDTH];
type Table2 = Map<TierSet, Quote>;
impl Packet {
    fn estimate(&self) -> Vec<Table2> {
        let mut end = Map::default();
        end.insert(0, [0, 0, 0, 0, HIGH, HIGH, HIGH, HIGH]);
        let mut tables = vec![end];
        for cut in self.cuts.iter().rev() {
            let e = cut.step.event;
            let next = tables.last().unwrap();
            let mut out = Table2::default();
            let mut empty = next[&0];
            for (i, p) in empty.iter_mut().enumerate() {
                if e.bit & (1 << (i % WIDTH)) != 0 {
                    *p = HIGH
                }
            }
            out.insert(0, empty);
            let mut mask = e.before;
            while mask != 0 {
                let src = mask.trailing_zeros() as i32;
                let active = mask & e.room.one;
                let mut v = next[&active];
                if e.bit != 0 {
                    for (i, p) in v.iter_mut().enumerate() {
                        if e.bit & (1 << (i % WIDTH)) != 0 {
                            *p += src
                        }
                    }
                } else if matches!(cut.turn, Turn::First | Turn::Second) {
                    for i in 0..WIDTH {
                        v[i + WIDTH] = v[i + WIDTH].min(v[i] + src);
                    }
                } else {
                    let mut slots = e.slots & !active;
                    while slots != 0 {
                        let bit = slots & slots.wrapping_neg();
                        slots ^= bit;
                        let alt = next[&(active | bit)];
                        for i in 0..2 * WIDTH {
                            v[i] = v[i].min(alt[i] + src)
                        }
                    }
                }
                out.insert(mask, v);
                mask = (mask - 1) & e.before;
            }
            tables.push(out)
        }
        tables.reverse();
        tables
    }
}

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
struct Key2 {
    names: Owners,
    // a and b are product tiers, zero when the term has yet to run.
    // Once combined, a is K plus the sum tier and b is zero.
    a: u8,
    b: u8,
    peer: u8,
}
impl Key2 {
    fn due(self) -> [bool; 2] {
        [self.a == 0, self.a < K as u8 && self.b == 0]
    }
    fn floor(&self, cost: &Table2) -> i32 {
        let due = self.due();
        let mut value = i32::from(due[0]) + i32::from(due[1]);
        for (i, n) in self.names.iter().enumerate() {
            value += cost[n][i + WIDTH * usize::from(due[i % 2])]
        }
        value
    }
}
#[derive(Clone, Copy)]
enum Action {
    Read,
    Copy(u8),
    Mul(u8),
    Add,
    Relay,
    Transfer,
}
#[derive(Clone, Copy)]
struct Prev {
    prior: usize,
    op: Action,
    src: [u8; 2],
    tier: u8,
}
#[derive(Clone, Copy)]
struct Candidate {
    key: Key2,
    cost: i32,
    prev: Prev,
}
#[derive(Default)]
struct Row {
    items: Vec<Candidate>,
    index: Map<Key2, usize>,
}
impl Row {
    fn push(&mut self, d: &Cut, mut v: Candidate, cap: i32) {
        if v.cost > cap {
            return;
        }
        let mut room = d.room;
        let mut done = d.step.done;
        let due = v.key.due();
        for (i, tag) in done.iter_mut().enumerate() {
            if due[i % 2] {
                *tag = 0
            }
        }
        if d.inside
            && (!room.take(v.key.a % K as u8)
                || !room.take(v.key.b)
                || !d.guard.reserve(&mut room, &mut v.key.peer))
        {
            return;
        }
        room.raw.apply(
            State {
                seen: done,
                names: v.key.names,
            },
            &mut |ok| {
                let key = Key2 {
                    names: ok.names,
                    ..v.key
                };
                let cand = Candidate { key, ..v };
                let pos = *self.index.entry(key).or_insert(self.items.len());
                if pos == self.items.len() {
                    self.items.push(cand)
                } else if v.cost < self.items[pos].cost {
                    self.items[pos] = cand
                }
            },
        );
    }
}
struct Answer {
    roots: Owners,
    plan: Vec<Prev>,
    delta: i32,
}

impl Packet {
    fn solve(&self, c: &Options, extra: i32, stats: &mut Stats) -> Option<Answer> {
        let p = &c.inner;
        let mut start = Layer::default();
        start.start(self.base.start, p.root);
        stats.roots += start.items.len();
        let mut now = Row::default();
        let mut next = Row::default();
        for x in &start.items {
            now.items.push(Candidate {
                key: Key2 {
                    names: x.names,
                    a: 0,
                    b: 0,
                    peer: 0,
                },
                cost: 0,
                prev: Prev {
                    prior: 0,
                    op: Action::Read,
                    src: [0; 2],
                    tier: 0,
                },
            })
        }
        let cap = self.paid + extra;
        let tables = self.estimate();
        let mut track = vec![];
        for (j, d) in self.cuts.iter().enumerate() {
            stats.maximum = stats.maximum.max(now.items.len());
            stats.states += now.items.len();
            if now.items.len() > p.graph {
                stats.limited += 1;
                return None;
            }
            next.items.clear();
            next.index.clear();
            let step = d.step;
            for (prior, cur) in now.items.iter().enumerate() {
                let key = cur.key;
                if j == 0 && cur.cost + key.floor(&tables[j]) > cap {
                    continue;
                }
                let mut x = *cur;
                x.prev = Prev {
                    prior,
                    op: Action::Read,
                    src: [0; 2],
                    tier: 0,
                };
                let src = key.names.map(|m| m.trailing_zeros() as u8);
                if matches!(d.turn, Turn::End)
                    && (key.a != K as u8 + self.end || self.peer.is_some() && key.peer == 0)
                {
                    continue;
                }
                for (i, &r) in step.read.iter().enumerate() {
                    if r != EMPTY {
                        x.prev.src[i] = src[r as usize];
                        x.cost += x.prev.src[i] as i32;
                    }
                }
                next.push(d, x, cap);
                match d.turn {
                    Turn::Transfer if key.peer == 0 => {
                        self.peer.unwrap().birth(d, x, &mut next, cap)
                    }
                    Turn::Raw | Turn::Tick if step.event.slots != 0 => {
                        for (i, &tier) in src.iter().enumerate() {
                            if tier == K as u8 || step.done[i] == DONE && !key.due()[i % 2] {
                                continue;
                            }
                            let mut slots = step.event.slots & !key.names[i];
                            while slots != 0 {
                                let bit = slots & slots.wrapping_neg();
                                slots ^= bit;
                                let mut copy = x;
                                copy.key.names[i] |= bit;
                                copy.cost += tier as i32;
                                copy.prev.op = Action::Copy(i as u8);
                                copy.prev.src[0] = tier;
                                copy.prev.tier = bit.trailing_zeros() as u8;
                                next.push(d, copy, cap);
                            }
                        }
                    }
                    Turn::First | Turn::Second => {
                        let missing = key.due();
                        if missing == [false, false]
                            || (missing == [true, true]) != matches!(d.turn, Turn::First)
                        {
                            continue;
                        }
                        for i in 0..2 {
                            if !missing[i] || (p.fixed || c.carry.is_some()) && missing[0] && i == 1
                            {
                                continue;
                            }
                            let mut m = x;
                            m.prev.op = Action::Mul(i as u8);
                            m.prev.src = [src[i], src[i + 2]];
                            m.cost += src[i] as i32 + src[i + 2] as i32;
                            let mut slots = d.room.raw.one;
                            while slots != 0 {
                                let z = slots.trailing_zeros() as u8;
                                slots &= slots - 1;
                                let mut v = m;
                                v.cost += z as i32;
                                if v.cost > cap {
                                    break;
                                }
                                if i == 0 {
                                    v.key.a = z
                                } else {
                                    v.key.b = z
                                }
                                v.prev.tier = z;
                                next.push(d, v, cap)
                            }
                        }
                    }
                    Turn::Close if key.a != 0 && key.b != 0 => {
                        let mut slots = d.room.raw.one;
                        if c.relays == 0 {
                            slots &= 1 << self.end
                        }
                        if c.exact_relays && c.relays > 0 {
                            slots &= !(1 << self.end)
                        }
                        while slots != 0 {
                            let z = slots.trailing_zeros() as u8;
                            slots &= slots - 1;
                            let mut sum = x;
                            sum.prev.op = Action::Add;
                            sum.prev.tier = z;
                            sum.key.a = K as u8 + z;
                            sum.key.b = 0;
                            if z != self.end {
                                sum.cost += z as i32
                            }
                            next.push(d, sum, cap)
                        }
                    }
                    Turn::Relay if key.a > K as u8 && key.a != K as u8 + self.end => {
                        let mut moved = x;
                        moved.prev.op = Action::Relay;
                        moved.prev.tier = self.end;
                        moved.key.a = K as u8 + self.end;
                        next.push(d, moved, cap)
                    }
                    _ => (),
                }
            }
            next.items
                .retain(|v| v.cost + v.key.floor(&tables[j + 1]) <= cap);
            if next.items.is_empty() {
                return None;
            }
            if j == 0 {
                stats.calls += 1
            }
            track.push(next.items.iter().map(|x| x.prev).collect::<Vec<_>>());
            std::mem::swap(&mut now, &mut next)
        }
        let (mut slot, ans) = now.items.iter().enumerate().min_by_key(|(_, x)| x.cost)?;
        let mut plan = vec![];
        for layer in track.iter().rev() {
            let pred = layer[slot];
            slot = pred.prior;
            plan.push(pred)
        }
        plan.reverse();
        stats.paths += 1;
        Some(Answer {
            roots: start.items[slot].names,
            plan,
            delta: ans.cost - self.paid,
        })
    }
    fn apply(&self, p: &Program, v: &Answer) -> Result<(Program, Value), String> {
        let mut patch = Patch::new(p);
        let mut source = [[NONE; K]; WIDTH];
        let mut products = [NONE; 2];
        let mut sum = NONE;
        let mut events = vec![];
        let mut copies = 0;
        for (i, &id) in self.base.indices.iter().enumerate() {
            let z = v.roots[i].trailing_zeros() as usize;
            patch.root(id, z);
            source[i][z] = id;
        }
        let spec = self.spec;
        for index in [spec.mul[0], spec.mul[1], spec.add] {
            patch.delete(index)
        }
        for (turn, act) in self.cuts.iter().zip(&v.plan) {
            let step = turn.step;
            let at = step.at;
            let z = act.tier as usize;
            if step.delete {
                patch.delete(at)
            }
            let [x, y] = act.src.map(usize::from);
            match act.op {
                Action::Transfer => {
                    events.push(self.peer.unwrap().install(p, &mut patch, at, act.tier))
                }
                Action::Copy(role) => {
                    let r = role as usize;
                    let a = source[r][x];
                    if a == NONE {
                        return Err("undefined packet input copy".into());
                    }
                    source[r][z] = patch.insert(at, a, z);
                    copies += 1;
                }
                Action::Read => {
                    for (i, &owner) in step.read.iter().enumerate() {
                        if owner == EMPTY {
                            continue;
                        }
                        let u = source[owner as usize][act.src[i] as usize];
                        if u == NONE {
                            return Err("undefined packet read".into());
                        }
                        patch.read(at, i, u)
                    }
                }
                Action::Mul(role) => {
                    let r = role as usize;
                    let a = source[r][x];
                    let b = source[r + 2][y];
                    if a == NONE || b == NONE {
                        return Err("undefined packet product input".into());
                    }
                    products[r] = patch.operation(
                        at,
                        Op {
                            a,
                            b,
                            code: Code::Mul,
                        },
                        z,
                    );
                    events.push(json!(["mul", at, spec.k[r], x, y, z]))
                }
                Action::Add => {
                    let [a, b] = products;
                    if a == NONE || b == NONE {
                        return Err("undefined packet product".into());
                    }
                    sum = patch.operation(
                        at,
                        Op {
                            a,
                            b,
                            code: Code::Add,
                        },
                        z,
                    );
                    events.push(json!(["add", at, z]))
                }
                Action::Relay => {
                    if sum == NONE {
                        return Err("undefined packet sum".into());
                    }
                    sum = patch.insert(at, sum, z);
                    events.push(json!(["copy", at, z]))
                }
            }
        }
        if sum == NONE {
            return Err("missing packet result".into());
        }
        let user = p.ops[spec.user];
        if user.a == N + spec.add {
            patch.read(spec.user, 0, sum)
        }
        if user.b == N + spec.add {
            patch.read(spec.user, 1, sum)
        }
        let q = patch.finish()?;
        if q.verify()? as i32 != p.score() as i32 + v.delta {
            return Err("incorrect packet charge".into());
        }
        q.addresses()?;
        let edit = json!({"cell":spec.label,"pair":spec.k,"old":[spec.mul[0],spec.mul[1],spec.add],"paid":self.paid,
            "delta":v.delta,"roots":v.roots.map(TierSet::trailing_zeros),"indices":self.base.indices,"events":events,"copies":copies});
        Ok((q, edit))
    }
}
pub(super) fn search(
    t: &Trace<'_>,
    ix: &Index,
    args: &Args,
    c: &Options,
) -> Result<ResultSet, String> {
    let p = &c.inner;
    if p.window > 64 || p.loans > 256 || c.relays > 1 || p.slots > 2 {
        return Err("invalid --kind k-packet parameters".into());
    }
    let mut list = vec![];
    for at in 0..t.p.ops.len() {
        let Some(pair) = Pair::new(t, at) else {
            continue;
        };
        let rank = ix.rank[at];
        if c.carry.is_some_and(|(_, v)| v != pair.mul[1] + 1) {
            continue;
        }
        let [a, b] = pair.k;
        if p.cell != 256 && p.cell != pair.label
            || rank < args.from
            || rank >= args.to
            || targets::intersects(ix.rank[pair.mul[0]], rank, c)
            || at - pair.mul[0] > c.gap
            || if p.pair.is_empty() {
                p.pairs & (1 << usize::from(a / 2 != b / 2)) == 0
            } else {
                p.pair != [a.min(b), a.max(b)]
            }
        {
            continue;
        }
        list.extend(Peer::all(t, ix, pair, p).into_iter().map(|q| (pair, q)))
    }
    let mut rng = Rng(args.cfg.seed);
    if c.shuffle {
        rng.shuffle(&mut list)
    }
    list.truncate(args.count);
    let room = (p.spare > 0).then(|| Coloring::new(t));
    let mut stats = Stats::default();
    let mut checked = 0;
    let mut result = None;
    let mut score = None;
    for &(spec, peer) in &list {
        checked += 1;
        let packet = Packet::new(t, ix, spec, peer, c, room.as_ref());
        let Some(answer) = packet.solve(c, args.cfg.extra, &mut stats) else {
            continue;
        };
        let key = (answer.delta, rng.next());
        if score.is_none_or(|old| key < old) {
            let (q, edit) = packet.apply(t.p, &answer)?;
            if q == *t.p {
                continue;
            }
            score = Some(key);
            result = Some((q, edit));
            if c.first {
                break;
            }
        }
    }
    let changed = result.is_some();
    let (q, details) = if let Some((q, edit)) = result {
        (q, json!([edit]))
    } else {
        (t.p.clone(), json!([]))
    };
    let data = json!({"sites":list.len(),"roots":stats.roots,"admitted":stats.calls,"peak":stats.maximum,"accepted":usize::from(changed),
        "search":{"calls":checked,"expanded":stats.states,"limited":stats.limited,"completed":stats.paths}});
    Ok(ResultSet {
        q,
        data,
        details,
        changed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::tests::seed;

    #[test]
    fn temporary_products_and_peer_can_leave_all_four_input_seats() {
        let mut r = Room::default();
        for _ in 0..7 {
            r.add(4)
        }
        for _ in 0..3 {
            assert!(r.take(4))
        }
        assert_eq!(r.raw.four, 1 << 4);
        for _ in 0..4 {
            assert!(r.take(4))
        }
        assert!(!r.take(4));
        assert!(r.take(0));
    }

    #[test]
    fn raw_copy_before_a_fixed_read_is_required_on_the_control_seed() {
        let p = seed();
        let t = Trace::staged(&p).unwrap();
        let ix = Index::new(&t);
        let free = Coloring::new(&t);
        let pair = Pair::new(&t, 1676).unwrap();
        assert_eq!(pair.k, [15, 14]);
        assert_eq!(pair.label, 145);
        let mut stats = Stats::default();
        for (slots, spare, wins) in [(0, 4, false), (1, 0, false), (1, 4, true)] {
            let cfg = Options {
                inner: Params {
                    slots,
                    spare,
                    graph: 1500000,
                    ..Params::default()
                },
                lock: true,
                relays: 1,
                ..Options::default()
            };
            let b = Packet::new(&t, &ix, pair, None, &cfg, (spare > 0).then_some(&free));
            let x = b.solve(&cfg, -1, &mut stats);
            assert_eq!(x.is_some(), wins);
            if let Some(result) = x {
                assert_eq!(result.delta, -2);
                let (q, _) = b.apply(&p, &result).unwrap();
                assert_eq!(q.verify().unwrap(), 62034);
                assert!(sutro16::sha256(&q.emit().unwrap()).starts_with("f57733376c74c17e"));
                Trace::staged(&q).unwrap();
            }
        }
        assert_eq!(stats.limited, 0);
    }

    #[test]
    fn the_clock_can_cross_the_first_pair_with_live_raw_copies() {
        let p = seed();
        let t = Trace::staged(&p).unwrap();
        let ix = Index::new(&t);
        let cfg = Options {
            inner: Params {
                window: 8,
                loans: 4,
                linked: true,
                slots: 1,
                ..Params::default()
            },
            ..Options::default()
        };
        let mut checked = 0;
        for at in 0..150 {
            let Some(pair) = Pair::new(&t, at) else {
                continue;
            };
            for link in Peer::all(&t, &ix, pair, &cfg.inner) {
                let b = Packet::new(&t, &ix, pair, link, &cfg, None);
                let mut stats = Stats::default();
                let result = b.solve(&cfg, 0, &mut stats).unwrap();
                let (q, edit) = b.apply(&p, &result).unwrap();
                assert!(q.verify().unwrap() <= p.score());
                assert_eq!(stats.limited, 0);
                assert!(edit["events"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|e| e[0] == "peer"));
                checked += 1;
                if checked == 4 {
                    return;
                }
            }
        }
        panic!("too few clocked reductions")
    }
}
