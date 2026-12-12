//! All local reductions at once. Within one output, any two live terms
//! can be added. Future moves depend only on their multiset of tiers.
//! A term from an earlier interval can be consumed or left for an
//! exported slot of the same tier. Recover the actual operands when
//! replaying the chosen sequence.
use super::{
    mix, Back, Code, Graph, Labels, Limits, Op, Prepared, Pressure, Program, State, Stats, Window,
    N,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

// An interval of n instructions exposes at most 2n source terms
// plus up to 16 optional terms carried across the whole interval.
// Zero marks an empty position in an output's sorted slice. The
// high bit marks a value produced directly in an outgoing tier above
// the temporary limit. It must remain available until the exit.
const OUT: u8 = 128;
// A forced input sorts after every real exit tier. It cannot satisfy
// an exit until an addition reads it and produces a replacement.
const MUST: u8 = 64;
const TIER: u8 = 31;
fn key(v: u8) -> (u8, bool) {
    (v & !OUT, v & OUT == 0)
}

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq, Ord, PartialOrd)]
struct Bag<const B: usize>([u8; B]);
impl<const B: usize> Bag<B> {
    fn insert(&mut self, room: &Room, z: u8) {
        let s = &mut self.0[room.at..room.end];
        debug_assert_eq!(s.last(), Some(&0));
        let j = s.partition_point(|&v| v != 0 && key(v) < key(z));
        let last = s.len() - 1;
        s.copy_within(j..last, j + 1);
        s[j] = z;
    }
    fn remove_two(&mut self, room: &Room, i: usize, j: usize) {
        let s = &mut self.0[room.at..room.end];
        let n = s.len();
        s.copy_within(j + 1..n, j);
        s.copy_within(i + 1..n - 1, i);
        s[n - 2..].fill(0);
    }
}

#[derive(Default)]
struct Room {
    at: usize,
    end: usize,
    tasks: u64,
    adds: u64,
    incoming: Vec<(u8, usize)>,
    targets: Vec<(u8, usize)>,
    skip: bool,
}

const INF: i32 = 1 << 20;
impl Room {
    // Match currently live tiers to required outgoing tiers. Every
    // pending binary addition needs at least one other term above
    // tier one. Reserving an available tag for an exit never increases
    // this lower bound, as replacing that tag would cost at least as
    // much as the one extra binary-read premium it can cover.
    fn lower<const B: usize>(&self, bag: &Bag<B>, left: u64) -> i32 {
        let live = &bag.0[self.at..self.end];
        let mut matched = 0;
        let mut premium = 0;
        let mut cost = 0;
        let mut j = 0;
        for &(z, _) in &self.targets {
            while j < live.len() && live[j] != 0 && live[j] & !OUT < z {
                if live[j] & OUT != 0 {
                    return INF;
                }
                premium += usize::from(live[j] & TIER > 1);
                j += 1;
            }
            if live.get(j).is_some_and(|&v| v & !OUT == z) {
                matched += 1;
                j += 1;
            } else {
                cost += z as i32 - 1;
            }
        }
        if live[j..].iter().any(|&v| v & OUT != 0) {
            return INF;
        }
        premium += live[j..].iter().filter(|&&v| v & TIER > 1).count();
        let need = ((self.adds & left).count_ones() as usize).saturating_sub(premium);
        if need + self.targets.len() - matched > (self.tasks & left).count_ones() as usize {
            INF
        } else {
            cost + need as i32
        }
    }
}

fn rooms_for(
    p: &Program,
    tags: &[u32],
    lives: &[(usize, usize, usize)],
    first: usize,
    last: usize,
    carry: usize,
    required: bool,
) -> BTreeMap<u32, Room> {
    let mut groups = BTreeMap::<u32, Room>::new();
    for v in first..=last {
        if tags[v] >> 31 != 0 {
            continue;
        }
        let r = groups.entry(tags[v] >> 16).or_default();
        let op = p.ops[v - N];
        r.tasks |= 1 << (v - first);
        if lives[v].2 != 1 || op.code == Code::Copy {
            r.skip = true;
        }
        if lives[v].1 + N - 1 > last {
            r.targets.push((p.tiers[v] as u8, v));
        }
        if op.code == Code::Add {
            r.adds |= 1 << (v - first);
            for u in [op.a, op.b] {
                if u < first {
                    if lives[u].2 != 1 {
                        r.skip = true;
                    }
                    r.incoming.push((p.tiers[u] as u8, u));
                }
            }
        }
    }
    if carry > 0 {
        // An untouched term crossing both cuts contributes one
        // incoming term and one required outgoing slot. Both have
        // the same tier. Its original later consumer can accept any
        // other term of this output that occupies the same slot.
        let mut through = (N..first)
            .filter(|&v| {
                lives[v].2 == 1
                    && lives[v].1 + N - 1 > last
                    && groups
                        .get(&(tags[v] >> 16))
                        .is_some_and(|g| !g.skip && g.adds != 0)
            })
            .map(|v| (p.tiers[v] as u8, v))
            .collect::<Vec<_>>();
        through.sort_unstable();
        for (z, v) in through.into_iter().take(carry) {
            let g = groups.get_mut(&(tags[v] >> 16)).unwrap();
            g.incoming.push((if required { z | MUST } else { z }, v));
            g.targets.push((z, v));
        }
    }
    groups
}

/// Is there a single-use arithmetic term whose lifetime spans
/// this interval and whose output has an addition inside it?
pub fn spans(
    p: &Program,
    tags: &[u32],
    lives: &[(usize, usize, usize)],
    first: usize,
    last: usize,
) -> bool {
    first >= N
        && first <= last
        && last < p.tiers.len()
        && last - first < 63
        && rooms_for(p, tags, lives, first, last, 1, false)
            .into_values()
            .any(|r| r.targets.iter().any(|&(_, v)| v < first))
}

// Every term has one consumer, either an addition inside the
// interval or one of its exits. Deduct the required exit fees to
// price just the additions. This bound is invariant under raw
// supplier changes and can be shared by an entire interval scan.
pub(super) fn surcharge(
    p: &Program,
    tags: &[u32],
    lives: &[(usize, usize, usize)],
    w: &Window,
) -> i32 {
    let mut extra = 0;
    for mut r in rooms_for(p, tags, lives, w.first, w.last, w.carry, w.require_carry).into_values()
    {
        if r.skip || r.adds == 0 {
            continue;
        }
        r.end = r.incoming.len() + (r.tasks & !r.adds).count_ones() as usize;
        let mut bag = Bag([0; 128]);
        for &(z, _) in &r.incoming {
            bag.insert(&r, z);
        }
        r.targets.sort_unstable();
        let sum = |xs: &[(u8, usize)]| xs.iter().map(|t| (t.0 & TIER) as i32).sum::<i32>();
        let bill = sum(&r.incoming) + r.tasks.count_ones() as i32 + r.lower(&bag, r.tasks)
            - sum(&r.targets);
        extra += (bill - 3 * r.adds.count_ones() as i32).max(0);
    }
    extra
}

struct Plan<const B: usize> {
    graph: Graph,
    groups: Vec<Room>,
    rooms: Vec<Option<usize>>,
    initial: Bag<B>,
    levels: usize,
}

impl<const B: usize> Plan<B> {
    fn build(prepared: &Prepared, c: Limits, w: &Window) -> Result<Self, String> {
        let mut graph = prepared.graph(c.lag)?;
        let p = &prepared.p;
        let n = graph.nodes.len();
        let first = prepared.first;
        let last = first + n - 1;
        let tags = p.tags()?;
        let mut lives = p.lives();
        let groups = rooms_for(p, &tags, &lives, first, last, w.carry, w.require_carry);
        if w.require_carry
            && !groups
                .values()
                .any(|r| r.incoming.iter().any(|v| v.0 & MUST != 0))
        {
            return Err("interval has no eligible spanning terms".into());
        }
        let mut rooms = vec![None; n];
        let mut kept = Vec::new();
        let mut initial = Bag([0; B]);
        let mut at = 0;
        for mut r in groups.into_values() {
            let through = r.targets.iter().filter(|&&(_, v)| v < first).count();
            if r.skip || r.tasks.count_ones() == 1 && through == 0 {
                continue;
            }
            if through != 0 {
                for &(_, v) in &r.targets {
                    if v < first {
                        // This tier-one slot might be released early.
                        // Suppress its old full-interval occupancy in
                        // the static lower bound only.
                        lives[v].1 = last + 1 - N;
                    }
                }
            }
            let sources = r.incoming.len() + (r.tasks & !r.adds).count_ones() as usize;
            if sources != r.targets.len() + r.adds.count_ones() as usize
                || at + sources > initial.0.len()
            {
                return Err("unbalanced output in reduction pool".into());
            }
            r.at = at;
            at += sources;
            r.end = at;
            r.targets.sort_unstable();
            for &(z, _) in &r.incoming {
                initial.insert(&r, z);
            }
            let mut last_add = 0;
            let mut tasks = r.tasks;
            while tasks != 0 {
                let id = tasks.trailing_zeros() as usize;
                tasks &= tasks - 1;
                rooms[id] = Some(kept.len());
                let node = &mut graph.nodes[id];
                if node.fixed != 0 {
                    graph.base -= node.fixed as i32 - 1;
                }
                // Pool prices its own terms. Only fixed dependencies
                // between raw operands survive in the conflict graph.
                node.fixed = 31;
                node.weight = 0;
                node.users = 0;
                if r.adds & (1 << id) != 0 {
                    // Equal-role additions can issue in label order.
                    node.dependency = last_add;
                    last_add = 1 << id;
                    node.operands = Default::default();
                }
            }
            kept.push(r);
        }
        let mut reads = vec![0u64; p.tiers.len()];
        for (i, &which) in rooms.iter().enumerate() {
            let op = p.ops[first + i - N];
            if which.is_some() && op.code == Code::Add {
                continue;
            }
            reads[op.a] |= 1 << i;
            if op.code != Code::Copy {
                reads[op.b] |= 1 << i;
            }
        }
        graph.pressure = Pressure::new(
            &graph.nodes,
            &lives,
            &reads,
            &p.tiers,
            first - N,
            last + 1 - N,
            c.lag,
        );
        Ok(Self {
            graph,
            groups: kept,
            rooms,
            initial,
            levels: c.levels,
        })
    }
}

#[derive(Clone, Copy)]
struct Item<const B: usize> {
    state: State,
    bag: Bag<B>,
    promised: i32,
    pair: [u8; 2],
}
impl<const B: usize> Item<B> {
    fn rank(&self, seed: u64) -> (i32, u32, u64, Labels, Bag<B>) {
        let (a, b, c, d) = self.state.priority(seed);
        (a, b, c, d, self.bag)
    }
}
#[derive(Default)]
struct Layer<const B: usize> {
    done: u64,
    entries: Vec<Item<B>>,
    index: HashMap<(Labels, Bag<B>), usize>,
}
impl<const B: usize> Layer<B> {
    fn push(&mut self, q: Item<B>) {
        let id = *self
            .index
            .entry((q.state.labels, q.bag))
            .or_insert(self.entries.len());
        if id == self.entries.len() {
            self.entries.push(q);
        } else {
            let old = self.entries[id].state;
            if (old.cost, !old.bonus) > (q.state.cost, !q.state.bonus) {
                self.entries[id] = q;
            }
        }
    }
}

type Trace = (Back, [u8; 2]);

struct Expansion<'a, const B: usize> {
    pressure: &'a mut Pressure,
    room: Option<&'a Room>,
    dest: &'a mut Layer<B>,
    stats: &'a mut Stats,
    left: u64,
    levels: usize,
    fixed: usize,
    weight: i32,
    max: i32,
}
impl<const B: usize> Expansion<'_, B> {
    fn place(&mut self, base: Item<B>) {
        let (lo, hi) = if self.fixed == 0 {
            let top = self
                .room
                .and_then(|r| r.targets.last())
                .map_or(0, |t| t.0 as usize);
            (1, self.levels.max(top))
        } else {
            (self.fixed, self.fixed)
        };
        let j = base.state.back.id as usize;
        let raw = self.pressure.lower(self.left, base.state.one);
        for z in lo..=hi {
            if base.state.free[z] == 0 {
                continue;
            }
            self.stats.trials += 1;
            let mut q = base;
            q.state.cost += (z as i32 - 1) * self.weight;
            if q.state.cost + q.promised + raw > self.max {
                break;
            }
            if let Some(r) = self.room {
                let tag = if z > self.levels {
                    if !r.targets.iter().any(|t| t.0 as usize == z) {
                        continue;
                    }
                    z as u8 | OUT
                } else {
                    z as u8
                };
                q.bag.insert(r, tag);
                q.promised += r.lower(&q.bag, self.left);
            } else if self.fixed == 0 {
                q.state.labels.set(j, z);
                if z == 1 {
                    q.state.one = 1 << j;
                }
            }
            let rest = if q.state.one == base.state.one {
                raw
            } else {
                self.pressure.lower(self.left, q.state.one)
            };
            q.state.remaining = q.promised + rest;
            if q.state.cost + q.state.remaining > self.max {
                self.stats.priced += 1;
                continue;
            }
            q.state.back.tier = z as u8;
            q.state.free[z] -= 1;
            self.dest.push(q);
            self.stats.combined += 1;
        }
    }
    fn advance(&mut self, mut q: Item<B>) {
        q.pair = [0; 2];
        if let Some(r) = self.room {
            let bit = 1 << q.state.back.id;
            q.promised -= r.lower(&q.bag, self.left | bit);
            if r.adds & bit != 0 {
                let live = &q.bag.0[r.at..r.end];
                for i in 0..live.len() {
                    let a = live[i];
                    if a == 0 {
                        break;
                    }
                    if a & OUT != 0 || i > 0 && live[i - 1] == a {
                        continue;
                    }
                    for k in i + 1..live.len() {
                        let b = live[k];
                        if b == 0 {
                            break;
                        }
                        if b & OUT != 0 || k > i + 1 && live[k - 1] == b {
                            continue;
                        }
                        let mut v = q;
                        v.pair = [a, b];
                        v.bag.remove_two(r, i, k);
                        v.state.free[(a & TIER) as usize] += 1;
                        v.state.free[(b & TIER) as usize] += 1;
                        self.place(v);
                    }
                }
                return;
            }
        }
        self.place(q);
    }
}

impl<const B: usize> Plan<B> {
    fn solve(&mut self, c: Limits, max: i32, s: &mut Stats) -> Option<Vec<Trace>> {
        let n = self.graph.nodes.len();
        let all = (1u64 << n) - 1;
        let promised = self
            .groups
            .iter()
            .map(|r| r.lower(&self.initial, all))
            .sum::<i32>();
        s.floor = self.graph.base + self.graph.pressure.lower(all, 0) + promised;
        if s.floor > max {
            return None;
        }
        let mut current = vec![Layer {
            entries: vec![Item {
                state: State {
                    free: self.graph.free,
                    cost: self.graph.base,
                    ..State::default()
                },
                bag: self.initial,
                promised,
                pair: [0; 2],
            }],
            ..Layer::default()
        }];
        let mut history = Vec::new();
        for t in 0..n {
            let salt = mix(c.seed ^ t as u64);
            let mut ids = HashMap::<u64, usize>::new();
            let mut next = Vec::<Layer<B>>::new();
            let mut offset = 0;
            for g in &current {
                let todo = all ^ g.done;
                let prefix = todo.trailing_zeros() as usize;
                let mut options = todo;
                while options != 0 {
                    let j = options.trailing_zeros() as usize;
                    options &= options - 1;
                    let node = &self.graph.nodes[j];
                    if node.dependency & todo != 0 {
                        continue;
                    }
                    if j > prefix + c.lag {
                        s.lagged += 1;
                        continue;
                    }
                    let done = g.done | (1 << j);
                    let left = all ^ done;
                    let index = *ids.entry(done).or_insert_with(|| {
                        next.push(Layer {
                            done,
                            ..Layer::default()
                        });
                        next.len() - 1
                    });
                    let room = self.rooms[j].map(|i| &self.groups[i]);
                    let bonus = if c.seed == 0 || t == j {
                        0
                    } else {
                        1 + mix(c.seed ^ ((t * 64 + j) as u64)) as u16 as u32
                    };
                    let mut e = Expansion {
                        pressure: &mut self.graph.pressure,
                        room,
                        dest: &mut next[index],
                        stats: s,
                        left,
                        levels: c.levels,
                        fixed: if room.is_some() { 0 } else { node.fixed },
                        weight: if room.is_some() { 1 } else { node.weight },
                        max,
                    };
                    for (i, &mutant) in g.entries.iter().enumerate() {
                        let mut q = mutant;
                        for input in node.operands {
                            q.state.read(input, left);
                        }
                        q.state.back = Back {
                            previous: offset + i,
                            id: j as u8,
                            tier: 0,
                        };
                        q.state.bonus += bonus;
                        e.advance(q);
                    }
                }
                offset += g.entries.len();
            }
            next.retain(|g| !g.entries.is_empty());
            if next.is_empty() {
                return None;
            }
            s.peak = s.peak.max(next.iter().map(|g| g.entries.len()).sum());
            s.masks = s.masks.max(next.len());
            let mut total = 0;
            for g in &mut next {
                g.index = HashMap::new();
                if c.keep > 0 && g.entries.len() > c.keep {
                    s.clipped += g.entries.len() - c.keep;
                    g.entries
                        .select_nth_unstable_by_key(c.keep, |q| q.rank(g.done ^ salt));
                    g.entries.truncate(c.keep);
                }
                total += g.entries.len();
            }
            if c.beam > 0 && total > c.beam {
                let mut ranking = next
                    .iter()
                    .flat_map(|g| {
                        g.entries
                            .iter()
                            .map(move |q| (q.rank(g.done ^ salt), g.done))
                    })
                    .collect::<Vec<_>>();
                let threshold = *ranking.select_nth_unstable(c.beam).1;
                for g in &mut next {
                    g.entries
                        .retain(|q| (q.rank(g.done ^ salt), g.done) < threshold);
                }
                next.retain(|g| !g.entries.is_empty());
                s.clipped += total - c.beam;
            }
            history.push(
                next.iter()
                    .flat_map(|g| g.entries.iter().map(|q| (q.state.back, q.pair)))
                    .collect::<Vec<_>>(),
            );
            current = next;
            s.progress = t + 1;
        }
        let mut k = current
            .first()?
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, q)| (q.state.cost, !q.state.bonus))?
            .0;
        let mut steps = Vec::new();
        for row in history.iter().rev() {
            let step = row[k];
            steps.push(step);
            k = step.0.previous;
        }
        steps.reverse();
        Some(steps)
    }
}

type Token = (u8, usize, usize);
fn take(live: &mut Vec<Token>, z: u8) -> Result<(usize, usize), String> {
    let i = live
        .iter()
        .position(|&(v, _, _)| v == z)
        .ok_or("missing output tier in backtrace")?;
    let (_, issued, old) = live.swap_remove(i);
    Ok((issued, old))
}

impl<const B: usize> Plan<B> {
    fn emit(
        &self,
        prepared: &Prepared,
        steps: &[Trace],
        report: &mut Value,
    ) -> Result<Prepared, String> {
        let p = &prepared.p;
        let first = prepared.first;
        let mut q = p.clone();
        let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
        let mut terms = self
            .groups
            .iter()
            .map(|r| {
                r.incoming
                    .iter()
                    .map(|&(z, id)| (z, id, id))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut order = Vec::new();
        let mut tiers = Vec::new();
        let mut origin = Vec::new();
        let mut joins = Vec::new();
        let mut exits = Vec::new();
        let original = |x: usize| {
            if x < first {
                x
            } else {
                prepared.origin[x - first]
            }
        };
        let mut billed = self.graph.base;
        for (i, &(b, pair)) in steps.iter().enumerate() {
            let j = b.id as usize;
            let source = first + j;
            let dest = first + i;
            let old = original(source);
            let mut op = p.ops[source - N];
            if pair[0] != 0 {
                let set = &mut terms[self.rooms[j].ok_or("addition lost its pool")?];
                let (a, x) = take(set, pair[0])?;
                let (b, y) = take(set, pair[1])?;
                if !((x == original(op.a) && y == original(op.b))
                    || (x == original(op.b) && y == original(op.a)))
                {
                    joins.push([old, x, y]);
                }
                op = Op {
                    code: Code::Add,
                    a,
                    b,
                };
            } else {
                op.a = map[op.a];
                op.b = map[op.b];
            }
            let weight = if let Some(k) = self.rooms[j] {
                let tier = if b.tier as usize > self.levels {
                    b.tier | OUT
                } else {
                    b.tier
                };
                terms[k].push((tier, dest, old));
                1
            } else {
                self.graph.nodes[j].weight
            };
            billed += weight * (b.tier as i32 - 1);
            q.ops[dest - N] = op;
            q.tiers[dest] = b.tier as usize;
            map[source] = dest;
            origin.push(old);
            if i != j {
                order.push([dest, old]);
            }
            if p.tiers[source] != b.tier as usize {
                tiers.push([old, p.tiers[source], b.tier as usize]);
            }
        }
        for (r, live) in self.groups.iter().zip(&mut terms) {
            for (tier, _, _) in live.iter_mut() {
                *tier &= !OUT;
            }
            for &(z, id) in &r.targets {
                let (issued, old) = take(live, z)?;
                map[id] = issued;
                if old != original(id) {
                    exits.push([original(id), old]);
                }
            }
            if !live.is_empty() {
                return Err("unassigned outgoing term".into());
            }
        }
        for op in &mut q.ops[first - N + steps.len()..] {
            op.a = map[op.a];
            op.b = map[op.b];
        }
        for v in &mut q.outputs {
            *v = map[*v];
        }
        q.addresses()?;
        let score = q.verify()?;
        if score as i32 != billed {
            return Err(format!("output pool billed {billed} but rebuilt {score}"));
        }
        report["pool"] = json!({"groups":self.groups.len(),"joins":joins,"exits":exits});
        report["order"] = json!(order);
        report["tiers"] = json!(tiers);
        report["score"] = json!(score);
        Ok(Prepared {
            p: q,
            origin,
            first,
        })
    }
}

pub(super) fn schedule(
    base: &Program,
    w: &Window,
    c: Limits,
    prepared: Prepared,
) -> Result<(Option<Prepared>, Value), String> {
    if w.forest.is_some() || w.rotate.is_some() || w.trade.is_some() {
        return Err("select implicit reductions or an explicit arithmetic edit".into());
    }
    let start = prepared.first;
    let sources = prepared.p.ops[start - N..start - N + prepared.origin.len()]
        .iter()
        .map(|op| match op.code {
            Code::Mul => 1,
            Code::Add => usize::from(op.a < start) + usize::from(op.b < start),
            Code::Copy => 0,
        })
        .sum::<usize>();
    if sources + w.carry <= 32 {
        solve::<32>(base, w, c, prepared)
    } else {
        solve::<144>(base, w, c, prepared)
    }
}
fn solve<const B: usize>(
    base: &Program,
    w: &Window,
    c: Limits,
    prepared: Prepared,
) -> Result<(Option<Prepared>, Value), String> {
    let mut plan = Plan::<B>::build(&prepared, c, w)?;
    let max = base.score() as i32 + c.budget;
    let mut stats = Stats::default();
    let result = plan.solve(c, max, &mut stats);
    let mut report = super::stats_report(w, &prepared, &stats);
    report["pool"] = json!({"groups":plan.groups.len()});
    let selected = if let Some(steps) = result {
        let q = plan.emit(&prepared, &steps, &mut report)?;
        if q.p.score() as i32 > max {
            return Err("pool exceeded its budget".into());
        }
        Some(q)
    } else {
        None
    };
    if w.require_carry {
        report["pool"]["required"] = json!(true);
    }
    if w.carry != 0 {
        report["pool"]["carry"] = json!(plan
            .groups
            .iter()
            .flat_map(|r| r.targets.iter())
            .filter_map(|&(_, v)| (v < prepared.first).then_some(v))
            .collect::<Vec<_>>());
    }
    Ok((selected, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exit_bound_matches_all_relaxed_coloring_costs() {
        // Forget dependencies and capacities except that every addition
        // needs at least one operand costing two or more. Exhaust the
        // colors of the future results and test the exit multiset.
        for first in [
            vec![],
            vec![1],
            vec![2],
            vec![1, 3],
            vec![2, 2, 3],
            vec![1, 2, 3],
            vec![1 | MUST],
            vec![1, 3 | MUST],
            vec![1 | MUST, 2 | MUST, 3],
            vec![1, 2, 3 | MUST],
            vec![2, 3, 3],
        ] {
            for targets in [
                vec![1],
                vec![2],
                vec![3],
                vec![1, 3],
                vec![2, 2],
                vec![2, 3, 3],
            ] {
                for n in 0..=4usize {
                    let k = first.len() + n;
                    if k < targets.len() || !(k - targets.len()).is_multiple_of(2) {
                        continue;
                    }
                    let adds = (k - targets.len()) / 2;
                    if adds > n {
                        continue;
                    }
                    let r = Room {
                        tasks: (1 << n) - 1,
                        adds: (1 << adds) - 1,
                        end: k,
                        targets: targets.iter().map(|&z| (z, 0)).collect(),
                        ..Room::default()
                    };
                    let mut bag = Bag([0; 128]);
                    for &z in &first {
                        bag.insert(&r, z);
                    }
                    let mut best = INF;
                    for mut code in 0..3usize.pow(n as u32) {
                        let mut counts = [0usize; 4];
                        let mut locked = 0;
                        for &z in &first {
                            if z & MUST == 0 {
                                counts[z as usize] += 1;
                            } else {
                                locked += usize::from(z & TIER > 1);
                            }
                        }
                        let mut cost = 0;
                        for _ in 0..n {
                            counts[1 + code % 3] += 1;
                            cost += (code % 3) as i32;
                            code /= 3;
                        }
                        if targets.iter().all(|&z| {
                            let c = &mut counts[z as usize];
                            if *c == 0 {
                                false
                            } else {
                                *c -= 1;
                                true
                            }
                        }) && counts[2] + counts[3] + locked >= adds
                        {
                            best = best.min(cost);
                        }
                    }
                    assert_eq!(
                        r.lower(&bag, r.tasks),
                        best,
                        "{first:?} -> {targets:?}, n={n}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod screening_tests {
    use super::super::{routing, trees};
    use super::*;
    #[test]
    fn protected_exits_have_priority_over_ordinary_terms() {
        let room = Room {
            at: 0,
            end: 4,
            tasks: 7,
            adds: 4,
            targets: vec![(20, 512)],
            ..Room::default()
        };
        let mut bag = Bag([0; 4]);
        bag.insert(&room, 20);
        bag.insert(&room, 20 | OUT);
        assert_eq!(bag.0, [20 | OUT, 20, 0, 0]);
        assert_eq!(room.lower(&bag, 4), 0);
        bag.insert(&room, 20 | OUT);
        assert_eq!(room.lower(&bag, 4), INF);
    }
    #[test]
    fn pooled_supplier_bound_survives_raw_changes() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let tags = p.tags().unwrap();
        let lives = p.lives();
        let mut checked = 0;
        for first in [519, 568, 1478, 2280, 3511, 5804, 7156, 9584] {
            let base = Window {
                first,
                last: first + 23,
                remove: vec![],
                birth: None,
                rotate: None,
                outside: vec![],
                readers: None,
                second: None,
                tree: None,
                trade: None,
                forest: None,
                pool: true,
                carry: 0,
                require_carry: false,
            };
            let extra = surcharge(&p, &tags, &lives, &base);
            let mut keys = vec![base.clone()];
            keys.extend(trees::catalog(&p, &tags, &lives, &base, 2, 4));
            keys.extend(
                routing::catalog(&p, &tags, &lives, [first, first + 23], 2, 2)
                    .into_iter()
                    .take(6)
                    .map(|a| Window {
                        readers: Some(a),
                        ..base.clone()
                    }),
            );
            for w in keys {
                let floor = p.score() as i32 + trees::floor(&p, &tags, &lives, &w).unwrap() + extra;
                let prep = w.prepare(&p).unwrap();
                let mut plan = Plan::<128>::build(&prep, Limits::default(), &w).unwrap();
                let mut stats = Stats::default();
                let _ = plan.solve(Limits::default(), 0, &mut stats);
                assert!(
                    floor <= stats.floor,
                    "{floor} exceeds {} on {w:?}",
                    stats.floor
                );
                checked += 1;
            }
        }
        assert!(checked > 40);
    }
}
