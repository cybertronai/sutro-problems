//! Reverse chronological k-pair scheduling for one row or column.
//! A product decides which of its two permitted k labels to consume.
//! At the later slot of the same output we save a bit that determines
//! the earlier one. At the first reverse use of a copy we may also
//! choose the logical raw value it carries for its remaining readers.
#[path = "align_bundle.rs"]
mod bundle;
#[path = "align_timeline.rs"]
mod timeline;
#[path = "align_turn.rs"]
mod turn;
use super::{json, scramble, Code, Config, Index, Op, Patch, Plan, Program, Value, N};
use std::collections::HashMap;
use timeline::{Event, Layer, Schedule, Slot, Task};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Mask([u64; 8]);
impl Mask {
    fn contains(self, id: usize) -> bool {
        self.0[id / 64] >> (id % 64) & 1 != 0
    }
    fn insert(&mut self, id: usize) {
        self.0[id / 64] |= 1 << (id % 64);
    }
    fn clear(&mut self, mask: Self) {
        for (x, b) in self.0.iter_mut().zip(mask.0) {
            *x &= !b;
        }
    }
    fn intersects(self, other: Self) -> bool {
        self.0.into_iter().zip(other.0).any(|(x, y)| x & y != 0)
    }
    fn count(self, other: Self) -> u32 {
        self.0
            .into_iter()
            .zip(other.0)
            .map(|(x, y)| (x & y).count_ones())
            .sum()
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Key {
    live: Mask,
    side: u128,
    paired: u32,
}
impl Key {
    fn read(&mut self, x: Slot, side: usize) -> bool {
        if x.index == usize::MAX {
            return true;
        }
        if x.group.count > 1
            && !self.live.contains(x.index)
            && (x.group.first..x.group.first + x.group.count).any(|j| self.live.contains(j))
        {
            return false;
        }
        if x.flex {
            if self.live.contains(x.index) {
                return (self.side >> (2 * x.group.owner)) & 3 == side as u128;
            }
            self.side |= (side as u128) << (2 * x.group.owner);
        }
        self.live.insert(x.index);
        true
    }
}
#[derive(Clone, Copy)]
struct Choice {
    a: usize,
    b: usize,
    tier: usize,
}
impl Default for Choice {
    fn default() -> Self {
        Self {
            a: usize::MAX,
            b: usize::MAX,
            tier: 0,
        }
    }
}
#[derive(Clone, Copy, Default)]
struct Path {
    key: Key,
    gain: i32,
    saved: i32,
    exchanges: usize,
    changes: usize,
    prev: usize,
    at: Choice,
}
impl Path {
    fn grade(self) -> (i32, i32, usize, usize) {
        (self.gain, self.saved, self.exchanges, self.changes)
    }
}
#[derive(Default)]
struct Counts {
    pairs: usize,
    omitted: usize,
    layers: usize,
    states: usize,
    tried: usize,
    compatible: usize,
    merged: usize,
    clipped: usize,
    trimmed: usize,
    complete: usize,
    changed: usize,
    neutral: usize,
    deleted: usize,
    positive: usize,
    peak: usize,
    blocked: usize,
    empty: usize,
    loss: usize,
}
struct Advance<'a> {
    t: &'a Index<'a>,
    layer: &'a Layer,
    index: HashMap<Key, usize>,
    out: Vec<Path>,
    stats: &'a mut Counts,
}
impl Advance<'_> {
    fn put(&mut self, next: Path) {
        self.stats.tried += 1;
        if !self.layer.permits(next.key.live) {
            return;
        }
        self.stats.compatible += 1;
        let slot = self.index.entry(next.key).or_insert(self.out.len());
        if *slot == self.out.len() {
            self.out.push(next);
        } else {
            self.stats.merged += 1;
            if self.out[*slot].grade() < next.grade() {
                self.out[*slot] = next;
            }
        }
    }
    fn process(&mut self, i: usize, p: Path) {
        let e = self.layer;
        if p.key.live.count(e.required) != e.must {
            return;
        }
        let mut next = p;
        next.prev = i;
        next.at = Choice::default();
        next.key.live.clear(e.expire);
        next.key.side &= !e.expire_side;
        let t = self.t;
        let z = &t.p.tiers;
        let at = (e.cut - 1) / 2;
        let op = t.p.ops[at];
        match &e.kind {
            Event::Boundary => self.put(next),
            Event::Exterior { name, options } => {
                for &x in options {
                    let mut q = next;
                    if !q.key.read(x, 0) {
                        continue;
                    }
                    q.changes += usize::from(x.tier != z[*name]);
                    q.gain += z[*name] as i32 - x.tier as i32;
                    q.at = Choice {
                        a: *name,
                        b: *name,
                        tier: x.tier,
                    };
                    self.put(q);
                }
            }
            Event::Load {
                name,
                group,
                tiers,
                old,
                flex,
                choices,
            } => {
                let extra = *name >= t.tags.len();
                if !extra {
                    next.gain += z[op.a] as i32;
                }
                let Some(slot) = (0..group.count).find(|j| p.key.live.contains(group.first + j))
                else {
                    if !extra {
                        next.saved += 1;
                        next.changes += 1;
                    }
                    self.put(next);
                    return;
                };
                if extra {
                    next.saved -= 1;
                }
                let tier = tiers[slot];
                let label = if *flex {
                    ((p.key.side >> (2 * group.owner)) & 3) as usize
                } else {
                    *old
                };
                for &src in &choices[label] {
                    let mut q = next;
                    if !q.key.read(src, label) {
                        continue;
                    }
                    q.gain -= src.tier as i32;
                    q.at = Choice {
                        a: src.v,
                        b: src.v,
                        tier,
                    };
                    q.changes += if extra {
                        1
                    } else {
                        usize::from(src.v != op.a) + usize::from(tier != z[N + at])
                    };
                    self.put(q);
                }
            }
            Event::Product {
                offset,
                bit,
                old,
                later,
                exchange,
                reverse,
                choices,
            } => {
                let forced = usize::from(p.key.paired & bit != 0);
                let last = if *later && *exchange { 1 } else { forced };
                next.gain += (z[op.a] + z[op.b]) as i32;
                for change in forced..=last {
                    let label = old ^ change;
                    let mut prefix = next;
                    if change != 0 {
                        prefix.key.paired ^= bit;
                        prefix.exchanges += usize::from(*later);
                    }
                    for &(x, y) in &choices[label] {
                        let mut q = prefix;
                        if !q.key.read(x, offset + label) || !q.key.read(y, label) {
                            continue;
                        }
                        let (a, b) = if *reverse { (y.v, x.v) } else { (x.v, y.v) };
                        q.gain -= (x.tier + y.tier) as i32;
                        q.at = Choice { a, b, tier: 0 };
                        q.changes += usize::from(a != op.a) + usize::from(b != op.b);
                        self.put(q);
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct Win {
    grade: (i32, i32, usize, usize, u64),
    patch: Option<Patch>,
    detail: Value,
    pool: Vec<bundle::Draft>,
}
fn pass(
    s: &Schedule<'_, '_>,
    task: Task,
    layers: &[Layer],
    counts: &mut Counts,
    win: &mut Win,
) -> Result<(), String> {
    let t = s.t;
    let c = s.c;
    let mut before = vec![Path {
        gain: task.2.map_or(0, |m| m.gain(t)),
        ..Path::default()
    }];
    let mut history = Vec::with_capacity(layers.len());
    let mut map = HashMap::new();
    let mut out = vec![];
    let mut clipped = false;
    for layer in layers.iter().rev() {
        counts.layers += 1;
        counts.states += before.len();
        map.clear();
        out.clear();
        let mut step = Advance {
            t,
            layer,
            index: map,
            out,
            stats: counts,
        };
        for (i, p) in before.iter().enumerate() {
            step.process(i, *p);
        }
        map = step.index;
        out = step.out;
        counts.peak = counts.peak.max(out.len());
        if task.2.is_some() && out.is_empty() {
            counts.empty += 1;
            counts.trimmed += usize::from(clipped);
            return Ok(());
        }
        let known = map.get(&layer.reference);
        if task.2.is_none() && known.is_none() {
            return Err(format!("missing parent at cut {} in {:?}", layer.cut, task));
        }
        if out.len() > c.align_width {
            counts.clipped += out.len() - c.align_width;
            clipped = true;
            let priority = |p: &Path| std::cmp::Reverse(p.grade());
            if task.2.is_some() {
                out.select_nth_unstable_by_key(c.align_width, priority);
            } else {
                out.swap(0, *known.unwrap());
                if c.align_width > 1 {
                    out[1..].select_nth_unstable_by_key(c.align_width - 1, priority);
                }
            }
            out.truncate(c.align_width);
        }
        let trace = out.iter().map(|p| (p.prev, p.at)).collect::<Vec<_>>();
        history.push(trace);
        std::mem::swap(&mut before, &mut out);
    }
    counts.trimmed += usize::from(clipped);
    counts.complete += before.len();
    let Some((mut i, top)) = before.iter().enumerate().max_by_key(|(_, p)| p.grade()) else {
        return Err("no line endpoint".into());
    };
    if task.2.is_some() && top.gain < 0 {
        counts.loss += 1;
        return Ok(());
    }
    if top.gain < 0 || top.key.paired != 0 {
        return Err("invalid terminal contraction state".into());
    }
    if top.changes == 0 {
        return Ok(());
    }
    counts.changed += 1;
    counts.neutral += usize::from(top.gain == 0);
    counts.deleted += top.saved.max(0) as usize;
    counts.positive += usize::from(top.gain > 0);
    let tie = task
        .ids()
        .iter()
        .fold(c.stream.seed as u64, |x, &v| scramble(x ^ v as u64));
    let rank = (top.gain, top.saved, top.exchanges, top.changes, tie);
    let collect = c.align_stage > 0 && top.gain == 0;
    if !collect && (top.gain == 0 && !c.neutral || rank <= win.grade) {
        return Ok(());
    }
    let mut edits = vec![];
    let mut removed = vec![];
    let mut added = vec![];
    let mut changed = vec![];
    let mut tiers = vec![];
    let mut outside = vec![];
    for (layer, trace) in layers.iter().zip(history.iter().rev()) {
        let (prev, a) = trace[i];
        i = prev;
        if matches!(layer.kind, Event::Boundary) {
            continue;
        }
        let at = (layer.cut - 1) / 2;
        if let Event::Exterior { name, .. } = layer.kind {
            if a.tier != t.p.tiers[name] {
                if c.align_carry & 2 == 0 {
                    tiers.push([name - N, a.tier]);
                }
                outside.push([name, t.p.tiers[name], a.tier]);
            }
            continue;
        }
        if let Event::Load { name, .. } = layer.kind {
            if name >= t.tags.len() {
                if a.a != usize::MAX {
                    added.push([at, name, a.a, a.tier]);
                }
                continue;
            }
        }
        let old = t.p.ops[at];
        if a.a == usize::MAX {
            if old.code != Code::Copy {
                return Err("removed a non-copy".into());
            }
            removed.push(at);
            continue;
        }
        if a.tier > 0 && a.tier != t.p.tiers[N + at] {
            tiers.push([at, a.tier]);
        }
        if old.a == a.a && old.b == a.b {
            continue;
        }
        edits.push((
            at,
            Op {
                code: old.code,
                a: a.a,
                b: a.b,
            },
        ));
        if old.code == Code::Mul {
            changed.push(at);
        }
    }
    if let Some(turn) = task.2 {
        turn.append(t, &mut edits, &mut tiers);
        if c.align_carry & 2 != 0 {
            // The product and its accumulated tail keep their original
            // variable names for pricing. Only now translate the tail
            // name to the physical program position of the moved packet.
            for &[id, _, z] in &outside {
                let target = id
                    .checked_sub(N + turn.length - 1)
                    .map(|first| turn.location(first) + turn.length - 1)
                    .unwrap_or(id - N);
                tiers.retain(|pair| pair[0] != target);
                if z != t.p.tiers[N + target] {
                    tiers.push([target, z]);
                }
            }
        }
    }
    if collect {
        win.pool.push(bundle::Draft {
            task,
            tie,
            exchanges: top.exchanges,
            saved: top.saved,
            edits,
            added,
            removed,
            tiers,
        });
        return Ok(());
    }
    let mut affected = edits
        .iter()
        .map(|(i, _)| *i)
        .chain(removed.iter().copied())
        .chain(added.iter().map(|x| x[0]))
        .chain(tiers.iter().map(|x| x[0]))
        .collect::<Vec<_>>();
    affected.sort_unstable();
    let lo = affected[0];
    let hi = affected.last().unwrap() + 1;
    let first = changed.first().copied().unwrap_or(lo);
    let last = changed.last().copied().unwrap_or(hi - 1);
    let source = t.p.ops[first].a;
    let mut work = t.p.ops[lo..hi].to_vec();
    let mut levels = t.p.tiers[N + lo..N + hi].to_vec();
    for &[at, z] in &tiers {
        levels[at - lo] = z;
    }
    for &(at, op) in &edits {
        work[at - lo] = op;
    }
    let mut order = vec![];
    let mut ops = vec![];
    let mut selected = vec![];
    let bind = |v: usize| {
        if v < t.tags.len() {
            return v;
        }
        N + hi
            + added
                .iter()
                .position(|x| x[1] == v)
                .expect("unbound optional transfer")
    };
    for at in lo..hi {
        if let Some((j, &[_, _, source, z])) = added.iter().enumerate().find(|(_, x)| x[0] == at) {
            let v = bind(source);
            order.push(hi + j);
            ops.push(Op {
                code: Code::Copy,
                a: v,
                b: v,
            });
            selected.push(z);
        }
        if removed.contains(&at) {
            continue;
        }
        let mut op = work[at - lo];
        op.a = bind(op.a);
        op.b = bind(op.b);
        order.push(at);
        ops.push(op);
        selected.push(levels[at - lo]);
    }
    debug_assert_eq!(hi as i32 - lo as i32 - order.len() as i32, top.saved);

    let patch = Patch {
        plan: Plan {
            left: t.chain(first, 0),
            right: t.chain(last, 0),
            extra: None,
            double: None,
            source,
            plain: true,
            rotate: false,
            closed: true,
            split: 180 + c.align_sweep,
            gap: lo,
            invert: false,
            offset: 0,
        },
        lo,
        hi,
        ops,
        tiers: selected,
        order,
        saving: top.gain,
        remote: 0,
        flips: vec![],
        balanced: vec![],
    };
    win.grade = rank;
    win.detail = json!({"sweep":task.ids(),"rank":[t.rank[first]+1,t.rank[last]+1],"cuts":[lo,hi],"raw":t.tags[source]as usize%N,
        "saving":top.gain,"removed":removed,"swaps":top.exchanges,"changed":top.changes,"clipped":clipped,
        "edits":edits.iter().map(|&(i,o)|[i,o.a,o.b]).collect::<Vec<_>>()});
    if !outside.is_empty() {
        win.detail["exterior"] = json!(outside);
    }
    if !added.is_empty() {
        win.detail["inserted"] = json!(added);
    }
    if !tiers.is_empty() {
        win.detail["tiers"] = json!(tiers);
    }
    win.patch = Some(patch);
    Ok(())
}
fn scan(schedule: &Schedule<'_, '_>) -> Result<(Win, Value), String> {
    let c = schedule.c;
    let mut tasks = vec![];
    let mut counts = Counts::default();
    let mut win = Win::default();
    for axis in 1..=2 {
        if c.axis & axis == 0 {
            continue;
        }
        for line in 0..16 {
            if c.align_row > 0 && c.align_row != line + 1 {
                continue;
            }
            for k in 0..16 {
                for l in k + 1..16 {
                    if c.pair.is_some_and(|pair| pair != [k, l]) {
                        continue;
                    }
                    let basic = [axis, line, k, l];
                    if c.align_dual == 0 {
                        tasks.push(Task(basic, None, None));
                    } else {
                        for other in (line + 1)..16 {
                            if c.align_other == 0 || c.align_other == other + 1 {
                                tasks.push(Task(basic, Some(other), None));
                            }
                        }
                    }
                }
            }
        }
    }
    if c.align_take > 0 && tasks.len() > c.align_take {
        tasks.sort_unstable_by_key(|task| {
            task.ids()
                .iter()
                .fold(c.stream.seed as u64, |code, &x| scramble(code ^ x as u64))
        });
        tasks.truncate(c.align_take);
    }
    let domains = tasks.len();
    for task in tasks
        .into_iter()
        .flat_map(|x| turn::candidates(schedule, x))
    {
        counts.pairs += 1;
        let Some(layers) = schedule.build(task) else {
            counts.omitted += 1;
            continue;
        };
        if layers.is_empty() {
            counts.blocked += 1;
            continue;
        }
        pass(schedule, task, &layers, &mut counts, &mut win)?;
    }
    let n = counts;
    let mut stats = json!({"pairs":n.pairs,"tried":n.tried,"ordered":n.complete,"nodes":n.states,"move":win.detail,
        "sweep":{"omitted":n.omitted,"layers":n.layers,"compatible":n.compatible,"merged":n.merged,
        "peak":n.peak,"clipped":n.clipped,"trimmed":n.trimmed,"changed":n.changed,"neutral":n.neutral,
        "deleted":n.deleted,"positive":n.positive}});
    if c.align_turn > 0 {
        stats["turns"] =
            json!({"domains":domains,"blocked":n.blocked,"empty":n.empty,"costly":n.loss});
    }
    Ok((win, stats))
}
pub(super) fn run(p: &Program, c: &Config) -> Result<(Option<Patch>, Value), String> {
    let t = Index::new(p)?;
    let (win, stats) = scan(&Schedule::new(&t, c))?;
    Ok((win.patch, stats))
}
pub(super) fn prepare(p: &Program, c: &Config, seed: u64) -> Result<(Program, Vec<Value>), String> {
    let mut trial = c.clone();
    trial.stream.seed = seed as usize;
    let t = Index::new(p)?;
    let (win, _) = scan(&Schedule::new(&t, &trial))?;
    if let Some(q) = win.patch {
        return Ok((q.apply(p)?, vec![win.detail]));
    }
    bundle::select(&t, c, win.pool)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Program {
        Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap()
    }
    #[test]
    fn exact_subset_count_matches_direct_product_enumeration() {
        let p = seed();
        let t = Index::new(&p).unwrap();
        let mut slot = [[0; 16]; 256];
        for (at, op) in p.ops.iter().enumerate() {
            if op.code == Code::Mul {
                let tag = t.tags[N + at];
                slot[(tag >> 16) as usize][tag.trailing_zeros() as usize] = at;
            }
        }
        let mut verified = 0;
        'cases: for i in 0..16 {
            for k in 0..16 {
                for l in k + 1..16 {
                    let mut pairs = vec![];
                    for j in 0..16 {
                        let [x, y] = [slot[i * 16 + j][k], slot[i * 16 + j][l]];
                        let possible = |src: usize, at: usize| {
                            let op = p.ops[src];
                            [op.a, op.b]
                                .into_iter()
                                .all(|v| t.lives[v].0 <= at && at < t.lives[v].1 + 128)
                        };
                        if t.rank[x].abs_diff(t.rank[y]) <= 64 && possible(x, y) && possible(y, x) {
                            pairs.push((x, y));
                        }
                    }
                    if !(2..=8).contains(&pairs.len()) {
                        continue;
                    }
                    let mut best = 0;
                    for mask in 1usize..1 << pairs.len() {
                        if mask.count_ones() <= best {
                            continue;
                        }
                        let mut q = p.clone();
                        for (r, &(x, y)) in pairs.iter().enumerate() {
                            if mask >> r & 1 != 0 {
                                q.ops.swap(x, y);
                            }
                        }
                        if q.addresses().is_ok() {
                            assert_eq!(q.verify().unwrap(), p.score());
                            best = mask.count_ones();
                        }
                    }
                    for look in [0, 7] {
                        let c = Config {
                            axis: 1,
                            pair: Some([k, l]),
                            align: 1,
                            align_sweep: 1,
                            align_mode: 5,
                            align_row: i + 1,
                            align_gap: 128,
                            align_span: 64,
                            align_width: 4096,
                            align_look: look,
                            neutral: true,
                            ..Config::default()
                        };
                        let (q, s) = run(&p, &c).unwrap();
                        assert_eq!(s["sweep"]["clipped"], 0);
                        assert_eq!(s["move"]["swaps"].as_u64().unwrap_or(0), best as u64);
                        if let Some(q) = q {
                            q.apply(&p).unwrap();
                        }
                    }
                    verified += 1;
                    if verified == 6 {
                        break 'cases;
                    }
                }
            }
        }
        assert_eq!(verified, 6);
    }
    #[test]
    fn two_lines_match_small_direct_enumerations() {
        let p = seed();
        let t = Index::new(&p).unwrap();
        let mut products = [[0; 16]; 256];
        for (i, op) in p.ops.iter().enumerate() {
            if op.code == Code::Mul {
                let x = t.tags[N + i];
                products[(x >> 16) as usize][x.trailing_zeros() as usize] = i;
            }
        }
        let mut checked = 0;
        'cases: for i in 0..15 {
            for other in i + 1..16 {
                for k in 0..16 {
                    for l in k + 1..16 {
                        let mut pairs = vec![];
                        let mut both = [false; 2];
                        for (n, row) in [i, other].into_iter().enumerate() {
                            for j in 0..16 {
                                let at = products[16 * row + j];
                                let (x, y) = (at[k], at[l]);
                                let possible = |src: usize, dst: usize| {
                                    let op = p.ops[src];
                                    [op.a, op.b]
                                        .into_iter()
                                        .all(|v| t.lives[v].0 <= dst && dst < t.lives[v].1 + 48)
                                };
                                if t.rank[x].abs_diff(t.rank[y]) <= 32
                                    && possible(x, y)
                                    && possible(y, x)
                                {
                                    both[n] = true;
                                    pairs.push((x, y));
                                }
                            }
                        }
                        if !both[0] || !both[1] || pairs.len() > 8 {
                            continue;
                        }
                        let mut best = 0;
                        for mask in 1usize..1 << pairs.len() {
                            if mask.count_ones() <= best {
                                continue;
                            }
                            let mut q = p.clone();
                            for (bit, &(a, b)) in pairs.iter().enumerate() {
                                if (mask >> bit) & 1 != 0 {
                                    q.ops.swap(a, b);
                                }
                            }
                            if q.addresses().is_ok() {
                                assert_eq!(q.verify().unwrap(), p.score());
                                best = mask.count_ones();
                            }
                        }
                        for look in [0, 7] {
                            let c = Config {
                                axis: 1,
                                pair: Some([k, l]),
                                align: 1,
                                align_sweep: 1,
                                align_dual: 1,
                                align_row: i + 1,
                                align_other: other + 1,
                                align_mode: 5,
                                align_gap: 48,
                                align_span: 32,
                                align_width: 4096,
                                align_look: look,
                                neutral: true,
                                ..Config::default()
                            };
                            let (q, s) = run(&p, &c).unwrap();
                            assert_eq!(s["ordered"], 1);
                            assert_eq!(s["sweep"]["clipped"], 0);
                            assert_eq!(s["move"]["swaps"].as_u64().unwrap_or(0), best as u64);
                            if let Some(q) = q {
                                q.apply(&p).unwrap();
                            }
                        }
                        checked += 1;
                        if checked == 8 {
                            break 'cases;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 8);
    }
    #[test]
    fn fixed_packet_swaps_match_full_lifetime_reconstruction() {
        let p = seed();
        let t = Index::new(&p).unwrap();
        for (align_end, align_rotate) in [(0, false), (1, false), (2, false), (0, true), (1, true)]
        {
            let c = Config {
                align_end,
                align_rotate,
                axis: 1,
                align: 1,
                align_sweep: 1,
                align_dual: 1,
                align_turn: 16,
                align_run: 4,
                align_mode: 7,
                align_gap: 16384,
                align_look: 7,
                neutral: true,
                ..Config::default()
            };
            let schedule = Schedule::new(&t, &c);
            let mut totals = [0; 3];
            'pairs: for row in 0..15 {
                for k in (0..16).step_by(2) {
                    for (axis, other) in [(1, Some(row + 1)), (2, None)] {
                        let task = Task([axis, row, k, k + 1], other, None);
                        for task in turn::candidates(&schedule, task) {
                            let m = task.2.unwrap();
                            let mut q = p.clone();
                            for src in [m.a, m.b].into_iter().chain(m.third) {
                                q.ops[m.location(src)] = p.ops[src];
                            }
                            let mut edits = vec![];
                            let mut tiers = vec![];
                            m.append(&t, &mut edits, &mut tiers);
                            for (at, op) in edits {
                                q.ops[at] = op;
                            }
                            for [at, z] in tiers {
                                q.tiers[at + N] = z;
                            }
                            let feasible = q.verify().is_ok()
                                && q.addresses().is_ok()
                                && q.score() <= p.score();
                            let layers = schedule.build(task).unwrap();
                            let mut win = Win::default();
                            let mut counts = Counts::default();
                            if !layers.is_empty() {
                                pass(&schedule, task, &layers, &mut counts, &mut win).unwrap();
                            }
                            assert_eq!(counts.clipped, 0);
                            assert_eq!(win.patch.is_some(), feasible, "{task:?}");
                            if let Some(h) = win.patch {
                                assert_eq!(h.apply(&p).unwrap(), q);
                            }
                            totals[usize::from(feasible)] += 1;
                            totals[2] += usize::from(m.length > 1);
                            if totals[0] + totals[1] >= 128 && totals[1] > 0 && totals[2] > 0 {
                                break 'pairs;
                            }
                        }
                    }
                }
            }
            assert!(
                totals.iter().all(|&n| n > 0),
                "{align_end} {align_rotate} {totals:?}"
            );
        }
    }
    #[test]
    fn mobile_exterior_terms_match_direct_tier_assignments() {
        let p = seed();
        let t = Index::new(&p).unwrap();
        for align_carry in [0, 1, 2, 3] {
            let c = Config {
                align_carry,
                axis: 2,
                align: 1,
                align_sweep: 1,
                align_mode: 7,
                align_gap: 16384,
                align_turn: 12,
                align_run: 4,
                align_end: usize::from(align_carry & 2 == 0),
                align_spare: 2,
                align_room: 3,
                align_look: 7,
                neutral: true,
                ..Config::default()
            };
            let schedule = Schedule::new(&t, &c);
            let mut trials = 0;
            let mut feasible = 0;
            'more: for line in 0..16 {
                for k in (0..16).step_by(2) {
                    for task in turn::candidates(&schedule, Task([2, line, k, k + 1], None, None)) {
                        let layers = schedule.build(task).unwrap();
                        let ids = layers
                            .iter()
                            .filter_map(|x| {
                                if let Event::Exterior { name, .. } = x.kind {
                                    Some(name)
                                } else {
                                    None
                                }
                            })
                            .collect::<Vec<_>>();
                        if ids.is_empty() {
                            continue;
                        }
                        let m = task.2.unwrap();
                        let mut q = p.clone();
                        q.ops.swap(m.a, m.b);
                        let mut edits = vec![];
                        let mut tiers = vec![];
                        m.append(&t, &mut edits, &mut tiers);
                        for (at, op) in edits {
                            q.ops[at] = op;
                        }
                        for [at, z] in tiers {
                            q.tiers[N + at] = z;
                        }
                        let mut best: Option<usize> = None;
                        let alternatives = ids
                            .iter()
                            .map(|&v| {
                                let target = if v == N + m.a + m.length - 1 {
                                    N + m.b + m.length - 1
                                } else if v == N + m.b + m.length - 1 {
                                    N + m.a + m.length - 1
                                } else {
                                    v
                                };
                                let mut tiers = vec![1, 2];
                                if p.tiers[v] > 2 {
                                    tiers.push(p.tiers[v]);
                                }
                                (target, tiers)
                            })
                            .collect::<Vec<_>>();
                        for mut code in 0usize..alternatives.iter().map(|x| x.1.len()).product() {
                            for (v, z) in &alternatives {
                                q.tiers[*v] = z[code % z.len()];
                                code /= z.len();
                            }
                            if let Ok(score) = q.verify() {
                                if score <= p.score() && q.addresses().is_ok() {
                                    best = Some(best.map_or(score, |b| b.min(score)));
                                }
                            }
                        }
                        let mut win = Win::default();
                        let mut counts = Counts::default();
                        pass(&schedule, task, &layers, &mut counts, &mut win).unwrap();
                        let found = win.patch.map(|x| x.apply(&p).unwrap().score());
                        assert_eq!(found, best, "{task:?}");
                        assert_eq!(counts.clipped, 0);
                        feasible += usize::from(best.is_some());
                        trials += 1;
                        if trials >= 48 && feasible > 0 {
                            break 'more;
                        }
                    }
                }
            }
            assert!(trials >= 48 && feasible > 0);
        }
    }
    #[test]
    fn mobile_load_recolors_all_its_readers() {
        let mut p = seed();
        let tags = p.tags().unwrap();
        let lives = p.lives();
        let v = (N..p.tiers.len())
            .find(|&v| {
                tags[v] >> 31 != 0
                    && (tags[v] as usize % N) < 256
                    && p.tiers[v] <= 5
                    && lives[v].2 > 1
            })
            .unwrap();
        let base = p.score();
        let raw = tags[v] as usize % N;
        let k = raw % 16;
        let partner = k ^ 1;
        p.tiers[v] = 31;
        p.addresses().unwrap();
        for look in [0, 7] {
            let mut c = Config {
                axis: 1,
                pair: Some([k.min(partner), k.max(partner)]),
                align: 1,
                align_sweep: 2,
                align_mode: 7,
                align_row: raw / 16 + 1,
                align_width: 4096,
                align_look: look,
                align_flex: 5,
                ..Config::default()
            };
            let (q, s) = run(&p, &c).unwrap();
            let q = q.unwrap().apply(&p).unwrap();
            assert!(s["move"]["tiers"].is_array());
            assert!(q.score() <= base);
            assert!(q.tiers[v] <= 5);
            c.align_flex = 0;
            assert!(run(&p, &c).unwrap().0.is_none());
        }
    }
    #[test]
    fn unchanged_schedule_survives_width_one() {
        let p = seed();
        for mode in 1..=4 {
            let c = Config {
                axis: 3,
                align: 1,
                align_sweep: mode,
                align_row: 8,
                align_width: 1,
                align_gap: 128,
                align_flex: if mode == 1 { 0 } else { 3 },
                align_look: 7,
                neutral: true,
                ..Config::default()
            };
            let (q, s) = run(&p, &c).unwrap();
            assert_eq!(s["sweep"]["omitted"], 0);
            assert_eq!(s["ordered"], 240);
            if let Some(q) = q {
                q.apply(&p).unwrap();
            }
        }
    }

    #[test]
    fn new_transfer_can_serve_several_products() {
        let mut p = seed();
        let tags = p.tags().unwrap();
        let mut earlier = vec![None; p.tiers.len()];
        let (raw, z) = p
            .ops
            .iter()
            .enumerate()
            .find_map(|(i, o)| {
                if o.code != Code::Mul {
                    return None;
                }
                let src = if tags[o.a] < tags[o.b] { o.a } else { o.b };
                let old = earlier[src].replace(i)?;
                (p.tiers[src] <= 3 && i - old <= 12)
                    .then_some((tags[src] as usize % N, p.tiers[src]))
            })
            .unwrap();
        let k = raw % 16;
        let partner = k ^ 1;
        for (v, &tag) in tags.iter().enumerate() {
            if tag >> 31 != 0 && (tag as usize % N) / 2 == raw / 2 {
                p.tiers[v] = 31;
            }
        }
        p.addresses().unwrap();
        let mut c = Config {
            axis: 1,
            pair: Some([k.min(partner), k.max(partner)]),
            align: 1,
            align_sweep: 4,
            align_row: raw / 16 + 1,
            align_mode: 6,
            align_look: 7,
            align_gap: 2048,
            align_width: 2048,
            ..Config::default()
        };
        let baseline = run(&p, &c)
            .unwrap()
            .0
            .map_or(p.score(), |q| q.apply(&p).unwrap().score());
        c.align_insert = z;
        let (q, s) = run(&p, &c).unwrap();
        let q = q.unwrap().apply(&p).unwrap();
        assert!(q.score() < baseline);
        assert!(s["move"]["inserted"].is_array());
        assert_eq!(q.verify().unwrap(), q.score());
    }
    #[test]
    fn multiple_line_scripts_share_physical_capacity() {
        let p = seed();
        let c = Config {
            axis: 3,
            align: 1,
            align_sweep: 4,
            align_flex: 2,
            align_insert: 1,
            align_look: 7,
            align_width: 32,
            align_gap: 32,
            align_span: 16,
            align_take: 96,
            align_stage: 8,
            ..Config::default()
        };
        let (q, s) = prepare(&p, &c, 58302).unwrap();
        let (r, u) = prepare(&p, &c, 58302).unwrap();
        assert_eq!(q.emit().unwrap(), r.emit().unwrap());
        assert_eq!(u, s);
        assert!(s.len() > 1);
        assert_eq!(q.score(), p.score());
        assert!(q.ops.len() <= p.ops.len());
        q.addresses().unwrap();
    }
}
