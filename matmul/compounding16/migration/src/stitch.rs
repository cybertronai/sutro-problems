//! Scan every physical insertion cut around a complete update. Delete the
//! update and its incoming partial's reservation once. Two directional sweeps
//! then price the new incoming and outgoing leases. A candidate creates all
//! its arithmetic inside the selected gap. Alternate captures can be chosen
//! jointly, including the cost and released lifetimes of any dead branches.
use crate::{
    permutations::Table,
    trace::{compact, Trace, N, TIERS, X},
};
use serde_json::{json, Value};
use sutro16::{Code, Op, Program};
use sutro_copy_search::Mt;
#[derive(Clone, Debug)]
pub struct Settings {
    pub radius: usize,
    pub band: Option<(usize, usize)>,
    pub size: usize,
    pub distance: usize,
    pub limit: usize,
    pub retier: bool,
    pub spend: usize,
    pub reroute: usize,
    pub owner: Option<usize>,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            radius: 0,
            band: None,
            size: 2,
            distance: 0,
            limit: 64,
            retier: true,
            spend: 0,
            reroute: 0,
            owner: None,
        }
    }
}
#[derive(Default)]
struct Counters {
    updates: usize,
    routes: usize,
    gaps: usize,
    sequences: usize,
    feasible: usize,
    improving: usize,
}
type Free = [i8; TIERS];
#[derive(Clone, Debug)]
pub(crate) struct Packet {
    pub(crate) owner: usize,
    pub(crate) src: usize,
    pub(crate) dest: usize,
    pub(crate) products: Vec<usize>,
    pub(crate) sums: Vec<usize>,
    pub(crate) all: Vec<usize>,
    pub(crate) before: usize,
}
impl Packet {
    pub(crate) fn extract(t: &Trace<'_>, owner: usize, j: usize, n: usize) -> Option<Self> {
        let src = t.cut[owner][j];
        let dest = t.cut[owner][j + n];
        if dest == X || (j > 0 && src == X) {
            return None;
        }
        Self::from_tree(t, owner, src, dest, n)
    }
    pub(crate) fn from_tree(
        t: &Trace<'_>,
        owner: usize,
        src: usize,
        dest: usize,
        n: usize,
    ) -> Option<Self> {
        let mut stack = vec![dest];
        let mut all = vec![];
        let mut products = vec![];
        let mut sums = vec![];
        let mut before = if src == X { 0 } else { t.p.tiers[src] };
        while let Some(v) = stack.pop() {
            if v == src {
                continue;
            }
            let op = t.p.ops[v - N];
            all.push(v);
            before += t.p.tiers[v];
            if op.code == Code::Mul {
                products.push(v)
            } else {
                // A partial copy is a packet boundary. Keep it in the
                // stationary sequence, including its original users.
                if op.code == Code::Copy {
                    return None;
                }
                sums.push(v);
                stack.extend([op.a, op.b])
            }
        }
        assert_eq!(products.len(), n);
        assert_eq!(sums.len(), n - usize::from(src == X));
        all.sort_unstable();
        products.sort_unstable();
        sums.sort_unstable();
        Some(Self {
            owner,
            src,
            dest,
            products,
            sums,
            all,
            before,
        })
    }
}
#[derive(Clone, Debug)]
struct Edit {
    packet: Packet,
    cut: usize,
    order: usize,
    entry: usize,
    z: [usize; 6],
    span: usize,
    from: usize,
    until: usize,
    cost: i32,
    tie: u32,
    sources: [usize; 6],
    charge: i32,
    redirects: usize,
}
impl Edit {
    fn key(&self) -> (i32, u32) {
        (self.cost, self.tie)
    }
    fn ops(&self) -> Vec<(usize, Op, usize)> {
        let packet = &self.packet;
        let mut out = vec![];
        let mut acc = packet.src;
        let mut sums = packet.sums.iter();
        for &idx in &Table::from(packet.products.len()).list[self.order][..packet.products.len()] {
            let v = packet.products[idx];
            out.push((
                v,
                Op {
                    code: Code::Mul,
                    a: self.sources[2 * idx],
                    b: self.sources[2 * idx + 1],
                },
                self.z[out.len()],
            ));
            if acc != X {
                let w = *sums.next().unwrap();
                out.push((
                    w,
                    Op {
                        code: Code::Add,
                        a: acc,
                        b: v,
                    },
                    self.z[out.len()],
                ));
                acc = w
            } else {
                acc = v
            }
        }
        debug_assert_eq!(acc, packet.dest);
        out
    }
}
fn apply(p: &Program, edits: &[Edit]) -> Result<Program, String> {
    if edits.is_empty() {
        return Ok(p.clone());
    }
    let mut skipped = vec![false; p.ops.len()];
    let mut change = p.tiers.clone();
    let mut ids = vec![X; p.tiers.len()];
    for (i, u) in ids[..N].iter_mut().enumerate() {
        *u = i
    }
    for e in edits {
        for &v in &e.packet.all {
            skipped[v - N] = true
        }
        if e.packet.src != X {
            change[e.packet.src] = e.entry
        }
    }
    let mut out = Program {
        ops: Vec::with_capacity(p.ops.len()),
        tiers: p.tiers[..N].to_vec(),
        outputs: vec![],
    };
    let mut emit = |v: usize, mut op: Op, z: usize| -> Result<(), String> {
        op.a = ids[op.a];
        op.b = ids[op.b];
        if op.a == X || op.b == X || ids[v] != X {
            return Err("non-topological packet placement".into());
        }
        ids[v] = out.tiers.len();
        out.ops.push(op);
        out.tiers.push(z);
        Ok(())
    };
    let mut at = 0;
    for i in 0..=p.ops.len() {
        while at < edits.len() && edits[at].cut == i {
            for (v, op, z) in edits[at].ops() {
                emit(v, op, z)?
            }
            at += 1;
        }
        if i < p.ops.len() && !skipped[i] {
            emit(i + N, p.ops[i], change[i + N])?
        }
    }
    out.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
    let delta: i32 = edits.iter().map(|e| e.cost).sum();
    let out = compact(out)?;
    let observed = out.verify()? as i32 - p.score() as i32;
    if observed != delta {
        return Err(format!("packet expected {delta:+}, got {observed:+}"));
    }
    out.addresses()?;
    Ok(out)
}
#[derive(Clone, Copy, Debug, Default)]
struct Input {
    since: usize,
    tier: usize,
}
struct Search<'a> {
    t: &'a Trace<'a>,
    s: &'a Settings,
    second: Vec<usize>,
    next_full: Vec<[usize; TIERS]>,
    rng: Mt,
    count: Counters,
}
impl<'a> Search<'a> {
    fn new(t: &'a Trace<'a>, s: &'a Settings, seed: u32) -> Self {
        let mut second = vec![0; t.life.len()];
        for (i, op) in t.p.ops.iter().enumerate() {
            for v in [op.a, op.b] {
                if i + 1 < t.life[v].1 {
                    second[v] = i + 1
                }
            }
        }
        let mut next_full = vec![[X; TIERS]; t.free.len()];
        let mut last = [X; TIERS];
        for i in (0..t.free.len()).rev() {
            for (z, v) in last.iter_mut().enumerate().skip(1) {
                if t.free[i][z] == 0 {
                    *v = i
                }
            }
            next_full[i] = last;
        }
        Self {
            t,
            s,
            second,
            next_full,
            rng: Mt::native(seed ^ 0x7d019bd8),
            count: Counters::default(),
        }
    }
    fn outside(&self, v: usize, a: usize, b: usize) -> u32 {
        if v == X {
            return 0;
        }
        let mut mask = 1u32 << self.t.p.tiers[v];
        if self.s.retier {
            for z in 1..TIERS {
                if self.next_full[a][z] >= b {
                    mask |= 1u32 << z
                }
            }
        }
        mask
    }
    fn best(&mut self, packet: &Packet) -> Option<Edit> {
        let t = self.t;
        let mut old = [X; 6];
        for (i, &product) in packet.products.iter().enumerate() {
            let op = t.p.ops[product - N];
            old[2 * i] = op.a;
            old[2 * i + 1] = op.b;
        }
        let mut choices = vec![(old, 0usize)];
        if self.s.reroute > 0 {
            let lo = (packet.all[0] - N)
                .saturating_sub(self.s.radius)
                .max(if packet.src == X {
                    0
                } else {
                    t.life[packet.src].0
                });
            let hi = (packet.dest - N + 1 + self.s.radius).min(t.life[packet.dest].1 - 1);
            for (i, &v) in old[..2 * packet.products.len()].iter().enumerate() {
                let tag = (t.tags[v] & 511) as usize;
                let bound = choices.len();
                for &alt in &t.aliases[tag] {
                    let (a, b, _) = t.life[alt];
                    if alt == v
                        || a > hi
                        || b < lo
                        || t.p.tiers[alt] > t.p.tiers[v] + self.s.spend + 3
                    {
                        continue;
                    }
                    for j in 0..bound {
                        let (mut next, count) = choices[j];
                        if count >= self.s.reroute {
                            continue;
                        }
                        next[i] = alt;
                        choices.push((next, count + 1));
                    }
                }
            }
        }
        self.count.updates += 1;
        choices
            .into_iter()
            .filter_map(|(sources, changed)| self.graft(packet, sources, changed))
            .min_by_key(Edit::key)
    }
    fn graft(&mut self, packet: &Packet, sources: [usize; 6], redirects: usize) -> Option<Edit> {
        let t = self.t;
        let n = packet.products.len();
        let initial = packet.src == X;
        let birth = if initial { 0 } else { t.life[packet.src].0 };
        let death = t.life[packet.dest].1;
        let first = packet.all[0] - N;
        let last = packet.dest - N + 1;
        if last - first > 3 * self.s.radius + 8 {
            return None;
        }
        self.count.routes += 1;
        let lo = first.saturating_sub(self.s.radius).max(birth);
        let hi = (last + self.s.radius).min(death - 1);
        let mut free = t.free[lo..=hi].to_vec();
        let mut earliest = lo;
        for &v in packet.all.iter().chain(std::iter::once(&packet.src)) {
            if v == X {
                continue;
            }
            let (a, b, _) = t.life[v];
            let z = t.p.tiers[v];
            for tick in &mut free[a.max(lo) - lo..b.min(hi + 1) - lo] {
                tick[z] += 1
            }
        }
        let mut inputs = [[Input::default(); 2]; 3];
        let mut charge = 0;
        let mut raw_start = first;
        let mut raw_end = last;
        for (i, &product) in packet.products.iter().enumerate() {
            let op = t.p.ops[product - N];
            for (side, x) in [op.a, op.b].into_iter().enumerate() {
                let y = sources[2 * i + side];
                let (birth, end, _) = t.life[y];
                let tier = t.p.tiers[y];
                charge += tier as i32;
                earliest = earliest.max(birth);
                let mut since = end;
                let mut v = x;
                let mut old = t.life[product].0;
                loop {
                    let (a, b, reads) = t.life[v];
                    let z = t.p.tiers[v];
                    charge -= z as i32;
                    let keep = if old == b { a.max(self.second[v]) } else { b };
                    if keep < b && b > lo {
                        for row in &mut free[keep.max(lo) - lo..b - lo] {
                            row[z] += 1
                        }
                    }
                    if v == y {
                        since = keep;
                        break;
                    }
                    if reads > 1 || v < N {
                        break;
                    }
                    old = a;
                    v = t.p.ops[v - N].a;
                }
                if x != y {
                    raw_start = raw_start.min(since.max(lo));
                    raw_end = raw_end.max(since.min(hi));
                }
                inputs[i][side] = Input { since, tier };
            }
        }
        if charge > self.s.spend as i32 + 3 {
            return None;
        }
        // Sweep from the consumer back toward each candidate gap. The
        // destination sees exactly the fixed reservations after the update.
        let mut live = self.outside(packet.dest, hi + 1, death);
        let mut tail = vec![TIERS; hi - lo + 1];
        for j in (0..free.len()).rev() {
            for (z, &cap) in free[j].iter().enumerate().skip(1) {
                if cap == 0 {
                    live &= !(1u32 << z)
                }
            }
            tail[j] = live.trailing_zeros() as usize;
        }
        let mut source = self.outside(packet.src, birth, lo);
        let mut best = None::<Edit>;
        let permutations = Table::from(n);
        for (j, mut row) in free.into_iter().enumerate() {
            let gap = lo + j;
            // Each raw alias must still exist up to the new read. As the
            // gap moves right, these extra obligations only accumulate.
            for input in inputs[..n].iter().flatten() {
                if input.since <= gap {
                    row[input.tier] -= 1;
                    if row[input.tier] < 0 {
                        return best;
                    }
                }
            }
            if !initial {
                for (z, &cap) in row.iter().enumerate().skip(1) {
                    if cap == 0 {
                        source &= !(1u32 << z)
                    }
                }
                if source == 0 {
                    break;
                }
            }
            if gap < earliest || tail[j] >= TIERS {
                continue;
            }
            let span = gap.abs_diff(first).max(gap.abs_diff(last));
            if span < self.s.distance {
                continue;
            }
            // A gap followed by a deleted operation is represented by the next gap.
            if packet.all.contains(&(gap + N)) {
                continue;
            }
            self.count.gaps += 1;
            let entry = if initial {
                0
            } else {
                source.trailing_zeros() as usize
            };
            let exit = tail[j];
            if !initial {
                row[entry] -= 1
            }
            for (id, order) in permutations.list.iter().enumerate() {
                self.count.sequences += 1;
                let mut room = row;
                let mut acc = entry;
                let mut sum = entry;
                let mut z = [0usize; 6];
                let mut at = 0;
                for (k, &idx) in order[..n].iter().enumerate() {
                    for a in inputs[idx] {
                        if a.since <= gap {
                            room[a.tier] += 1
                        }
                    }
                    let product = if k + 1 == n && acc == 0 {
                        exit
                    } else {
                        cheapest(&room)
                    };
                    z[at] = product;
                    sum += product;
                    at += 1;
                    // The newly written product is consumed immediately.
                    // Its temporary slot is released on that same addition.
                    if acc != 0 {
                        room[acc] += 1;
                        acc = if k + 1 == n { exit } else { cheapest(&room) };
                        z[at] = acc;
                        sum += acc;
                        at += 1;
                    } else {
                        acc = product
                    }
                    room[acc] -= 1;
                }
                let cost = charge + sum as i32 - packet.before as i32;
                if cost > self.s.spend as i32 {
                    continue;
                }
                if redirects == 0
                    && cost == 0
                    && last - first == packet.all.len()
                    && gap == last
                    && packet.all.iter().zip(z).all(|(&v, z)| t.p.tiers[v] == z)
                {
                    continue;
                }
                self.count.feasible += 1;
                self.count.improving += usize::from(cost < 0);
                let tie = self.rng.seed32();
                if best.as_ref().is_some_and(|b| b.key() <= (cost, tie)) {
                    continue;
                }
                let from = if !initial && entry != t.p.tiers[packet.src] {
                    birth
                } else {
                    gap.min(raw_start)
                };
                let until = if exit != t.p.tiers[packet.dest] {
                    death
                } else {
                    gap.max(raw_end) + 1
                };
                best = Some(Edit {
                    packet: packet.clone(),
                    cut: gap,
                    sources,
                    charge,
                    redirects,
                    order: id,
                    entry,
                    z,
                    span,
                    from,
                    until,
                    cost,
                    tie,
                });
            }
        }
        best
    }
}
fn cheapest(room: &Free) -> usize {
    (1..TIERS).find(|&z| room[z] > 0).unwrap()
}
pub fn sweep(
    p: &Program,
    s: &Settings,
    seed: u32,
    detail: bool,
) -> Result<(Program, Value), String> {
    let t = Trace::new(p)?;
    let mut search = Search::new(&t, s, seed);
    let region = t.region(s.band);
    let mut candidates = vec![];
    for g in 0..256 {
        for j in 0..=16 - s.size {
            let Some(packet) = Packet::extract(&t, g, j, s.size) else {
                continue;
            };
            if !region.contains(&packet.products[0]) {
                continue;
            }
            if let Some(e) = search.best(&packet) {
                candidates.push(e)
            }
        }
    }
    candidates.sort_unstable_by_key(Edit::key);
    let mut selected = vec![];
    let mut labels = [false; 256];
    let mut reserved = vec![false; p.tiers.len()];
    let mut margin = s.spend as i32;
    let mut moved = 0;
    let mut farthest = 0;
    let mut changes = vec![];
    let mut redirected = 0;
    for e in candidates {
        let g = e.packet.owner;
        if s.owner.is_some_and(|h| g != h)
            || labels[g]
            || e.cost > margin
            || selected
                .iter()
                .any(|b: &Edit| e.from < b.until && b.from < e.until)
        {
            continue;
        }
        let raws = e
            .packet
            .products
            .iter()
            .flat_map(|&v| {
                let op = p.ops[v - N];
                [op.a, op.b].map(|v| {
                    if s.reroute > 0 {
                        (t.tags[v] & 511) as usize
                    } else {
                        v
                    }
                })
            })
            .collect::<Vec<_>>();
        if raws.iter().any(|&v| reserved[v]) {
            continue;
        }
        for v in raws {
            reserved[v] = true
        }
        margin -= e.cost.max(0);
        farthest = farthest.max(e.span);
        moved += usize::from(e.span >= 12);
        if detail || e.cost != 0 {
            changes.push(
                json!({"owner":g,"from":e.packet.products.iter().map(|v|v-N).collect::<Vec<_>>(),
            "to":e.cut,"cost":e.cost,"order":e.order,"redirects":e.redirects,"charge":e.charge,"entry":e.entry,"tiers":e.z}),
            )
        }
        labels[g] = true;
        redirected += e.redirects;
        selected.push(e);
        if selected.len() >= s.limit {
            break;
        }
    }
    selected.sort_unstable_by_key(|e| e.cut);
    let out = apply(p, &selected)?;
    let c = search.count;
    let info = json!({"updates":c.updates,"routes":c.routes,"redirected":redirected,"removed":p.ops.len()-out.ops.len(),"gaps":c.gaps,"sequences":c.sequences,"feasible":c.feasible,
        "improving":c.improving,"accepted":selected.len(),"wide":moved,"max_span":farthest,
        "lift":p.score() as i32-out.score() as i32,"changes":changes});
    Ok((out, info))
}
