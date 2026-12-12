//! Move a multiplication next to a use of the same symbol at a lower
//! price. Let both raw sources change together, move dependent arithmetic
//! or upstream copies as needed, and erase orphaned transfers. The new
//! SSA trace may exceed capacity. Restore all tiers before returning it.
use super::{mix, Contact, Variant};
use crate::parity::{marginal::frontier::forks::order, ResultProgram};
use crate::{Trace, N, T};
use serde_json::json;
use sutro16::{Code, Program};

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Maximum distance in multiplication ranks.
    pub gap: usize,
    /// Maximum original tier at the receiving use.
    pub price: usize,
    /// Maximum number of dependent adds or partial copies moved along.
    pub depth: usize,
    /// 1 advances, 2 delays, 4 equal-price aliases, 8 original opposite
    /// operand, 16 live alternatives, 32 upstream copies, 64 both sides.
    pub mask: usize,
    /// Optional [receiver, moved] in the original product sequence.
    pub target: Option<[usize; 2]>,
    pub tiers: [usize; 2],
    pub order: order::Options,
    pub flex: order::Flexibility,
    /// Padding on each side of the edited interval.
    pub radius: usize,
    /// Upper bound on the new bill minus the original.
    pub debt: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            gap: 16,
            price: 2,
            depth: 3,
            mask: 59,
            target: None,
            tiers: [1, 2],
            order: order::Options {
                lag: 4,
                lead: 4,
                ..Default::default()
            },
            flex: order::Flexibility {
                local_terms: true,
                alias_reads: true,
                ..Default::default()
            },
            radius: 10,
            debt: 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Move {
    pub ranks: [usize; 2],
    pub line: usize,
    pub symbol: usize,
    pub supply: [usize; 2],
    pub after: bool,
    pub hint: i32,
    pub seed: u64,
}

#[derive(Default)]
pub struct Counts {
    pub tested: usize,
    pub staged: usize,
    pub missing: usize,
    pub feasible: usize,
    pub charged: usize,
    pub moves: usize,
    pub removed: usize,
    pub searched: usize,
    pub visits: usize,
    pub states: usize,
}

#[derive(Clone, Copy)]
struct Use {
    rank: usize,
    v: usize,
    other: usize,
}
pub(super) fn settings(t: &Trace<'_>, c: Settings) -> Result<(), String> {
    if c.gap == 0
        || c.gap > 4096
        || c.price == 0
        || c.price >= T
        || c.depth > 32
        || c.mask & 3 == 0
        || c.mask & 56 == 0
        || c.mask > 127
        || c.radius > 512
        || c.debt > 16
        || c.target
            .is_some_and(|p| p.iter().any(|&v| v >= t.mul.len()))
    {
        return Err("invalid product lift settings".into());
    }
    Ok(())
}
pub fn proposals(t: &Trace<'_>, c: Settings) -> Result<Vec<Move>, String> {
    settings(t, c)?;
    let mut reads = vec![Vec::<Use>::new(); N];
    let mut aliases = vec![Vec::<usize>::new(); N];
    for (v, &tag) in t.tags.iter().enumerate() {
        if tag >> 31 != 0 {
            aliases[tag as usize & (N - 1)].push(v)
        }
    }
    for (rank, op) in t.mul.iter().enumerate() {
        let q = t.p.ops[op.at];
        for (v, other) in [(q.a, q.b), (q.b, q.a)] {
            reads[t.tags[v] as usize & (N - 1)].push(Use { rank, v, other })
        }
    }
    let mut proposals = vec![];
    for (symbol, users) in reads.iter().enumerate() {
        for u in users {
            let cheap = t.p.tiers[u.v];
            if cheap > c.price {
                continue;
            }
            let at = t.mul[u.rank].at;
            for v in users {
                let ranks = [u.rank, v.rank];
                let price = t.p.tiers[v.v];
                let advance = v.rank > u.rank;
                if c.target.is_some_and(|a| a != ranks)
                    || v.v == u.v
                    || price < cheap
                    || price == cheap && c.mask & 4 == 0
                    || u.rank.abs_diff(v.rank) > c.gap
                    || c.mask & if advance { 1 } else { 2 } == 0
                {
                    continue;
                }
                let line = |x: usize| {
                    let dot = t.tags[N + t.mul[x].at] as usize >> 16;
                    if symbol < 256 {
                        dot & 15
                    } else {
                        dot >> 4
                    }
                };
                let (a, b) = (line(u.rank), line(v.rank));
                let line = usize::from(symbol < 256) * 256 + a.min(b) * 16 + a.max(b);
                for after in [false, true] {
                    if c.mask & 64 == 0 && after == advance {
                        continue;
                    }
                    let gap = at + usize::from(after);
                    let mut suppliers = vec![];
                    if c.mask & 8 != 0 {
                        suppliers.push(v.other)
                    }
                    if c.mask & 16 != 0 {
                        for &x in &aliases[t.tags[v.other] as usize & (N - 1)] {
                            if x != v.other && t.live[x].0 <= gap && gap < t.live[x].1 {
                                suppliers.push(x)
                            }
                        }
                    }
                    if c.mask & 32 != 0 {
                        let mut x = v.other;
                        while x >= N {
                            x = t.p.ops[x - N].a;
                            if t.live[x].0 <= gap && t.live[x].1.saturating_add(c.radius) >= gap {
                                suppliers.push(x)
                            }
                        }
                    }
                    suppliers.sort_unstable();
                    suppliers.dedup();
                    for other in suppliers {
                        let seed = mix(c.order.seed
                            ^ (u.rank as u64) << 48
                            ^ (v.rank as u64) << 32
                            ^ (other as u64) << 1
                            ^ u64::from(after));
                        let hint =
                            (price + t.p.tiers[v.other]) as i32 - (cheap + t.p.tiers[other]) as i32;
                        proposals.push(Move {
                            ranks,
                            line,
                            symbol,
                            supply: [u.v, other],
                            after,
                            hint,
                            seed,
                        });
                    }
                }
            }
        }
    }
    proposals.sort_unstable_by_key(|m| {
        let dist = m.ranks[0].abs_diff(m.ranks[1]);
        let key = m.hint.clamp(-6, 4) * 24 - dist.min(32) as i32 * 4 + (m.seed & 255) as i32;
        std::cmp::Reverse((key, m.seed))
    });
    Ok(proposals)
}

struct Stage {
    raw: Program,
    original: usize,
    moved: usize,
    packet: Vec<usize>,
    removed: Vec<usize>,
}

fn stage(t: &Trace<'_>, c: Settings, m: Move) -> Result<Option<Stage>, String> {
    let p = t.p;
    let [anchor, remote] = m.ranks.map(|i| t.mul[i].at);
    let at = anchor + usize::from(m.after);
    let mut op = p.ops[remote];
    let [x, y] = m.supply;
    if t.tags[op.a] == t.tags[x] {
        op.a = x;
        op.b = y;
    } else {
        op.b = x;
        op.a = y;
    }
    let mut packet = Vec::new();
    if remote >= at {
        // Pull the remote source from its high carrier if necessary.
        // Another proposal may bypass this load with a direct read.
        let mut supplier = y;
        while supplier >= N + at {
            let item = p.ops[supplier - N];
            if item.code != Code::Copy {
                return Err("nonlinear product supplier".into());
            }
            packet.push(supplier - N);
            supplier = item.a;
        }
        packet.reverse();
    }
    packet.push(remote);
    let mut current = remote;
    for _ in 0..c.depth {
        let Some(&next) = t.reads[N + current].first() else {
            break;
        };
        let item = p.ops[next];
        if remote < at {
            if next >= at {
                break;
            }
        } else {
            let other = if item.a == N + current {
                item.b
            } else {
                item.a
            };
            if item.code != Code::Copy && other >= N + at {
                break;
            }
        }
        packet.push(next);
        current = next;
    }
    if remote < at && t.reads[N + current].first().is_some_and(|&j| j < at) {
        return Ok(None);
    }
    // Compute a topological order, then mark every required source in
    // reverse order. A copy-only chain can disappear at either input.
    let mut selected = vec![false; p.ops.len()];
    for &j in &packet {
        selected[j] = true
    }
    let mut order = Vec::with_capacity(p.ops.len());
    for (i, &skip) in selected.iter().enumerate() {
        if i == at {
            order.extend_from_slice(&packet)
        }
        if !skip {
            order.push(i)
        }
    }
    if at == p.ops.len() {
        order.extend_from_slice(&packet)
    }
    let get = |j| if j == remote { op } else { p.ops[j] };
    let mut marked = vec![false; p.tiers.len()];
    for &v in &p.outputs {
        marked[v] = true
    }
    for &j in order.iter().rev() {
        if marked[N + j] {
            let old = get(j);
            marked[old.a] = true;
            marked[old.b] = true;
        }
    }
    let mut q = Program {
        tiers: p.tiers[..N].to_vec(),
        ops: Vec::with_capacity(p.ops.len()),
        outputs: vec![],
    };
    let mut ids = vec![usize::MAX; p.tiers.len()];
    for (i, v) in ids[..N].iter_mut().enumerate() {
        *v = i
    }
    let mut removed = vec![];
    let mut old = 0;
    for &j in &order {
        let mut item = get(j);
        if !marked[N + j] {
            if item.code != Code::Copy {
                return Err("dead arithmetic in lift".into());
            }
            removed.push(j);
            continue;
        }
        if j < remote {
            old += 1
        }
        item.a = ids[item.a];
        item.b = ids[item.b];
        if item.a == usize::MAX || item.b == usize::MAX {
            return Err("impossible topological lift".into());
        }
        ids[N + j] = q.tiers.len();
        q.ops.push(item);
        q.tiers.push(p.tiers[N + j]);
    }
    q.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
    if q == *p {
        return Ok(None);
    }
    Ok(Some(Stage {
        raw: q,
        original: old,
        moved: ids[N + remote] - N,
        packet,
        removed,
    }))
}

// The order DP works in a clock without internal copies. Every
// violating cut and both ends of a relocation can move together.
fn ranges(t: &Trace<'_>, stage: &Stage, c: Settings) -> Vec<[usize; 2]> {
    let mut clock = vec![0usize; t.p.ops.len() + 1];
    let mut cuts = vec![];
    for (j, op) in t.p.ops.iter().enumerate() {
        let drop = op.code == Code::Copy
            && c.tiers.contains(&t.p.tiers[op.a])
            && c.tiers.contains(&t.p.tiers[N + j]);
        clock[j + 1] = clock[j] + usize::from(!drop);
        if t.free[j].iter().any(|&v| v < 0) {
            cuts.push(j)
        }
    }
    let left = stage.moved.min(stage.original);
    let right = (stage.moved.max(stage.original) + stage.packet.len()).min(t.p.ops.len());
    let mut intervals = vec![(left, right)];
    intervals.extend(cuts.into_iter().map(|j| (j, j + 1)));
    intervals.sort_unstable();
    let mut blocks = Vec::<[usize; 2]>::new();
    for (a, b) in intervals {
        let l = clock[a].saturating_sub(c.radius);
        let r = (clock[b] + c.radius).min(*clock.last().unwrap());
        if let Some(last) = blocks.last_mut().filter(|x| x[1] >= l) {
            last[1] = last[1].max(r)
        } else {
            blocks.push([l, r])
        }
    }
    blocks
}

/// Test one proposal from the list for this trace. The result is a
/// regular recovery candidate which can pass through further repairs.
pub fn attempt(
    t: &Trace<'_>,
    c: Settings,
    m: Move,
    n: &mut Counts,
) -> Result<Option<Variant>, String> {
    n.tested += 1;
    settings(t, c)?;
    if m.ranks.iter().any(|&v| v >= t.mul.len())
        || m.ranks[0] == m.ranks[1]
        || m.line >= 768
        || m.supply.iter().any(|&u| u >= t.tags.len())
    {
        return Err("invalid product lift".into());
    }
    // A public Move can outlive the trace which supplied its SSA ids.
    // Check both operands before traversing a proposed supplier chain.
    let [a, b] = m.ranks.map(|i| t.p.ops[t.mul[i].at]);
    let [x, y] = m.supply;
    if ![a.a, a.b].contains(&x)
        || m.symbol != t.tags[x] as usize & (N - 1)
        || ![[t.tags[b.a], t.tags[b.b]], [t.tags[b.b], t.tags[b.a]]]
            .contains(&[t.tags[x], t.tags[y]])
    {
        return Err("product lift has stale operands".into());
    }
    let Some(s) = stage(t, c, m)? else {
        return Ok(None);
    };
    let view = Trace::build(&s.raw, false)?;
    n.staged += 1;
    n.moves += s.packet.len();
    n.removed += s.removed.len();
    let over = view
        .free
        .iter()
        .flat_map(|u| u.iter())
        .filter(|&&k| k < 0)
        .count();
    n.missing += over;
    let intervals = ranges(&view, &s, c);
    n.searched += 1;
    let cfg = order::Options {
        seed: m.seed,
        ..c.order
    };
    let Some(out) = order::restore_capacity(&view, c.tiers, cfg, c.flex, &intervals)? else {
        return Ok(None);
    };
    n.feasible += 1;
    n.visits += out.counts.visits;
    n.states += out.counts.orders;
    let q = out.assignment.program;
    let bill = q.verify()?;
    let gain = t.p.score() as i32 - bill as i32;
    if gain < -(c.debt as i32) {
        return Ok(None);
    }
    n.charged += usize::from(gain < 0);
    let next = Trace::new(&q)?;
    let tags = m.ranks.map(|i| t.tags[N + t.mul[i].at]);
    let mut loc = [usize::MAX; 2];
    for (i, u) in next.mul.iter().enumerate() {
        for j in 0..2 {
            if next.tags[N + u.at] == tags[j] {
                loc[j] = i
            }
        }
    }
    if loc.contains(&usize::MAX) {
        return Err("lost product during lift".into());
    }
    let mut sorted = loc;
    sorted.sort_unstable();
    let kind = usize::from(m.symbol >= 256);
    let contacts = vec![Contact {
        kind,
        pair: sorted,
        weight: 260,
    }];
    let nominal = t.p.score() as i32 - s.raw.score() as i32;
    let details = json!({"pair":m.line,"symbol":m.symbol,"ranks":m.ranks,"suppliers":m.supply,"after":m.after,
        "packet":s.packet,"removed":s.removed,"staged":s.moved,"before":s.original,"locations":loc,
        "overdraw":over,"gain":gain,"initial":nominal,"pool":c.tiers,"bands":intervals,"order":out.counts.json()});
    let change = ResultProgram {
        program: q,
        details,
        gain,
        key: m.seed,
    };
    Ok(Some(Variant {
        change,
        contacts,
        nominal,
        defects: over,
    }))
}
