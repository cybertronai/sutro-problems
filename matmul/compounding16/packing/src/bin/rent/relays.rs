//! Reservation columns for moving one value through multiple tiers.
//! Each move must lie at an odd event, between original instructions.
//! Capacity is enforced on both sides. When several different values
//! change in the same gap the integer witness must admit a serial order.
use super::*;
use sutro16::Op;
pub(super) const RELAY: usize = usize::MAX - 2;
pub(super) struct Chain {
    pub v: usize,
    pub end: usize,
    pub reads: usize,
    // (tier, birth, next use or transfer, number of reads including transfer)
    pub legs: Vec<(usize, usize, usize, usize)>,
}
#[derive(Default)]
pub(super) struct Relays {
    pub(super) active: Vec<usize>,
    demands: Vec<Vec<usize>>,
    pub plans: Vec<Chain>,
    pub elapsed: f64,
    pub full: bool,
    pub replacements: BTreeMap<usize, Chain>,
}

impl Columns {
    pub(super) fn enable_relays(
        &mut self,
        p: &Program,
        live: &[Life],
        mode: &str,
        owners: &[usize],
    ) -> Result<(), String> {
        let tags = p.tags()?;
        let mut demands = vec![vec![]; live.len()];
        for (i, op) in p.ops.iter().enumerate() {
            if live[i + 512].2 == 0 || op.code == Code::Add {
                continue;
            }
            demands[op.a].push(i + 1);
            if op.code == Code::Mul {
                demands[op.b].push(i + 1);
            }
        }
        let mut active = vec![];
        for (route, &(v, end)) in self.routes[..self.standard].iter().enumerate() {
            let (a, _, w) = live[v];
            if w == 0 || end <= a + 1 {
                continue;
            }
            let key = if tags[v] & (1 << 31) != 0 {
                if mode == "sums" {
                    continue;
                }
                if demands[v].len() != w {
                    return Err("missing raw demand".into());
                }
                (tags[v] & !(1 << 31)) as usize
            } else {
                if mode == "raw" {
                    continue;
                }
                512 + (tags[v] >> 16) as usize
            };
            if owners.is_empty() || owners.contains(&key) {
                active.push(route);
            }
        }
        self.relays.active = active;
        self.relays.demands = demands;
        Ok(())
    }

    pub(super) fn relay_prices(
        &mut self,
        p: &Program,
        live: &[Life],
        dual: &[f64],
        round: &RoundPrices<'_>,
        todo: &mut Vec<(usize, usize)>,
    ) {
        if self.relays.active.is_empty() && !self.relays.full {
            return;
        }
        let clock = Instant::now();
        let prefix = round.prefix;
        let prices = round.ticks();
        let costs = round.transfers();
        // A whole input can discard every internal copy. Serve all 16
        // product uses along one path, with no restriction on the gaps.
        // Lock the whole group exactly as for a fixed-time input tree.
        if self.relays.full {
            for i in 0..self.trees.count {
                let g = &self.trees.group[(i + self.trees.first) % 512];
                let limit = g
                    .members
                    .iter()
                    .map(|&v| {
                        let (a, b, w) = live[v];
                        let z = p.tiers[v];
                        (w * z) as f64 + prefix[z][b] - prefix[z][a] - dual[v]
                    })
                    .sum::<f64>()
                    - EPS;
                if limit <= 16.0 {
                    continue;
                }
                let reads = g
                    .events
                    .iter()
                    .filter(|e| !e.copy)
                    .map(|e| e.time)
                    .collect::<Vec<_>>();
                let path = costs.private(0, &reads);
                if path.fee as f64 / UNIT as f64 > limit + 1e-6 {
                    continue;
                }
                let mut legs = vec![];
                let end = *reads.last().unwrap();
                let mut a = 0;
                let mut j = 0;
                let mut sum = 0.;
                for step in path.legs {
                    let before = j;
                    let b = (step.through + 1) / 2;
                    while j < reads.len() && reads[j] <= b {
                        j += 1;
                    }
                    let w = j - before + usize::from(b != end);
                    assert!(a < b && w > 0 && (b == end || b % 2 == 1));
                    let z = step.tier;
                    legs.push((z, a, b, w));
                    sum += (z * w) as f64 + prefix[z][b] - prefix[z][a];
                    a = b;
                }
                if sum < limit {
                    // The single logical id is rebound to its active leg
                    // by assemble(). Repeated values here are accounting
                    // intervals, not repeated SSA definitions.
                    let root = g.root;
                    let alt = sutro_pack::forest::Replacement {
                        root,
                        values: legs
                            .iter()
                            .map(|&(z, a, b, w)| (root, z, a, b, w))
                            .collect(),
                        bindings: g
                            .events
                            .iter()
                            .filter(|e| !e.copy)
                            .map(|e| (e.time, e.port, root))
                            .collect(),
                    };
                    assert_eq!(alt.fee(prices, UNIT), path.fee);
                    let reads = legs.iter().map(|&(z, _, _, w)| z * w).sum();
                    let k = self.trees.variants.len();
                    self.relays.replacements.insert(
                        k,
                        Chain {
                            v: root,
                            end,
                            reads,
                            legs,
                        },
                    );
                    self.trees.variants.push(alt);
                    self.trees.binding.push(vec![]);
                    todo.push((trees::TREE, k));
                }
            }
        }
        for &idx in &self.relays.active {
            let (v, end) = self.routes[idx];
            let (a, b, w) = live[v];
            let base = p.tiers[v];
            let mut limit = (w * base) as f64 + prefix[base][b] - prefix[base][a] - dual[v] - EPS;
            if end != b {
                limit += dual[self.shift[b].unwrap().0] - dual[self.shift[end].unwrap().0];
            }
            if limit <= (w + 1) as f64 {
                continue;
            }
            let only = [end];
            let demand = if self.relays.demands[v].is_empty() {
                &only[..]
            } else {
                &self.relays.demands[v]
            };
            let path = costs.private(a, demand);
            if path.legs.len() < 2 || path.fee as f64 / UNIT as f64 > limit + 1e-6 {
                continue;
            }
            let mut legs = vec![];
            let mut start = a;
            let mut reads = 0;
            let mut j = 0;
            let mut total = 0.;
            for step in path.legs {
                let stop = (step.through + 1) / 2;
                let before = j;
                while j < demand.len() && demand[j] <= stop {
                    j += 1;
                }
                let count = j - before + usize::from(stop != end);
                let z = step.tier;
                assert!(count > 0 && start < stop && (stop == end || stop % 2 == 1));
                total += (z * count) as f64 + prefix[z][stop] - prefix[z][start];
                reads += z * count;
                legs.push((z, start, stop, count));
                start = stop;
            }
            assert_eq!(start, end);
            if total < limit {
                self.screen.include(v, limit + EPS - total);
                todo.push((RELAY, self.relays.plans.len()));
                self.relays.plans.push(Chain {
                    v,
                    end,
                    reads,
                    legs,
                });
            }
        }
        self.relays.elapsed += clock.elapsed().as_secs_f64();
    }

    pub(super) fn relay_column(
        &mut self,
        lp: &mut Model,
        prices: &Prices,
        p: &Program,
        live: &[Life],
        index: usize,
    ) {
        let plan = &self.relays.plans[index];
        let v = plan.v;
        let (a, b, w) = live[v];
        let (z, end) = (p.tiers[v], plan.end);
        let mut terms = vec![(self.owner[v], 1.)];
        if b != end {
            terms.push((self.shift[b].unwrap().1, -1.));
            terms.push((self.shift[end].unwrap().1, 1.));
        }
        let mut delta = BTreeMap::<(usize, usize), i32>::new();
        *delta.entry((z, a)).or_default() -= 1;
        *delta.entry((z, b)).or_default() += 1;
        let mut savings = (z * w) as f64 + prices.diff(z, a, b);
        for &(level, start, stop, reads) in &plan.legs {
            *delta.entry((level, start)).or_default() += 1;
            *delta.entry((level, stop)).or_default() -= 1;
            savings -= (level * reads) as f64 + prices.diff(level, start, stop);
        }
        self.interval_column(lp, prices, terms, delta, savings, (RELAY, index));
    }
}

/// Remove dormant sites and remap later uses to the newest carrier.
/// Process a set of simultaneous moves only if actual physical slots
/// can be freed in sequence. Never rely on fractional occupancy here.
pub(super) fn assemble(p: &Program, plans: &[&Chain]) -> Result<Program, String> {
    let mut copies = vec![vec![]; p.ops.len() + 1];
    let mut uses = vec![0usize; p.tiers.len()];
    let mut out = Program {
        tiers: p.tiers[..512].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    let mut room = vec![0i32; 64];
    for z in 1..room.len() {
        room[z] = 2 * z as i32 - 1;
    }
    for &z in &out.tiers {
        room[z] -= 1;
    }
    let mut map = vec![usize::MAX; p.tiers.len()];
    for (i, d) in map.iter_mut().take(512).enumerate() {
        *d = i;
    }
    for (i, op) in p.ops.iter().enumerate() {
        if p.tiers[i + 512] == 0 {
            continue;
        }
        uses[op.a] += 1;
        if op.code != Code::Copy {
            uses[op.b] += 1;
        }
    }
    for &v in &p.outputs {
        uses[v] += 1;
    }
    for chain in plans {
        for &(z, a, _, _) in &chain.legs[1..] {
            if a >= copies.len() || a % 2 == 0 {
                return Err("invalid transfer time".into());
            }
            copies[a].push((chain.v, z));
        }
    }
    for (i, op) in p.ops.iter().enumerate() {
        let mut pending = std::mem::take(&mut copies[i + 1]);
        while !pending.is_empty() {
            let j = pending
                .iter()
                .position(|&(_, z)| room[z] > 0)
                .ok_or("cycle in simultaneous tier transfers")?;
            let (v, z) = pending.swap_remove(j);
            let u = map[v];
            if u == usize::MAX || uses[v] == 0 {
                return Err("relay source is not live".into());
            }
            room[out.tiers[u]] += 1;
            room[z] -= 1;
            map[v] = out.tiers.len();
            out.tiers.push(z);
            out.ops.push(Op {
                code: Code::Copy,
                a: u,
                b: u,
            });
        }
        let z = p.tiers[i + 512];
        if z == 0 {
            if op.code != Code::Copy {
                return Err("missing arithmetic operation".into());
            }
            continue;
        }
        let (a, b) = (map[op.a], map[op.b]);
        if a == usize::MAX || b == usize::MAX {
            return Err("missing input in relay solution".into());
        }
        for &u in &[op.a, op.b][..if op.code == Code::Copy { 1 } else { 2 }] {
            uses[u] -= 1;
            if uses[u] == 0 {
                room[out.tiers[map[u]]] += 1;
            }
        }
        if room[z] <= 0 {
            return Err("no free destination for scheduled value".into());
        }
        room[z] -= 1;
        map[i + 512] = out.tiers.len();
        out.tiers.push(z);
        out.ops.push(Op {
            code: op.code,
            a,
            b,
        });
    }
    out.outputs = p.outputs.iter().map(|&v| map[v]).collect();
    out.verify()?;
    Ok(out)
}

/// A program with unary arithmetic copies contracted. The assignment on
/// the contracted graph is a feasible fallback, not the incumbent. Keep
/// all incumbent relay chains as initial columns to restore its cost.
pub(super) struct Contracted {
    pub program: Program,
    pub original: Vec<Chain>,
    pub lift: Vec<usize>,
}
impl Contracted {
    /// Prices and existing paths initially refer to a trace with a transfer
    /// before each original event. Expand it by adding private operation
    /// times, each with its own transfer. The terminal has odd index.
    pub(super) fn retime(&mut self, lift: &[usize]) {
        let map = |t: usize| lift[t / 2] + t % 2;
        for t in &mut self.lift {
            *t = map(*t);
        }
        for chain in &mut self.original {
            chain.v = 511 + map(chain.v - 511);
            chain.end = map(chain.end);
            for (_, a, b, _) in &mut chain.legs {
                *a = map(*a);
                *b = map(*b);
            }
        }
    }
}

pub(super) fn contract(p: &Program, mode: &Mode) -> Result<Option<Contracted>, String> {
    let tags = p.tags()?;
    let lives = p.lives();
    let mut chains = BTreeMap::<usize, Vec<(usize, usize)>>::new();
    let mut lift = vec![0];
    let mut map = (0..512).collect::<Vec<_>>();
    let mut q = Program {
        tiers: p.tiers[..512].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    for (i, op) in p.ops.iter().enumerate() {
        let v = i + 512;
        if op.code == Code::Copy && tags[v] >> 31 == 0 {
            let key = 512 + (tags[v] >> 16) as usize;
            if mode.relays == "raw"
                || (!mode.relay_owners.is_empty() && !mode.relay_owners.contains(&key))
            {
                return Err("an existing sum transfer is outside the chosen relay scope".into());
            }
            if lives[op.a].2 != 1 || lives[v].2 != 1 {
                return Err("partial copy must have one consumer".into());
            }
            let source = map[op.a];
            let t = 2 * q.ops.len() + 1;
            let steps = chains.entry(source).or_default();
            if let Some((u, z)) = steps.last_mut().filter(|(u, _)| *u == t) {
                debug_assert_eq!(*u, t);
                *z = p.tiers[v];
            } else {
                steps.push((t, p.tiers[v]));
            }
            map.push(source);
            lift.push(t);
        } else {
            map.push(q.tiers.len());
            q.tiers.push(p.tiers[v]);
            q.ops.push(Op {
                code: op.code,
                a: map[op.a],
                b: map[op.b],
            });
            lift.push(2 * q.ops.len());
        }
    }
    if chains.is_empty() {
        return Ok(None);
    }
    q.outputs = p.outputs.iter().map(|&v| map[v]).collect();
    let terminal = q.ops.len() + 1;
    for t in &mut lift {
        *t = (*t).min(2 * q.ops.len());
    }
    lift.push(2 * q.ops.len() + 1);
    let lifetimes = q.lives();
    let mut room = (0..63)
        .map(|z| vec![z * 2i32 - 1; terminal])
        .collect::<Vec<_>>();
    for (v, &(a, b, _)) in lifetimes.iter().enumerate() {
        if chains.contains_key(&v) {
            continue;
        }
        let row = room.get_mut(q.tiers[v]).ok_or("too many tiers")?;
        for free in &mut row[a..b] {
            *free -= 1;
            if *free < 0 {
                return Err("invalid contraction".into());
            }
        }
    }
    let mut original = vec![];
    for (v, mut rows) in chains {
        let (a, b, w) = lifetimes[v];
        if w != 1 {
            return Err("invalid contracted sum".into());
        }
        // Retiring at an output immediately dominates a final copy.
        rows.retain(|(t, _)| *t <= 2 * q.ops.len());
        let end = if b == terminal { 2 * b - 1 } else { 2 * b };
        let (mut z, mut start) = (q.tiers[v], 2 * a);
        let mut legs = vec![];
        for (t, next) in rows {
            if !(start < t && t < end) {
                return Err("misplaced transfer".into());
            }
            legs.push((z, start, t, 1));
            start = t;
            z = next;
        }
        legs.push((z, start, end, 1));
        let level = (1..room.len())
            .find(|&r| room[r][a..b].iter().all(|&x| x > 0))
            .ok_or("no direct fallback tier")?;
        q.tiers[v] = level;
        for free in &mut room[level][a..b] {
            *free -= 1;
        }
        if legs.len() > 1 {
            let reads = legs.iter().map(|l| l.0).sum();
            original.push(Chain {
                v: 511 + 2 * a,
                end,
                reads,
                legs,
            });
        }
    }
    q.verify()?;
    q.addresses()?;
    Ok(Some(Contracted {
        program: q,
        original,
        lift,
    }))
}
