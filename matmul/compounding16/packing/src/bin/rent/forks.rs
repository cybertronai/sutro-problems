//! An input may replace all of its original copies with entirely new
//! ones at arbitrary gaps. The two-carrier search and the unrestricted
//! search both retain the original tree and path options.
use super::*;
use sutro16::Op;
use sutro_pack::forest::{Group, Replacement};
use sutro_pack::pairpath::{Plan, Rents};
#[derive(Default)]
pub(super) struct Forks {
    pub ids: Vec<usize>,
    pub many: bool,
    pub plans: BTreeMap<usize, Plan>,
    pub seconds: f64,
    pub conflict_file: Option<PathBuf>,
    // Replacement index -> changed product read schedule for this root.
    pub moved: BTreeMap<usize, usize>,
}

fn decode(g: &Group, plan: &Plan) -> Replacement {
    let root = g.root;
    let mut values = vec![(root, plan.actions[0].source, 0, 0, 0)];
    let mut index = [usize::MAX; 32];
    index[values[0].1] = 0;
    for step in &plan.actions {
        let at = index[step.source];
        values[at].3 = step.time;
        values[at].4 += 1;
        if step.last {
            index[step.source] = usize::MAX
        }
        if step.dest != 0 {
            assert!(index[step.dest] == usize::MAX);
            index[step.dest] = values.len();
            // The master needs occupancy intervals. Actual SSA ids
            // are assigned when combining several selected plans.
            values.push((root, step.dest, step.time, 0, 0));
        }
    }
    assert!(index.iter().all(|&x| x == usize::MAX));
    let bindings = g
        .events
        .iter()
        .filter(|e| !e.copy)
        .map(|e| (e.time, e.port, root))
        .collect();
    Replacement {
        root,
        values,
        bindings,
    }
}

/// A replacement with r product reads and c copies costs at least
/// r+c, so it has at most floor(limit)-r+1 value intervals. The two
/// rounded endpoints per interval contribute at most one tick in total.
/// With prices below 2^15, reserve 0.1 tick extra per interval for the
/// floating sum and the conversion to ticks. For larger values use the
/// original generous margin. This changes only trace reconstruction.
fn trace_limit(limit: f64, reads: usize, small: bool, ceiling: i64) -> i64 {
    if !small || !(16.0..1024.0).contains(&limit) {
        return ceiling;
    }
    let count = (limit.floor() - reads as f64 + 1.0).max(1.0);
    // Include a guard tick at each end of the threshold computation.
    ceiling.min((limit * UNIT as f64 + 1.1 * count).ceil() as i64 + 2)
}

impl Columns {
    pub(super) fn fork_prices(
        &mut self,
        p: &Program,
        live: &[Life],
        dual: &[f64],
        round: &RoundPrices<'_>,
        todo: &mut Vec<(usize, usize)>,
    ) {
        if self.forks.ids.is_empty() {
            return;
        }
        let tick = Instant::now();
        let prefix = round.prefix;
        let prices = round.ticks();
        let costs = (!self.forks.many).then(|| Rents::new(prices, UNIT));
        let any = self
            .forks
            .many
            .then(|| sutro_pack::unlimited::Rents::new(prices, UNIT));
        let small = prefix
            .iter()
            .all(|row| row.last().is_some_and(|&n| n < 32768.));
        let jobs = self.trees.jobs.min(self.forks.ids.len());
        let search = |thread: usize| {
            let mut out = vec![];
            // Different rotations can require exactly the same reads.
            // Cache by price threshold as well as time to preserve traces.
            let mut cache = std::collections::HashMap::new();
            for &r in self.forks.ids.iter().skip(thread).step_by(jobs) {
                let g = &self.trees.group[r];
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
                // An arc changes the date and possibly the operand port.
                // Price each admissible request set separately. The owner
                // rows still refer to the values of the original input.
                let schedules = &self.trees.moved[r];
                for (id, bind, g) in std::iter::once((0, &[][..], g)).chain(
                    schedules
                        .iter()
                        .enumerate()
                        .map(|(i, (rows, requests))| (i + 1, rows.as_slice(), requests)),
                ) {
                    let limit = limit
                        - bind
                            .iter()
                            .map(|&(idx, _)| dual[idx] * self.trees.sign(r, idx))
                            .sum::<f64>();
                    if limit <= 16.0 {
                        continue;
                    }
                    let reads = g
                        .events
                        .iter()
                        .filter(|e| !e.copy)
                        .map(|e| e.time)
                        .collect::<Vec<_>>();
                    let plan = if let Some(any) = &any {
                        let ceiling = ((limit + 1e-6) * UNIT as f64).ceil() as i64;
                        let trace = trace_limit(limit, reads.len(), small, ceiling);
                        let best = cache.entry((reads, ceiling, trace)).or_insert_with_key(
                            |(reads, _, _)| {
                                let result = any.price_below(reads, ceiling, 1_000_000, trace);
                                assert!(!result.clipped, "Incomplete arbitrary transfer search");
                                (!result.actions.is_empty()).then_some(Plan {
                                    fee: result.cost,
                                    actions: result.actions,
                                })
                            },
                        );
                        let Some(plan) = best else {
                            continue;
                        };
                        plan.clone()
                    } else {
                        let oracle = costs.as_ref().unwrap();
                        let fee = oracle.fee(&reads);
                        if fee as f64 / UNIT as f64 > limit + 1e-6 {
                            continue;
                        }
                        let plan = oracle.price(&reads);
                        assert_eq!(plan.fee, fee);
                        plan
                    };
                    let fee = plan.fee;
                    let alt = decode(g, &plan);
                    assert_eq!(alt.fee(prices, UNIT), fee);
                    let total = alt
                        .values
                        .iter()
                        .map(|&(_, z, a, b, w)| (z * w) as f64 + prefix[z][b] - prefix[z][a])
                        .sum::<f64>();
                    if total < limit {
                        out.push((alt, plan, id));
                    }
                }
            }
            out
        };
        let mut plans = if jobs == 1 {
            search(0)
        } else {
            std::thread::scope(|s| {
                let chunks = (0..jobs)
                    .map(|j| s.spawn(move || search(j)))
                    .collect::<Vec<_>>();
                chunks
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };
        plans.sort_unstable_by_key(|r| (r.0.root, r.2));
        for (alt, plan, id) in plans {
            let j = self.trees.variants.len();
            self.forks.plans.insert(j, plan);
            let binding = if id > 0 {
                self.forks.moved.insert(j, id - 1);
                self.trees.moved[alt.root][id - 1].0.clone()
            } else {
                vec![]
            };
            self.trees.variants.push(alt);
            self.trees.binding.push(binding);
            todo.push((trees::TREE, j));
        }
        self.forks.seconds += tick.elapsed().as_secs_f64();
    }
}

#[derive(Clone, Copy)]
struct Move {
    from: usize,
    to: usize,
    tier: usize,
}
/// Turn a plan into source ids for the required products.
fn wire(
    p: &mut Program,
    g: &Group,
    plan: &Plan,
    moves: &mut [Vec<Move>],
    extra: &mut usize,
) -> Result<(), String> {
    let mut ids = [usize::MAX; 32];
    let mut targets = g.events.iter().filter(|e| !e.copy);
    ids[plan.actions[0].source] = g.root;
    p.tiers[g.root] = plan.actions[0].source;
    for step in &plan.actions {
        let from = ids[step.source];
        if from == usize::MAX {
            return Err("missing live input".into());
        }
        if step.last {
            ids[step.source] = usize::MAX;
        }
        if step.dest != 0 {
            if ids[step.dest] != usize::MAX || step.time % 2 != 1 {
                return Err("bad fork move".into());
            }
            let to = *extra;
            *extra += 1;
            ids[step.dest] = to;
            moves[step.time].push(Move {
                from,
                to,
                tier: step.dest,
            });
        } else {
            let e = targets.next().ok_or("extra product in fork")?;
            if e.time != step.time {
                return Err("misplaced product in fork".into());
            }
            let op = &mut p.ops[e.time - 1];
            if op.code != Code::Mul {
                return Err("fork needs a product slot".into());
            }
            if e.port == 0 {
                op.a = from;
            } else {
                op.b = from;
            }
        }
    }
    if targets.next().is_some() || ids.iter().any(|&v| v != usize::MAX) {
        return Err("unconsumed input".into());
    }
    Ok(())
}

/// Materialize arbitrary virtual copy nodes and the original chain moves
/// with one common topological serialization. A chain updates the mapping
/// of its logical name. A fork produces a distinct name.
pub(super) fn assemble(
    mut p: Program,
    chains: &[&relays::Chain],
    trees: &[(&Group, &Plan)],
    diagnostic: Option<&std::path::Path>,
    arbitrary_times: bool,
) -> Result<Program, String> {
    let mut n = p.tiers.len();
    let mut moves = vec![vec![]; p.ops.len() + 1];
    for (g, plan) in trees {
        wire(&mut p, g, plan, &mut moves, &mut n)?;
    }
    for chain in chains {
        for &(z, a, _, _) in &chain.legs[1..] {
            if a >= moves.len() || a % 2 == 0 {
                return Err("invalid transfer time".into());
            }
            moves[a].push(Move {
                from: chain.v,
                to: chain.v,
                tier: z,
            });
        }
    }
    let mut q = Program {
        tiers: p.tiers[..512].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    let mut mapping = vec![usize::MAX; n];
    let mut room = [0i32; 64];
    for (z, slots) in room.iter_mut().enumerate().skip(1) {
        *slots = 2 * z as i32 - 1;
    }
    for v in 0..512 {
        mapping[v] = v;
        room[p.tiers[v]] -= 1;
    }
    if room.iter().any(|&v| v < 0) {
        return Err("entry does not fit".into());
    }
    let mut uses = vec![0usize; n];
    for m in moves.iter().flatten() {
        if m.from != m.to {
            uses[m.from] += 1;
        }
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
    let mut failures = vec![];
    for (i, op) in p.ops.iter().enumerate() {
        let mut pending = std::mem::take(&mut moves[i + 1]);
        while !pending.is_empty() {
            let j = pending
                .iter()
                .enumerate()
                .filter(|(_, m)| mapping[m.from] != usize::MAX && room[m.tier] > 0)
                .min_by_key(|(_, m)| usize::from(m.from != m.to && uses[m.from] > 1))
                .map(|r| r.0)
                .or_else(|| {
                    // Keep the symbolic DAG so a blocked gap can be rescheduled.
                    // It may not be emitted or archived until all tiers fit.
                    let j = pending.iter().position(|m| mapping[m.from] != usize::MAX)?;
                    failures.push((q.ops.len(), i + 1, pending[j].tier));
                    Some(j)
                })
                .ok_or("cyclic dependencies among input transfers")?;
            let Move { from, to, tier } = pending.swap_remove(j);
            let u = mapping[from];
            if uses[from] == 0 {
                return Err("dead source for transfer".into());
            }
            if from != to {
                uses[from] -= 1;
            }
            if from == to || uses[from] == 0 {
                room[q.tiers[u]] += 1;
            }
            room[tier] -= 1;
            mapping[to] = q.tiers.len();
            q.ops.push(Op {
                code: Code::Copy,
                a: u,
                b: u,
            });
            q.tiers.push(tier);
        }
        let z = p.tiers[i + 512];
        if z == 0 {
            if op.code != Code::Copy {
                return Err("deleted arithmetic".into());
            }
            continue;
        }
        let (a, b) = (mapping[op.a], mapping[op.b]);
        if a == usize::MAX || b == usize::MAX {
            return Err("missing arithmetic source".into());
        }
        for &v in &[op.a, op.b][..if op.code == Code::Copy { 1 } else { 2 }] {
            uses[v] -= 1;
            if uses[v] == 0 {
                room[q.tiers[mapping[v]]] += 1;
            }
        }
        if room[z] <= 0 {
            failures.push((q.ops.len(), i + 1, z));
        }
        room[z] -= 1;
        mapping[i + 512] = q.tiers.len();
        q.ops.push(Op {
            code: op.code,
            a,
            b,
        });
        q.tiers.push(z);
    }
    q.outputs = p.outputs.iter().map(|&v| mapping[v]).collect();
    q.verify()?;
    if !failures.is_empty() {
        eprintln!(
            "Relaxed schedule at {} has {} conflicts, first {:?}",
            q.score(),
            failures.len(),
            failures[0]
        );
        if let Some(file) = diagnostic {
            let ops = q
                .ops
                .iter()
                .map(|op| {
                    (
                        match op.code {
                            Code::Copy => "copy",
                            Code::Mul => "mul",
                            Code::Add => "add",
                        },
                        op.a,
                        op.b,
                    )
                })
                .collect::<Vec<_>>();
            let data = json!({"ops":ops,"tiers":q.tiers,"outputs":q.outputs,"score":q.score(),"failures":failures});
            std::fs::write(file, data.to_string()).map_err(|e| e.to_string())?;
        }
        if arbitrary_times {
            return sutro_pack::serialize::repair(&q, 400_000);
        }
    }
    q.addresses()?;
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_threshold_is_conservative_at_rounding_boundaries() {
        for limit in [
            16.000_000_001,
            52.125_000_000_5,
            306.999_999_999,
            1_023.999_9,
        ] {
            let cap = ((limit + 1e-6) * UNIT as f64).ceil() as i64;
            let trace = trace_limit(limit, 16, true, cap);
            let intervals = limit.floor() as i64 - 16 + 1;
            // Each interval may be rounded up by one full tick. For the
            // largest costs the existing cap takes precedence.
            let worst = (limit * UNIT as f64).floor() as i64 + intervals;
            assert!(trace >= worst.min(cap));
            assert!(trace <= cap);
            assert_eq!(trace_limit(limit, 16, false, cap), cap);
        }
        assert!(trace_limit(72.0, 16, true, 72 * UNIT + 1000) < 72 * UNIT + 100);
        for limit in [15.999, 1024., f64::INFINITY, f64::NAN] {
            assert_eq!(trace_limit(limit, 16, true, 999), 999);
        }
    }
}
