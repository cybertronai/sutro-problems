//! Combine compatible, independently optimized intervals. A replacement
//! keeps the old tiers of all crossing values. Thus its operation count
//! can change without altering the storage contract of the next one.
use super::{schedule, Limits, Window, N};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use sutro16::{Code, Op, Program};

#[derive(Default, Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
struct Weight {
    saved: usize,
    shorter: i32,
    moved: usize,
    changed: usize,
}
impl std::ops::Add for Weight {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            saved: self.saved + b.saved,
            shorter: self.shorter + b.shorter,
            moved: self.moved + b.moved,
            changed: self.changed + b.changed,
        }
    }
}
struct Piece {
    first: usize,
    last: usize,
    trace: Vec<usize>,
    exits: Vec<[usize; 2]>,
    ops: Vec<Op>,
    tiers: Vec<usize>,
    weight: Weight,
    event: Value,
}
fn choose(pieces: &[Piece]) -> (Vec<usize>, Weight) {
    let n = pieces.len();
    let mut best = vec![Weight::default(); n + 1];
    let mut jump = vec![None; n];
    for (i, p) in pieces.iter().enumerate() {
        let back = pieces[..i].partition_point(|q| q.last < p.first);
        let offer = best[back] + p.weight;
        if offer > best[i] {
            best[i + 1] = offer;
            jump[i] = Some(back);
        } else {
            best[i + 1] = best[i]
        }
    }
    let mut i = n;
    let mut selected = Vec::new();
    while i != 0 {
        i -= 1;
        if let Some(back) = jump[i] {
            selected.push(i);
            i = back
        }
    }
    selected.reverse();
    (selected, best[n])
}

fn stitch(p: &Program, pieces: &[Piece], selected: &[usize]) -> Result<Program, String> {
    let mut q = Program {
        tiers: p.tiers[..N].to_vec(),
        ops: Vec::new(),
        outputs: Vec::new(),
    };
    let mut map = vec![usize::MAX; p.tiers.len()];
    for (i, v) in map.iter_mut().take(N).enumerate() {
        *v = i
    }
    let mut next = selected.iter().map(|&i| &pieces[i]).peekable();
    let mut id = N;
    while id < p.tiers.len() {
        let offset = q.tiers.len();
        if let Some(piece) = next.next_if(|x| x.first == id) {
            // Values before this interval use the global map. Operands
            // inside already use the selected schedule's local order.
            for (j, &old) in piece.trace.iter().enumerate() {
                if old != 0 {
                    map[old] = offset + j
                }
            }
            // The assignment may permute several exported roots. Read
            // all original destinations before changing any of them.
            let exits: Vec<_> = piece
                .exits
                .iter()
                .map(|&[from, to]| (from, map[to]))
                .collect();
            let source = |x: usize| if x < id { map[x] } else { offset + (x - id) };
            for op in &piece.ops {
                q.ops.push(Op {
                    code: op.code,
                    a: source(op.a),
                    b: source(op.b),
                });
            }
            // The interval itself still reads any original crossing
            // terms. Only its suffix receives the replacement ids.
            for (from, to) in exits {
                map[from] = to;
            }
            q.tiers.extend_from_slice(&piece.tiers);
            id = piece.last + 1;
        } else {
            map[id] = offset;
            let op = p.ops[id - N];
            q.ops.push(Op {
                code: op.code,
                a: map[op.a],
                b: map[op.b],
            });
            q.tiers.push(p.tiers[id]);
            id += 1;
        }
    }
    q.outputs = p.outputs.iter().map(|&v| map[v]).collect();
    q.addresses()?;
    q.verify()?;
    Ok(q)
}

#[derive(Default, Clone, Copy)]
pub struct Goal {
    pub shorter: bool,
    pub skip_screen: bool,
}

pub fn search(
    p: &Program,
    keys: impl Iterator<Item = Window>,
    c: Limits,
) -> Result<(Option<Program>, Value), String> {
    search_with_goal(p, keys, c, Goal::default())
}

pub fn search_with_goal(
    p: &Program,
    keys: impl Iterator<Item = Window>,
    c: Limits,
    goal: Goal,
) -> Result<(Option<Program>, Value), String> {
    let Goal {
        shorter,
        skip_screen,
    } = goal;
    c.validate()?;
    let original = p.score();
    let tags = p.tags()?;
    let lives = p.lives();
    let mut unique = BTreeMap::<(usize, usize), Piece>::new();
    let (mut tries, mut feasible, mut limited) = (0, 0, 0);
    let mut last_pool = ((0, 0, 0, false), 0);
    for w in keys {
        if !w.outside.is_empty()
            || w.remove
                .iter()
                .any(|&v| tags.get(v).is_none_or(|t| t >> 31 == 0))
            || c.budget > 0
        {
            return Err("packing requires fixed exterior tiers, retained sum copies and a nonpositive budget".into());
        }
        tries += 1;
        if !skip_screen {
            if let Some(mut delta) = super::trees::floor(p, &tags, &lives, &w) {
                if w.pool {
                    if last_pool.0 != (w.first, w.last, w.carry, w.require_carry) {
                        last_pool = (
                            (w.first, w.last, w.carry, w.require_carry),
                            super::pool::surcharge(p, &tags, &lives, &w),
                        );
                    }
                    delta += last_pool.1;
                }
                if delta > c.budget {
                    continue;
                }
            }
        }
        let (candidate, report) = schedule(p, &w, c)?;
        limited += usize::from(report["discarded"] != 0);
        let Some(q) = candidate else { continue };
        feasible += 1;
        let ops = &q.p.ops[w.first - N..w.first - N + q.origin.len()];
        let tiers = &q.p.tiers[w.first..w.first + q.origin.len()];
        let saved = original - q.p.score();
        let moved = (w.first..=w.last)
            .filter(|&v| p.ops[v - N].code == Code::Mul)
            .zip(
                ops.iter()
                    .zip(&q.origin)
                    .filter_map(|(op, &v)| (op.code == Code::Mul).then_some(v)),
            )
            .filter(|(u, v)| u != v)
            .count();
        let changed = report["tiers"].as_array().unwrap().len()
            + report["order"].as_array().unwrap().len()
            + usize::from(w.rotate.is_some())
            + usize::from(w.trade.is_some())
            + report["pool"]["joins"].as_array().map_or(0, Vec::len)
            + report["pool"]["exits"].as_array().map_or(0, Vec::len)
            + w.forest
                .as_ref()
                .map_or(0, |f| f.joins.len() + f.exits.len())
            + usize::from(w.readers.is_some())
            + usize::from(w.second.is_some())
            + w.tree.as_ref().map_or(0, |t| t.arcs.len())
            + w.remove.len();
        let weight = Weight {
            saved,
            shorter: if shorter {
                p.ops.len() as i32 - q.p.ops.len() as i32
            } else {
                0
            },
            moved,
            changed,
        };
        let key = (w.last, w.first);
        if weight == Weight::default() || unique.get(&key).is_some_and(|x| x.weight >= weight) {
            continue;
        }
        let mut event = json!([
            w.first,
            w.last,
            saved,
            moved,
            w.rotate,
            report["readers"],
            w.birth,
            w.remove
        ]);
        if w.second.is_some() {
            event.as_array_mut().unwrap().push(report["second"].clone())
        }
        if let Some(t) = &w.tree {
            event.as_array_mut().unwrap().push(json!({"tree":t.arcs}));
        }
        if let Some(pair) = w.trade {
            event.as_array_mut().unwrap().push(json!({"trade":pair}));
        }
        if let Some(f) = &w.forest {
            event
                .as_array_mut()
                .unwrap()
                .push(json!({"joins":f.joins,"exits":f.exits}));
        }
        let exits = if w.pool {
            event
                .as_array_mut()
                .unwrap()
                .push(json!({"pool":report["pool"]}));
            serde_json::from_value(report["pool"]["exits"].clone()).map_err(|e| e.to_string())?
        } else {
            w.forest.map(|f| f.exits).unwrap_or_default()
        };
        unique.insert(
            key,
            Piece {
                first: w.first,
                last: w.last,
                trace: q.origin,
                exits,
                ops: ops.to_vec(),
                tiers: tiers.to_vec(),
                weight,
                event,
            },
        );
    }
    let pieces = unique.into_values().collect::<Vec<_>>();
    let (selected, best) = choose(&pieces);
    let mut stats = json!({"tried":tries,"found":feasible,"intervals":pieces.len(),"limited":limited,
        "saved":best.saved,"moved":best.moved,"changed":best.changed,"selected":selected.len(),
        "pieces":selected.iter().map(|&i|&pieces[i].event).collect::<Vec<_>>()});
    if shorter {
        stats["shorter"] = json!(best.shorter);
    }
    if selected.is_empty() {
        return Ok((None, stats));
    }
    let q = stitch(p, &pieces, &selected)?;
    let products = |p: &Program, tags: &[u32]| {
        p.ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| (op.code == Code::Mul).then_some(tags[i + N]))
            .collect::<Vec<_>>()
    };
    let moved = products(p, &tags)
        .into_iter()
        .zip(products(&q, &q.tags()?))
        .filter(|(a, b)| a != b)
        .count();
    if q.score() + best.saved != original
        || moved != best.moved
        || (shorter && p.ops.len() as i32 - q.ops.len() as i32 != best.shorter)
    {
        return Err("packed edits changed price or product order unexpectedly".into());
    }
    stats["score"] = json!(q.score());
    Ok((Some(q), stats))
}
