//! Reassign one collection of intervals, then schedule separate windows
//! around each overfull portion. Interior costs can spend the saving of
//! the shared reassignment. Verify and color the assembled program only
//! after all overfull portions have been repaired.
use super::*;
use crate::emit::Edit;
use cycles::{Deal, Range};

struct Block {
    first: usize,
    last: usize,
    holes: Vec<Range>,
}
fn blocks(t: &Trace<'_>, ix: &Index, d: &Deal, c: &Options) -> Option<Vec<Block>> {
    let mut result = Vec::<Block>::new();
    for h in &d.deficit {
        if h.a == 0 || h.b > t.p.ops.len() {
            return None;
        }
        let first = ix.rank[h.a].saturating_sub(1 + c.radius);
        let last = (ix.rank[h.b] + 1 + c.radius).min(4096);
        if first >= last || targets::intersects(first, last, c) {
            return None;
        }
        if let Some(b) = result.last_mut() {
            if first <= b.last + c.chains.pad {
                b.last = b.last.max(last);
                b.holes.push(h.clone());
                continue;
            }
        }
        result.push(Block {
            first,
            last,
            holes: vec![h.clone()],
        });
    }
    Some(result)
}
impl Block {
    fn hints(&self, t: &Trace<'_>, ix: &Index, c: &Options) -> Option<Vec<Vec<(usize, usize)>>> {
        let lo = if self.first == 0 {
            0
        } else {
            t.slots[self.first - 1] + 1
        };
        let hi = t.slots.get(self.last).copied().unwrap_or(t.p.ops.len());
        let mut options = vec![];
        for h in &self.holes {
            let mut candidates = vec![];
            for op in lo..hi {
                let row = t.p.ops[op];
                for v in [row.a, row.b, N + op] {
                    let (a, b, _) = t.live[v];
                    if t.p.tiers[v] != h.tier || a >= h.b || b <= h.a {
                        continue;
                    }
                    let tag = t.tags[v];
                    let raw = tag >> 31 != 0;
                    if c.gates.role & (1 << usize::from(raw)) == 0 {
                        continue;
                    }
                    let distance = a.abs_diff(h.a).min(b.abs_diff(h.b));
                    let labels = if raw {
                        let id = tag as usize & 511;
                        let mut nearest = vec![];
                        for &u in &ix.aliases[id] {
                            for &j in &ix.reads[u] {
                                if (lo..hi).contains(&j) && t.p.ops[j].code == Code::Mul {
                                    let dist = j.abs_diff(h.a).min(j.abs_diff(h.b));
                                    nearest.push((dist, (t.tags[N + j] >> 16) as usize));
                                }
                            }
                        }
                        nearest.sort_unstable();
                        nearest
                            .into_iter()
                            .take(2)
                            .map(|(_, j)| (id, j))
                            .collect::<Vec<_>>()
                    } else {
                        let label = (tag >> 16) as usize;
                        let src = t.slots[self.first..self.last]
                            .iter()
                            .copied()
                            .find(|&j| (t.tags[N + j] >> 16) as usize == label)
                            .map_or(N, |j| t.tags[t.p.ops[j].a] as usize & 511);
                        vec![(src, label)]
                    };
                    for (id, j) in labels {
                        candidates.push((distance, usize::from(raw), id, j));
                    }
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            if candidates.is_empty() {
                let j = t.slots[ix.rank[h.a].min(4095)];
                candidates.push((
                    0,
                    0,
                    t.tags[t.p.ops[j].a] as usize & 511,
                    (t.tags[N + j] >> 16) as usize,
                ));
            }
            options.push(candidates.into_iter().map(|(_, _, i, j)| (i, j)).collect());
        }
        Some(options)
    }
}
#[derive(Default)]
struct Worker {
    cache: Cache,
    engine: solve::Engine,
    attempts: usize,
    eligible: usize,
    solved: usize,
}
impl Worker {
    #[allow(clippy::too_many_arguments)]
    fn repair(
        &mut self,
        t: &Trace<'_>,
        ix: &Index,
        b: &Block,
        args: &Args,
        c: &Options,
        cap: i32,
        r: &mut Rng,
    ) -> Result<Option<Edit>, String> {
        let Some(hints) = b.hints(t, ix, c) else {
            return Ok(None);
        };
        let mut cfg = c.clone();
        cfg.radius = 0;
        let mut best = None;
        let mut best_key = None;
        for attempt in 0..args.tries {
            let mut picked = vec![];
            let mut foci = vec![];
            for hint in &hints {
                let (v, g) = if attempt == 0 { hint[0] } else { r.pick(hint) };
                picked.push(g);
                foci.push(v);
            }
            picked.sort_unstable();
            picked.dedup();
            let focus = if c.symbol < N {
                c.symbol
            } else {
                r.pick(&foci)
            };
            let target = targets::Target {
                first: b.first,
                last: b.last,
                v: focus.min(511),
                labels: picked,
                anchor: None,
                gate: None,
                pattern: slab::Pattern::default(),
                benefit: 0,
                near: 0,
                kind: "chain",
            };
            let Some(s) = target.choose(t, attempt, &cfg, r) else {
                continue;
            };
            let seed = r.next();
            let mode = if c.detach == 8 {
                1 + r.draw(7)
            } else {
                c.detach
            };
            let detach = extract::Detach {
                mode,
                focus,
                seed,
                wide: c.wide,
                parks: c.parks,
                park_mode: c.park_mode,
                hold: c.hold,
                mobile: c.mobile,
                defer: c.defer,
                late: c.late,
                freeze: c.freeze,
                kind: c.mobile_kind,
            };
            self.attempts += 1;
            let Some(w) = Window::take(
                t,
                ix,
                &s,
                &mut self.cache,
                detach,
                profile::Profile::default(),
            ) else {
                continue;
            };
            self.eligible += 1;
            let start = if c.exact_relays { c.relays } else { 0 };
            let end = if c.exact_relays {
                c.relays
            } else {
                c.relays.max(w.old_relays)
            };
            for credits in start..=end {
                let params = solve::Config {
                    cfg: crate::solve::Settings {
                        seed,
                        extra: cap,
                        ..args.cfg
                    },
                    guide: c.guide,
                    time: c.time,
                    pairs: c.pairs,
                    span: c.span,
                    lock: c.lock,
                    donor: 0,
                    credits: credits as u8,
                    internal: c.internal,
                };
                let Some(plan) = self.engine.solve(&w, params) else {
                    continue;
                };
                let key = (plan.gain, plan.inversions);
                if best_key.is_none_or(|old| key > old) {
                    let mut e = w.build(t, &s, &plan)?;
                    e.details["seed"] = json!(seed);
                    e.details["focus"] = json!(focus);
                    best_key = Some(key);
                    best = Some(e);
                }
            }
            if best_key.is_some_and(|x| x.0 >= 0) {
                break;
            }
        }
        self.solved += usize::from(best.is_some());
        Ok(best)
    }
}
fn summary(t: &Trace<'_>, ix: &Index, d: &Deal) -> Value {
    let parts = d
        .deficit
        .iter()
        .map(|g| (ix.rank[g.a], g.a, g.b, g.tier))
        .collect::<Vec<_>>();
    json!({"gain":d.gain,"length":d.duration,"gaps":parts,"moves":d.moves,
        "pair":[t.p.tiers[d.moves[0].0],d.moves[0].1]})
}
pub(super) fn search(
    t: &Trace<'_>,
    ix: &Index,
    args: &Args,
    c: &Options,
) -> Result<ResultSet, String> {
    let mut stats = cycles::Stats::default();
    let list = cycles::all(t, ix, args, c, &mut stats);
    let mut rng = Rng(args.cfg.seed ^ 0xb6158c7865c3982c);
    let mut worker = Worker::default();
    let mut count = 0;
    let mut offers = 0;
    let mut strict = 0;
    let mut regions = 0;
    let mut winner = None;
    let mut receipt = Value::Null;
    let mut key = None;
    'choose: for d in list.iter().take(args.count) {
        let Some(blocks) = blocks(t, ix, d, c) else {
            continue;
        };
        count += 1;
        regions += blocks.len();
        let mut priced = t.p.clone();
        let mut room = t.room.clone();
        if !c.gates.plain {
            for &(v, z) in &d.moves {
                let (a, b, _) = t.live[v];
                for row in &mut room[a..b] {
                    row[priced.tiers[v]] += 1;
                    row[z] -= 1;
                }
                priced.tiers[v] = z;
            }
        }
        let cost = t.p.score() as i32 - priced.score() as i32;
        let tr = Trace {
            p: &priced,
            slots: t.slots.clone(),
            live: t.live.clone(),
            tags: t.tags.clone(),
            room,
        };
        let mut edits = vec![];
        let mut budget = cost + args.cfg.extra;
        for b in &blocks {
            let Some(e) = worker.repair(&tr, ix, b, args, c, budget, &mut rng)? else {
                continue 'choose;
            };
            budget += e.gain;
            edits.push(e);
        }
        let gain = budget - args.cfg.extra;
        let priority = (gain, rng.next());
        offers += 1;
        strict += usize::from(gain > 0);
        if key.is_none_or(|best| priority > best) {
            let q = crate::emit::apply(&priced, &edits)?;
            if q.score() as i32 + gain != t.p.score() as i32 {
                return Err("chain bill mismatch".into());
            }
            receipt = summary(t, ix, d);
            receipt["repairs"] = Value::Array(edits.into_iter().map(|e| e.details).collect());
            winner = Some(q);
            key = Some(priority);
            if c.first {
                break;
            }
        }
    }
    let changed = winner.is_some();
    let mut data = json!({"search":worker.engine.stats.json(),"chains":stats.json(),"sites":list.len(),
      "proposals":count,"regions":regions,"windows":worker.attempts,"eligible":worker.eligible,"solved":worker.solved,
      "offers":offers,"strict":strict,"accepted":usize::from(changed)});
    if c.gates.show > 0 {
        data["top"] = Value::Array(
            list.iter()
                .take(c.gates.show)
                .map(|d| summary(t, ix, d))
                .collect(),
        );
    }
    Ok(ResultSet {
        q: winner.unwrap_or_else(|| t.p.clone()),
        data,
        details: receipt,
        changed,
    })
}
