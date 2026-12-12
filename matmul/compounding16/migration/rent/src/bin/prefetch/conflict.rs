//! Repair symbolic input-tree proposals whose parallel copies would
//! overfill one or more physical tiers. Never emit a provisional graph.
use super::model::{Index, Problem};
use super::solve::{solve, Stats};
use super::{json, sha256, Archive, Code, Config, Instant, Op, Program, Value, LANE, N};
use std::cmp::Reverse;
pub(crate) fn read(s: &str) -> Result<Program, String> {
    let mut row: Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
    let ops: Vec<(String, usize, usize)> =
        serde_json::from_value(row["ops"].take()).map_err(|e| e.to_string())?;
    let ops = ops
        .into_iter()
        .map(|(code, a, b)| {
            let code = match code.as_str() {
                "copy" => Code::Copy,
                "add" => Code::Add,
                "mul" => Code::Mul,
                _ => return Err("unknown opcode".to_string()),
            };
            Ok(Op {
                code,
                a,
                b: if code == Code::Copy { a } else { b },
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let q = Program {
        ops,
        tiers: serde_json::from_value(row["tiers"].take()).map_err(|e| e.to_string())?,
        outputs: serde_json::from_value(row["outputs"].take()).map_err(|e| e.to_string())?,
    };
    if q.tiers.iter().any(|&v| v >= super::Z) {
        return Err("invalid provisional tier".into());
    }
    let checked = q.verify()?;
    if q.ops.len() > 30000 || row["score"] != checked {
        return Err("invalid provisional score or length".into());
    }
    Ok(q)
}
pub(crate) fn deficits(t: &Index<'_>) -> Vec<[usize; 3]> {
    t.free
        .iter()
        .enumerate()
        .flat_map(|(i, f)| {
            f.iter()
                .enumerate()
                .filter_map(move |(z, &n)| (n < 0).then_some([i, z, n.unsigned_abs() as usize]))
        })
        .collect()
}
fn label(t: &Index<'_>, v: usize) -> String {
    let h = t.tags[v] as usize;
    let id = if h >> 31 != 0 {
        format!("R{}", h % N)
    } else {
        format!("C{}_{}_{:04x}", h >> 20, (h >> 16) % 16, h % 65536)
    };
    format!("{id}@{}.{}", t.p.tiers[v], v as i32 - N as i32)
}
fn nearby(t: &Index<'_>, at: usize) -> Vec<Value> {
    let mut rows = vec![];
    for i in at.saturating_sub(12)..(at + 12).min(t.p.ops.len()) {
        let o = t.p.ops[i];
        let b = if o.code == Code::Copy {
            String::new()
        } else {
            label(t, o.b)
        };
        rows.push(json!([
            i,
            format!("{:?}", o.code),
            label(t, o.a),
            b,
            label(t, N + i),
            t.lives[N + i].1
        ]));
    }
    rows
}
fn choices(t: &Index<'_>, bad: &[[usize; 3]], c: &Config, lo: usize, hi: usize) -> Vec<Vec<usize>> {
    if !c.symbols.is_empty() {
        return vec![c.symbols.clone()];
    }
    let mut score = [0usize; N];
    for &[at, z, _] in bad.iter().take(6) {
        if at < lo || at > hi {
            continue;
        }
        for (v, &(a, b, _)) in t.lives.iter().enumerate() {
            if a <= at && at < b && t.p.tiers[v] == z && t.tags[v] >> 31 != 0 {
                score[t.tags[v] as usize % N] += 200 / (1 + at.abs_diff(a).min(at.abs_diff(b)));
            }
        }
        for i in at.saturating_sub(10)..(at + 8).min(t.p.ops.len()) {
            let o = t.p.ops[i];
            for v in std::iter::once(o.a).chain((o.code != Code::Copy).then_some(o.b)) {
                if t.tags[v] >> 31 != 0 {
                    score[t.tags[v] as usize % N] += if o.code == Code::Copy { 80 } else { 10 }
                        / (1 + i.abs_diff(at.saturating_sub(1)));
                }
            }
        }
    }
    let mut ids = (0..N).filter(|&v| score[v] > 0).collect::<Vec<_>>();
    ids.sort_unstable_by_key(|&v| Reverse(score[v]));
    ids.truncate(12);
    let mut out = vec![];
    for count in 1..=c.movers.min(ids.len()) {
        for mask in 1usize..(1 << ids.len()) {
            if mask.count_ones() as usize != count {
                continue;
            }
            let mut selected = ids
                .iter()
                .enumerate()
                .filter_map(|(i, &x)| (mask >> i & 1 != 0).then_some(x))
                .collect::<Vec<_>>();
            selected.sort_unstable();
            out.push(selected);
            if out.len() >= if c.trials == 0 { 128 } else { c.trials } {
                return out;
            }
        }
    }
    out
}
fn mass(bad: &[[usize; 3]]) -> usize {
    bad.iter().map(|x| x[2]).sum()
}

// If two bad cuts are separated by an intact stretch, keep each window
// strictly inside that stretch. After a successful edit cut numbers can
// change, so the next round starts with a new lifetime analysis.
fn groups(bad: &[[usize; 3]], n: usize) -> Vec<(std::ops::Range<usize>, usize, usize)> {
    let mut list = vec![];
    let mut a = 0;
    while a < bad.len() {
        let mut b = a + 1;
        while b < bad.len() && bad[b][0] <= bad[b - 1][0] + 5 {
            b += 1;
        }
        let lo = if a == 0 { 0 } else { bad[a - 1][0] + 1 };
        let hi = if b == bad.len() { n } else { bad[b][0] - 1 };
        list.push((a..b, lo, hi));
        a = b;
    }
    list
}

fn profiles(c: &Config) -> Vec<Config> {
    if c.resolve == 0 {
        return vec![c.clone()];
    }
    // Radius, allowed packet displacement, largest packet, low raw
    // tiers, low temporary tiers, flexible dots, flexible relays,
    // paths per packet set, maximum number of packet sets per layer.
    [
        [8, 6, 2, 3, 4, 3, 1, 350, 120],
        [5, 5, 1, 5, 3, 1, 1, 600, 180],
        [12, 4, 2, 4, 3, 4, 2, 320, 100],
        [7, 7, 1, 2, 2, 4, 2, 350, 120],
        [17, 3, 4, 6, 5, 2, 2, 360, 100],
        [26, 2, 6, 7, 3, 1, 1, 480, 80],
        [10, 5, 2, 6, 6, 3, 0, 320, 120],
        [18, 0, 4, 8, 2, 3, 3, 1200, 1],
    ]
    .into_iter()
    .map(
        |[span, drift, length, tiers, local, dots, relay, width, paths]| Config {
            span,
            drift: if c.fixed { 0 } else { drift },
            length,
            tiers,
            local,
            dots: if c.wired { 0 } else { dots },
            relay: if c.wired { 0 } else { relay },
            width,
            paths,
            trials: c.resolve,
            mode: c.mode | 2097152,
            limit: 3500000,
            ..c.clone()
        },
    )
    .collect()
}

// Arithmetic order fixes the exact product and the output of each
// addition. The wired control also fixes which partials are combined.
fn order(p: &Program, wired: bool) -> Result<Vec<(Code, u32)>, String> {
    let tags = p.tags()?;
    Ok(p.ops
        .iter()
        .enumerate()
        .filter(|(_, o)| o.code != Code::Copy)
        .map(|(i, o)| {
            (
                o.code,
                tags[N + i]
                    & if wired || o.code == Code::Mul {
                        u32::MAX
                    } else {
                        0xffff0000
                    },
            )
        })
        .collect())
}

#[derive(Default)]
struct Attempts {
    stats: Stats,
    windows: usize,
    complete: usize,
    history: Vec<Value>,
}

impl Attempts {
    fn repair(&mut self, mut q: Program, c: &Config) -> Result<Program, String> {
        let ceiling = q.score() + c.debt;
        let variants = profiles(c);
        let manual = c.resolve == 0;
        let mut round = 0;
        loop {
            let t = Index::inspect(&q)?;
            let bad = deficits(&t);
            if bad.is_empty() || manual && round >= c.rounds {
                break;
            }
            round += 1;
            let initial = mass(&bad);
            let ranges = if !manual {
                groups(&bad, q.ops.len())
            } else {
                let b = bad.partition_point(|x| x[0] <= bad[0][0] + c.span);
                vec![(0..b, 0, q.ops.len())]
            };
            let mut selected = None;
            let mut best = None;
            for (range, left, right) in ranges {
                let part = &bad[range];
                let first = part[0][0];
                let last = part[part.len() - 1][0];
                let mut row = json!({"deficits":&part[..part.len().min(64)],"violations":bad.len(),"mass":initial,"round":round});
                if c.detail {
                    row["near"] = json!(nearby(&t, first));
                }
                let mut trials = vec![];
                'profile: for (id, base) in variants.iter().take(c.profiles).enumerate() {
                    let mut cfg = base.clone();
                    let lo = if c.hi > 0 {
                        c.lo
                    } else {
                        first.saturating_sub(cfg.span).max(left)
                    };
                    let hi = if c.hi > 0 {
                        c.hi
                    } else {
                        (last + cfg.span).min(right)
                    };
                    if hi > q.ops.len() || hi <= lo {
                        return Err("invalid conflict window".to_owned());
                    }
                    if !manual {
                        cfg.debt = ceiling.saturating_sub(q.score());
                        if first == 0 && cfg.launch == 0 {
                            cfg.launch = 31;
                        }
                        if last == q.ops.len() && cfg.dock == 0 && !cfg.wired {
                            cfg.dock = 31;
                        }
                    }
                    let cfg = &cfg;
                    let candidates = choices(&t, if manual { &bad } else { part }, cfg, lo, hi);
                    if id == 0 {
                        row["core"] = json!([lo, hi]);
                        row["roots"] = json!(&candidates[..candidates.len().min(12)]);
                    }
                    let mut trial =
                        json!({"core":[lo,hi],"drift":cfg.drift,"candidates":candidates.len()});
                    let pre = [self.windows, self.complete, self.stats.states];
                    if c.mode & 4194304 != 0 {
                        break;
                    }
                    let mut stop = false;
                    for names in candidates {
                        let Some(m) = Problem::build(&t, cfg, lo, hi, &names, cfg.plant) else {
                            continue;
                        };
                        self.windows += 1;
                        let mut st = Stats::default();
                        let x = solve(&m, cfg, &mut st);
                        self.stats.add(&st);
                        let Some(x) = x else { continue };
                        self.complete += 1;
                        let r = x.construct(t.p, &m)?;
                        let residual = deficits(&Index::inspect(&r)?);
                        let remaining = mass(&residual);
                        if remaining >= initial {
                            continue;
                        }
                        let rank = (remaining, r.score(), r.ops.len());
                        if best.is_none_or(|old| rank < old) {
                            best = Some(rank);
                            let mut report = x.report(&m);
                            if !c.detail {
                                report.as_object_mut().unwrap().remove("steps");
                            }
                            report["stats"] = st.json();
                            row["edit"] = report;
                            row["selected"] = json!(id);
                            row["remaining"] = json!(remaining);
                            row["score"] = json!(r.score());
                            row["core"] = json!([lo, hi]);
                            selected = Some(r);
                        }
                        if c.mode & 8388608 == 0
                            && (remaining == 0 || !manual && remaining + mass(part) <= initial)
                        {
                            stop = true;
                            break;
                        }
                    }
                    trial["windows"] = json!(self.windows - pre[0]);
                    trial["complete"] = json!(self.complete - pre[1]);
                    trial["states"] = json!(self.stats.states - pre[2]);
                    trials.push(trial);
                    if stop {
                        break 'profile;
                    }
                }
                if !manual {
                    row["attempts"] = json!(trials);
                }
                self.history.push(row);
                if selected.is_some() {
                    break;
                }
            }
            let Some(next) = selected else { break };
            if c.fixed && order(&q, c.wired)? != order(&next, c.wired)? {
                return Err("arithmetic order changed under --fixed".into());
            }
            q = next;
        }
        Ok(q)
    }
}

#[path = "handoff.rs"]
pub(crate) mod handoff;

fn from_file(p: &Program, parent: &str, c: &Config) -> Result<(Program, Value), String> {
    let bytes = std::fs::read_to_string(&c.relaxed).map_err(|e| e.to_string())?;
    let q = read(&bytes)?;
    let value = q.score();
    let mut attempts = Attempts::default();
    let q = attempts.repair(q, c)?;
    let Attempts {
        windows: n,
        complete,
        history,
        stats,
    } = attempts;
    let residual = deficits(&Index::inspect(&q)?);
    let left = residual.len();
    let row = json!({"parent":parent,"initial":p.score(),"relaxed":sha256(&bytes),"symbolic":value,"left":left,"mass":mass(&residual),"unresolved":&residual[..residual.len().min(64)],"resolve":c.resolve,"fixed":c.fixed,"wired":c.wired,
        "history":history,"windows":n,"complete":complete,"stats":stats.json(),"states":stats.states,
        "score":p.score(),"sha":parent,"copies":p.ops.len()-7936,"solved":left==0});
    Ok((q, row))
}
pub(super) fn run(
    p: &Program,
    parent: &str,
    c: &Config,
    db: &mut Archive,
    start: Instant,
) -> Result<Value, String> {
    let (q, mut row) = if c.handoff > 0 {
        handoff::run(p, parent, c)?
    } else {
        from_file(p, parent, c)?
    };
    let solved = row["solved"] == true;
    if solved {
        q.addresses()?;
        let text = q.emit()?;
        let sha = sha256(&text);
        let score = q.verify()?;
        if db.official(&text)?["score"] != score || Program::parse(&text)?.verify()? != score {
            return Err("reconstruction mismatch".into());
        }
        row["sha"] = json!(sha);
        row["score"] = json!(score);
        row["copies"] = json!(q.ops.len() - 7936);
        if c.submit && (score < p.score() || c.keep && score == p.score() && sha != parent) {
            let rec=db.submit(&text,parent,LANE,"Rebuild mobile copies in reverse and reschedule product packets to serialize conflicting input transfers.",start.elapsed().as_secs_f64())?;
            if rec.sha != sha || rec.score != score {
                return Err("wrong repair receipt".into());
            }
            row["receipt"] = json!([rec.seq, rec.status]);
        }
        if !c.output.is_empty() {
            std::fs::write(&c.output, text).map_err(|e| e.to_string())?;
        }
    }
    if !c.expected.is_empty() && (!solved || row["sha"] != c.expected) {
        return Err("wrong conflict endpoint".into());
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deserialized_overdraw_only_leaves_after_a_physical_rewrite() {
        let mut p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let base = p.verify().unwrap();
        let v = p.ops[0].a;
        assert!(v < N);
        let at = Index::new(&p).unwrap();
        let z = (1usize..31)
            .find(|&z| z != p.tiers[v] && at.free[0][z] == 0)
            .unwrap();
        for op in &mut p.ops {
            if op.a >= N {
                op.a += 1;
            }
            if op.b >= N {
                op.b += 1;
            }
        }
        for v in &mut p.outputs {
            *v += 1;
        }
        p.ops[0].a = N;
        if p.ops[0].code == Code::Copy {
            p.ops[0].b = N;
        }
        p.ops.insert(
            0,
            Op {
                code: Code::Copy,
                a: v,
                b: v,
            },
        );
        p.tiers.insert(N, z);
        assert!(p.addresses().is_err());
        let ops = p
            .ops
            .iter()
            .map(|o| {
                (
                    match o.code {
                        Code::Add => "add",
                        Code::Mul => "mul",
                        Code::Copy => "copy",
                    },
                    o.a,
                    o.b,
                )
            })
            .collect::<Vec<_>>();
        let source =
            json!({"score":p.score(),"ops":ops,"tiers":p.tiers,"outputs":p.outputs}).to_string();
        let p = read(&source).unwrap();
        let idx = Index::inspect(&p).unwrap();
        let bad = deficits(&idx);
        assert_eq!(bad[0], [1, z, 1]);
        let c = Config {
            local: 0,
            movers: 1,
            ..Default::default()
        };
        let menu = choices(&idx, &bad, &c, 0, 8);
        assert!(menu.contains(&vec![v]));
        let m = Problem::build(&idx, &c, 0, 8, &[v], None).unwrap();
        let x = solve(&m, &c, &mut Stats::default()).unwrap();
        let q = x.apply(&p, &m).unwrap();
        assert!(q.verify().unwrap() <= base);
        assert!(deficits(&Index::new(&q).unwrap()).is_empty());
    }

    fn two_bad_copies() -> (Program, usize) {
        let mut p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let mut last_name = 0;
        for rank in [3010, 10] {
            let at = Index::inspect(&p).unwrap();
            let i = at.products[rank];
            let v = p.ops[i].a;
            if rank == 3010 {
                last_name = at.tags[v] as usize % N;
            }
            let z = (1..31)
                .find(|&z| z != p.tiers[v] && at.free[i][z] == 0)
                .unwrap();
            for op in &mut p.ops {
                if op.a >= N + i {
                    op.a += 1;
                }
                if op.b >= N + i {
                    op.b += 1;
                }
            }
            for out in &mut p.outputs {
                if *out >= N + i {
                    *out += 1;
                }
            }
            p.ops[i].a = N + i;
            p.ops.insert(
                i,
                Op {
                    code: Code::Copy,
                    a: v,
                    b: v,
                },
            );
            p.tiers.insert(N + i, z);
        }
        let t = Index::inspect(&p).unwrap();
        assert_eq!(mass(&deficits(&t)), 2);
        (p, last_name)
    }

    #[test]
    fn adaptive_reindexes_every_remaining_conflict_in_fixed_order() {
        let (p, _) = two_bad_copies();
        let old = order(&p, true).unwrap();
        let c = Config {
            resolve: 4,
            fixed: true,
            wired: true,
            ..Default::default()
        };
        let mut trials = Attempts::default();
        let q = trials.repair(p, &c).unwrap();
        assert_eq!(trials.history.len(), 2);
        assert_eq!(trials.history[0]["remaining"], 1);
        assert_eq!(trials.history[1]["remaining"], 0);
        assert_eq!(old, order(&q, true).unwrap());
        q.addresses().unwrap();
        assert!(q.verify().unwrap() <= 62036);
    }

    #[test]
    fn adaptive_skips_stuck_group_and_attempts_the_next() {
        let (p, v) = two_bad_copies();
        let c = Config {
            resolve: 1,
            fixed: true,
            wired: true,
            symbols: vec![v],
            ..Default::default()
        };
        let mut trials = Attempts::default();
        let q = trials.repair(p, &c).unwrap();
        assert_eq!(mass(&deficits(&Index::inspect(&q).unwrap())), 1);
        assert_eq!(trials.history.len(), 3);
        assert!(trials.history[0]["edit"].is_null());
        assert_eq!(trials.history[1]["remaining"], 1);
        assert!(trials.history[2]["edit"].is_null());
        assert!(q.addresses().is_err());
    }
}
