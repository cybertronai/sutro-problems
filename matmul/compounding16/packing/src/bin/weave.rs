//! Recombine an entire 16-read input tree or an entire scalar reduction,
//! even across donors with different product orders. Align the 4,096
//! product positions, with ordered slots between them for copies and sums.
//! A permutation cycle of product identities moves together. At any changed
//! position, the owners whose identities differ must follow that cycle.
//! Those that are the same in both donors can choose either plan. This
//! preserves every operand's demand times and read counts. Solve the signed
//! capacity constraints, then rebuild and verify the full physical program.
use highs::{HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;
use sutro16::{sha256, work, Archive, Code, Mixture, Op, Program};
use sutro_copy_search::Mt;

const N: usize = 512;
const OWNERS: usize = 768;
const M: usize = 4096;
const FRAME: usize = 16384;
const U: usize = usize::MAX;
const END: usize = (M + 1) * FRAME * 1024;
#[derive(Clone, Copy, Debug)]
struct Product {
    key: usize,
    owners: [usize; 3],
    args: [usize; 2],
}
struct Trace {
    p: Program,
    owner: Vec<usize>,
    prods: Vec<Product>,
    ticks: Vec<usize>,
    lives: Vec<(usize, usize, usize)>,
    cost: Vec<i32>,
}
impl Trace {
    fn new(p: Program, align: usize, offset: usize) -> Result<Self, String> {
        let tags = p.tags()?;
        let owner = tags
            .iter()
            .map(|&x| {
                if x >> 31 != 0 {
                    (x & 511) as usize
                } else {
                    N + (x >> 16) as usize
                }
            })
            .collect::<Vec<_>>();
        let mut prods = vec![];
        let mut ticks = vec![0; N];
        let mut i = 0;
        let mut seen = [false; M];
        while i < p.ops.len() {
            let op = p.ops[i];
            if op.code == Code::Mul {
                let (a, b) = if owner[op.a] < 256 {
                    (op.a, op.b)
                } else {
                    (op.b, op.a)
                };
                let owners = [owner[a], owner[b], owner[i + N]];
                let key = (owners[2] - N) * 16 + owners[0] % 16;
                if std::mem::replace(&mut seen[key], true) {
                    return Err("duplicate product".into());
                }
                prods.push(Product {
                    key,
                    owners,
                    args: [a, b],
                });
                ticks.push(prods.len() * FRAME * 1024);
                i += 1;
            } else {
                let first = i;
                while i < p.ops.len() && p.ops[i].code != Code::Mul {
                    i += 1
                }
                let count = i - first;
                if count >= FRAME {
                    return Err("unsupported gap".into());
                }
                for j in 0..count {
                    let o = owner[first + j + N];
                    let pos = match align {
                        0 => j + 1,
                        1 => FRAME - count + j,
                        2 => (j + 1) * FRAME / (count + 1),
                        _ => {
                            if prods.len() % 2 == 0 {
                                j + 1
                            } else {
                                FRAME - count + j
                            }
                        }
                    };
                    ticks.push((prods.len() * FRAME + pos) * 1024 + (o + offset) % OWNERS);
                }
            }
        }
        if prods.len() != M {
            return Err("expected 4096 products".into());
        }
        let mut lives = p.lives();
        let mut cost = vec![0; OWNERS];
        for (v, (a, b, w)) in lives.iter_mut().enumerate() {
            if *w == 0 {
                return Err("unused operation".into());
            }
            *a = ticks[v];
            *b = if *b > p.ops.len() {
                END
            } else {
                ticks[*b + N - 1]
            };
            cost[owner[v]] += (p.tiers[v] * *w) as i32;
        }
        if cost.iter().sum::<i32>() != p.score() as i32 {
            return Err("component cost mismatch".into());
        }
        Ok(Self {
            p,
            owner,
            prods,
            ticks,
            lives,
            cost,
        })
    }
}
struct Groups {
    ids: Vec<usize>,
}
impl Groups {
    fn root(&mut self, mut a: usize) -> usize {
        while self.ids[a] != a {
            self.ids[a] = self.ids[self.ids[a]];
            a = self.ids[a]
        }
        a
    }
    fn join(&mut self, a: usize, b: usize) {
        let x = self.root(a);
        let y = self.root(b);
        self.ids[x.max(y)] = x.min(y)
    }
    fn classes(s: &[Trace; 2]) -> (Vec<usize>, usize, usize) {
        let mut links = Self {
            ids: (0..OWNERS + M).collect(),
        };
        let mut where2 = [0; M];
        for (i, p) in s[1].prods.iter().enumerate() {
            where2[p.key] = i
        }
        let mut different = 0;
        for i in 0..M {
            let a = s[0].prods[i];
            let b = s[1].prods[i];
            if a.key == b.key {
                continue;
            }
            different += 1;
            links.join(i + OWNERS, where2[a.key] + OWNERS);
            for j in 0..3 {
                if a.owners[j] != b.owners[j] {
                    links.join(i + OWNERS, a.owners[j]);
                    links.join(i + OWNERS, b.owners[j])
                }
            }
        }
        let mut classes = HashMap::new();
        let ids = (0..OWNERS)
            .map(|i| {
                let n = classes.len();
                *classes.entry(links.root(i)).or_insert(n)
            })
            .collect();
        (ids, classes.len(), different)
    }
}
type Cut = Vec<(usize, i32)>;
fn constraints(s: &[Trace; 2], groups: &[usize]) -> Result<BTreeMap<Cut, i32>, String> {
    let mut events = vec![vec![]; 40];
    for (j, p) in s.iter().enumerate() {
        let (load, diff) = if j == 0 { (1, -1) } else { (0, 1) };
        for (v, &(a, b, _)) in p.lives.iter().enumerate() {
            let z = p.p.tiers[v];
            if z >= events.len() {
                return Err("too many tiers".into());
            }
            let k = groups[p.owner[v]];
            events[z].push((a, k, load, diff));
            events[z].push((b, k, -load, -diff));
        }
    }
    let mut cuts = BTreeMap::new();
    for (z, list) in events.iter_mut().enumerate().skip(1) {
        list.sort_unstable();
        let mut active = BTreeMap::<usize, i32>::new();
        let mut count = 0;
        let mut positive = 0;
        for (i, &(t, g, c, d)) in list.iter().enumerate() {
            count += c;
            let v = active.entry(g).or_default();
            positive -= (*v).max(0);
            *v += d;
            positive += (*v).max(0);
            if *v == 0 {
                active.remove(&g);
            }
            if i + 1 < list.len() && list[i + 1].0 == t {
                continue;
            }
            let room = (2 * z - 1) as i32 - count;
            if positive <= room {
                continue;
            }
            if room < 0 || active.values().sum::<i32>() > room {
                return Err("donor infeasible at aligned cut".into());
            }
            let key = active.iter().map(|(&g, &d)| (g, d)).collect::<Vec<_>>();
            let cost = cuts.entry(key).or_insert(room);
            *cost = room.min(*cost);
        }
        assert!(active.is_empty() && count == 0)
    }
    Ok(cuts)
}
fn rebuild(s: &[Trace; 2], chosen: &[usize]) -> Result<Program, String> {
    let mut remap = [vec![U; s[0].owner.len()], vec![U; s[1].owner.len()]];
    let mut queue = vec![];
    let mut q = Program {
        ops: vec![],
        tiers: vec![0; N],
        outputs: vec![],
    };
    for (j, p) in s.iter().enumerate() {
        for v in 0..p.owner.len() {
            if chosen[p.owner[v]] != j {
                continue;
            }
            if v < N {
                q.tiers[v] = p.p.tiers[v];
                remap[j][v] = v
            } else {
                queue.push((p.ticks[v], j, v))
            }
        }
    }
    queue.sort_unstable();
    let mut last = 0;
    for (t, j, v) in queue {
        if last >= t {
            return Err("coincident operation slots".into());
        }
        last = t;
        let p = &s[j];
        let op = p.p.ops[v - N];
        let (a, b) = if op.code == Code::Mul {
            let r = t / (FRAME * 1024) - 1;
            let mut ids = [U; 2];
            for (k, x) in ids.iter_mut().enumerate() {
                let src = chosen[s[0].prods[r].owners[k]];
                let raw = s[src].prods[r].args[k];
                *x = remap[src][raw];
            }
            if p.owner[op.a] < 256 {
                (ids[0], ids[1])
            } else {
                (ids[1], ids[0])
            }
        } else {
            (remap[j][op.a], remap[j][op.b])
        };
        if a == U || b == U {
            return Err("unavailable dependency".into());
        }
        remap[j][v] = q.tiers.len();
        q.tiers.push(p.p.tiers[v]);
        q.ops.push(Op {
            code: op.code,
            a,
            b,
        });
    }
    for i in 0..256 {
        let j = chosen[N + i];
        q.outputs.push(remap[j][s[j].p.outputs[i]])
    }
    let expected = (0..OWNERS).map(|v| s[chosen[v]].cost[v]).sum::<i32>();
    if q.verify()? as i32 != expected {
        return Err("wrong combined cost".into());
    }
    q.addresses()?;
    Ok(q)
}

fn choose(s: &[Trace; 2], seed: u64, seconds: f64) -> Result<(Vec<usize>, Value), String> {
    let mut rng = Mt::native(seed as u32);
    let (classes, n, diff) = Groups::classes(s);
    let cuts = constraints(s, &classes)?;
    let mut delta = vec![0; n];
    for (i, &v) in classes.iter().enumerate() {
        delta[v] += s[1].cost[i] - s[0].cost[i]
    }
    let mut pb = RowProblem::new();
    let weights = delta
        .iter()
        .map(|&d| i64::from(d) * 32768 + rng.below(31) as i64 - 15)
        .collect::<Vec<_>>();
    let vars = weights
        .iter()
        .map(|&w| pb.add_integer_column(w as f64, 0..=1))
        .collect::<Vec<_>>();
    for (cut, &cap) in &cuts {
        pb.add_row(..=cap, cut.iter().map(|&(i, d)| (vars[i], d as f64)));
    }
    let mut m = pb.optimise(Sense::Minimise);
    m.make_quiet();
    m.set_option("threads", 1);
    m.set_option("time_limit", seconds);
    m.set_option("mip_rel_gap", 0.);
    m.set_option("random_seed", (seed % 1000000) as i32);
    let solved = m.try_solve().map_err(|e| format!("{e:?}"))?;
    let mut choice = vec![usize::from(s[1].p.score() < s[0].p.score()); n];
    let mut gain = (s[0].p.score() as i32 - s[1].p.score() as i32).max(0);
    if solved.primal_solution_status() == HighsSolutionStatus::Feasible {
        let sol = solved.get_solution();
        let take = vars
            .iter()
            .map(|&c| usize::from(sol[c] > 0.5))
            .collect::<Vec<_>>();
        let sum = take
            .iter()
            .zip(&weights)
            .map(|(&x, &w)| x as i64 * w)
            .sum::<i64>();
        if (sum as f64 - solved.objective_value()).abs() > 1e-4 {
            return Err("integer objective failed replay".into());
        }
        if cuts
            .iter()
            .any(|(cut, cap)| cut.iter().map(|&(i, d)| take[i] as i32 * d).sum::<i32>() > *cap)
        {
            return Err("invalid mixture at an aligned cut".into());
        }
        let saved = -take
            .iter()
            .zip(&delta)
            .map(|(&x, &d)| x as i32 * d)
            .sum::<i32>();
        if saved >= gain {
            choice = take;
            gain = saved;
        }
    }
    let selected = classes.iter().map(|&g| choice[g]).collect::<Vec<_>>();
    let metrics = json!({"classes":n,"different":diff,"cuts":cuts.len(),"nonzero":delta.iter().filter(|&&d|d!=0).count(),
       "gain":gain,"status":format!("{:?}",solved.status())});
    Ok((selected, metrics))
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut rounds, mut n, mut band, mut seed, mut sec) = (1usize, 1000usize, 5usize, 7904u64, 5.);
    let (mut submit, mut root, mut ids) = (false, None, vec![]);
    let mut tag = "rust_weave".to_string();
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--n" => n = read!(),
            "--seed" => seed = read!(),
            "--rounds" => rounds = read!(),
            "--seconds" => sec = read!(),
            "--band" => band = read!(),
            "--root" => root = Some(args.next().ok_or("missing root")?),
            "--lane" => tag = args.next().ok_or("missing lane")?,
            "--submit" => submit = true,
            _ if k.starts_with('-') => return Err(format!("invalid option {k}")),
            _ => ids.push(k),
        }
    }
    let mut db = Archive::open()?;
    if !(2..=100000).contains(&n)
        || rounds == 0
        || ids.len() > 2
        || !tag.starts_with("rust_")
        || !(0.01..=1800.).contains(&sec)
    {
        return Err("invalid parameters".into());
    }
    for key in &mut ids {
        *key = db.identify(key)?
    }
    let mut wins = 0;
    let wall = Instant::now();
    for i in 0..rounds {
        let round = seed.wrapping_add(i as u64);
        let mut rng = Mt::native(round as u32);
        let mut keys = ids.clone();
        if keys.len() < 2 {
            let mut pool = if let Some(k) = &root {
                db.subtree(k, n)?
            } else {
                db.leaders(n)?
            };
            let best = pool[0].1;
            pool.retain(|(k, c)| *c <= best + band && !keys.contains(k));
            while keys.len() < 2 {
                if pool.is_empty() {
                    return Err("at least two distinct donors required".into());
                }
                let index = if keys.is_empty() && rng.below(2) > 0 {
                    0
                } else {
                    rng.below(pool.len())
                };
                keys.push(pool.swap_remove(index).0);
            }
        }
        if submit && i % 75 == 0 {
            db.brief(&tag,"active",&format!("Combine complete input trees and sum schedules across two program orders. Completed {i} of {rounds} pairs."),Some(&keys[0]))?
        }
        let now = Instant::now();
        let align = rng.below(4);
        let offset = rng.below(OWNERS);
        let mut load = |i: usize| Trace::new(Program::parse(&db.fetch(&keys[i])?)?, align, offset);
        let s = [load(0)?, load(1)?];
        let (choice, stats) = choose(&s, round, sec)?;
        let q = rebuild(&s, &choice)?;
        let score = q.score();
        let ir = q.emit()?;
        let cost = [s[0].p.score(), s[1].p.score()];
        let best = cost[0].min(cost[1]);
        if score > best {
            return Err("worse than both parents".into());
        }
        wins += usize::from(score < best);
        let elapsed = now.elapsed().as_secs_f64();
        let selected = choice
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s > 0).then_some(i))
            .collect::<Vec<_>>();
        let mut row = json!({"parents":keys,"before":cost,"best":best,"score":score,"sha":sha256(&ir),"stats":stats,
                   "selected":selected,"align":align,"offset":offset,"seconds":elapsed,"seed":round});
        if submit {
            let j = usize::from(cost[1] < cost[0]);
            let note=format!("Combine {} component schedules with {} across {} changed products. Second donor {}. Seed {round}.",selected.len(),OWNERS-selected.len(),stats["different"],&keys[1-j][..16]);
            let rec = db.submit_mixture(
                &ir,
                &keys[j],
                &tag,
                &note,
                elapsed,
                Mixture {
                    donors: [&keys[0], &keys[1]],
                    alignment: align,
                    rotation: offset,
                    choices: &choice,
                },
            )?;
            row["seq"] = json!(rec.seq);
            row["status"] = json!(rec.status);
            if rec.status != "duplicate" {
                let dir = work().join("weave");
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                std::fs::write(dir.join(format!("{}.json", rec.seq)), row.to_string())
                    .map_err(|e| e.to_string())?;
            }
        } else if db.official(&ir)?["score"] != score {
            return Err("wrong official score".into());
        }
        println!("{row}");
    }
    if submit {
        db.brief(
            &tag,
            "complete",
            &format!(
                "Combined {rounds} pairs in {:.1} seconds. {wins} results beat both parents.",
                wall.elapsed().as_secs_f64()
            ),
            None,
        )?
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_donors_are_always_available() {
        let a = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let b = Program::parse(include_str!("../../../results/leader.ir")).unwrap();
        for align in 0..4 {
            let s = [
                Trace::new(a.clone(), align, 237).unwrap(),
                Trace::new(b.clone(), align, 237).unwrap(),
            ];
            let (groups, n, _) = Groups::classes(&s);
            assert!((1..=OWNERS).contains(&n));
            for (cut, room) in constraints(&s, &groups).unwrap() {
                assert!(room >= 0);
                assert!(cut.iter().map(|x| x.1).sum::<i32>() <= room);
            }
            for (j, p) in [&a, &b].iter().enumerate() {
                assert_eq!(**p, rebuild(&s, &vec![j; OWNERS]).unwrap());
            }
        }
    }
    #[test]
    fn complementary_assignments() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let mut a = p.clone();
        a.tiers[0] = 29;
        let mut b = p.clone();
        b.tiers[511] = 29;
        let s = [
            Trace::new(a, 2, 193).unwrap(),
            Trace::new(b, 2, 193).unwrap(),
        ];
        let (take, stats) = choose(&s, 913, 5.).unwrap();
        assert_eq!(stats["status"], "Optimal");
        assert_eq!(take[0], 1);
        assert_eq!(take[511], 0);
        assert_eq!(rebuild(&s, &take).unwrap(), p);
    }
}
