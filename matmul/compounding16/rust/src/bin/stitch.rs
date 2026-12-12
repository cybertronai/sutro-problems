//! Crossover by shortest paths through equal live-value multisets.
//! Hashing only proposes handoffs. Actual symbols and tiers are checked
//! before emission, followed by full independent symbolic verification.
use std::collections::HashMap;
use std::time::Instant;
use sutro16::{Archive, Code, Op, Program};
#[path = "stitch/bridge.rs"]
mod bridge;
#[path = "stitch/census.rs"]
mod census;
#[path = "stitch/pool.rs"]
mod pool;
use bridge::Group;

struct Trace {
    sha: String,
    p: Program,
    tag: Vec<u32>,
    lives: Vec<(usize, usize, usize)>,
    ids: Vec<usize>,
    fees: Vec<usize>,
    potential: Vec<i32>,
    terminal: usize,
}
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
impl Trace {
    fn new(sha: String, p: Program, vertices: &mut HashMap<u128, usize>) -> Result<Self, String> {
        Self::grouped(sha, p, vertices, Group::EXACT)
    }
    fn grouped(
        sha: String,
        p: Program,
        vertices: &mut HashMap<u128, usize>,
        g: Group,
    ) -> Result<Self, String> {
        let tag = p.tags()?;
        let lives = p.lives();
        let mut changes = vec![0u128; p.ops.len() + 2];
        let mut potential = vec![0i32; changes.len()];
        for (v, &(a, b, reads)) in lives.iter().enumerate() {
            let z = p.tiers[v];
            let val = ((tag[v] as u64) << 32) | g.start(z) as u64;
            let charge = g.charge(z, tag[v], reads);
            potential[a] += charge;
            potential[b] -= charge;
            let h = ((mix(val) as u128) << 64) | mix(val ^ 0xa5bc768d) as u128;
            changes[a] = changes[a].wrapping_add(h);
            changes[b] = changes[b].wrapping_sub(h);
        }
        for i in 1..potential.len() {
            potential[i] += potential[i - 1]
        }
        potential[0] = 0;
        potential[p.ops.len()] = 0;
        let mut state = 0u128;
        let ids = changes[..changes.len() - 1]
            .iter()
            .map(|&delta| {
                state = state.wrapping_add(delta);
                let k = vertices.len();
                *vertices.entry(state).or_insert(k)
            })
            .collect();
        let fees = p
            .ops
            .iter()
            .map(|op| {
                p.tiers[op.a]
                    + if op.code == Code::Copy {
                        0
                    } else {
                        p.tiers[op.b]
                    }
            })
            .collect();
        let terminal = p.outputs.iter().map(|&v| p.tiers[v]).sum();
        Ok(Self {
            sha,
            p,
            tag,
            lives,
            ids,
            fees,
            potential,
            terminal,
        })
    }
    fn live(&self, t: usize) -> Vec<(u32, usize, usize)> {
        let mut values = self
            .lives
            .iter()
            .enumerate()
            .filter(|(_, r)| r.0 <= t && t < r.1)
            .map(|(i, _)| (self.tag[i], self.p.tiers[i], i))
            .collect::<Vec<_>>();
        values.sort_unstable();
        values
    }
}
type Section = (usize, usize, usize);
fn shortest(traces: &[Trace], n: usize) -> Result<(usize, Vec<Section>, usize), String> {
    path(traces, n, 0)
}
fn path(traces: &[Trace], n: usize, toll: i32) -> Result<(usize, Vec<Section>, usize), String> {
    // Stay on the current donor at equal cost. Recording whole sections also
    // avoids a large number of gratuitous handoffs through equivalent states.
    let mut dist = vec![i32::MAX; n];
    let mut pred = vec![usize::MAX; n];
    let mut chain: Vec<(Section, usize)> = Vec::with_capacity(n);
    let mut passes = 0;
    let (mut best, mut chosen) = (i32::MAX, usize::MAX);
    loop {
        let mut changed = false;
        for (k, t) in traces.iter().enumerate() {
            let (mut d, mut left, mut prev) = (0, 0, usize::MAX);
            for (i, &id) in t.ids.iter().enumerate() {
                let effective = d + t.potential[i];
                if effective < dist[id] {
                    changed = true;
                    dist[id] = effective;
                    pred[id] = chain.len();
                    chain.push(((k, left, i), prev));
                } else if dist[id] + toll < effective {
                    left = i;
                    d = dist[id] + toll - t.potential[i];
                    prev = pred[id];
                }
                if let Some(&fee) = t.fees.get(i) {
                    d += fee as i32
                }
            }
            if d + (t.terminal as i32) < best {
                best = d + t.terminal as i32;
                chosen = chain.len();
                chain.push(((k, left, t.fees.len()), prev));
            }
        }
        passes += 1;
        if !changed {
            break;
        }
        if passes > 100 {
            return Err("archive paths did not converge".into());
        }
    }
    let mut parts = vec![];
    while chosen != usize::MAX {
        let ((k, l, r), prev) = chain[chosen];
        if l < r {
            parts.push((k, l, r));
        }
        chosen = prev;
    }
    if parts.is_empty() {
        return Err("no donors".into());
    }
    parts.reverse();
    Ok((
        best.try_into().map_err(|_| "invalid route cost")?,
        parts,
        passes,
    ))
}
fn join(traces: &[Trace], parts: &[Section]) -> Result<Program, String> {
    join_groups(traces, parts, Group::EXACT)
}
fn join_groups(traces: &[Trace], parts: &[Section], g: Group) -> Result<Program, String> {
    let mut p = Program {
        ops: vec![],
        outputs: vec![],
        tiers: vec![],
    };
    let mut names = vec![];
    let mut previous: Option<(&Trace, usize)> = None;
    for &(k, l, r) in parts {
        let t = &traces[k];
        let mut ids = vec![usize::MAX; t.p.tiers.len()];
        if let Some((old, point)) = previous {
            let a = old.live(point);
            let b = t.live(l);
            if a.len() != b.len() {
                return Err("frontier length mismatch".into());
            }
            for ((x, z, v), (y, w, u)) in a.into_iter().zip(b) {
                if x != y || g.start(z) != g.start(w) {
                    return Err("frontier labels mismatch".into());
                }
                ids[u] = names[v];
            }
        } else {
            if l != 0 {
                return Err("missing initial section".into());
            }
            for (i, item) in ids[..512].iter_mut().enumerate() {
                *item = i
            }
            p.tiers.extend_from_slice(&t.p.tiers[..512]);
        }
        for i in l..r {
            let op = t.p.ops[i];
            ids[512 + i] = p.tiers.len();
            p.ops.push(Op {
                code: op.code,
                a: ids[op.a],
                b: ids[op.b],
            });
            p.tiers.push(t.p.tiers[512 + i]);
        }
        names = ids;
        previous = Some((t, r));
    }
    let (t, r) = previous.ok_or("empty route")?;
    if r != t.p.ops.len() {
        return Err("missing terminal section".into());
    }
    p.outputs = t.p.outputs.iter().map(|&v| names[v]).collect();
    p.verify()?;
    Ok(p)
}

// Read one donor list per line. Force both interpreters on every replay, even
// for programs the archive already knows. Never submit the timed replays.
fn replay(db: &mut Archive) -> Result<(), String> {
    for line in std::io::stdin().lines() {
        let keys: Vec<String> =
            serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let start = Instant::now();
        let mut vertices = HashMap::with_capacity(keys.len() * 5400);
        let mut traces = Vec::new();
        for key in keys {
            let p = Program::parse(&db.fetch(&key)?)?;
            traces.push(Trace::new(key, p, &mut vertices)?);
        }
        let (score, parts, passes) = shortest(&traces, vertices.len())?;
        let p = join(&traces, &parts)?;
        let ir = p.emit()?;
        let search = start.elapsed().as_secs_f64();
        let checked = db.official(&ir)?;
        let elapsed = start.elapsed().as_secs_f64();
        if checked["score"] != score {
            return Err("verification mismatch".into());
        }
        println!(
            "{}",
            serde_json::json!({"score":score,"parts":parts.len(),"states":vertices.len(),"passes":passes,
          "sha":sutro16::sha256(&ir),"search":search,"elapsed":elapsed})
        );
    }
    Ok(())
}
fn main() -> Result<(), String> {
    let mut db = Archive::open()?;
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.first().map(String::as_str) == Some("--replay") {
        return replay(&mut db);
    }
    if args.first().map(String::as_str) == Some("pool") {
        return pool::main(&mut db, &args[1..]);
    }
    if args.first().map(String::as_str) == Some("census") {
        return census::main(&mut db, &args[1..]);
    }
    if args.first().map(String::as_str) == Some("bridge") {
        return bridge::main(&mut db, &args[1..]);
    }
    let n = args
        .first()
        .and_then(|i| i.parse::<usize>().ok())
        .unwrap_or(48);
    let rounds = args
        .get(1)
        .and_then(|i| i.parse::<usize>().ok())
        .unwrap_or(1);
    if n == 0 || rounds == 0 {
        return Err("positive batch sizes required".into());
    }
    let mut rng = 713u64;
    let start = Instant::now();
    for round in 0..rounds {
        let now = Instant::now();
        let mut pool = db.leaders(if round == 0 { n } else { n * 6 })?;
        if round > 0 {
            for j in (2..pool.len()).rev() {
                rng = mix(rng);
                pool.swap(j, 1 + rng as usize % j)
            }
            pool.truncate(n);
        }
        db.brief(
            "rust_stitch",
            "active",
            &format!(
                "Match every live frontier in {} archived programs. Rust batch {} of {rounds}.",
                pool.len(),
                round + 1
            ),
            Some(&pool[0].0),
        )?;
        let mut vertices = HashMap::with_capacity(n * 5400);
        let mut traces = Vec::new();
        for (sha, _) in &pool {
            traces.push(Trace::new(
                sha.clone(),
                Program::parse(&db.fetch(sha)?)?,
                &mut vertices,
            )?);
        }
        let (score, parts, passes) = shortest(&traces, vertices.len())?;
        let p = join(&traces, &parts)?;
        if p.verify()? != score {
            return Err("join cost mismatch".into());
        }
        let ir = p.emit()?;
        let mut freq = vec![0; pool.len()];
        for &(k, l, r) in &parts {
            freq[k] += r - l
        }
        let parent = freq.iter().enumerate().max_by_key(|(_, n)| *n).unwrap().0;
        let note=format!("Recombine {} sections from {} programs by matching live polynomials and tiers across {} archived candidates.",parts.len(),freq.iter().filter(|&&i|i>0).count(),pool.len());
        let sections = parts
            .iter()
            .map(|&(k, l, r)| (traces[k].sha.clone(), l, r))
            .collect::<Vec<_>>();
        let work = now.elapsed().as_secs_f64();
        let rec = db.submit_join(&ir, &traces[parent].sha, &note, work, &sections)?;
        println!(
            "{}",
            serde_json::json!({"n":pool.len(),"passes":passes,"states":vertices.len(),"best":pool[0].1,
     "result":score,"parts":parts.len(),"elapsed":work,"verify":rec.verify_s,"status":rec.status,"sha":rec.sha})
        );
    }
    db.brief(
        "rust_stitch",
        "complete",
        &format!(
            "Rust evaluated {rounds} groups of up to {n} programs in {:.2} seconds.",
            start.elapsed().as_secs_f64()
        ),
        None,
    )?;
    Ok(())
}
