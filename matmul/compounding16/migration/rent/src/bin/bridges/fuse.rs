//! Merge a copy with its parent and repair every lifetime of the two
//! affected tiers, including assignments far from the removed copy.
//! Keep the chronological cuts while contracting, then renumber once.
use super::{balance, check, json, stream, Archive, Code, Config, Instant, Program, Value, N, Z};

type Life = (usize, usize, usize);
struct State {
    ids: Vec<Vec<usize>>,
    redirect: Vec<usize>,
    lives: Vec<Life>,
    tiers: Vec<usize>,
    rooms: Vec<u32>,
    charge: i32,
}
impl State {
    fn new(p: &Program) -> Self {
        let mut r = Self {
            ids: vec![vec![]; Z],
            redirect: (0..p.tiers.len()).collect(),
            lives: p.lives(),
            tiers: p.tiers.clone(),
            rooms: vec![0; p.ops.len() + 2],
            charge: p.score() as i32,
        };
        r.reindex();
        r
    }
    fn reindex(&mut self) {
        for line in &mut self.ids {
            line.clear();
        }
        for (i, &w) in self.tiers.iter().enumerate() {
            if self.redirect[i] == i {
                self.ids[w].push(i);
            }
        }
        self.rooms.fill(0);
        let mut delta = vec![0i32; self.rooms.len()];
        for z in 1..Z {
            delta.fill(0);
            for &i in &self.ids[z] {
                let (a, b, _) = self.lives[i];
                delta[a] += 1;
                delta[b] -= 1;
            }
            let mut used = 0;
            for (d, bits) in delta.iter().zip(&mut self.rooms) {
                used += d;
                if used < (2 * z - 1) as i32 {
                    *bits |= 1u32 << z;
                }
            }
        }
    }
    fn resolve(&self, mut i: usize) -> usize {
        while self.redirect[i] != i {
            i = self.redirect[i];
        }
        i
    }
    fn collapse(&self, p: &Program) -> Result<Program, String> {
        let mut q = Program {
            ops: vec![],
            tiers: self.tiers[..N].to_vec(),
            outputs: vec![],
        };
        let mut index = (0..p.tiers.len()).collect::<Vec<_>>();
        for (i, &mut_op) in p.ops.iter().enumerate() {
            let v = N + i;
            if self.redirect[v] != v {
                index[v] = index[self.resolve(v)];
                continue;
            }
            let mut op = mut_op;
            op.a = index[op.a];
            op.b = index[op.b];
            index[v] = q.tiers.len();
            q.tiers.push(self.tiers[v]);
            q.ops.push(op);
        }
        q.outputs = p.outputs.iter().map(|&v| index[v]).collect();
        if q.verify()? as i32 != self.charge {
            return Err("copy contraction price mismatch".into());
        }
        q.addresses()?;
        Ok(q)
    }
    fn attempt(
        &mut self,
        v: usize,
        src: usize,
        c: &Config,
        counts: &mut Tally,
    ) -> Option<(i32, usize)> {
        let a = self.resolve(src);
        let (az, vz) = (self.tiers[a], self.tiers[v]);
        let (aa, ab, aw) = self.lives[a];
        let (va, vb, vw) = self.lives[v];
        debug_assert!(aa < va && va <= ab && vb > va && aw > 0 && vw > 0);
        let (z, w) = (az.min(vz), az.max(vz));
        let (rep, dead) = if z == az { (a, v) } else { (v, a) };
        let (ra, rb, _) = self.lives[rep];
        let stop = ab.max(vb);
        let weight = aw + vw - 1;
        let budget = (az * aw + vz * vw - z * weight) as i32;
        // A two-tier repair is impossible if the two classes already
        // fill some common cut in the extended lifetime.
        let mut need = false;
        let mut allowed = u32::MAX;
        if z != w {
            for t in (aa..ra).chain(rb..stop) {
                let mask = self.rooms[t];
                if mask & (1u32 << z) == 0 {
                    need = true;
                    allowed &= mask | (1u32 << w);
                }
            }
        }
        let mut gain = budget;
        let mut changes = 0;
        if need {
            if c.fast {
                return None;
            }
            let saved = self.lives[rep];
            self.lives[rep] = (aa, stop, weight);
            let line = &mut self.ids[w];
            let j = line.binary_search(&dead).expect("missing copy interval");
            line.remove(j);
            let mut found = None;
            let order = std::iter::once(w).chain(
                (1..=c.reach_tier)
                    .flat_map(|d| [z.saturating_sub(d), z + d])
                    .filter(|&k| k != w && k > 0 && k < Z),
            );
            for k in order {
                if allowed & (1u32 << k) == 0 {
                    continue;
                }
                counts.probes += 1;
                if let Some(q) =
                    balance::attempt::<false>(&self.lives, &self.ids, z, k, budget, c.loan.scans)
                {
                    found = Some(q);
                    break;
                }
            }
            self.ids[w].insert(j, dead);
            self.lives[rep] = saved;
            let repair = found?;
            changes = repair.moves.len();
            gain -= repair.price;
            for (i, tier) in repair.moves {
                self.tiers[i] = tier;
            }
            counts.repairs += 1;
        } else {
            counts.direct += 1;
        }
        self.tiers[a] = self.tiers[rep];
        self.lives[a] = (aa, stop, weight);
        self.redirect[v] = a;
        self.charge -= gain;
        self.reindex();
        Some((gain, changes))
    }
}
#[derive(Default)]
struct Tally {
    considered: usize,
    direct: usize,
    probes: usize,
    repairs: usize,
    changes: usize,
    longest: usize,
}
fn shuffle(ids: &mut [usize], state: &mut u64) {
    for j in (1..ids.len()).rev() {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let k = ((*state >> 16) as usize) % (j + 1);
        ids.swap(k, j);
    }
}
pub fn solve(p: &Program, c: &Config, seed: u64) -> Result<(Program, Value), String> {
    let mut ids = p
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (op.code == Code::Copy).then_some(N + i))
        .collect::<Vec<_>>();
    let initial = ids.len();
    let mut state = State::new(p);
    let mut rng = seed;
    let mut passes = vec![];
    for _ in 0..c.fuse {
        let mut tally = Tally::default();
        let start = state.charge;
        let mut sample = vec![];
        if seed != 0 {
            shuffle(&mut ids, &mut rng);
        }
        for &v in &ids {
            if state.redirect[v] != v {
                continue;
            }
            let src = p.ops[v - N].a;
            let distance = state.lives[v].1 - state.lives[state.resolve(src)].0;
            tally.considered += 1;
            if let Some((gain, edits)) = state.attempt(v, src, c, &mut tally) {
                tally.changes += edits;
                tally.longest = tally.longest.max(distance);
                if sample.len() < 3 || gain > 0 {
                    sample.push((v, src, gain, edits));
                }
            }
        }
        passes.push(json!({"considered":tally.considered,"direct":tally.direct,"probes":tally.probes,"repaired":tally.repairs,"recolored":tally.changes,"longest":tally.longest,"saved":start-state.charge,"sample":sample}));
        if tally.direct + tally.repairs == 0 {
            break;
        }
    }
    let q = state.collapse(p)?;
    let copies = initial + q.ops.len() - p.ops.len();
    Ok((
        q,
        json!({"start_copies":initial,"copies":copies,"passes":passes}),
    ))
}
pub fn run(c: &Config, db: &mut Archive, p: &Program, parent: &str) -> Result<(), String> {
    let initial = p.score();
    for k in 0..c.stream.rounds {
        let start = Instant::now();
        let seed = c.stream.seed.wrapping_add(k * 23) as u64;
        let (q, mut result) = solve(p, c, seed)?;
        let score = q.score();
        let note = format!(
            "Contract copy links and reassign their two tiers at seed {seed}, removing {} copies.",
            p.ops.len() - q.ops.len()
        );
        let (key, rec) = stream::capture(
            &q,
            parent,
            &note,
            c.submit && (score < initial || c.keep),
            db,
            start,
        )?;
        result["parent"] = json!(parent);
        result["initial"] = json!(initial);
        result["seed"] = json!(seed);
        result["sha"] = json!(key);
        result["score"] = json!(score);
        result["receipt"] = rec;
        result["seconds"] = json!(start.elapsed().as_secs_f64());
        check(c, &result)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Op;
    #[test]
    fn contract_repeated_source_and_nested_alias() {
        let mut p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let original = p.score();
        let base = p.outputs[0];
        let tier = p.tiers[base];
        for _ in 0..2 {
            let v = p.outputs[0];
            p.ops.push(Op {
                code: Code::Copy,
                a: v,
                b: v,
            });
            p.outputs[0] = p.tiers.len();
            p.tiers.push(tier);
        }
        let c = Config {
            fuse: 1,
            ..Config::default()
        };
        for order in [[1, 2], [2, 1]] {
            let mut s = State::new(&p);
            let mut tally = Tally::default();
            for a in order {
                let v = p.tiers.len() - 3 + a;
                let (gain, edits) = s.attempt(v, p.ops[v - N].a, &c, &mut tally).unwrap();
                assert_eq!((gain as usize, edits), (tier, 0));
            }
            let q = s.collapse(&p).unwrap();
            assert_eq!(q.verify().unwrap(), original);
            assert_eq!(q.outputs[0], base);
            assert_eq!(q.ops.len() + 2, p.ops.len());
        }
    }
}
