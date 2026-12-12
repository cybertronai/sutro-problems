//! Two residual cycles sharing a tier. A first cycle between A and B
//! changes B's interval and vacancy edges in the graph for B and C.
//! If neither pair admits an improving cycle initially, a strict second
//! cycle must contain a newly added edge with negative reduced cost.
mod graph;
use crate::{Trace, T};
use graph::{Clock, Finder, Graph};
use serde_json::{json, Value};
use sutro16::Program;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Upper bound on visited vertices per path.
    pub budget: usize,
    /// Number of candidate first arcs per oriented triple.
    pub cap: usize,
    /// Maximum provisional cost of the first cycle.
    pub slack: i32,
    pub seed: u64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            budget: 96,
            cap: 128,
            slack: 0,
            seed: 1,
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub triples: usize,
    pub skipped: usize,
    pub possible: usize,
    pub trials: usize,
    pub first: usize,
    pub second: usize,
    pub visited: usize,
    pub limited: usize,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"triples":self.triples,"skipped":self.skipped,"possible":self.possible,
         "trials":self.trials,"first":self.first,"second":self.second,
         "visited":self.visited,"limited_paths":self.limited})
    }
}
pub struct Hit {
    pub program: Program,
    pub gain: usize,
    pub details: Value,
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
#[derive(Default)]
struct Search {
    seeds: Vec<(i32, u64, usize)>,
    first: Finder,
    second: Finder,
    n: Counts,
}
struct Witness {
    first: Vec<usize>,
    second: Vec<usize>,
    charge: i32,
    gain: i32,
}
impl Search {
    fn trial(
        &mut self,
        ab: &Graph,
        bc: &mut Graph,
        data: &Clock<'_>,
        c: Options,
        b: usize,
    ) -> Option<Witness> {
        self.seeds.clear();
        for (i, &arc) in ab.edges.iter().enumerate() {
            if arc.cost > c.slack {
                continue;
            }
            if let Some((true, edge)) = bc.reflect(data, ab, arc, b) {
                let bound = arc.cost + edge.cost;
                if bound < 0 {
                    self.seeds.push((bound, mix(c.seed ^ i as u64), i))
                }
            }
        }
        self.n.possible += self.seeds.len();
        if self.seeds.len() > c.cap {
            self.seeds.select_nth_unstable(c.cap);
            self.seeds.truncate(c.cap);
        }
        self.seeds.sort_unstable();
        let base = bc.edges.len();
        for &(_, _, i) in &self.seeds {
            self.n.trials += 1;
            let Some(charge) = self.first.cycle(ab, i, c.slack, c, &mut self.n) else {
                continue;
            };
            self.n.first += 1;
            for &k in &self.first.path {
                if let Some((add, edge)) = bc.reflect(data, ab, ab.edges[k], b) {
                    bc.install(add, edge)
                }
            }
            // The chosen first edge installed the negative anchor.
            if bc.edges[base].cost + charge < 0 {
                self.n.second += 1;
                if let Some(saved) = self.second.cycle(bc, base, -charge - 1, c, &mut self.n) {
                    let changed = |g: &Graph, p: &[usize]| {
                        p.iter()
                            .filter_map(|&id| {
                                let a = g.edges[id];
                                g.variable(a).then_some(a.id)
                            })
                            .collect::<Vec<_>>()
                    };
                    let witness = Witness {
                        first: changed(ab, &self.first.path),
                        second: changed(bc, &self.second.path),
                        charge,
                        gain: -saved - charge,
                    };
                    bc.rollback(base);
                    return Some(witness);
                }
            }
            bc.rollback(base);
        }
        None
    }
}
impl Witness {
    fn assign(&self, p: &Program, [a, b, c]: [usize; 3]) -> Result<Hit, String> {
        let mut q = p.clone();
        let mut moves = vec![];
        let before = p.score();
        for (u, v, ids) in [(a, b, &self.first), (b, c, &self.second)] {
            for &id in ids {
                let z = q.tiers[id];
                if z != u && z != v {
                    return Err("invalid transition between tier pairs".into());
                }
                q.tiers[id] = u + v - z;
                moves.push((id, z, q.tiers[id]))
            }
            if u == a && q.score() != before + self.charge as usize {
                return Err("first residual cycle price mismatch".into());
            }
        }
        if self.gain <= 0 || q.verify()? + self.gain as usize != before {
            return Err("second residual cycle price mismatch".into());
        }
        let details = json!({"tiers":[a,b,c],"first":self.first,"second":self.second,
            "changes":moves,"charge":self.charge,"gain":self.gain});
        Ok(Hit {
            program: q,
            gain: self.gain as usize,
            details,
        })
    }
}

/// Each [a,b,c] tests both orders of the pairs (a,b) and (b,c). The
/// prices need not be consecutive. The first strict improvement wins.
pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    triples: &[[usize; 3]],
) -> Result<(Option<Hit>, Counts), String> {
    if c.budget == 0 || c.cap == 0 || !(0..=32).contains(&c.slack) {
        return Err("invalid triple settings".into());
    }
    let mut clock = Clock::new(t);
    let mut left = Graph::default();
    let mut right = Graph::default();
    let mut scan = Search::default();
    for &[a, b, d] in triples {
        if a == b || b == d || a == d || [a, b, d].into_iter().any(|z| !(1..T).contains(&z)) {
            return Err("invalid tier triple".into());
        }
        scan.n.triples += 1;
        if !clock.setup([a, b, d]) || !left.build(&clock, [a, b]) || !right.build(&clock, [b, d]) {
            scan.n.skipped += 1;
            continue;
        }
        if let Some(w) = scan.trial(&left, &mut right, &clock, c, b) {
            return Ok((Some(w.assign(t.p, [a, b, d])?), scan.n));
        }
        if let Some(w) = scan.trial(&right, &mut left, &clock, c, b) {
            return Ok((Some(w.assign(t.p, [d, b, a])?), scan.n));
        }
    }
    Ok((None, scan.n))
}

/// Generate tier triples in order of increasing diameter. Bit 1
/// makes the middle tier common, bit 2 the cheapest, bit 4 the dearest.
pub fn triples(first: usize, last: usize, diameter: usize, mask: usize) -> Vec<[usize; 3]> {
    let mut out = vec![];
    if first == 0 || last >= T || first >= last {
        return out;
    }
    for size in 2..=(last - first).min(diameter) {
        for a in first..=last - size {
            let d = a + size;
            for b in a + 1..d {
                if mask & 1 != 0 {
                    out.push([a, b, d])
                }
                if mask & 2 != 0 {
                    out.push([b, a, d])
                }
                if mask & 4 != 0 {
                    out.push([a, d, b])
                }
            }
        }
    }
    out
}
