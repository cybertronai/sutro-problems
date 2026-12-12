//! Lift two or three products from a single dot and insert them as a unit
//! beside another updating the same inner indices, or compress them into a
//! free gap. The source addition schedule is discarded. The joint worker
//! rebuilds the full output tree and any input capture invalidated by motion.
use crate::trace::{Trace, X};
use serde_json::{json, Value};
use sutro16::Program;
use sutro_copy_search::Mt;
use sutro_joint::{conflict::Solver, dots::Params, frame::Frame, Options};
const SCALE: usize = 4;
#[derive(Clone, Debug)]
pub struct Settings {
    pub count: usize,
    pub size: usize,
    pub reach: usize,
    pub distance: usize,
    pub scheme: usize,
    pub routes: usize,
    pub span: usize,
    pub beam: usize,
    pub nodes: usize,
    pub ties: usize,
    pub spend: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            count: 0,
            size: 2,
            reach: 54,
            distance: 0,
            scheme: 0,
            routes: 0,
            span: 0,
            beam: 14,
            nodes: 9,
            ties: 18,
            spend: 0,
        }
    }
}
impl Settings {
    pub fn valid(&self) -> bool {
        (1..=3).contains(&self.size)
            && self.reach >= 1
            && self.reach <= 4096
            && self.distance <= self.reach
            && self.scheme <= 5
            && self.routes <= 4
            && self.span <= 10
            && self.beam > 0
            && self.nodes > 0
            && self.ties <= 100
            && self.spend <= 40
    }
}
#[derive(Clone)]
struct Packet {
    g: usize,
    ticks: Vec<usize>,
    peers: Vec<Vec<usize>>,
}
fn packets(t: &Trace<'_>, s: &Settings) -> Vec<Packet> {
    let mut list = vec![];
    for (g, map) in t.terms.iter().enumerate() {
        let mut order = std::array::from_fn::<_, 16, _>(|k| k);
        order.sort_unstable_by_key(|&k| map[k]);
        for (start, ks) in order.windows(s.size).enumerate() {
            let ticks = ks.iter().map(|&k| map[k] - 511).collect::<Vec<_>>();
            if ticks[s.size - 1] - ticks[0] > s.reach {
                continue;
            }
            // Common product pairs and triples receive higher weight than
            // an accidental overlap with a neighboring update.
            let weight = if (start == 0 || t.cut[g][start] != X) && t.cut[g][start + s.size] != X {
                3
            } else {
                1
            };
            let mut peers = vec![];
            for (other, terms) in t.terms.iter().enumerate() {
                if g == other || (g % 16 != other % 16 && g / 16 != other / 16) {
                    continue;
                }
                if ks
                    .iter()
                    .zip(&ticks)
                    .all(|(&k, &u)| (terms[k] - 511).abs_diff(u) <= s.reach)
                {
                    peers.push(ks.iter().map(|&k| terms[k] - 511).collect::<Vec<_>>());
                }
            }
            if s.scheme == 1 && peers.is_empty() {
                continue;
            }
            for _ in 0..weight {
                list.push(Packet {
                    g,
                    ticks: ticks.clone(),
                    peers: peers.clone(),
                })
            }
        }
    }
    list
}
impl Packet {
    fn propose(
        &self,
        s: &Settings,
        occupied: &[bool],
        rng: &mut Mt,
    ) -> Option<(Vec<usize>, usize, usize)> {
        let n = self.ticks.len();
        let scheme = if s.scheme == 0 {
            [1, 1, 1, 2, 2, 3, 4, 5][rng.below(8)]
        } else {
            s.scheme
        };
        let now = self.ticks[0];
        let peer = if self.peers.is_empty() {
            None
        } else {
            Some(&self.peers[rng.below(self.peers.len())])
        };
        let offset = if rng.below(2) == 0 { -1 } else { 1 };
        let mut targets = match scheme {
            // Stagger the moved products on either side of the peer's slots.
            1 => peer?
                .iter()
                .map(|&t| {
                    (SCALE * t).saturating_add_signed(if rng.below(4) == 0 {
                        -offset
                    } else {
                        offset
                    })
                })
                .collect(),
            // Dense pack in the seam of a competing update.
            2 => {
                let t = peer?[rng.below(n)].saturating_sub(rng.below(2));
                (1..=n).map(|d| SCALE * t + d).collect()
            }
            // Rigid shift of the whole multiplier packet.
            3 => {
                let step = (rng.below(s.reach) + 1) as isize * offset;
                self.ticks
                    .iter()
                    .map(|&t| t.saturating_add_signed(step) * SCALE + 1)
                    .collect()
            }
            // Any free gap in the requested radius.
            4 => {
                let step = rng.below(s.reach * 2 + 1) as isize - s.reach as isize;
                let t = now.saturating_add_signed(step);
                (1..=n).map(|d| t * SCALE + d).collect()
            }
            // Move both sides of the old packet independently.
            _ => self
                .ticks
                .iter()
                .map(|&t| {
                    let step = rng.below(s.reach * 2 + 1) as isize - s.reach as isize;
                    t.saturating_add_signed(step) * SCALE + 1 + rng.below(3)
                })
                .collect::<Vec<_>>(),
        };
        if rng.below(4) == 0 {
            targets.reverse()
        }
        let mut span = 0;
        for (i, &tick) in targets.iter().enumerate() {
            if tick == 0 || tick >= occupied.len() || occupied[tick] || targets[..i].contains(&tick)
            {
                return None;
            }
            span = span.max(tick.abs_diff(self.ticks[i] * SCALE) / SCALE);
        }
        if span < s.distance || span > s.reach {
            return None;
        }
        Some((targets, scheme, span))
    }
}
fn inputs(
    f: &Frame,
    t: &Trace<'_>,
    packet: &Packet,
    targets: &[usize],
    routes: usize,
    rng: &mut Mt,
) -> Vec<usize> {
    let mut raws = vec![];
    let reroute = if routes == 4 {
        rng.below(3) + 1
    } else {
        routes
    };
    for (&u, &at) in packet.ticks.iter().zip(targets) {
        let op = t.p.ops[u - 1];
        for v in [op.a, op.b] {
            let raw = (t.tags[v] & 511) as usize;
            let (a, b, _) = t.life[v];
            if reroute == 3
                || reroute == 1 && raw < 256
                || reroute == 2 && raw >= 256
                || f.ins[raw].plan.is_some()
                || a * SCALE >= at
                || b * SCALE < at
            {
                raws.push(raw)
            }
        }
    }
    raws
}
pub fn apply(
    p: &Program,
    s: &Settings,
    seed: u32,
    detail: bool,
) -> Result<(Program, Value), String> {
    let t = Trace::new(p)?;
    if t.relayed.contains(&true) {
        return Ok((p.clone(), json!({"probes":0,"skipped":"arithmetic relay"})));
    }
    let choices = packets(&t, s);
    if choices.is_empty() {
        return Ok((p.clone(), json!({"probes":0})));
    }
    let mut f = Frame::new(p.clone(), SCALE)?;
    let mut rng = Mt::native(seed ^ 0x15df20cd);
    let mut solver = Solver::new(f.room.n);
    let params = Params {
        maximum: 5,
        breadth: s.beam,
        choices: 3,
        span: s.span,
    };
    let opts = Options {
        params,
        limit: s.nodes,
        ..Options::default()
    };
    let mut occupied = vec![false; f.room.n];
    let mut touched = [false; 256];
    let mut count = 0;
    let mut accepted = 0;
    let mut lift = 0;
    let mut totals = [[0usize; 3]; 6];
    let mut trail = vec![];
    let mut best_span = 0;
    let mut margin = s.spend as i32;
    let mut raw_attempts = 0;
    let mut raw_wins = 0;
    let mut shifted = 0;
    let mut sampled = 0;
    for _ in 0..(s.count * 12 + 16) {
        if count >= s.count || accepted == 256 {
            break;
        }
        sampled += 1;
        let packet = &choices[rng.below(choices.len())];
        let g = packet.g;
        if touched[g] {
            continue;
        }
        let Some((targets, scheme, span)) = packet.propose(s, &occupied, &mut rng) else {
            continue;
        };
        let raws = inputs(&f, &t, packet, &targets, s.routes, &mut rng);
        let budget = if rng.below(100) < s.ties { margin } else { -1 };
        let before = raws.iter().map(|&r| f.ins[r].cost).sum::<i32>() + f.outs[g].cost;
        for &r in &raws {
            f.book_input(r, true)
        }
        f.book_output(g, true);
        for (&u, &at) in packet.ticks.iter().zip(&targets) {
            f.time[u] = at
        }
        count += 1;
        raw_attempts += raws.len();
        totals[scheme][0] += 1;
        if let Some(paths) = solver.solve(&f, &raws, g, before + budget, &opts, &mut rng) {
            let gain = before - paths.cost();
            lift += gain;
            margin += gain.min(0);
            accepted += 1;
            raw_wins += raws.len();
            totals[scheme][1] += 1;
            totals[scheme][2] += usize::from(gain > 0);
            best_span = best_span.max(span);
            shifted += usize::from(span >= 12);
            touched[g] = true;
            for &at in &targets {
                occupied[at] = true
            }
            if detail || gain != 0 {
                trail.push(json!({"g":g,"from":packet.ticks,"at":targets,"raws":raws,"scheme":scheme,"gain":gain}))
            }
            for (&r, plan) in raws.iter().zip(paths.ins) {
                f.assign_input(r, plan)
            }
            f.assign_output(g, paths.out);
        } else {
            for &u in &packet.ticks {
                f.time[u] = u * SCALE
            }
        }
        for &r in &raws {
            f.book_input(r, false)
        }
        f.book_output(g, false);
    }
    let b = solver.beam.counts;
    let r = solver.stats;
    let out = json!({"pool":choices.len(),"samples":sampled,"probes":count,"accepted":accepted,"wide":shifted,"lift":lift,
        "max_shift":best_span,"routes":raw_attempts,"rerouted":raw_wins,"raw":r.raw,"raw_visits":r.visits,
        "nodes":r.nodes,"capped":r.capped,"states":b.visits,"solves":b.solves,"schemes":totals,"moves":trail});
    let q = f.build()?;
    if q.score() as i32 + lift != p.score() as i32 {
        return Err("packet relocation accounting error".into());
    }
    q.addresses()?;
    Ok((q, out))
}
