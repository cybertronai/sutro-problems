//! Optional beam checks around products affected by the previous solve.
//! The default chain runs only the exact order search and tier cycles.
use super::{json, Draw, Program, Trace, Value};
use std::cmp::Reverse;
use sutro16::{
    attribution::{analyze, UNIT},
    Code,
};
use sutro_fragment::{apply, reserve, solve, timing, Config, Stats, VARIED};

#[derive(Clone, Copy)]
pub(super) struct Settings {
    pub count: usize,
    pub mask: usize,
    pub width: usize,
    pub beam: usize,
    pub phase: usize,
    pub carry: usize,
    pub bases: usize,
}

#[derive(Default)]
pub(super) struct Report {
    pub probes: usize,
    pub carried: usize,
    pub work: Stats,
    pub wins: Vec<Value>,
}
#[derive(Clone, Copy, Default)]
struct Metric {
    rank: usize,
    price: u64,
    busy: u32,
    exits: u32,
    enters: u32,
    placement: [usize; 3],
}
pub(super) struct Contact {
    keys: Vec<usize>,
    marks: Vec<Metric>,
}
impl Contact {
    pub fn new(p: &Program) -> Result<Self, String> {
        let costs = analyze(p)?;
        let mut keys = (0..4096).collect::<Vec<_>>();
        keys.sort_unstable_by_key(|&id| costs.ticks[id]);
        let mut marks = vec![Metric::default(); 4096];
        // Prices and occupancy refer to the product identity, independent
        // of position. Record full tiers before each instruction and any
        // release or acquisition since the previous product.
        let mut delta = vec![[0i8; 16]; p.ops.len() + 2];
        for (&z, (start, end, _)) in p.tiers.iter().zip(p.lives()) {
            if z >= delta[0].len() {
                continue;
            }
            delta[start][z] += 1;
            delta[end][z] -= 1;
        }
        let mut free = [0i8; 16];
        for (z, v) in free.iter_mut().enumerate().skip(1) {
            *v = (2 * z - 1) as i8;
        }
        let mut last = 0;
        let mut busy = 0u32;
        for (rank, &id) in keys.iter().enumerate() {
            let tick = costs.ticks[id];
            let mut exits = 0;
            let mut enters = 0;
            for change in &delta[last..tick] {
                for (z, &d) in change.iter().enumerate().skip(1) {
                    if d == 0 {
                        continue;
                    }
                    free[z] -= d;
                    if free[z] == 0 {
                        enters |= 1 << z;
                        busy |= 1 << z;
                    } else if busy & (1 << z) != 0 {
                        exits |= 1 << z;
                        busy &= !(1 << z);
                    }
                }
            }
            last = tick;
            let op = p.ops[tick - 1];
            debug_assert_eq!(op.code, Code::Mul);
            let placement = [p.tiers[op.a], p.tiers[op.b], p.tiers[511 + tick]];
            marks[id] = Metric {
                rank,
                price: costs.terms[id].iter().sum(),
                busy,
                exits,
                enters,
                placement,
            };
        }
        Ok(Self { keys, marks })
    }
    fn signal(&self, old: &Self, mask: usize) -> Vec<usize> {
        self.keys
            .iter()
            .map(|&id| {
                let prev = old.marks[id];
                let now = self.marks[id];
                let mut score = 0;
                if mask & 1 != 0 {
                    score += (16 * now.price.saturating_sub(prev.price) / UNIT) as usize;
                }
                if mask & 2 != 0 {
                    score += 4 * now
                        .placement
                        .iter()
                        .zip(prev.placement)
                        .filter(|(x, y)| **x != *y)
                        .count();
                }
                if mask & 4 != 0 {
                    score += 8 * (prev.busy & !now.busy).count_ones() as usize;
                }
                if mask & 8 != 0 {
                    score += 4
                        * ((now.enters ^ prev.enters) | (now.exits ^ prev.exits)).count_ones()
                            as usize;
                }
                if mask & 16 != 0 {
                    score += prev.rank.abs_diff(now.rank).min(16);
                }
                if mask & 32 != 0 {
                    score += 1;
                }
                score
            })
            .collect()
    }
    fn fronts(&self, old: &Self, c: Settings, r: &mut Draw) -> Vec<(usize, usize, usize)> {
        let signal = self.signal(old, c.mask);
        let mut candidates = Vec::new();
        let mut used = vec![false; signal.len()];
        for (a, row) in signal.windows(c.width).enumerate() {
            let b = a + c.width;
            let score = row.iter().sum::<usize>();
            if score == 0 {
                continue;
            }
            let key = if c.mask & 64 != 0 {
                r.next()
            } else {
                (1 + r.next() % 4096) * score as u64
            };
            candidates.push((Reverse(key), a, b, score));
        }
        candidates.sort_unstable();
        let mut chosen = vec![];
        for (_, a, b, score) in candidates {
            let i = (a + b) / 2;
            if used[i] {
                continue;
            }
            let gap = c.width / 3;
            used[i - gap..=i + gap].fill(true);
            chosen.push((a, b, score));
            if chosen.len() >= c.count {
                break;
            }
        }
        chosen
    }
}
impl Report {
    pub fn probe(
        &mut self,
        old: &Contact,
        p: &mut Program,
        c: Settings,
        seed: u64,
        step: usize,
        phase: &str,
    ) -> Result<(), String> {
        let mut r = Draw(seed);
        let now = Contact::new(p)?;
        let windows = now.fronts(old, c, &mut r);
        let t = Trace::new(p)?
            .with_forks(true)
            .with_late_exports(true)
            .with_delay(1)
            .with_alias_slots(6);
        let settings = |seed| Config {
            width: c.beam,
            span: 0,
            seed,
            pressure: 30,
            extra: if c.carry > 0 { 0 } else { -1 },
            mode: VARIED
                | reserve::JOINT_BOUND
                | timing::POOL_OUTPUTS
                | timing::BOUNDARY_COPIES
                | timing::sum_relays(1),
            ..Default::default()
        };
        if c.bases != 0 && !windows.is_empty() {
            use sutro_fragment::parity::marginal::{Options, Prices};
            let starts = windows.iter().map(|x| x.0).collect::<Vec<_>>();
            let (z, w) = r.choose(&[(1, 2), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4)]);
            let prices = Prices::smooth_circulation(p, z, w)?;
            let opts = Options {
                width: c.width,
                slack: 1,
                scale: 15,
                completions: 8,
                radius: 0,
                mask: 8,
                cfg: Config {
                    extra: 2,
                    ..settings(r.next())
                },
            };
            let (trial, count) = prices.frontier_with(&t, opts, &starts, c.carry > 0, c.bases)?;
            self.probes += starts.len();
            self.work.add(count.work);
            if let Some(hit) = trial {
                let before = p.score();
                let after = hit.program.verify()?;
                if after > before {
                    return Err("positive loss in post-order frontier".into());
                }
                if after < before {
                    self.wins.push(json!({"step":step,"phase":phase,"products":starts,"seed":opts.cfg.seed,
                        "pair":[z,w],"before":before,"score":after,"gain":before-after,"detail":hit.details,
                        "parent":sutro16::sha256(&p.emit()?)}));
                } else {
                    self.carried += count.retained;
                }
                *p = hit.program;
            }
            return Ok(());
        }
        let mut neutral = Vec::<sutro_fragment::Patch>::new();
        for (a, b, weight) in windows {
            let cfg = settings(r.next());
            let Some(f) = t.extract_with(a, b, cfg.mode) else {
                continue;
            };
            self.probes += 1;
            let (trial, stats) = solve(&f, cfg)?;
            self.work.add(stats);
            if let Some(patch) = trial {
                if patch.gain == 0 {
                    if neutral.len() < c.carry
                        && neutral
                            .iter()
                            .all(|other| other.hi <= patch.lo || patch.hi <= other.lo)
                    {
                        neutral.push(patch);
                    }
                    continue;
                }
                let score = p.score();
                let child = apply(p, vec![&patch])?;
                if patch.gain <= 0 || child.verify()? + patch.gain as usize != score {
                    return Err("incorrect post-order repair".into());
                }
                self.wins.push(
                    json!({"step":step,"phase":phase,"products":[a,b],"weight":weight,
                  "ops":[patch.lo,patch.hi],"gain":patch.gain,"seed":cfg.seed,"before":score,
                  "parent":sutro16::sha256(&p.emit()?),"score":child.score()}),
                );
                *p = child;
                return Ok(());
            }
        }
        if !neutral.is_empty() {
            let child = apply(p, neutral.iter().collect())?;
            if child.score() != p.score() {
                return Err("neutral follow-up changed the bill".into());
            }
            self.carried += neutral.len();
            *p = child;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Program {
        Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap()
    }
    #[test]
    fn product_contacts_match_the_physical_occupancy() {
        let p = seed();
        let data = Contact::new(&p).unwrap();
        assert_eq!(data.signal(&data, 31), vec![0; 4096]);
        let ticks = analyze(&p).unwrap().ticks;
        let intervals = p.lives();
        for rank in [0, 1, 7, 128, 1500, 3000, 4095] {
            let id = data.keys[rank];
            let at = ticks[id] - 1;
            let mut used = [0usize; 16];
            for ((a, b, _), &z) in intervals.iter().zip(&p.tiers) {
                if *a <= at && at < *b && z < used.len() {
                    used[z] += 1;
                }
            }
            let mask = used
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(z, n)| **n == 2 * z - 1)
                .fold(0u32, |m, (z, _)| m | (1 << z));
            assert_eq!(data.marks[id].busy, mask);
        }
    }

    #[test]
    fn an_ordinary_follow_up_is_a_checked_strict_change() {
        let mut p = seed();
        let old = Contact::new(&p).unwrap();
        let c = Settings {
            count: 2048,
            mask: 32,
            width: 9,
            beam: 196,
            phase: 1,
            carry: 0,
            bases: 0,
        };
        let mut r = Report::default();
        r.probe(&old, &mut p, c, 1953007, 1, "ordered").unwrap();
        let score = p.verify().unwrap();
        assert!(score < 62036);
        assert_eq!(r.wins[0]["score"], score);
        assert_eq!(r.wins[0]["gain"], 62036 - score);
    }
}
