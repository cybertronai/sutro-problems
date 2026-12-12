//! Exchange entire dot products between rows or columns, rebuilding the
//! two affected input trees at each contraction index. Unrelated trees
//! and all arithmetic times are preserved.
use crate::phase::Axis;
use std::rc::Rc;
use sutro16::Program;
use sutro_copy_search::{Ban, Engine, Mt, Plan};
use sutro_joint::frame::Frame;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub nodes: usize,
    pub slack: i32,
    pub pref: i32,
    pub mode: usize,
    pub tries: usize,
}
#[derive(Default, Debug)]
pub struct Counts {
    pub pairs: usize,
    pub solves: usize,
    pub visits: u64,
    pub clashes: usize,
    pub capped: usize,
    pub positive: usize,
    pub neutral: usize,
    pub costly: usize,
    pub patterns: usize,
    pub complete: usize,
}

type Read = (usize, usize);
type Bundle = [Read; 16];
type Assignment = [Rc<Plan>; 2];
#[derive(Clone)]
struct Branch {
    plans: Assignment,
    bans: [Vec<Ban>; 2],
}
impl Branch {
    fn fee(&self) -> i32 {
        self.plans[0].cost + self.plans[1].cost
    }
}
pub struct Builder {
    f: Frame,
    engine: Engine,
    requests: Vec<Bundle>,
    pub counts: Counts,
}
impl Builder {
    pub fn new(p: Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let f = Frame::new(p, 1)?;
        let mut requests = vec![[(0, 0); 16]; 512];
        for (r, raw) in f.ins.iter().enumerate() {
            for &(t, side) in &raw.reads {
                let out = (tags[t + 511] >> 16) as usize;
                let other = if r < 256 { out % 16 } else { out / 16 };
                if requests[r][other].0 != 0 {
                    return Err("duplicate read".into());
                }
                requests[r][other] = (t, side);
            }
        }
        Ok(Self {
            engine: Engine::new(f.room.n),
            requests,
            f,
            counts: Counts::default(),
        })
    }
    fn single(
        &mut self,
        req: &[usize; 16],
        budget: i32,
        ban: &[Ban],
        cfg: Settings,
        rng: &mut Mt,
    ) -> Option<Rc<Plan>> {
        self.counts.solves += 1;
        let p = self
            .engine
            .solve(&self.f.room, req, budget, 4, 4, cfg.pref, rng.seed32(), ban);
        self.counts.visits += self.engine.visits;
        p.map(Rc::new)
    }
    /// Try the cheapest individual paths first. If they exceed joint
    /// capacity, one of the inputs needs to vacate a contested slot.
    fn solve(
        &mut self,
        req: &[[usize; 16]; 2],
        budget: i32,
        cfg: Settings,
        rng: &mut Mt,
    ) -> Option<Assignment> {
        self.counts.pairs += 1;
        let a = self.single(&req[0], budget - 16, &[], cfg, rng)?;
        let b = self.single(&req[1], budget - a.cost, &[], cfg, rng)?;
        let mut queue = vec![Branch {
            plans: [a, b],
            bans: [vec![], vec![]],
        }];
        let mut known = vec![];
        for _ in 0..cfg.nodes {
            let at = (0..queue.len()).min_by_key(|&i| queue[i].fee())?;
            let node = queue.swap_remove(at);
            let Some(ban) =
                self.f
                    .room
                    .intersection(&node.plans[0].cells, &node.plans[1].cells, cfg.mode)
            else {
                return Some(node.plans);
            };
            self.counts.clashes += 1;
            for (side, request) in req.iter().enumerate() {
                let mut child = node.clone();
                let b = &mut child.bans[side];
                let pos = b.binary_search(&ban).unwrap_err();
                b.insert(pos, ban);
                if known.contains(&child.bans) {
                    continue;
                }
                known.push(child.bans.clone());
                let Some(plan) = self.single(
                    request,
                    budget - node.plans[1 - side].cost,
                    &child.bans[side],
                    cfg,
                    rng,
                ) else {
                    continue;
                };
                child.plans[side] = plan;
                queue.push(child);
            }
        }
        self.counts.capped += usize::from(!queue.is_empty());
        None
    }

    pub fn pattern(
        &mut self,
        axis: Axis,
        pair: [usize; 2],
        mask: u16,
        cfg: Settings,
        rng: &mut Mt,
        all: bool,
    ) -> Result<Option<Program>, String> {
        self.counts.patterns += 1;
        let mut order = std::array::from_fn::<_, 16, _>(|i| i);
        let mut best = None;
        for _ in 0..cfg.tries {
            rng.shuffle(&mut order);
            let mut used = Vec::new();
            let mut sum = 0;
            for &k in &order {
                let raw = pair.map(|x| axis.input(x, k));
                let mut reads = raw.map(|r| self.requests[r]);
                for i in 0..16 {
                    if mask >> i & 1 == 1 {
                        let [a, b] = &mut reads;
                        std::mem::swap(&mut a[i], &mut b[i]);
                    }
                }
                let req = reads.map(|group| {
                    let mut r = group.map(|x| x.0);
                    r.sort_unstable();
                    r
                });
                let fee = raw.iter().map(|&r| self.f.ins[r].cost).sum::<i32>();
                for &r in &raw {
                    self.f.book_input(r, true)
                }
                let result = self.solve(&req, fee + cfg.slack, cfg, rng);
                if let Some(paths) = result {
                    let gain = fee - paths[0].cost - paths[1].cost;
                    match gain.cmp(&0) {
                        std::cmp::Ordering::Greater => self.counts.positive += 1,
                        std::cmp::Ordering::Equal => self.counts.neutral += 1,
                        std::cmp::Ordering::Less => self.counts.costly += 1,
                    }
                    sum += gain;
                    for (i, p) in paths.into_iter().enumerate() {
                        let r = raw[i];
                        let prev = std::mem::replace(&mut self.f.ins[r].reads, reads[i].to_vec());
                        used.push((r, prev, self.f.ins[r].cost));
                        self.f.assign_input(r, p);
                        self.f.book_input(r, false)
                    }
                } else {
                    for &r in &raw {
                        self.f.book_input(r, false)
                    }
                    if !all {
                        break;
                    }
                }
            }
            if used.len() == 32 && sum >= -cfg.slack {
                self.counts.complete += 1;
                let swap = |f: &mut Frame| {
                    for i in 0..16 {
                        if mask >> i & 1 == 1 {
                            let [a, b] = pair.map(|x| axis.out(x, i));
                            f.p.outputs.swap(a, b)
                        }
                    }
                };
                swap(&mut self.f);
                let candidate = self.f.build()?;
                swap(&mut self.f);
                candidate.addresses()?;
                if best
                    .as_ref()
                    .is_none_or(|p: &Program| p.score() > candidate.score())
                {
                    best = Some(candidate)
                }
            }
            for &(r, _, _) in &used {
                self.f.book_input(r, true)
            }
            for (r, reads, cost) in used.into_iter().rev() {
                let q = &mut self.f.ins[r];
                q.plan = None;
                q.cost = cost;
                q.reads = reads;
                self.f.book_input(r, false)
            }
            if best.as_ref().is_some_and(|p| p.score() < self.f.p.score()) {
                break;
            }
        }
        Ok(best)
    }
}
pub fn masks(axis: Axis, level: usize) -> Vec<u16> {
    let cuts = match axis {
        Axis::Row => vec![0, 8, 16],
        Axis::Column => vec![0, 5, 10, 16],
    };
    let mut list = vec![];
    match level {
        0 => list.push(0),
        1 => {
            for band in cuts.windows(2) {
                list.push(((1u32 << band[1]) - (1u32 << band[0])) as u16)
            }
        }
        2 => {
            for i in 0..16 {
                list.push(1u16 << i)
            }
        }
        3 => {
            for i in 0..15 {
                for j in i + 1..16 {
                    list.push((1u16 << j) - (1u16 << i))
                }
            }
        }
        4 => {
            for i in 0..15 {
                for j in i + 1..16 {
                    list.push((1u16 << j) | (1u16 << i))
                }
            }
        }
        5 => {
            for band in cuts.windows(2) {
                let mut m = (1u32 << band[1]) - (1u32 << band[0]);
                for i in 0..16 {
                    m ^= 1u32 << i;
                    list.push(m as u16);
                    m ^= 1u32 << i;
                }
            }
        }
        _ => {
            for band in cuts.windows(2) {
                for v in 1..1u16 << (band[1] - band[0]) {
                    list.push(v << band[0])
                }
            }
        }
    }
    for m in &mut list {
        *m = (*m).min(!*m)
    }
    list.sort_unstable();
    list.dedup();
    list
}
