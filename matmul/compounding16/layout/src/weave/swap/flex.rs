//! Give the two intersection products movable times and share their
//! third input with the trellis. Every other crossing choice still has
//! to extend to a legal assignment of all thirty retained factors.
use super::{Cut, Motion, Problem, Stats, Task};
use crate::{
    phase::Axis,
    weave::{
        decode,
        factors::project::Code,
        joint::{
            self,
            trellis::{Gate, Prefix, Request},
            Lift, Limits,
        },
        Projection,
    },
};
use serde_json::{json, Value};
use sutro16::Program;

pub(super) struct Flex {
    gates: Vec<Gate>,
    labels: [u8; 2],
    side: usize,
    requests: Vec<Request>,
}

impl Flex {
    fn new(
        task: &mut Task,
        p: &Problem,
        projection: &Projection,
        code: &Code,
        k: usize,
    ) -> Result<Self, String> {
        task.pair.restore_labels(&p.groups);
        let (axis, pair) = decode(projection.board.id)?;
        let side = usize::from(axis == Axis::Column);
        let labels = pair.map(|r| {
            task.raw
                .iter()
                .position(|&id| id == axis.input(r, k))
                .unwrap() as u8
        });
        let mut requests = Vec::new();
        let mut needed = 0;
        for e in task.cuts.iter_mut().rev() {
            e.needed = needed;
            let mut active = None;
            for (s, &label) in e.demand.iter().enumerate() {
                if label == super::NONE {
                    continue;
                }
                if let Some(owner) = labels.iter().position(|&r| r == label) {
                    if s != side {
                        return Err("unexpected operand order".into());
                    }
                    let output = (p.groups.tags[e.op] >> 16) as usize;
                    let j = if axis == Axis::Row {
                        output % 16
                    } else {
                        output / 16
                    };
                    active = Some((1 << j, owner));
                } else {
                    needed |= 1 << label;
                }
            }
            requests.push((active, e.sum.map_or(0, |i| task.pair.request(i))));
        }
        requests.reverse();
        let gates = Gate::compile(&requests, code, 30);
        Ok(Self {
            gates,
            labels,
            side,
            requests,
        })
    }
    pub(super) fn needed(&self, t: usize, bits: u32) -> u8 {
        let q = self.gates[t].needed(bits as u16);
        ((q & 1) << self.labels[0]) | ((q >> 1) << self.labels[1])
    }
    fn apply(&self, t: usize, bits: u32, e: &mut Cut) {
        if let Some((b, i)) = self.requests[t].0 {
            e.demand[self.side] = self.labels[i ^ usize::from(bits & b != 0)];
        }
        e.needed |= self.needed(t, bits);
    }
    pub(super) fn branch(
        &self,
        t: usize,
        p: Prefix,
        flip: bool,
        e: &mut Cut,
    ) -> Option<(Prefix, u128)> {
        let g = &self.gates[t];
        let q = p.branch(g, flip)?;
        self.apply(t, q.mask, e);
        let key = ((q.group() as u128) << 32) | ((q.mask & g.open) as u128);
        Some((q, key))
    }
    pub(super) fn variable(&self, role: u8) -> bool {
        self.labels.contains(&role)
    }
}

pub fn search(
    p: &Problem,
    projection: &Projection,
    [k, m]: [usize; 2],
    c: Limits,
    motion: Motion,
    gap: usize,
) -> Result<(Option<Program>, Value), String> {
    if k >= 16 || m >= 16 || c.width == 0 || motion.slide == 0 {
        return Err("need a crossing, nonempty beam and motion".into());
    }
    let id = projection.board.id;
    let (axis, pair) = decode(id)?;
    let mut selected = pair.map(|r| axis.out(r, m) * 16 + k);
    selected.sort_by_key(|&u| p.groups.ranks[u]);
    let sites = selected.map(|u| p.groups.ranks[u]);
    let mut report = json!({"positions":sites,"quotes":[],"restricted":projection.restricted});
    if sites[1] - sites[0] > gap {
        return Ok((None, report));
    }
    let code = projection.pinned(k, m);
    let rank = code.full.rank - code.ordinary.rank;
    report["rank"] = json!(rank);
    report["active_rank"] = json!(code.full.rank);
    report["single"] = json!(code.class);
    if 1usize << rank <= 1 + usize::from(code.class != 0) {
        return Ok((None, report));
    }
    let order = [0, 1];
    let mut task = Task::new(p, &selected, &order, c, motion)?;
    let flex = Flex::new(&mut task, p, projection, &code, k)?;
    let mut info = Stats {
        steps: task.cuts.len(),
        source: selected
            .iter()
            .map(|&u| [u / 256, u / 16 % 16, u % 16])
            .collect(),
        positions: vec![(0, 0); 2],
        order: order.to_vec(),
        ..Stats::default()
    };
    let Some(path) = task.explore(&mut info, !motion.greedy, Some(&flex)) else {
        report["quotes"] = json!([info.report()]);
        return Ok((None, report));
    };
    let bits = path.last().unwrap().prefix.mask;
    let (defect, mut solution) = code.lift(bits, c.seed)?;
    if defect == 0 || defect == code.class {
        return Err("invalid moving class".into());
    }
    // Retain the selected physical orientation for replay. A normalized
    // representative may have complemented all 256 labels.
    if solution.mask[k] >> m & 1 != 0 {
        solution.mask = solution.mask.map(|w| !w);
    }
    if bits != solution.mask[k] as u32 | ((solution.mask[16 + m] as u32) << 16) {
        return Err("lift lost projected labels".into());
    }
    for (t, e) in task.cuts.iter_mut().enumerate() {
        flex.apply(t, bits, e);
    }
    task.change = solution.mask[16 + m];
    let lift = Lift {
        board: &projection.board,
        solution,
        inner: k,
        opposite: m,
    };
    let q = task.replay(&p.trace.p, &path, &mut info, Some(lift))?;
    let (fixed, stats) =
        joint::quote(p, id, [k, m], c, false, Some((&projection.board, solution)))?;
    let mut quote = info.report();
    quote["class"] = json!(defect);
    quote["mask"] = json!(&solution.mask[..16]);
    quote["active"] = json!([solution.mask[k], solution.mask[16 + m]]);
    quote["products"] = json!(2 * solution.flips());
    quote["fixed"] = json!({"delta":stats.delta,"feasible":fixed.is_some()});
    report["quotes"] = json!([quote]);
    Ok((Some(q), report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weave::Settings;

    #[test]
    fn reversed_products_pay_for_a_static_crossing_deficit() {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let problem = Problem::new(p).unwrap();
        let projection = Projection::new(&problem, 1).unwrap();
        let c = Limits {
            settings: Settings {
                folds: 1,
                slots: 1,
                relays: true,
                ..Settings::default()
            },
            width: 72,
            budget: 2,
            seed: 0,
            hold: false,
            free: 3,
            sites: 0,
        };
        let motion = Motion {
            slide: 6,
            dense: 6,
            either: true,
            ..Motion::default()
        };
        let (q, report) = search(&problem, &projection, [9, 7], c, motion, 40).unwrap();
        let result = &report["quotes"][0];
        assert_eq!(result["fixed"], json!({"delta":1,"feasible":true}));
        assert_eq!(result["positions"], json!([[999, 1], [990, 1]]));
        let q = q.unwrap();
        assert_eq!(q.verify().unwrap(), 62036);
        let ir = q.emit().unwrap();
        assert_eq!(Program::parse(&ir).unwrap(), q);
        assert_eq!(
            sutro16::sha256(&ir),
            "3dc02d9a7e359cfd663138259b6178c7fca79d3550d78b60225b97e5157d3c89"
        );
    }
}
