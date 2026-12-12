//! SSA director for simultaneous changes to input routes, product order
//! and output reductions. The room counts half-open lifetimes after a tick.
//! Ties within a tick execute product, input copies, then output additions.
use crate::dots::Tree;
use std::rc::Rc;
use sutro16::{Code, Op, Program};
use sutro_copy_search::{Cell, Plan, Room};

const RAW: u32 = 1 << 31;
const UNIT: usize = 65536;
const MISSING: usize = usize::MAX;
const N: usize = 512;

#[derive(Default)]
pub struct Input {
    pub reads: Vec<(usize, usize)>,
    pub base: Vec<Cell>,
    pub cost: i32,
    pub plan: Option<Rc<Plan>>,
}
#[derive(Default)]
pub struct Output {
    pub products: Vec<usize>,
    pub adds: Vec<usize>,
    pub base: Vec<Cell>,
    pub cost: i32,
    pub plan: Option<Rc<Tree>>,
}
pub struct Frame {
    pub p: Program,
    pub ins: Vec<Input>,
    pub outs: Vec<Output>,
    pub room: Room,
    pub time: Vec<usize>,
    pub products: Vec<usize>,
    owner: Vec<usize>,
}
impl Frame {
    pub fn new(p: Program, scale: usize) -> Result<Self, String> {
        let tags = p.tags()?;
        let owner = tags
            .iter()
            .map(|&v| if v & RAW == 0 { v >> 16 } else { v ^ RAW } as usize)
            .collect::<Vec<_>>();
        let mut ins = (0..N).map(|_| Input::default()).collect::<Vec<_>>();
        let mut outs = (0..256).map(|_| Output::default()).collect::<Vec<_>>();
        let k = *p.tiers.iter().max().unwrap();
        if !(1..31).contains(&k) {
            return Err("unsupported tier count".into());
        }
        let mut room = Room::new(k, (p.ops.len() + 1) * scale);
        let mut products = Vec::with_capacity(4096);
        for (i, (a, b, reads)) in p.lives().into_iter().enumerate() {
            let z = p.tiers[i];
            if reads == 0 {
                return Err("unused operation".into());
            }
            let cell = Cell {
                z,
                a: a * scale,
                b: b * scale,
            };
            room.change(cell, false);
            let id = owner[i];
            if tags[i] & RAW != 0 {
                ins[id].base.push(cell);
                ins[id].cost += (reads * z) as i32;
            } else {
                if reads != 1 {
                    return Err("expected one read of each partial sum".into());
                }
                let group = &mut outs[id];
                group.base.push(cell);
                group.cost += z as i32;
                let op = p.ops[i - N];
                match op.code {
                    Code::Mul => {
                        products.push(a);
                        group.products.push(a);
                        ins[owner[op.a]].reads.push((a, 0));
                        ins[owner[op.b]].reads.push((a, 1));
                    }
                    Code::Add => group.adds.push(a * scale),
                    Code::Copy => return Err("cannot move a copy of a partial sum".into()),
                }
            }
        }
        if ins.iter().any(|q| q.reads.len() != 16)
            || outs
                .iter()
                .any(|q| q.products.len() != 16 || q.adds.len() != 15)
        {
            return Err("incomplete classical program".into());
        }
        let time = (0..=p.ops.len()).map(|i| i * scale).collect();
        Ok(Self {
            p,
            ins,
            outs,
            room,
            time,
            products,
            owner,
        })
    }
    pub fn price(&self) -> i32 {
        self.ins.iter().map(|q| q.cost).sum::<i32>() + self.outs.iter().map(|q| q.cost).sum::<i32>()
    }
    pub fn ports(&self, t: usize) -> (usize, usize, usize) {
        let op = self.p.ops[t - 1];
        (self.owner[op.a], self.owner[op.b], self.owner[t + 511])
    }
    pub fn book_input(&mut self, r: usize, release: bool) {
        let q = &self.ins[r];
        self.room
            .book(q.plan.as_ref().map_or(&q.base, |p| &p.cells), release);
    }
    pub fn book_output(&mut self, g: usize, release: bool) {
        let q = &self.outs[g];
        self.room
            .book(q.plan.as_ref().map_or(&q.base, |p| &p.cells), release);
    }
    pub fn demand(&self, r: usize) -> [usize; 16] {
        let mut reads = std::array::from_fn(|i| self.time[self.ins[r].reads[i].0]);
        reads.sort_unstable();
        reads
    }
    pub fn schedule(&self, g: usize) -> [usize; 16] {
        let mut times = std::array::from_fn(|i| self.time[self.outs[g].products[i]]);
        times.sort_unstable();
        times
    }
    pub fn assign_input(&mut self, r: usize, p: Rc<Plan>) {
        self.ins[r].cost = p.cost;
        self.ins[r].plan = Some(p);
    }
    pub fn assign_output(&mut self, g: usize, p: Rc<Tree>) {
        self.outs[g].cost = p.cost;
        self.outs[g].plan = Some(p);
    }
    pub fn build(&self) -> Result<Program, String> {
        let mut ops = self.p.ops.clone();
        let mut outputs = self.p.outputs.clone();
        let mut tiers = self.p.tiers.clone();
        let mut queue = Vec::with_capacity(ops.len() + 3000);
        for (raw, input) in self.ins.iter().enumerate() {
            let Some(plan) = &input.plan else { continue };
            let mut ids = vec![raw];
            tiers[raw] = plan.nodes[0].z;
            for (j, node) in plan.nodes[1..].iter().enumerate() {
                if j >= 96 {
                    return Err("more than 96 copies for one input".into());
                }
                let v = tiers.len();
                let a = ids[node.from];
                queue.push((
                    node.at * UNIT + 1 + 96 * raw + j,
                    v,
                    Op {
                        code: Code::Copy,
                        a,
                        b: a,
                    },
                ));
                ids.push(v);
                tiers.push(node.z)
            }
            let mut ports = input.reads.clone();
            ports.sort_unstable_by_key(|&(t, _)| self.time[t]);
            assert_eq!(plan.edges.len(), ports.len());
            for ((tick, which), &id) in ports.into_iter().zip(&plan.edges) {
                let op = &mut ops[tick - 1];
                if which == 0 {
                    op.a = ids[id]
                } else {
                    op.b = ids[id]
                }
            }
        }
        for (g, out) in self.outs.iter().enumerate() {
            let Some(tree) = &out.plan else { continue };
            let mut pending: [Vec<usize>; 32] = std::array::from_fn(|_| vec![]);
            let mut ticks = out.products.clone();
            ticks.sort_unstable_by_key(|&t| self.time[t]);
            let (mut mul, mut add) = (0, 0);
            for &act in &tree.actions {
                let z = act.z as usize;
                let v = if act.left == 0 {
                    let t = ticks[mul];
                    mul += 1;
                    assert_eq!(self.time[t], act.at);
                    tiers[511 + t] = z;
                    511 + t
                } else {
                    let a = pending[act.left as usize].pop().unwrap();
                    let b = pending[act.right as usize].pop().unwrap();
                    let v = tiers.len();
                    tiers.push(z);
                    add += 1;
                    queue.push((
                        act.at * UNIT + 50000 + g * 16 + add,
                        v,
                        Op {
                            code: Code::Add,
                            a,
                            b,
                        },
                    ));
                    v
                };
                pending[z].push(v);
                outputs[g] = v;
            }
            assert_eq!((mul, add), (16, 15));
        }
        for (i, op) in ops.into_iter().enumerate() {
            let v = N + i;
            let group = self.owner[v];
            if (op.code == Code::Copy && self.ins[group].plan.is_some())
                || (op.code == Code::Add && self.outs[group].plan.is_some())
            {
                continue;
            }
            queue.push((self.time[i + 1] * UNIT, v, op));
        }
        queue.sort_unstable_by_key(|v| v.0);
        let mut ids = vec![MISSING; tiers.len()];
        for (i, item) in ids[..N].iter_mut().enumerate() {
            *item = i
        }
        let mut q = Program {
            ops: Vec::with_capacity(queue.len()),
            outputs: vec![],
            tiers: tiers[..N].to_vec(),
        };
        let mut prev = 0;
        for (stamp, v, op) in queue {
            if stamp <= prev || ids[op.a] == MISSING || ids[op.b] == MISSING {
                return Err(format!("invalid event {stamp}"));
            }
            prev = stamp;
            ids[v] = q.tiers.len();
            q.ops.push(Op {
                code: op.code,
                a: ids[op.a],
                b: ids[op.b],
            });
            q.tiers.push(tiers[v]);
        }
        q.outputs = outputs.iter().map(|&v| ids[v]).collect();
        if q.verify()? as i32 != self.price() {
            return Err("predicted cost does not match".into());
        }
        Ok(q)
    }
}
