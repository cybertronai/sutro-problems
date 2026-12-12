//! Merge 32 independent route descriptions on the original timeline.
//! Appended value IDs denote new copies until IDs are compacted.
use super::*;
use line::{Choice, Kind};
use sutro16::Op;
struct New {
    id: usize,
    at: usize,
    op: Op,
    tier: usize,
}
pub(super) struct Patch {
    q: Program,
    remove: Vec<bool>,
    add: Vec<New>,
}
impl Patch {
    pub fn new(p: &Program) -> Self {
        Self {
            q: p.clone(),
            remove: vec![false; p.tiers.len()],
            add: vec![],
        }
    }
    pub fn root(&mut self, v: usize, z: usize) {
        self.q.tiers[v] = z
    }
    pub fn delete(&mut self, at: usize) {
        self.remove[N + at] = true
    }
    pub fn insert(&mut self, at: usize, source: usize, tier: usize) -> usize {
        self.operation(
            at,
            Op {
                code: Code::Copy,
                a: source,
                b: source,
            },
            tier,
        )
    }
    pub fn operation(&mut self, at: usize, op: Op, tier: usize) -> usize {
        let id = self.q.tiers.len() + self.add.len();
        self.add.push(New { id, at, op, tier });
        id
    }
    pub fn read(&mut self, at: usize, side: usize, v: usize) {
        if side == 0 {
            self.q.ops[at].a = v
        } else {
            self.q.ops[at].b = v
        }
    }
    pub fn pay(&mut self, price: &crate::outside::Price) {
        for &(v, z) in &price.moves {
            self.q.tiers[v] = z
        }
    }
    pub fn place(&mut self, g: &line::Graph, c: &Choice) -> Result<(), String> {
        let mut slot = [NONE; 64];
        for i in 0..2 {
            let z = g.tiers[i ^ c.shift];
            let v = g.roots[i];
            self.q.tiers[v] = z;
            slot[2 * z + i] = v;
        }
        for &(port, edge) in &c.edges {
            let at = port.at;
            if edge.source == 0 {
                if port.kind == Kind::Copy {
                    self.remove[N + at] = true
                }
                continue;
            }
            let source = slot[edge.source as usize];
            if source == NONE {
                return Err("undefined inner route source".into());
            }
            let dst = edge.target as usize;
            let tier = dst / 2;
            match port.kind {
                Kind::Fence => unreachable!(),
                Kind::Copy => {
                    self.q.ops[at] = Op {
                        a: source,
                        b: source,
                        code: Code::Copy,
                    };
                    self.q.tiers[N + at] = tier;
                    slot[dst] = N + at;
                }
                Kind::Product(side) => {
                    if side == 0 {
                        self.q.ops[at].a = source
                    } else {
                        self.q.ops[at].b = source
                    }
                }
                Kind::Insert => {
                    let id = self.q.tiers.len() + self.add.len();
                    self.add.push(New {
                        id,
                        at,
                        op: Op {
                            code: Code::Copy,
                            a: source,
                            b: source,
                        },
                        tier,
                    });
                    slot[dst] = id;
                }
            }
        }
        Ok(())
    }
    pub fn finish(mut self) -> Result<Program, String> {
        let mut map = vec![NONE; self.q.tiers.len() + self.add.len()];
        for (i, u) in map[..N].iter_mut().enumerate() {
            *u = i
        }
        self.add.sort_unstable_by_key(|v| (v.at, v.id));
        let mut added = self.add.into_iter().peekable();
        let mut ops = vec![];
        let mut tiers = self.q.tiers[..N].to_vec();
        for (at, mut op) in self.q.ops.into_iter().enumerate() {
            while added.peek().is_some_and(|v| v.at == at) {
                let item = added.next().unwrap();
                let a = map[item.op.a];
                let b = map[item.op.b];
                if a == NONE || b == NONE {
                    return Err("new operation lacks source".into());
                }
                map[item.id] = tiers.len();
                ops.push(Op {
                    a,
                    b,
                    code: item.op.code,
                });
                tiers.push(item.tier);
            }
            if self.remove[N + at] {
                continue;
            }
            op.a = map[op.a];
            op.b = map[op.b];
            if op.a == NONE || op.b == NONE {
                return Err("removed live input branch".into());
            }
            map[N + at] = tiers.len();
            ops.push(op);
            tiers.push(self.q.tiers[N + at]);
        }
        let outputs = self.q.outputs.into_iter().map(|u| map[u]).collect();
        Ok(Program {
            ops,
            tiers,
            outputs,
        })
    }
}
