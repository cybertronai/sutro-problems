//! Recover an SSA program from a suffix path. At a gap, every new
//! target can use the same source, optionally via a temporary hub.
//! A product then reads the cheapest currently available alias.
use super::{
    backward::{low, transfer, Search, Work},
    calendar::Index,
    N, TIERS,
};
use sutro16::{Code, Op, Program};

impl Search {
    /// The intermediate member of a pair may occupy the second
    /// member's original space. Check addresses on the complete pair.
    pub fn apply(&self, r: usize, x: &Index, w: &Work, check: bool) -> Result<Program, String> {
        let p = x.p;
        let mut q = Program {
            tiers: p.tiers[..N].to_vec(),
            ops: vec![],
            outputs: vec![],
        };
        let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
        let mut mask = self.carrier;
        let root = low(mask) as usize;
        assert!(root < TIERS);
        let mut ids = [usize::MAX; TIERS];
        ids[root] = r;
        q.tiers[r] = root;
        let mut ptr = self.from;
        let mut pay = 0;
        for (n, op) in p.ops.iter().enumerate() {
            let t = n + 1;
            let mut supplier = None;
            if ptr != 0 && self.links[ptr as usize].time == t {
                let link = self.links[ptr as usize];
                let mut lost = link.mid & !mask;
                if lost != 0 {
                    let mut src = low(mask) as usize;
                    let mut copy = |dest: usize, s: usize| {
                        let id = ids[s];
                        assert!(id < q.tiers.len());
                        pay += s as u32;
                        q.ops.push(Op {
                            a: id,
                            b: id,
                            code: Code::Copy,
                        });
                        ids[dest] = q.tiers.len();
                        q.tiers.push(dest);
                    };
                    let (_, hub) = transfer(lost, mask, w.space[t - 1]);
                    if hub != 0 {
                        let z = low(hub) as usize;
                        copy(z, src);
                        src = z;
                        lost &= !hub;
                    }
                    while lost != 0 {
                        let z = low(lost) as usize;
                        copy(z, src);
                        lost &= lost - 1;
                    }
                }
                supplier = Some(low(link.mid) as usize);
                mask = link.after;
                ptr = link.tail;
            }
            if op.code == Code::Copy && x.tags[n + N] == x.tags[r] {
                continue;
            }
            let mut access = |v: usize| {
                if x.tags[v] == x.tags[r] {
                    assert_eq!(op.code, Code::Mul);
                    let z = supplier.unwrap();
                    pay += z as u32;
                    let id = ids[z];
                    assert!(id < q.tiers.len());
                    id
                } else {
                    map[v]
                }
            };
            let a = access(op.a);
            let b = if op.code == Code::Copy {
                a
            } else {
                access(op.b)
            };
            map[n + N] = q.tiers.len();
            q.tiers.push(p.tiers[n + N]);
            q.ops.push(Op {
                a,
                b,
                code: op.code,
            });
        }
        assert_eq!((ptr, mask, pay), (0, 0, self.cost));
        q.outputs = p.outputs.iter().map(|&v| map[v]).collect();
        if q.verify()? + x.inputs[r].cost as usize != p.score() + self.cost as usize {
            return Err("Physical input price disagrees with reconstruction".into());
        }
        if check {
            q.addresses()?;
        }
        Ok(q)
    }
}
