//! Seed the packet or parity search with several compatible neutral
//! k transpositions in one pass. Distinct actions may freely overlap
//! in time, but may not share a logical raw identity. Check the summed
//! signed occupancy changes, including every simultaneous release.
use super::{
    footprint::{Alternative, Shift},
    json, Code, Config, Index, Program, Value, N,
};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Default, Ord, PartialOrd, Eq, PartialEq)]
struct Choice {
    prefer: usize,
    tie: u64,
    key: Vec<usize>,
    edits: Vec<[usize; 3]>,
    shifts: Vec<Shift>,
    redirected: usize,
}
#[derive(Default)]
pub(super) struct Pool(BinaryHeap<Reverse<Choice>>);
impl Pool {
    pub fn offer<'a>(
        &mut self,
        c: &Config,
        key: &[usize],
        tie: u64,
        options: impl Iterator<Item = &'a Alternative>,
    ) {
        let mut a = Choice {
            key: key.to_vec(),
            tie,
            ..Choice::default()
        };
        for opt in options {
            a.edits.extend_from_slice(&opt.edits);
            a.shifts.extend_from_slice(&opt.shifts);
            a.redirected += opt.redirects;
        }
        let role = usize::from(a.redirected > 0) + 2 * usize::from(!a.shifts.is_empty());
        a.prefer = (role & c.align_bias).count_ones() as usize;
        self.0.push(Reverse(a));
        if self.0.len() > 16384 {
            self.0.pop();
        }
    }
    pub fn assemble(self, p: &Program, c: &Config) -> Result<(Program, Vec<Value>), String> {
        let t = Index::new(p)?;
        let mut free = t.free.iter().map(|r| r.map(i16::from)).collect::<Vec<_>>();
        let mut busy = [false; N];
        let mut q = p.clone();
        let mut actions = vec![];
        let raw = |v: usize| t.tags[v] as usize % N;
        for Reverse(a) in self.0.into_sorted_vec() {
            if a.edits
                .iter()
                .any(|&[_, x, y]| busy[raw(x)] || busy[raw(y)])
            {
                continue;
            }
            let apply = |r: &mut [[i16; crate::Z]], sign: i16| {
                for s in &a.shifts {
                    let delta = if s.new > s.old { sign } else { -sign };
                    for row in &mut r[s.old.min(s.new)..s.old.max(s.new)] {
                        row[s.tier] -= delta
                    }
                }
            };
            apply(&mut free, 1);
            if a.shifts
                .iter()
                .any(|s| s.old < s.new && free[s.old..s.new].iter().any(|r| r[s.tier] < 0))
            {
                apply(&mut free, -1);
                continue;
            }
            for &[at, x, y] in &a.edits {
                busy[raw(x)] = true;
                busy[raw(y)] = true;
                let op = &mut q.ops[at];
                if op.a == x {
                    op.a = y;
                    if op.code == Code::Copy {
                        op.b = y;
                    }
                } else if op.code == Code::Mul && op.b == x {
                    op.b = y;
                } else {
                    return Err("conflicting raw group during packing".into());
                }
            }
            actions.push(json!({"key":a.key,"reads":a.edits.len(),"redirected":a.redirected,"lifetimes":a.shifts.len()}));
            if actions.len() >= c.align_stage {
                break;
            }
        }
        if q.verify()? != p.score() {
            return Err("non-neutral combined raw group".into());
        }
        q.addresses()?;
        Ok((q, actions))
    }
}
