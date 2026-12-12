//! Reassemble subsets of the final multi-pass schedule while preserving
//! all randomness used for the original selection. A change that touches
//! an older interval inherits that whole interval. The resulting connected
//! components can be independently included or reverted.
use super::{json, Patch, Program, Value, N};
use sutro16::Op;
#[derive(Clone, Copy, Default)]
pub struct Choice {
    pub pieces: Option<(usize, usize)>,
    pub raw: bool,
    pub drop: bool,
    pub fraction: Option<usize>,
    pub salt: usize,
}
impl Choice {
    pub fn enabled(self) -> bool {
        self.pieces.is_some() || self.raw || self.fraction.is_some()
    }
    pub fn valid(self) -> bool {
        (!self.drop || self.enabled())
            && self.pieces.is_none_or(|(a, b)| a <= b)
            && self.fraction.is_none_or(|x| x <= 1000)
    }
}
#[derive(Clone, Copy)]
struct Span {
    lo: usize,
    hi: usize,
    kind: u8,
}
impl Span {
    fn union(&mut self, other: Self) {
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
        self.kind |= other.kind;
    }
}
pub struct Trace {
    origin: Vec<Option<usize>>,
    spans: Vec<Span>,
}
struct Component {
    scope: Span,
    first: usize,
    last: usize,
}
fn mapped(op: Op, ids: &[usize]) -> Result<Op, String> {
    let (a, b) = (ids[op.a], ids[op.b]);
    if a == usize::MAX || b == usize::MAX {
        return Err("unavailable input across component boundary".into());
    }
    Ok(Op {
        code: op.code,
        a,
        b,
    })
}
impl Trace {
    pub fn new(p: &Program) -> Self {
        Self {
            origin: (0..p.ops.len()).map(Some).collect(),
            spans: (0..p.ops.len())
                .map(|i| Span {
                    lo: i,
                    hi: i + 1,
                    kind: 0,
                })
                .collect(),
        }
    }
    pub fn step(&mut self, edits: &[Patch]) {
        let mut spans = vec![];
        let mut origin = vec![];
        let mut start = 0;
        for q in edits {
            spans.extend_from_slice(&self.spans[start..q.lo]);
            origin.extend_from_slice(&self.origin[start..q.lo]);
            let kind = if !q.plan.plain {
                1
            } else if q.plan.rotate {
                2
            } else if q.plan.closed {
                4
            } else {
                8
            };
            let mut merged = Span {
                lo: usize::MAX,
                hi: 0,
                kind,
            };
            for &v in &self.spans[q.lo..q.hi] {
                merged.union(v);
            }
            for &v in &q.order {
                spans.push(merged);
                origin.push(if v >= q.hi { None } else { self.origin[v] });
            }
            start = q.hi;
        }
        spans.extend_from_slice(&self.spans[start..]);
        origin.extend_from_slice(&self.origin[start..]);
        self.spans = spans;
        self.origin = origin;
    }
    fn groups(&self) -> Vec<Component> {
        let mut list = Vec::<Component>::new();
        for (i, &scope) in self.spans.iter().enumerate() {
            let mut next = Component {
                scope,
                first: i,
                last: i + 1,
            };
            while list.last().is_some_and(|g| g.scope.hi > next.scope.lo) {
                let old = list.pop().unwrap();
                next.scope.union(old.scope);
                next.first = old.first;
            }
            list.push(next);
        }
        list
    }
    pub fn select(
        &self,
        old: &Program,
        new: &Program,
        choice: Choice,
        seed: u64,
    ) -> Result<(Program, Value), String> {
        if self.origin.len() != new.ops.len() {
            return Err("unexpected packed schedule length".into());
        }
        let mut q = Program {
            ops: vec![],
            tiers: old.tiers[..N].to_vec(),
            outputs: vec![],
        };
        let init = |n: usize| {
            (0..n)
                .map(|i| if i < N { i } else { usize::MAX })
                .collect::<Vec<_>>()
        };
        let mut a = init(old.tiers.len());
        let mut b = init(new.tiers.len());
        let mut pieces = 0;
        let mut used = 0;
        let mut raw = vec![];
        let mut ins = 0;
        let mut state = seed.wrapping_add((choice.salt as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let mut next = 0;
        for g in self.groups() {
            let Span { lo, hi, kind } = g.scope;
            if lo != next {
                return Err("gap between packed components".into());
            }
            next = hi;
            let selected = if kind == 0 {
                true
            } else {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let pick = choice.pieces.is_none_or(|(u, v)| u <= pieces && pieces < v)
                    && (!choice.raw || kind & 1 != 0)
                    && choice
                        .fraction
                        .is_none_or(|f| ((state >> 32) as usize) % 1000 < f);
                let yes = pick != choice.drop;
                if kind & 1 != 0 {
                    raw.push((pieces, lo, hi));
                }
                pieces += 1;
                used += usize::from(yes);
                if yes {
                    ins += hi - lo;
                }
                yes
            };
            if selected {
                for i in g.first..g.last {
                    q.ops.push(mapped(new.ops[i], &b)?);
                    b[N + i] = q.tiers.len();
                    if let Some(v) = self.origin[i] {
                        a[N + v] = q.tiers.len();
                    }
                    q.tiers.push(new.tiers[N + i]);
                }
            } else {
                for i in lo..hi {
                    q.ops.push(mapped(old.ops[i], &a)?);
                    a[N + i] = q.tiers.len();
                    q.tiers.push(old.tiers[N + i]);
                }
                for i in g.first..g.last {
                    if let Some(v) = self.origin[i] {
                        b[N + i] = a[N + v];
                    }
                }
            }
        }
        q.outputs = old.outputs.iter().map(|&v| a[v]).collect();
        if next != old.ops.len() || q.verify()? != old.score() {
            return Err("independent components lost parent charge".into());
        }
        q.addresses()?;
        Ok((
            q,
            json!({"count":pieces,"retained":used,"touched":ins,"raw":raw}),
        ))
    }
}
