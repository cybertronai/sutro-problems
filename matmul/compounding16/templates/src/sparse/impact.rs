//! Compare physical dataflow without relying on logical labels. New
//! copies change all later instruction indices. Identify a definition by
//! the number of earlier multiplies and its offset in that interval.
use super::*;
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
struct Signature {
    code: u8,
    z: usize,
    a: (usize, usize),
    b: (usize, usize),
}
#[derive(Default)]
struct Profile {
    events: Vec<Signature>,
    charge: usize,
}
fn profile(p: &Program) -> Vec<Profile> {
    let mut keys = (0..N).collect::<Vec<_>>();
    let mut bins = std::iter::repeat_with(Profile::default)
        .take(4097)
        .collect::<Vec<_>>();
    let mut j = 0;
    for (i, op) in p.ops.iter().enumerate() {
        let b = &mut bins[j];
        let key = N + j * (1 << 16) + b.events.len();
        let sig = Signature {
            code: op.code as u8,
            z: p.tiers[N + i],
            a: (keys[op.a], p.tiers[op.a]),
            b: (keys[op.b], p.tiers[op.b]),
        };
        b.events.push(sig);
        keys.push(key);
        b.charge += sig.a.1 + if op.code == Code::Copy { 0 } else { sig.b.1 };
        j += usize::from(op.code == Code::Mul);
    }
    bins
}
pub(super) fn scores(a: &Program, b: &Program) -> Vec<usize> {
    let old = profile(a);
    let new = profile(b);
    let mut out = vec![0; 4096];
    for (i, (x, y)) in old.into_iter().zip(new).enumerate() {
        if x.events == y.events {
            continue;
        }
        let mut affected = 2 * x.events.len().abs_diff(y.events.len());
        for (u, v) in x.events.iter().rev().zip(y.events.iter().rev()) {
            affected += usize::from(u.code != v.code)
                + usize::from(u.a != v.a)
                + usize::from(u.b != v.b)
                + usize::from(u.z != v.z);
        }
        out[i.min(4095)] += affected + 4 * y.charge.saturating_sub(x.charge);
    }
    out
}
