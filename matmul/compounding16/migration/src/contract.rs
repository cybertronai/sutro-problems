//! Collapse an input copy into its source and reprice the merged reads.
//! A blocker covering the entire pressure interval may move into a
//! newly freed tier, alone or with a second copy contraction.
mod residual;
use crate::trace::{Trace, N, TIERS, X};
use serde_json::{json, Value};
use sutro16::{Code, Program};
use sutro_copy_search::Mt;

#[derive(Clone, Copy, Debug)]
struct Slot {
    src: usize,
    drop: usize,
    tier: usize,
    from: usize,
    to: usize,
    gain: i32,
}
impl Slot {
    fn new(t: &Trace<'_>, src: usize, drop: usize, tier: usize) -> Self {
        let (from, mut to, mut count) = t.life[src];
        let mut old = t.p.tiers[src] * count;
        if drop != X {
            let (_, last, uses) = t.life[drop];
            old += t.p.tiers[drop] * uses;
            count += uses - 1;
            to = to.max(last);
        }
        Self {
            src,
            drop,
            tier,
            from,
            to,
            gain: old as i32 - (tier * count) as i32,
        }
    }
    fn contains(self, v: usize) -> bool {
        v != X && (self.src == v || self.drop == v)
    }
    fn distinct(self, b: Self) -> bool {
        !self.contains(b.src) && !self.contains(b.drop)
    }
    fn releases(self, t: &Trace<'_>, z: usize, i: usize) -> bool {
        let live = |v: usize| t.p.tiers[v] == z && t.life[v].0 <= i && i < t.life[v].1;
        live(self.src) || self.drop != X && live(self.drop)
    }
    // Outside this interval the new slot is guaranteed by the source
    // or target already occupying the requested tier.
    fn check_span(self, t: &Trace<'_>) -> std::ops::Range<usize> {
        let a = if t.p.tiers[self.src] == self.tier {
            t.life[self.src].1
        } else {
            self.from
        };
        let b = if self.drop != X
            && t.p.tiers[self.drop] == self.tier
            && t.life[self.drop].1 == self.to
        {
            t.life[self.drop].0
        } else {
            self.to
        };
        a..b
    }
    fn fits(self, t: &Trace<'_>, other: Option<Self>) -> bool {
        self.check_span(t).all(|i| {
            t.free[i][self.tier] > 0
                || self.releases(t, self.tier, i)
                || other.is_some_and(|b| b.releases(t, self.tier, i))
        })
    }
    fn conflicts(self, t: &Trace<'_>) -> Option<(usize, usize)> {
        let blocked = |&i: &usize| t.free[i][self.tier] == 0 && !self.releases(t, self.tier, i);
        let mut span = self.check_span(t);
        let first = span.find(blocked)?;
        Some((first, span.rfind(blocked).unwrap_or(first)))
    }
    fn reserve(
        self,
        t: &mut Trace<'_>,
        taken: &mut [bool],
        tiers: &mut [usize],
        redirect: &mut [usize],
    ) {
        for v in [self.src, self.drop] {
            if v == X {
                continue;
            }
            taken[v] = true;
            let (a, b, _) = t.life[v];
            for row in &mut t.free[a..b] {
                row[t.p.tiers[v]] += 1
            }
        }
        for row in &mut t.free[self.from..self.to] {
            row[self.tier] -= 1
        }
        tiers[self.src] = self.tier;
        if self.drop != X {
            redirect[self.drop] = self.src
        }
    }
}
const BLOCK: usize = 64;
struct Index {
    residents: Vec<Vec<Vec<usize>>>,
    copies: Vec<Vec<(usize, usize)>>,
}
impl Index {
    fn new(t: &Trace<'_>, mode: usize) -> Self {
        let mut residents = vec![vec![vec![]; t.free.len().div_ceil(BLOCK)]; TIERS];
        let mut copies = vec![vec![]; t.life.len()];
        if mode >= 3 {
            for (v, &(a, b, _)) in t.life.iter().enumerate() {
                for row in &mut residents[t.p.tiers[v]][a / BLOCK..b.div_ceil(BLOCK)] {
                    row.push(v)
                }
            }
        }
        if mode >= 4 {
            for (i, op) in t.p.ops.iter().enumerate() {
                if op.code != Code::Copy {
                    continue;
                }
                let pair = (op.a, N + i);
                copies[op.a].push(pair);
                copies[N + i].push(pair);
            }
        }
        Self { residents, copies }
    }
}
#[derive(Clone, Copy)]
struct Edit {
    first: Slot,
    second: Option<Slot>,
    tie: u32,
}
impl Edit {
    fn gain(self) -> i32 {
        self.first.gain + self.second.map_or(0, |x| x.gain)
    }
    fn paired(self) -> bool {
        self.second.is_some_and(|x| x.drop != X)
    }
    fn key(self) -> (i32, bool, u32) {
        (self.gain(), self.paired(), self.tie)
    }
}
fn candidate(
    t: &Trace<'_>,
    index: &Index,
    mode: usize,
    x: usize,
    y: usize,
    tie: u32,
) -> Option<Edit> {
    let mut best = None::<Edit>;
    let mut add = |a: Slot, b: Option<Slot>| {
        let e = Edit {
            first: a,
            second: b,
            tie,
        };
        if e.gain() >= 0 && best.is_none_or(|old| e.key() > old.key()) {
            best = Some(e)
        }
    };
    let start = if mode == 1 { t.p.tiers[x] } else { 1 };
    let last = if mode == 1 { start } else { TIERS - 1 };
    for z in start..=last {
        let first = Slot::new(t, x, y, z);
        if first.gain < if mode >= 3 { -2 } else { 0 } {
            break;
        }
        if mode <= 2 {
            if first.fits(t, None) {
                add(first, None);
                break;
            }
            continue;
        }
        let Some((a, b)) = first.conflicts(t) else {
            add(first, None);
            break;
        };
        // One displaced value must span every conflicting cut. Its
        // new tier is one of the two just vacated by this contraction.
        for &v in &index.residents[z][a / BLOCK] {
            if first.contains(v) || t.life[v].0 > a || t.life[v].1 <= b {
                continue;
            }
            for w in [t.p.tiers[x], t.p.tiers[y]] {
                if w == z {
                    continue;
                }
                let next = Slot::new(t, v, X, w);
                if first.gain + next.gain >= 0 && next.fits(t, Some(first)) {
                    add(first, Some(next));
                }
                for &(s, d) in &index.copies[v] {
                    let other = Slot::new(t, s, d, w);
                    if first.distinct(other)
                        && first.gain + other.gain >= 0
                        && other.fits(t, Some(first))
                    {
                        add(first, Some(other));
                    }
                }
            }
        }
    }
    best
}
fn emit(p: &Program, tiers: Vec<usize>, redirect: &[usize]) -> Program {
    let mut ids = vec![X; tiers.len()];
    for (v, id) in ids[..N].iter_mut().enumerate() {
        *id = v
    }
    let mut out = Program {
        ops: Vec::with_capacity(p.ops.len()),
        tiers: tiers[..N].to_vec(),
        outputs: vec![],
    };
    for (i, &op) in p.ops.iter().enumerate() {
        let v = i + N;
        if redirect[v] != X {
            ids[v] = ids[redirect[v]];
            continue;
        }
        let mut op = op;
        op.a = ids[op.a];
        op.b = ids[op.b];
        ids[v] = out.tiers.len();
        out.ops.push(op);
        out.tiers.push(tiers[v]);
    }
    out.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
    out
}
pub(super) fn sweep(
    p: &Program,
    mode: usize,
    seed: u32,
    detail: bool,
) -> Result<(Program, Value), String> {
    if mode <= 4 {
        return single(p, mode, seed, detail);
    }
    let (out, mut simple, route) = if mode == 5 {
        let (q, simple) = single(p, 3, seed, detail)?;
        let (r, route) = residual::run(&q, 28, seed, detail)?;
        (r, simple, route)
    } else {
        let (q, route) = residual::run(p, 76, seed, detail)?;
        let (r, simple) = single(&q, 3, seed, detail)?;
        (r, simple, route)
    };
    simple["removed"] = json!(p.ops.len() - out.ops.len());
    simple["gain"] = json!(p.score() - out.score());
    simple["route"] = route;
    Ok((out, simple))
}
fn single(p: &Program, mode: usize, seed: u32, detail: bool) -> Result<(Program, Value), String> {
    let mut t = Trace::new(p)?;
    let index = Index::new(&t, mode);
    let mut rng = Mt::native(seed ^ 0x981bc47e);
    let mut edits = Vec::new();
    for (i, op) in p.ops.iter().enumerate() {
        if op.code != Code::Copy {
            continue;
        }
        if let Some(e) = candidate(&t, &index, mode, op.a, N + i, rng.seed32()) {
            edits.push(e)
        }
    }
    edits.sort_unstable_by_key(|e| std::cmp::Reverse(e.key()));
    let mut taken = vec![false; t.life.len()];
    let mut tiers = p.tiers.clone();
    let mut redirect = vec![X; t.life.len()];
    let mut gain = 0i32;
    let mut removed = 0usize;
    let mut swaps = 0usize;
    let mut paired = 0usize;
    let mut cases = Vec::new();
    for &e in &edits {
        let used = |a: Slot| taken[a.src] || a.drop != X && taken[a.drop];
        if used(e.first)
            || e.second.is_some_and(used)
            || !e.first.fits(&t, e.second)
            || e.second.is_some_and(|s| !s.fits(&t, Some(e.first)))
        {
            continue;
        }
        e.first
            .reserve(&mut t, &mut taken, &mut tiers, &mut redirect);
        if let Some(second) = e.second {
            second.reserve(&mut t, &mut taken, &mut tiers, &mut redirect);
            if e.paired() {
                paired += 1
            } else {
                swaps += 1
            }
        }
        removed += 1 + usize::from(e.paired());
        gain += e.gain();
        if detail || e.gain() > 0 {
            let show = |a: Slot| json!([a.src, (a.drop != X).then_some(a.drop), a.tier, a.gain]);
            cases.push(json!([show(e.first), e.second.map(show)]));
        }
    }
    let out = if removed > 0 {
        let q = emit(p, tiers, &redirect);
        if q.ops.len() + removed != p.ops.len()
            || crate::trace::ordered(&q)? as i32 + gain != p.score() as i32
        {
            return Err("contracted copy accounting mismatch".into());
        }
        q.addresses()?;
        q
    } else {
        p.clone()
    };
    Ok((
        out,
        json!({"available":edits.len(),"removed":removed,"swaps":swaps,"paired":paired,"gain":gain,"cases":cases}),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contracted_inputs_reprice_all_uses() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let mut removed = 0;
        for mode in 1..=6 {
            let mut q = p.clone();
            for seed in 0..3 {
                let (r, info) = sweep(&q, mode, 12524 + seed, false).unwrap();
                assert!(r.verify().unwrap() <= q.score());
                assert_eq!(
                    q.ops.len() - r.ops.len(),
                    info["removed"].as_u64().unwrap() as usize
                );
                removed += q.ops.len() - r.ops.len();
                q = r;
            }
        }
        assert!(removed > 0);
    }
    #[test]
    fn conflict_span_matches_inclusive_scan() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        for (i, op) in p.ops.iter().enumerate().step_by(7) {
            if op.code != Code::Copy {
                continue;
            }
            for tier in [1, 2, 3, 7, p.tiers[op.a], p.tiers[N + i]] {
                let m = Slot::new(&t, op.a, N + i, tier);
                let mut all =
                    (m.from..m.to).filter(|&j| t.free[j][tier] == 0 && !m.releases(&t, tier, j));
                let expected = all.next().map(|a| (a, all.next_back().unwrap_or(a)));
                assert_eq!(m.conflicts(&t), expected);
                assert_eq!(m.fits(&t, None), expected.is_none());
            }
        }
    }
}
