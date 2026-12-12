//! Equivalent cuts after renaming one matrix index, redistributing terms
//! among unfinished sums of the same output, or reordering final reads.
//!
//! The suffix requires every unfinished cell to contain the same *union*
//! of terms and the same multiset of live sum tiers. How these terms were
//! partitioned among the sums doesn't affect a later reduction. The suffix
//! only needs the tiers of finished outputs. Unread inputs can be assigned
//! their future tiers retroactively if their tier histogram is unchanged.
//! Each transfer is rebuilt from the equivalent cuts and verified before use.
use super::super::{mix, Code, Op, Program, Section, Trace};
use std::collections::BTreeMap;

const RAW: u32 = 1 << 31;
const ANY: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Axis {
    Fixed,
    I,
    J,
    K,
}
impl Axis {
    pub(super) fn parse(text: &str) -> Result<Self, String> {
        match text {
            "none" => Ok(Self::Fixed),
            "i" => Ok(Self::I),
            "j" => Ok(Self::J),
            "k" => Ok(Self::K),
            _ => Err("Choose symmetry none, i, j or k".into()),
        }
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Fixed => "none",
            Self::I => "i",
            Self::J => "j",
            Self::K => "k",
        }
    }
}

fn hash(lo: u64, hi: u64) -> u128 {
    ((mix(lo ^ 0x4e26651b) as u128) << 64) | mix(hi ^ 0x145cb03a) as u128
}

fn wrap(x: u128) -> u128 {
    hash(x as u64, (x >> 64) as u64)
}

fn coords(root: usize) -> [usize; 3] {
    if root < 256 {
        [root / 16, ANY, root % 16]
    } else {
        [ANY, root % 16, (root - 256) / 16]
    }
}

/// Unchanging coordinates contribute to one common sum. A coordinate on
/// the chosen axis contributes to its own bucket. The commutative sum of
/// mixed buckets is invariant under reordering the 16 axis labels.
struct State {
    axis: Axis,
    seen: [bool; 512],
    groups: [u128; 16],
    total: u128,
}
impl State {
    fn new(p: &Program, axis: Axis) -> Self {
        let mut s = Self {
            axis,
            seen: [false; 512],
            groups: [0; 16],
            total: wrap(0).wrapping_mul(16),
        };
        for root in 0..512 {
            s.unread(root, p.tiers[root], true);
        }
        s
    }
    #[inline]
    fn change(&mut self, mut pos: [usize; 3], z: usize, put: bool) {
        let g = match self.axis {
            Axis::Fixed => ANY,
            Axis::I => std::mem::replace(&mut pos[0], ANY),
            Axis::J => std::mem::replace(&mut pos[1], ANY),
            Axis::K => std::mem::replace(&mut pos[2], ANY),
        };
        // Each token class has a different coordinate support or tier.
        // Encode which coordinates were present, even when abstracted.
        let key = (pos[0] + (pos[1] << 5) + (pos[2] << 10) + (((g != ANY) as usize) << 15)) as u64
            | ((z as u64) << 16);
        let token = hash(key, key);
        let diff = if put { token } else { token.wrapping_neg() };
        if g == ANY {
            self.total = self.total.wrapping_add(diff);
        } else {
            let prev = self.groups[g];
            self.groups[g] = prev.wrapping_add(diff);
            self.total = self
                .total
                .wrapping_sub(wrap(prev))
                .wrapping_add(wrap(self.groups[g]));
        }
    }
    fn unread(&mut self, root: usize, z: usize, put: bool) {
        self.change(coords(root), 0, put);
        self.change([ANY; 3], 2 * z, put);
    }
    fn live(&mut self, tag: u32, z: usize, put: bool) {
        if tag & RAW != 0 {
            self.change(coords((tag - RAW) as usize), z, put);
        } else if tag as u16 == 0xffff {
            self.change([ANY; 3], 2 * z + 1, put);
        } else {
            let c = (tag >> 16) as usize;
            self.change([c / 16, c % 16, ANY], z, put);
        }
    }
    fn advance(&mut self, t: &Trace, n: usize) -> Result<(), String> {
        let op = t.p.ops[n];
        for v in [op.a, op.b]
            .into_iter()
            .take(if op.code == Code::Copy { 1 } else { 2 })
        {
            if v < 512 && !self.seen[v] {
                self.seen[v] = true;
                self.unread(v, t.p.tiers[v], false);
                self.live(t.tag[v], t.p.tiers[v], true);
            }
            if t.lives[v].1 == n + 1 {
                self.live(t.tag[v], t.p.tiers[v], false);
            }
        }
        let v = 512 + n;
        let tag = t.tag[v];
        if op.code == Code::Mul {
            let c = (tag >> 16) as usize;
            self.change([c / 16, c % 16, tag.trailing_zeros() as usize], 0, true);
        }
        if t.lives[v].2 == 0 || (tag & RAW == 0 && t.lives[v].2 != 1) {
            return Err("Requires productive donors with single-use arithmetic".into());
        }
        self.live(tag, t.p.tiers[v], true);
        Ok(())
    }
    fn boundary(t: &Trace, n: usize, axis: Axis) -> Result<Self, String> {
        let mut s = Self::new(&t.p, axis);
        for i in 0..n {
            s.advance(t, i)?;
        }
        Ok(s)
    }
    fn key(&self) -> [u64; 2] {
        [self.total as u64, (self.total >> 64) as u64]
    }
}

pub(super) fn keys(t: &Trace, axis: Axis) -> Result<Vec<[u64; 2]>, String> {
    let mut keys = Vec::with_capacity(t.p.ops.len() + 1);
    let mut s = State::new(&t.p, axis);
    keys.push(s.key());
    for i in 0..t.p.ops.len() {
        s.advance(t, i)?;
        keys.push(s.key());
    }
    Ok(keys)
}

struct Rename {
    map: [[usize; 16]; 3],
}
impl Rename {
    fn between(from: &State, to: &State) -> Result<Self, String> {
        if from.axis != to.axis || from.total != to.total {
            return Err("Different symmetry states".into());
        }
        let mut r = Self {
            map: [std::array::from_fn(|i| i); 3],
        };
        let axis = match from.axis {
            Axis::Fixed => return Ok(r),
            Axis::I => 0,
            Axis::J => 1,
            Axis::K => 2,
        };
        let sorted = |s: &State| {
            let mut ids = std::array::from_fn::<_, 16, _>(|i| (s.groups[i], i));
            ids.sort_unstable();
            ids
        };
        for ((x, i), (y, j)) in sorted(from).into_iter().zip(sorted(to)) {
            if x != y {
                return Err("Unmatched matrix labels".into());
            }
            r.map[axis][i] = j;
        }
        Ok(r)
    }
    fn cell(&self, c: usize) -> usize {
        16 * self.map[0][c / 16] + self.map[1][c % 16]
    }
    fn raw(&self, v: usize) -> usize {
        if v < 256 {
            16 * self.map[0][v / 16] + self.map[2][v % 16]
        } else {
            256 + 16 * self.map[2][(v - 256) / 16] + self.map[1][v % 16]
        }
    }
}

fn splice(left: &Trace, l: usize, right: &Trace, r: usize, axis: Axis) -> Result<Program, String> {
    let a = State::boundary(left, l, axis)?;
    let b = State::boundary(right, r, axis)?;
    let rename = Rename::between(&b, &a)?;
    let mut child = Program {
        ops: left.p.ops[..l].to_vec(),
        tiers: left.p.tiers[..512 + l].to_vec(),
        outputs: vec![usize::MAX; 256],
    };
    let mut ids = vec![usize::MAX; right.p.tiers.len()];
    let mut cells = std::array::from_fn::<_, 256, _>(|c| rename.cell(c));
    let live = |tag: u32, remap: bool| {
        if tag & RAW != 0 {
            let x = (tag - RAW) as usize;
            if remap {
                rename.raw(x)
            } else {
                x
            }
        } else if tag as u16 == 0xffff {
            768
        } else {
            let c = (tag >> 16) as usize;
            512 + if remap { cells[c] } else { c }
        }
    };
    let mut bank: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (tag, z, v) in left.live(l) {
        if v >= 512 || a.seen[v] {
            bank.entry((live(tag, false), z)).or_default().push(v);
        }
    }
    let mut completed = vec![];
    for (tag, z, v) in right.live(r) {
        if v < 512 && !b.seen[v] {
            let root = rename.raw(v);
            if a.seen[root] {
                return Err("Live value has already been read".into());
            }
            ids[v] = root;
            child.tiers[root] = z;
        } else {
            let token = live(tag, true);
            let u = bank
                .get_mut(&(token, z))
                .and_then(|row| row.pop())
                .ok_or("Missing crossover token")?;
            ids[v] = u;
            if token == 768 {
                completed.push(((tag >> 16) as usize, (left.tag[u] >> 16) as usize));
            }
        }
    }
    if bank.values().any(|b| !b.is_empty()) {
        return Err("Extra crossover tokens".into());
    }
    for (src, dst) in completed {
        cells[src] = dst;
    }
    for (i, &op) in right.p.ops.iter().enumerate().skip(r) {
        ids[512 + i] = child.tiers.len();
        let a = ids[op.a];
        let b = if op.code == Code::Copy { a } else { ids[op.b] };
        if a == usize::MAX || b == usize::MAX {
            return Err("Unmapped operand".into());
        }
        child.ops.push(Op {
            code: op.code,
            a,
            b,
        });
        child.tiers.push(right.p.tiers[512 + i]);
    }
    for (c, &v) in right.p.outputs.iter().enumerate() {
        child.outputs[cells[c]] = ids[v];
    }
    let expected = left.fees[..l].iter().sum::<usize>()
        + right.fees[r..].iter().sum::<usize>()
        + right.terminal;
    if child.verify()? != expected {
        return Err("Unexpected crossover cost".into());
    }
    child.addresses()?;
    Ok(child)
}

pub(super) fn join(traces: &[Trace], parts: &[Section], axis: Axis) -> Result<Program, String> {
    let &(first, start, mut cursor) = parts.first().ok_or("Empty crossover")?;
    if start != 0 {
        return Err("Missing crossover prefix".into());
    }
    let mut current = Trace::new(
        String::new(),
        traces[first].p.clone(),
        &mut Default::default(),
    )?;
    for &(d, l, r) in &parts[1..] {
        let q = splice(&current, cursor, &traces[d], l, axis)?;
        current = Trace::new(String::new(), q, &mut Default::default())?;
        cursor += r - l;
    }
    if cursor != current.p.ops.len() {
        return Err("Missing crossover suffix".into());
    }
    Ok(current.p)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Trace {
        let p = Program::parse(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../seeds/best_62036.ir"
        )))
        .unwrap();
        Trace::new("source".into(), p, &mut Default::default()).unwrap()
    }
    fn renamed(t: &Trace, axis: Axis) -> Trace {
        let mut r = Rename {
            map: [std::array::from_fn(|i| i); 3],
        };
        let which = match axis {
            Axis::I => 0,
            Axis::J => 1,
            Axis::K => 2,
            _ => unreachable!(),
        };
        for i in 0..16 {
            r.map[which][i] = (i * 3 + 5) % 16;
        }
        let mut p = t.p.clone();
        let rename = |v: usize| if v >= 512 { v } else { r.raw(v) };
        for op in &mut p.ops {
            op.a = rename(op.a);
            op.b = rename(op.b);
        }
        for root in 0..512 {
            p.tiers[r.raw(root)] = t.p.tiers[root];
        }
        for c in 0..256 {
            p.outputs[r.cell(c)] = t.p.outputs[c];
        }
        Trace::new("relabel".into(), p, &mut Default::default()).unwrap()
    }

    #[test]
    fn axis_equivariance_at_every_boundary() {
        let left = seed();
        let base = keys(&left, Axis::Fixed).unwrap();
        for axis in [Axis::I, Axis::J, Axis::K] {
            let right = renamed(&left, axis);
            assert_eq!(keys(&left, axis).unwrap(), keys(&right, axis).unwrap());
            assert_ne!(base, keys(&right, Axis::Fixed).unwrap());
            let n = left.p.ops.len();
            for point in [0, 14, 493, 2810, n / 2, n - 74, n] {
                let child = splice(&left, point, &right, point, axis).unwrap();
                assert_eq!(
                    Program::parse(&child.emit().unwrap())
                        .unwrap()
                        .verify()
                        .unwrap(),
                    62036
                );
            }
            assert!(splice(&left, n / 2, &right, n / 2, Axis::Fixed).is_err());
        }
    }

    #[test]
    fn unread_tier_shuffle_and_multiple_handoffs() {
        let left = seed();
        let n = left.p.ops.len();
        let point = 1000;
        let s = State::boundary(&left, point, Axis::Fixed).unwrap();
        let x = (0..512).find(|&v| !s.seen[v]).unwrap();
        let y = (0..512)
            .find(|&v| !s.seen[v] && left.p.tiers[v] != left.p.tiers[x])
            .unwrap();
        let mut p = left.p.clone();
        p.tiers.swap(x, y);
        let right = Trace::new("tier".into(), p, &mut Default::default()).unwrap();
        let result = splice(&left, point, &right, point, Axis::Fixed);
        // Shuffling arbitrary tiers may overload the suffix. This should
        // succeed precisely when that independently constructed donor fits.
        assert_eq!(result.is_ok(), right.p.addresses().is_ok());
        let next = renamed(&left, Axis::K);
        let q = join(
            &[left, next],
            &[(0, 0, point), (1, point, n / 2), (0, n / 2, n)],
            Axis::K,
        )
        .unwrap();
        assert_eq!(q.verify().unwrap(), 62036);
    }
}
