//! Local dependency interface with physical tier capacities at both cuts.
use crate::carrier::{Cache, Policy, Shape};
use crate::{Slots, K, MAX, N};
use std::rc::Rc;
use sutro16::{Code, Program};
const NONE: usize = usize::MAX;
pub struct Trace<'a> {
    pub p: &'a Program,
    pub slots: Vec<usize>,
    pub tags: Vec<u32>,
    pub live: Vec<(usize, usize, usize)>,
    pub room: Vec<Slots>,
}
#[derive(Clone, Copy, Debug)]
pub struct Task {
    pub row: usize,
    pub a: usize,
    pub b: usize,
    pub k: usize,
    pub rank: u8,
    pub product: usize,
}
#[derive(Clone)]
pub struct Raw {
    pub mask: u32,
    pub origin: usize,
    pub exits: Vec<usize>,
    pub policy: Rc<Policy>,
}
#[derive(Clone, Debug)]
pub struct Group {
    pub end: usize,
    pub dst: u8,
    pub from: Vec<usize>,
    pub start: usize,
    pub mask: u32,
}
#[derive(Clone)]
pub struct Tile {
    pub lo: usize,
    pub hi: usize,
    pub start: usize,
    pub free: Slots,
    pub tasks: Vec<Task>,
    pub groups: Vec<Group>,
    pub raw: Vec<Raw>,
    pub parts: [u8; 2 * MAX],
    pub paid: i32,
    pub lower: i32,
}
impl Tile {
    pub fn ceiling(&self, extra: i32) -> i32 {
        self.paid - self.lower + extra
    }
    pub fn visibility(&self) -> u32 {
        (1u32 << self.tasks.len()) - 1
    }
}
impl<'a> Trace<'a> {
    pub fn new(p: &'a Program) -> Result<Self, String> {
        Self::build(p, false)
    }
    pub fn staged(p: &'a Program) -> Result<Self, String> {
        Self::build(p, true)
    }
    fn build(p: &'a Program, allow_partial: bool) -> Result<Self, String> {
        let tags = p.tags()?;
        let live = p.lives();
        let n = p.ops.len();
        let mut room = vec![[0i8; K]; n + 2];
        for (z, slot) in room[0].iter_mut().enumerate().skip(1) {
            *slot = (2 * z - 1) as i8
        }
        let mut slots = vec![];
        for (v, &(a, b, w)) in live.iter().enumerate() {
            let z = p.tiers[v];
            if z == 0 || z >= K || w == 0 || tags[v] >> 31 == 0 && w != 1 {
                return Err(format!("unsupported value {v}"));
            }
            if v >= N {
                match p.ops[v - N].code {
                    Code::Mul => slots.push(v - N),
                    Code::Copy if !allow_partial && tags[v] >> 31 == 0 => {
                        return Err("only input copies supported".into())
                    }
                    _ => {}
                }
            }
            room[a][z] -= 1;
            room[b][z] += 1;
        }
        let mut previous = [0i8; K];
        for (t, slots) in room[..=n].iter_mut().enumerate() {
            for (z, slot) in slots.iter_mut().enumerate().skip(1) {
                *slot += previous[z];
                previous[z] = *slot;
                if *slot < 0 {
                    return Err(format!("tier {z} over capacity at {t}"));
                }
            }
        }
        if slots.len() != 4096 {
            return Err("expected classical 16×16 multiplication".into());
        }
        Ok(Self {
            p,
            tags,
            live,
            slots,
            room,
        })
    }
    pub fn extract(&self, start: usize, n: usize, cache: &mut Cache) -> Option<Tile> {
        if n == 0 || n > MAX || start + n > self.slots.len() {
            return None;
        }
        let a = if start > 0 {
            self.slots[start - 1] + 1
        } else {
            0
        };
        let b = self
            .slots
            .get(start + n)
            .copied()
            .unwrap_or(self.p.ops.len());
        let x = self.slots[start] - a;
        let y = b - self.slots[start + n - 1] - 1;
        for trim in 0..=x + y {
            for left in trim.saturating_sub(y)..=trim.min(x) {
                if let Some(t) = self.slice(a + left, b - (trim - left), start, n, cache) {
                    return Some(t);
                }
            }
        }
        None
    }
    fn slice(
        &self,
        lo: usize,
        hi: usize,
        start: usize,
        n: usize,
        cache: &mut Cache,
    ) -> Option<Tile> {
        let p = self.p;
        let mut ids = vec![NONE; hi - lo];
        let mut paid = 0;
        let mut groups = Vec::<Group>::new();
        let mut incoming = [NONE; N];
        let mut exits = [[NONE; 2]; N];
        let mut active = 0usize;
        for i in (lo..hi).rev() {
            let v = i + N;
            let op = p.ops[i];
            let leaves = self.live[v].1 > hi;
            if op.code == Code::Copy {
                let id = self.tags[v] as usize & 511;
                if leaves {
                    if exits[id][1] != NONE {
                        return None;
                    }
                    if exits[id][0] == NONE {
                        exits[id][0] = v
                    } else {
                        exits[id][1] = v
                    }
                }
            } else {
                paid += p.tiers[v] as i32;
                if leaves {
                    ids[i - lo] = groups.len();
                    groups.push(Group {
                        end: v,
                        dst: p.tiers[v] as u8,
                        from: vec![],
                        start: 0,
                        mask: 0,
                    });
                }
                let g = ids[i - lo];
                if g == NONE {
                    return None;
                }
                if op.code == Code::Add {
                    for u in [op.a, op.b] {
                        if u >= lo + N {
                            ids[u - lo - N] = g
                        } else {
                            groups[g].from.push(u)
                        }
                    }
                }
            }
            if op.code != Code::Add {
                for u in [op.a, op.b] {
                    paid += p.tiers[u] as i32;
                    if u < N + lo {
                        let id = self.tags[u] as usize & 511;
                        if incoming[id] != NONE && incoming[id] != u {
                            return None;
                        }
                        if incoming[id] == NONE {
                            active += 1
                        }
                        incoming[id] = u;
                    }
                    if op.code == Code::Copy {
                        break;
                    }
                }
            }
        }
        let mut tasks = Vec::with_capacity(n);
        let mut rawid = [NONE; N];
        let mut names = vec![];
        let mut masks = vec![];
        for j in 0..n {
            let i = self.slots[start + j];
            let op = p.ops[i];
            let mut x = self.tags[op.a] as usize & 511;
            let mut y = self.tags[op.b] as usize & 511;
            if x > y {
                std::mem::swap(&mut x, &mut y)
            }
            for id in [x, y] {
                if rawid[id] == NONE {
                    rawid[id] = names.len();
                    names.push(id);
                    masks.push(0u32);
                }
                masks[rawid[id]] |= 1u32 << j;
            }
            let g = ids[i - lo];
            groups[g].mask |= 1u32 << j;
            tasks.push(Task {
                row: g,
                a: rawid[x],
                b: rawid[y],
                k: x % 16,
                rank: 0,
                product: i,
            });
        }
        if active != names.len() {
            return None;
        }
        let mut pos = 0;
        let mut lower = (hi - lo) as i32;
        // Charge each short-lived term once at the cheapest possible tier.
        lower -= p.ops[lo..hi]
            .iter()
            .filter(|x| x.code == Code::Copy)
            .count() as i32;
        let mut parts = [0u8; 2 * MAX];
        for group in &mut groups {
            let len = group.mask.count_ones() as usize;
            let size = len + group.from.len();
            if len == 0 || size > 6 || pos + size > 2 * MAX {
                return None;
            }
            group.start = pos;
            group.from.sort_unstable_by_key(|&u| (p.tiers[u], u));
            for (j, &u) in group.from.iter().enumerate() {
                parts[pos + j] = p.tiers[u] as u8
            }
            lower += group.dst as i32 - 1;
            let mut bits = group.mask;
            while bits != 0 {
                let j = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let k = tasks[j].k;
                tasks[j].rank = tasks
                    .iter()
                    .enumerate()
                    .filter(|(ix, x)| group.mask & (1 << ix) != 0 && x.k < k)
                    .count() as u8;
            }
            pos += size;
        }
        let mut raw = vec![];
        for (&id, mask) in names.iter().zip(masks) {
            let u = incoming[id];
            if u == NONE {
                return None;
            }
            let mut dst = exits[id]
                .iter()
                .copied()
                .filter(|&v| v != NONE)
                .collect::<Vec<_>>();
            dst.sort_unstable_by_key(|&v| (p.tiers[v], v));
            let mut ex = [0; 2];
            for (j, &v) in dst.iter().enumerate() {
                ex[j] = p.tiers[v] as u8
            }
            let shape = Shape {
                z: p.tiers[u] as u8,
                fixed: self.live[u].1 > hi,
                exits: ex,
                jobs: mask.count_ones() as u8,
            };
            let policy = cache.policy(shape);
            lower += policy.minimum;
            raw.push(Raw {
                mask,
                origin: u,
                exits: dst,
                policy,
            });
        }
        Some(Tile {
            lo,
            hi,
            start,
            free: self.room[lo],
            tasks,
            groups,
            raw,
            parts,
            paid,
            lower,
        })
    }
}
