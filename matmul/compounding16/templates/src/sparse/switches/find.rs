use super::*;
use crate::sparse::targets::intersects;

#[derive(Clone, Copy, Debug, Default)]
struct Line {
    raw: [u8; 16],
    pieces: [u8; 16],
    done: [u16; 16],
}
impl Line {
    fn matches(&self, s: &Self, minimum: usize) -> bool {
        self.done == s.done
            && self.raw == s.raw
            && (0..16).all(|j| self.done[j] == u16::MAX || self.pieces[j] == s.pieces[j])
            && self.done.iter().any(|&v| v != u16::MAX)
            && self.done.iter().filter(|&&v| v > 0 && v < u16::MAX).count() >= minimum
    }
}
fn change(lines: &mut [[Line; 16]; 2], touch: &mut [u16; 2], tag: u32, born: bool, mul: bool) {
    let old = (tag & 511) as usize;
    let adjust = |n: &mut u8| if born { *n += 1 } else { *n -= 1 };
    if tag >> 31 != 0 {
        let arm = old / 256;
        let (j, k) = if arm == 0 {
            (old / 16, old % 16)
        } else {
            (old % 16, (old - 256) / 16)
        };
        adjust(&mut lines[arm][j].raw[k]);
        touch[arm] |= 1 << j
    } else {
        let (row, col) = ((tag >> 20) as usize, ((tag >> 16) & 15) as usize);
        for (arm, (j, k)) in [(row, col), (col, row)].into_iter().enumerate() {
            let item = &mut lines[arm][j];
            adjust(&mut item.pieces[k]);
            if mul {
                item.done[k] |= tag as u16
            }
            touch[arm] |= 1 << j
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Turn {
    pub cut: usize,
    pub rank: usize,
    pub axis: usize,
    pub a: usize,
    pub b: usize,
    pub done: [u16; 16],
}
pub(super) fn all(t: &Trace<'_>, ix: &Index, args: &Args, c: &Options) -> Vec<Turn> {
    let p = &c.switches;
    let mut states = [[Line::default(); 16]; 2];
    let mut touch = [0; 2];
    for &tag in &t.tags[..N] {
        change(&mut states, &mut touch, tag, true, false)
    }
    let mut out = vec![];
    let mut last = NONE;
    for (i, op) in t.p.ops.iter().enumerate() {
        let cut = i + 1;
        let rank = ix.rank[cut];
        if rank >= args.to {
            break;
        }
        touch = [0; 2];
        for v in [op.a, op.b] {
            if t.live[v].1 == cut {
                change(&mut states, &mut touch, t.tags[v], false, false)
            }
            if op.code == Code::Copy {
                break;
            }
        }
        change(
            &mut states,
            &mut touch,
            t.tags[N + i],
            true,
            op.code == Code::Mul,
        );
        if rank < args.from || intersects(rank, rank + 1, c) {
            continue;
        }
        if last == NONE || !p.pin.is_empty() {
            touch = [u16::MAX; 2]
        }
        last = rank;
        for axis in 0..2 {
            if p.axes & (1 << axis) == 0 {
                continue;
            }
            let lines = &states[axis];
            for a in 0..15 {
                for b in a + 1..16 {
                    if touch[axis] & ((1 << a) | (1 << b)) == 0
                        || !p.pin.is_empty() && p.pin != [cut, axis + 1, a, b]
                    {
                        continue;
                    }
                    if lines[a].matches(&lines[b], p.min_partial) {
                        out.push(Turn {
                            cut,
                            rank,
                            axis,
                            a,
                            b,
                            done: lines[a].done,
                        });
                    }
                }
            }
        }
    }
    out
}

fn coordinates(axis: usize, tag: usize) -> Option<(usize, usize)> {
    if tag >> 31 != 0 {
        let id = tag & 511;
        if id / 256 != axis {
            return None;
        }
        return Some(if axis == 0 {
            (id / 16, id % 16)
        } else {
            (id % 16, (id - 256) / 16)
        });
    }
    let label = tag >> 16;
    Some(if axis == 0 {
        (label / 16, 16 + label % 16)
    } else {
        (label % 16, 16 + label / 16)
    })
}
impl Turn {
    pub fn connect(
        self,
        t: &Trace<'_>,
        ix: &Index,
        p: &Params,
        r: &mut Rng,
    ) -> Option<Alternative> {
        let mut side: [Vec<(usize, usize)>; 2] = [vec![], vec![]];
        for (v, &(a, b, _)) in t.live.iter().enumerate() {
            if a > self.cut {
                break;
            }
            if b <= self.cut {
                continue;
            }
            let Some((q, group)) = coordinates(self.axis, t.tags[v] as usize) else {
                continue;
            };
            if q != self.a && q != self.b || group >= 16 && self.done[group - 16] == u16::MAX {
                continue;
            }
            side[usize::from(q == self.b)].push((group, v))
        }
        if side[0].len() != side[1].len() {
            return None;
        }
        for line in &mut side {
            if p.match_arms {
                r.shuffle(line)
            }
            line.sort_by_key(|&(g, v)| {
                (
                    g,
                    if p.exact { t.tags[v] & 65535 } else { 0 },
                    if p.match_arms { 0 } else { t.p.tiers[v] },
                )
            })
        }
        let mut map = vec![];
        for (&(g, x), &(j, y)) in side[0].iter().zip(&side[1]) {
            if g != j || p.exact && g >= 16 && t.tags[x] & 65535 != t.tags[y] & 65535 {
                return None;
            }
            if ix.reads[x].last().is_none_or(|&i| i < self.cut)
                || ix.reads[y].last().is_none_or(|&i| i < self.cut)
            {
                return None;
            }
            map.push((x, y));
        }
        let mut outputs = vec![];
        let mut moved = 0;
        for (k, &mask) in self.done.iter().enumerate() {
            if mask != u16::MAX {
                let key = |a| {
                    if self.axis == 0 {
                        a * 16 + k
                    } else {
                        k * 16 + a
                    }
                };
                outputs.push((key(self.a), key(self.b)));
                moved += 2 * (16 - mask.count_ones() as usize);
            }
        }
        Some(Alternative {
            turn: self,
            map,
            flips: vec![],
            outputs,
            moved,
            gain: 0,
            relay: None,
        })
    }
}

impl Alternative {
    pub fn endpoints(
        &self,
        t: &Trace<'_>,
        ix: &Index,
        p: &Params,
        r: &mut Rng,
    ) -> Option<Vec<Endpoint>> {
        let cut = self.turn.cut;
        let mut picked = vec![];
        let mut choices = vec![];
        let mut affected = [false; K];
        let left = |v: usize| ix.reads[v].partition_point(|&i| i < cut);
        for &(x, y) in &self.map {
            let equal = t.p.tiers[x] == t.p.tiers[y];
            for (v, u) in [(x, y), (y, x)] {
                let u = if p.identity { v } else { u };
                let after = t.live[u].2 - left(u);
                let e = Endpoint {
                    v,
                    other: u,
                    weight: (left(v) + after) as i32,
                };
                if !equal || p.preserve {
                    picked.push(e);
                    affected[t.p.tiers[v]] = true;
                }
            }
        }
        if p.donors != 0 {
            for (v, &(a, b, n)) in t.live.iter().enumerate() {
                if a > cut {
                    break;
                }
                if cut >= b
                    || !affected[t.p.tiers[v]]
                    || self.map.iter().any(|&(x, y)| x == v || y == v)
                {
                    continue;
                }
                choices.push(Endpoint {
                    v,
                    other: v,
                    weight: n as i32,
                })
            }
            r.shuffle(&mut choices);
            picked.extend(choices.into_iter().take(p.donors));
        }
        (picked.len() <= 120).then_some(picked)
    }
}
