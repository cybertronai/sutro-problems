//! Introduce another raw copy on the opposite operand, or redistribute
//! the uses of the same operand after deleting an alias. Unlike a fixed
//! capture position, the injected copy can cross independent packets.
use super::{reads, token, Code, Config, Index, N, W};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Share {
    pub(super) source: usize,
    pub(super) positions: [usize; 3],
    pub(super) count: usize,
}
impl Share {
    pub(super) fn uses(&self) -> &[usize] {
        &self.positions[..self.count]
    }
    pub(super) fn candidates(
        t: &Index<'_>,
        c: &Config,
        anchor: usize,
        remove: &[usize],
    ) -> Vec<Self> {
        let p = t.p;
        let cfg = c.gather;
        if cfg.share == 0 || t.tags[anchor + N] >> 31 == 0 {
            return vec![];
        }
        let mut list = vec![];
        let mut lo = anchor;
        let mut hi = t.lives[anchor + N].1;
        for &x in remove {
            lo = lo.min(x);
            hi = hi.max(t.lives[x + N].1);
        }
        if hi - lo >= W {
            return vec![];
        }
        let resolve = |mut v: usize| {
            while v >= N && remove.contains(&(v - N)) {
                v = p.ops[v - N].a;
            }
            v
        };
        let name = t.tags[anchor + N];
        let mut add = |s: Self| {
            let first = s.uses()[0];
            let last = *s.uses().last().unwrap();
            if hi.max(last + 1) - lo.min(first) >= W {
                return;
            }
            if remove.iter().any(|&a| {
                t.lives[N + a].2 == s.count
                    && s.uses()
                        .iter()
                        .all(|&j| reads(p.ops[j]).any(|v| v == a + N))
            }) {
                return;
            }
            if list.iter().any(|(_, other)| *other == s) {
                return;
            }
            let fee = ((s.count - 1) * p.tiers[s.source]) as i32 - s.count as i32;
            let excess = 4 * fee - (last - first) as i32 / 4;
            let key = (
                -excess,
                token(first + c.stream.seed % 65536, last + s.source),
            );
            list.push((key, s));
        };
        for i in lo..hi {
            let o = p.ops[i];
            if o.code != Code::Mul || !reads(o).any(|v| t.tags[v] == name) {
                continue;
            }
            for v in reads(o) {
                let source = resolve(v);
                let same = t.tags[source] == name;
                if cfg.channels & (if same { 2 } else { 1 }) == 0
                    || p.tiers[source] < 3
                    || t.lives[source].2 == 1 && !remove.contains(&anchor)
                {
                    continue;
                }
                let floor = i.saturating_sub(cfg.reach);
                let stop = (i + cfg.reach + 1).min(p.ops.len());
                let mut group = vec![];
                for j in floor..stop {
                    if p.ops[j].code == Code::Mul && reads(p.ops[j]).any(|x| resolve(x) == source) {
                        group.push(j);
                    }
                }
                for (a, &j) in group.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    add(Share {
                        source,
                        positions: [i.min(j), i.max(j), 0],
                        count: 2,
                    });
                    if cfg.channels & 4 == 0 {
                        continue;
                    }
                    for &k in &group[a + 1..] {
                        if k == i {
                            continue;
                        }
                        let mut positions = [i, j, k];
                        positions.sort_unstable();
                        if positions[2] - positions[0] <= cfg.reach {
                            add(Share {
                                source,
                                positions,
                                count: 3,
                            });
                        }
                    }
                }
            }
        }
        list.sort_unstable_by_key(|x| x.0);
        list.into_iter().take(cfg.share).map(|x| x.1).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Index,
        gather::{Packet, Results},
        Engine, Program,
    };
    #[test]
    fn synthesized_copy_precedes_its_readers() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let mut c = Config::default();
        c.gather.width = 28;
        c.gather.share = 5;
        c.gather.channels = 15;
        let mut e = Engine::new(&p, c.loan);
        let mut g = p.ops.clone();
        g.push(p.ops[0]);
        let mut tested = 0;
        for (i, o) in p.ops.iter().enumerate() {
            if o.code != Code::Copy || t.lives[i + N].1 > i + W || t.lives[i + N].1 > p.ops.len() {
                continue;
            }
            for s in Share::candidates(&t, &c, i, &[]) {
                let Some(a) = Packet::layout(&t, &c, i, &[], Some(s), &[], &mut g) else {
                    continue;
                };
                let mut results = Results::default();
                for order in a.orders(&c, &e, &mut results) {
                    let j = order.iter().position(|&id| id == a.hi).unwrap();
                    assert!(s.uses().iter().all(|v| order[j + 1..].contains(v)));
                    assert_eq!(g[a.hi].a, s.source);
                    if let Some(q) = e.splice(&t, a.plan, 0, 400, (a.lo, a.hi, &order), &g) {
                        assert_eq!(q.apply(&p).unwrap().ops.len(), p.ops.len() + 1);
                        tested += 1;
                        break;
                    }
                }
                if tested >= 3 {
                    return;
                }
            }
            if i > 4096 {
                break;
            }
        }
        assert!(tested > 0);
    }
}
