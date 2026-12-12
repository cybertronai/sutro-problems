//! Swap the evaluation times of two products from different outputs.
//! The earlier product has a pending consumer after the later product,
//! so both original consumers can stay in place. The default keeps
//! destination tiers attached to their products. Another mode also
//! changes both tiers until the original consumers.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Swap {
    times: [usize; 2],
    pub readers: [usize; 2],
    dest: [usize; 2],
    tiers: [usize; 2],
    roles: [[usize; 2]; 2],
}
impl Swap {
    fn layout(t: &Trace<'_>, times: [usize; 2], p: &Params, dest: [usize; 2]) -> Layout {
        let ids = times.map(|at| {
            let op = t.p.ops[at];
            [op.a, op.b].map(|v| t.tags[v] as usize & 511)
        });
        let mut indices = [ids[0][0], ids[0][1], ids[1][0], ids[1][1]];
        // If a raw operand is common, its paired contraction partner
        // supplies a fourth input tree for the shared capacity pool.
        for i in 2..4 {
            if indices[..2].contains(&indices[i]) {
                indices[i] ^= if indices[i] < 256 { 1 } else { 16 }
            }
        }
        let roles = ids.map(|pair| pair.map(|u| indices.iter().position(|&id| u == id).unwrap()));
        let readers = times.map(|at| t.live[N + at].1 - 1);
        let tiers = times.map(|at| t.p.tiers[N + at]);
        let exchange = (!p.fixed).then_some(Self {
            times,
            readers,
            dest,
            tiers,
            roles,
        });
        Layout {
            indices,
            exchange,
            flip: None,
        }
    }
    pub fn changed(self) -> bool {
        self.tiers != self.dest
    }
    pub fn credit(self) -> i32 {
        self.tiers.iter().sum::<usize>() as i32 - self.dest.iter().sum::<usize>() as i32
    }
    fn destinations(base: [usize; 2], p: &Params) -> Vec<[usize; 2]> {
        let [a, b] = base;
        if p.fixed {
            return vec![base];
        }
        if p.linked {
            return if a == b { vec![] } else { vec![[b, a]] };
        }
        if p.loans == 0 {
            return vec![base];
        }
        let range = |z: usize| z.saturating_sub(p.distance).max(1)..=(z + p.distance).min(p.tier);
        let mut options = vec![];
        for x in range(a) {
            for y in range(b) {
                if [x, y] != base && p.sign & (1 << usize::from(x + y > a + b)) != 0 {
                    options.push([x, y])
                }
            }
        }
        options.sort_unstable_by_key(|[x, y]| (x + y, x.abs_diff(a) + y.abs_diff(b), *x));
        options.truncate(p.loans);
        options
    }
    pub fn input(self, at: usize, side: usize, original: usize) -> usize {
        if at == self.times[0] {
            self.roles[1][side]
        } else if at == self.times[1] {
            self.roles[0][side]
        } else {
            original
        }
    }
    pub fn reserve(self, at: usize, room: &mut Space, free: &mut Slots, max: usize) -> Option<()> {
        if at <= self.times[0] || at > self.readers[0].max(self.readers[1]) {
            return Some(());
        }
        // Cancel equal tiers before accounting for free slots. At most
        // two old and two new product lifetimes cross a time boundary.
        let mut released = [0; 2];
        let mut reserved = [0; 2];
        for i in 0..2 {
            if at <= self.readers[i] {
                if at > self.times[i] {
                    released[i] = self.tiers[i]
                }
                if at > self.times[1 - i] {
                    reserved[i] = self.dest[i]
                }
            }
        }
        for item in &mut reserved {
            if *item == 0 {
                continue;
            }
            if let Some(drop) = released.iter_mut().find(|r| **r == *item) {
                *item = 0;
                *drop = 0;
            }
        }
        for z in released {
            if z != 0 {
                room.add(z)
            }
        }
        for z in reserved {
            if z == 0 {
                continue;
            }
            if z <= max && free[z] > 0 {
                free[z] -= 1
            } else {
                let bit = 1 << z;
                if room.one & bit == 0 {
                    return None;
                }
                let adjust = |a: &mut TierSet, b: TierSet| *a = (*a & !bit) | (b & bit);
                adjust(&mut room.one, room.two);
                adjust(&mut room.two, room.three);
                adjust(&mut room.three, room.four);
                room.four &= !bit;
            }
        }
        Some(())
    }
    pub fn patch(self, p: &Program, out: &mut Patch) {
        for i in 0..2 {
            let at = self.readers[i];
            let old = N + self.times[i];
            let new = N + self.times[1 - i];
            out.root(new, self.dest[i]);
            if p.ops[at].a == old {
                out.read(at, 0, new)
            }
            if p.ops[at].b == old {
                out.read(at, 1, new)
            }
        }
    }
}

pub(super) fn search(
    t: &Trace<'_>,
    ix: &Index,
    args: &Args,
    c: &Options,
) -> Result<ResultSet, String> {
    let p = &c.inner;
    if p.tier >= K || p.distance >= K || p.sign > 3 || p.loans > 1024 {
        return Err("invalid --kind k-cross parameters".into());
    }
    let mut list = vec![];
    for (x, &a) in t.slots.iter().enumerate() {
        let left = t.tags[N + a];
        let first = (left >> 16) as usize;
        let end = (x + c.gap + 1).min(t.slots.len()).min(args.to);
        for y in (x + 1).max(args.from)..end {
            let b = t.slots[y];
            if t.live[N + a].1 <= b + 1 {
                break;
            }
            let right = t.tags[N + b];
            let second = (right >> 16) as usize;
            if first == second
                || p.cell != 256 && p.cell != first && p.cell != second
                || targets::intersects(x, y + 1, c)
            {
                continue;
            }
            let mut k = [
                left.trailing_zeros() as usize,
                right.trailing_zeros() as usize,
            ];
            k.sort_unstable();
            if !p.pair.is_empty() && p.pair != k {
                continue;
            }
            let base = [t.p.tiers[N + a], t.p.tiers[N + b]];
            for dest in Swap::destinations(base, p) {
                list.push(([x, y], dest))
            }
        }
    }
    let mut rng = Rng(args.cfg.seed);
    if c.shuffle {
        rng.shuffle(&mut list)
    }
    list.truncate(args.count);
    let room = (p.spare > 0).then(|| Coloring::new(t));
    let mut stats = Stats::default();
    let mut checked = 0;
    let mut blocked = 0;
    let mut best = None;
    let mut score = None;
    for &(ranks, dest) in &list {
        checked += 1;
        let times = ranks.map(|i| t.slots[i]);
        let layout = Swap::layout(t, times, p, dest);
        let Some(board) = Board::build(t, ix, layout, p, room.as_ref()) else {
            blocked += 1;
            continue;
        };
        let Some(route) = board.solve(p, args.cfg.extra, &mut stats) else {
            continue;
        };
        let key = (route.delta, rng.next());
        if score.is_none_or(|old| key < old) {
            let q = board.apply(t.p, &route)?;
            if q == *t.p {
                continue;
            }
            let edit = json!({"positions":times,"ranks":ranks,"tiers":times.map(|i|t.p.tiers[N+i]),"dest":dest,
                "indices":board.indices,"roots":route.root.map(TierSet::trailing_zeros),
                "copies":route.choices.iter().filter(|x|x.dst!=0).count(),"paid":board.paid,"delta":route.delta});
            score = Some(key);
            best = Some((q, edit));
            if c.first {
                break;
            }
        }
    }
    let changed = best.is_some();
    let (q, details) = if let Some((q, edit)) = best {
        (q, json!([edit]))
    } else {
        (t.p.clone(), json!([]))
    };
    let data = json!({"sites":list.len(),"roots":stats.roots,"admitted":stats.calls,"blocked":blocked,
        "peak":stats.maximum,"accepted":usize::from(changed),
        "search":{"calls":checked,"expanded":stats.states,"limited":stats.limited,"completed":stats.paths}});
    Ok(ResultSet {
        q,
        data,
        details,
        changed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::tests::seed;

    #[test]
    fn move_the_two_products_across_each_other_and_reconnect_additions() {
        let p = seed();
        let t = Trace::staged(&p).unwrap();
        let ix = Index::new(&t);
        let free = Coloring::new(&t);
        let cfg = Params {
            slots: 1,
            spare: 2,
            ..Params::default()
        };
        let ranks = [232, 234];
        let positions = ranks.map(|i| t.slots[i]);
        assert_eq!(positions, [579, 581]);
        assert_eq!(positions.map(|i| p.tiers[N + i]), [3, 2]);
        let layout = Swap::layout(&t, positions, &cfg, [2, 3]);
        let b = Board::build(&t, &ix, layout, &cfg, Some(&free)).unwrap();
        let mut stats = Stats::default();
        let path = b.solve(&cfg, 0, &mut stats).unwrap();
        let q = b.apply(&p, &path).unwrap();
        let u = Trace::staged(&q).unwrap();
        let mut old = t.slots.iter().map(|&i| t.tags[N + i]).collect::<Vec<_>>();
        let new = u.slots.iter().map(|&i| u.tags[N + i]).collect::<Vec<_>>();
        old.swap(232, 234);
        assert_eq!(old, new);
        assert_eq!(stats.limited, 0);
        assert_eq!(p.score(), q.score());
        assert!(sutro16::sha256(&q.emit().unwrap()).starts_with("c6813edf3"));
    }
    #[test]
    fn moving_capacity_between_the_users_cannot_borrow_an_occupied_tier() {
        let x = Swap {
            times: [2, 4],
            readers: [6, 8],
            tiers: [2, 3],
            dest: [3, 2],
            roles: [[0, 1], [2, 3]],
        };
        let mut space = Space::default();
        let mut free = [0; K];
        // At time 6 both products coexist with the original occupancy.
        assert!(x.reserve(6, &mut space, &mut free, 3).is_some());
        // After the first consumer, tier 2 must still house the other product.
        assert!(x.reserve(7, &mut space, &mut free, 3).is_none());
        let mut space = Space::default();
        free[2] = 1;
        assert!(x.reserve(7, &mut space, &mut free, 3).is_some());
        assert_eq!(space.one, 1 << 3);
        assert_eq!(free[2], 0);
    }
}
