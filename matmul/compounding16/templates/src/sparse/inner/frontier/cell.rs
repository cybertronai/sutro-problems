//! Exchange the two contracted indices at exactly one output. Pool the
//! capacity of A[i,a], A[i,b], B[a,j], B[b,j] while preserving the
//! original arithmetic times. Each input may now borrow from either side.
mod cross;
mod packet;
use super::*;
use crate::sparse::inner::patch::Patch;

const EMPTY: u8 = u8::MAX;
const HIGH: i32 = 1 << 23;
type Owners = [TierSet; WIDTH];
type Price = [i32; WIDTH];

#[derive(Clone, Copy)]
struct Step {
    event: Port,
    at: usize,
    read: [u8; 2],
    delete: bool,
    done: [u16; WIDTH],
}
struct Layout {
    indices: [usize; WIDTH],
    flip: Option<usize>,
    exchange: Option<cross::Swap>,
}
struct Board {
    exchange: Option<cross::Swap>,
    indices: [usize; WIDTH],
    start: Owners,
    steps: Vec<Step>,
    paid: i32,
}
impl Board {
    fn new(
        t: &Trace<'_>,
        ix: &Index,
        k: [usize; 2],
        cell: usize,
        p: &Params,
        free: Option<&Coloring>,
    ) -> Self {
        let [a, b] = k;
        let row = cell & !15;
        let col = 256 + cell % 16;
        let indices = [row + a, row + b, col + 16 * a, col + 16 * b];
        Self::build(
            t,
            ix,
            Layout {
                indices,
                flip: (!p.fixed).then_some(cell),
                exchange: None,
            },
            p,
            free,
        )
        .unwrap()
    }
    fn build(
        t: &Trace<'_>,
        ix: &Index,
        layout: Layout,
        p: &Params,
        free: Option<&Coloring>,
    ) -> Option<Self> {
        let Layout {
            indices,
            flip,
            exchange,
        } = layout;
        let start = indices.map(|i| 1 << t.p.tiers[i]);
        let mut cells = vec![];
        let mut events = vec![];
        let mut paid = 0;
        for (role, &id) in indices.iter().enumerate() {
            for &v in &ix.aliases[id] {
                let (lo, hi, n) = t.live[v];
                let z = t.p.tiers[v];
                cells.push((lo, hi, z));
                paid += (n * z) as i32;
                for &op in &ix.reads[v] {
                    let is_other_side = t.p.ops[op].a != v;
                    events.push((op, role, is_other_side as usize));
                }
            }
        }
        if let Some(x) = exchange.filter(|x| x.changed()) {
            // A changed destination may remain live after the last input
            // read. Split the timeline at both fixed arithmetic users.
            for consumer in x.readers {
                events.push((consumer, NONE, 0))
            }
            paid += x.credit();
        }
        events.sort_unstable();
        let mut step = 0;
        let mut last = None;
        let mut steps = vec![];
        let cheap = TierSet::MAX >> (K - 1 - p.cheap);
        while step < events.len() {
            let at = events[step].0;
            let mut read = [EMPTY; 2];
            let mut before = Space::default();
            let mut after = Space::default();
            for &(a, b, z) in &cells {
                if a <= at && at < b {
                    before.add(z)
                }
                if a <= at + 1 && at + 1 < b {
                    after.add(z)
                }
            }
            let copy = t.p.ops[at].code == Code::Copy && events[step].1 != NONE;
            let mut bits = 0;
            let opposite = usize::from(flip == Some((t.tags[N + at] >> 16) as usize));
            while step < events.len() && events[step].0 == at {
                let (_, role, side) = events[step];
                if !copy && role != NONE {
                    let use_role = exchange.map_or(role ^ opposite, |x| x.input(at, side, role));
                    read[side] = use_role as u8;
                    bits |= 1 << use_role;
                }
                step += 1;
            }
            let mut available = last.unwrap_or(before.one);
            let mut here = if free.is_some() { t.room[at] } else { [0; K] };
            let mut later = if let (Some(space), Some(&(next, _, _))) = (free, events.get(step)) {
                space.room(at + 1, next + 1)
            } else {
                [0; K]
            };
            if let Some(x) = exchange {
                x.reserve(at, &mut before, &mut here, p.spare)?;
                x.reserve(at + 1, &mut after, &mut later, p.spare)?;
            }
            if free.is_some() {
                before.include(here, p.spare);
                after.include(later, p.spare)
            }
            for _ in 0..p.slots {
                steps.push(Step {
                    event: Port {
                        bit: 0,
                        before: available,
                        room: before,
                        slots: before.one & cheap,
                    },
                    at,
                    read: [EMPTY; 2],
                    delete: false,
                    done: [0; WIDTH],
                });
                available = before.one;
            }
            steps.push(Step {
                event: Port {
                    bit: bits,
                    before: available,
                    room: after,
                    slots: if copy { after.one } else { 0 },
                },
                at,
                read,
                delete: copy,
                done: [0; WIDTH],
            });
            last = Some(after.one);
        }
        let mut needed = 0;
        for s in steps.iter_mut().rev() {
            s.done = std::array::from_fn(|i| if needed & (1 << i) == 0 { DONE } else { 0 });
            needed |= s.event.bit;
        }
        Some(Self {
            exchange,
            indices,
            start,
            steps,
            paid,
        })
    }
    // Eliminate interaction with other names to get four independent
    // cost-to-go tables. Each name may use the full tier capacity.
    fn estimate(&self) -> Vec<Map<TierSet, Price>> {
        let mut end = Map::default();
        end.insert(0, [0; WIDTH]);
        let mut rows = vec![end];
        for s in self.steps.iter().rev() {
            let e = s.event;
            let next = rows.last().unwrap();
            let mut table = Map::default();
            let mut empty = next[&0];
            for (i, p) in empty.iter_mut().enumerate() {
                if e.bit & (1 << i) != 0 {
                    *p = HIGH
                }
            }
            table.insert(0, empty);
            let mut mask = e.before;
            while mask != 0 {
                let active = mask & e.room.one;
                let src = mask.trailing_zeros() as i32;
                let mut row = next[&active];
                if e.bit != 0 {
                    for (i, p) in row.iter_mut().enumerate() {
                        if e.bit & (1 << i) != 0 {
                            *p += src
                        }
                    }
                } else {
                    let mut add = e.slots & !active;
                    while add != 0 {
                        let bit = add & add.wrapping_neg();
                        add ^= bit;
                        let alt = next[&(active | bit)];
                        for i in 0..WIDTH {
                            row[i] = row[i].min(alt[i] + src)
                        }
                    }
                }
                table.insert(mask, row);
                mask = (mask - 1) & e.before;
            }
            rows.push(table)
        }
        rows.reverse();
        rows
    }
}
#[derive(Clone, Copy, Default)]
struct Link {
    prior: usize,
    src: [u8; WIDTH],
    copy: usize,
    dst: TierSet,
}
#[derive(Clone, Copy)]
struct Item {
    names: Owners,
    cost: i32,
    link: Link,
}
#[derive(Default)]
struct Layer {
    items: Vec<Item>,
    slot: Map<Owners, usize>,
}
fn bound(f: &Map<TierSet, Price>, names: Owners) -> i32 {
    (0..WIDTH).map(|i| f[&names[i]][i]).sum()
}
impl Layer {
    fn start(&mut self, names: Owners, permute: bool) {
        if permute {
            let mut v = names;
            v.sort_unstable();
            loop {
                self.items.push(Item {
                    names: v,
                    cost: 0,
                    link: Link::default(),
                });
                let Some(i) = (0..WIDTH - 1).rev().find(|&i| v[i] < v[i + 1]) else {
                    break;
                };
                let j = (i + 1..WIDTH).rev().find(|&j| v[i] < v[j]).unwrap();
                v.swap(i, j);
                v[i + 1..].reverse();
            }
        } else {
            self.items.push(Item {
                names,
                cost: 0,
                link: Link::default(),
            })
        }
    }
    fn offer(&mut self, s: &Step, item: Item) {
        s.event.room.apply(
            State {
                seen: s.done,
                names: item.names,
            },
            &mut |state| {
                let slot = self.slot.entry(state.names).or_insert(self.items.len());
                let v = Item {
                    names: state.names,
                    ..item
                };
                if *slot == self.items.len() {
                    self.items.push(v)
                } else if v.cost < self.items[*slot].cost {
                    self.items[*slot] = v
                }
            },
        )
    }
}
#[derive(Default)]
struct Stats {
    roots: usize,
    calls: usize,
    states: usize,
    limited: usize,
    maximum: usize,
    paths: usize,
}
struct Path {
    choices: Vec<Link>,
    root: Owners,
    delta: i32,
}
impl Board {
    fn solve(&self, p: &Params, extra: i32, stats: &mut Stats) -> Option<Path> {
        let cap = self.paid + extra;
        let costs = self.estimate();
        let mut links = vec![];
        let mut current = Layer::default();
        let mut next = Layer::default();
        current.start(self.start, p.root);
        let roots = current.items.clone();
        stats.roots += roots.len();
        for (j, step) in self.steps.iter().enumerate() {
            stats.states += current.items.len();
            stats.maximum = stats.maximum.max(current.items.len());
            if current.items.len() > p.graph {
                stats.limited += 1;
                return None;
            }
            next.items.clear();
            next.slot.clear();
            for (prior, x) in current.items.iter().enumerate() {
                if x.cost + bound(&costs[j], x.names) > cap {
                    continue;
                }
                let src = x.names.map(|mask| mask.trailing_zeros() as u8);
                let mut item = Item {
                    names: x.names,
                    cost: x.cost,
                    link: Link {
                        prior,
                        src,
                        ..Link::default()
                    },
                };
                for &r in &step.read {
                    if r != EMPTY {
                        item.cost += src[r as usize] as i32
                    }
                }
                if item.cost > cap {
                    continue;
                }
                next.offer(step, item);
                for (i, &tier) in src.iter().enumerate() {
                    if step.done[i] == DONE || tier == K as u8 {
                        continue;
                    }
                    let mut allow = step.event.slots & !x.names[i];
                    while allow != 0 {
                        let bit = allow & allow.wrapping_neg();
                        allow ^= bit;
                        let mut copy = item;
                        copy.cost += tier as i32;
                        if copy.cost > cap {
                            break;
                        }
                        copy.names[i] |= bit;
                        copy.link.copy = i;
                        copy.link.dst = bit;
                        next.offer(step, copy);
                    }
                }
            }
            if next.items.is_empty() {
                return None;
            }
            if j == 0 {
                stats.calls += 1
            }
            links.push(next.items.iter().map(|x| x.link).collect::<Vec<_>>());
            std::mem::swap(&mut current, &mut next);
        }
        let (mut slot, result) = current
            .items
            .iter()
            .enumerate()
            .min_by_key(|(_, x)| x.cost)?;
        let mut choices = vec![];
        for layer in links.iter().rev() {
            let turn = layer[slot];
            choices.push(turn);
            slot = turn.prior;
        }
        choices.reverse();
        stats.paths += 1;
        Some(Path {
            choices,
            root: roots[slot].names,
            delta: result.cost - self.paid,
        })
    }
    fn apply(&self, p: &Program, path: &Path) -> Result<Program, String> {
        let mut patch = Patch::new(p);
        if let Some(x) = self.exchange {
            x.patch(p, &mut patch)
        }
        let mut source = [[NONE; K]; WIDTH];
        for (i, &v) in self.indices.iter().enumerate() {
            let z = path.root[i].trailing_zeros() as usize;
            patch.root(v, z);
            source[i][z] = v;
        }
        for (s, r) in self.steps.iter().zip(&path.choices) {
            let get = |i: usize| source[i][r.src[i] as usize];
            if s.delete {
                patch.delete(s.at)
            }
            if r.dst != 0 {
                let z = r.dst.trailing_zeros() as usize;
                let src = get(r.copy);
                if src == NONE {
                    return Err("missing cell source".into());
                }
                source[r.copy][z] = patch.insert(s.at, src, z)
            } else {
                for (j, &owner) in s.read.iter().enumerate() {
                    if owner == EMPTY {
                        continue;
                    }
                    let src = get(owner as usize);
                    if src == NONE {
                        return Err("missing cell operand".into());
                    }
                    patch.read(s.at, j, src)
                }
            }
        }
        let q = patch.finish()?;
        if q.verify()? as i32 != p.score() as i32 + path.delta {
            return Err("incorrect cell read bill".into());
        }
        q.addresses()?;
        Ok(q)
    }
}
pub(in crate::sparse) fn search(
    t: &Trace<'_>,
    ix: &Index,
    args: &Args,
    c: &Options,
) -> Result<ResultSet, String> {
    let p = &c.inner;
    if !(1..=3).contains(&p.pairs)
        || p.cell > 256
        || p.slots > 3
        || p.cheap >= K
        || p.spare > 8
        || p.graph == 0
        || p.graph > 2_000_000
        || !p.pair.is_empty() && (p.pair.len() != 2 || p.pair[0] >= p.pair[1] || p.pair[1] >= 16)
    {
        return Err("invalid --kind k-cell parameters".into());
    }
    if c.kind == "k-cross" {
        return cross::search(t, ix, args, c);
    }
    if c.kind == "k-packet" {
        return packet::search(t, ix, args, c);
    }
    let mut positions = [[0; 16]; 256];
    for (pos, &i) in t.slots.iter().enumerate() {
        let tag = t.tags[N + i];
        positions[(tag >> 16) as usize][tag.trailing_zeros() as usize] = pos;
    }
    let mut list = vec![];
    for (label, terms) in positions.iter().enumerate() {
        if p.cell != 256 && p.cell != label {
            continue;
        }
        for a in 0..15 {
            for b in a + 1..16 {
                if if p.pair.is_empty() {
                    p.pairs & (1 << usize::from(a / 2 != b / 2)) == 0
                } else {
                    p.pair != [a, b]
                } {
                    continue;
                }
                let x = terms[a];
                let y = terms[b];
                let last = x.max(y);
                if last < args.from
                    || last >= args.to
                    || targets::intersects(x, x + 1, c)
                    || targets::intersects(y, y + 1, c)
                {
                    continue;
                }
                list.push((label, [a, b]));
            }
        }
    }
    let mut rng = Rng(args.cfg.seed);
    if c.shuffle {
        rng.shuffle(&mut list)
    }
    list.truncate(args.count);
    let room = (p.spare > 0).then(|| Coloring::new(t));
    let mut best = None;
    let mut score = None;
    let mut stats = Stats::default();
    let mut checked = 0;
    for &(label, pair) in &list {
        checked += 1;
        let b = Board::new(t, ix, pair, label, p, room.as_ref());
        let Some(route) = b.solve(p, args.cfg.extra, &mut stats) else {
            continue;
        };
        let key = (route.delta, rng.next());
        if score.is_none_or(|old| key < old) {
            let q = b.apply(t.p, &route)?;
            if q == *t.p {
                continue;
            }
            let copies = route.choices.iter().filter(|x| x.dst != 0).count();
            let edit = json!({"cell":label,"pair":pair,"paid":b.paid,"delta":route.delta,"roots":route.root.map(TierSet::trailing_zeros),"indices":b.indices,"copies":copies});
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
    let data = json!({"sites":list.len(),"roots":stats.roots,"admitted":stats.calls,"peak":stats.maximum,"accepted":usize::from(changed),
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
    fn swapping_two_products_changes_only_the_chosen_output() {
        let p = seed();
        let t = Trace::staged(&p).unwrap();
        let ix = Index::new(&t);
        let cfg = Params {
            slots: 1,
            ..Params::default()
        };
        let board = Board::new(&t, &ix, [0, 1], 0, &cfg, None);
        let mut stats = Stats::default();
        let path = board.solve(&cfg, 0, &mut stats).unwrap();
        assert_eq!(path.delta, 0);
        assert!(bound(&board.estimate()[0], path.root) <= board.paid);
        let q = board.apply(&p, &path).unwrap();
        let u = Trace::staged(&q).unwrap();
        let mut changed = 0;
        for (&a, &b) in t.slots.iter().zip(&u.slots) {
            let from = t.tags[N + a];
            let to = u.tags[N + b];
            if from != to {
                assert!(from == 1 || from == 2);
                assert_eq!(to, from ^ 3);
                changed += 1;
            }
        }
        assert_eq!(changed, 2);
        let ir = q.emit().unwrap();
        assert!(sutro16::sha256(&ir).starts_with("6fca40c691bfcc58"));
        assert_eq!(Program::parse(&ir).unwrap(), q);
    }

    #[test]
    fn fixed_cell_rebuilds_an_existing_route_and_reports_a_limit() {
        let p = seed();
        let t = Trace::staged(&p).unwrap();
        let ix = Index::new(&t);
        let cfg = Params {
            fixed: true,
            slots: 1,
            ..Params::default()
        };
        let board = Board::new(&t, &ix, [0, 1], 70, &cfg, None);
        let mut stats = Stats::default();
        assert!(board
            .solve(
                &Params {
                    graph: 1,
                    ..cfg.clone()
                },
                0,
                &mut stats
            )
            .is_none());
        assert_eq!(stats.limited, 1);
        let path = board.solve(&cfg, 0, &mut stats).unwrap();
        let q = board.apply(&p, &path).unwrap();
        assert!(q.verify().unwrap() <= p.score());
        assert_eq!(stats.paths, 1)
    }
}
