//! Schedule every addition of one output. Products have fixed positions
//! for one run of this DP. Gaps can hold any number of additions. All
//! terms are read exactly once, so charge their tiers at birth and
//! remember just the multiplicity of each tier.
use super::{backward::Ban, TIERS};
use std::collections::BTreeMap;

// Each nibble holds up to seven live terms. The fourth bit is reserved
// for testing a condition on every tier in one word operation.
const HIGH: u64 = 0x8888_8888_8888_8888;
const SEVEN: u64 = HIGH - HIGH / 8;
pub(super) fn first(m: u64) -> u64 {
    m & m.wrapping_neg()
}
pub(super) fn tier(m: u64) -> usize {
    (m.trailing_zeros() / 4 + 1) as usize
}
pub(super) fn occupied(q: u64) -> u64 {
    (SEVEN + q) & HIGH
}
pub(super) fn choices(q: u64, cap: u64) -> u64 {
    HIGH & !(HIGH - cap + q)
}
pub(super) fn fits(q: u64, cap: u64) -> bool {
    (SEVEN - cap + q) & HIGH == 0
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Link {
    pub time: usize,
    // x=0 denotes a product. In retiming mode y is its original rank
    // within this output. The fixed-date searches leave y at zero.
    pub x: usize,
    pub y: usize,
    pub z: usize,
    pub tail: usize,
}
type Layer = BTreeMap<u64, (u32, usize)>;
fn put<const TRACE: bool>(dst: &mut Layer, links: &mut Vec<Link>, q: u64, c: u32, action: Link) {
    let row = dst.entry(q).or_insert((u32::MAX, 0));
    if c < row.0 {
        let ptr = if TRACE {
            links.push(action);
            links.len() - 1
        } else {
            0
        };
        *row = (c, ptr)
    }
}

#[derive(Default)]
pub(super) struct Plan {
    pub cost: u32,
    pub states: usize,
    pub peak: usize,
    pub actions: Vec<Link>,
}

pub(super) struct Calendar {
    pub room: Vec<[u8; TIERS]>,
    pub product: Vec<usize>,
    pub first: usize,
    pub last: usize,
    pub count: usize,
}
impl Calendar {
    pub fn new(room: Vec<[u8; TIERS]>, product: Vec<usize>) -> Self {
        assert_eq!(room.len(), product.len());
        let first = product.iter().position(|&x| x != 0).unwrap();
        let last = product.iter().rposition(|&x| x != 0).unwrap();
        let count = product.iter().filter(|&&x| x != 0).count();
        assert!(first > 0 && count >= 2);
        Self {
            room,
            product,
            first,
            last,
            count,
        }
    }

    // At cut t we distinguish the stock immediately after the exterior
    // instruction (before new additions) and the stock before t+1. A ban
    // leaves one slot free on just the specified side of the gap.
    fn limits(&self, bans: &[Ban]) -> (Vec<[u32; 2]>, Vec<u32>) {
        let n = self.room.len();
        let mut limits = vec![[0u32; 2]; n];
        for b in bans {
            limits[b.i][b.side] |= b.bit
        }
        let mut finish = vec![TIERS as u32; n];
        let mut mask = u32::MAX - 1;
        // Last result may use any tier. It must survive to the final read.
        // A result born in the gap at t only has to fit on its second side.
        for t in (self.last..n).rev() {
            let mut m = mask;
            while m != 0 {
                let z = m.trailing_zeros() as usize;
                let k = self.room[t][z];
                if k == 0 || k == 1 && limits[t][1] & (1 << z) != 0 {
                    mask &= !(1 << z)
                }
                m &= m - 1;
            }
            finish[t] = mask.trailing_zeros();
            let mut m = limits[t][0];
            while m != 0 {
                let z = m.trailing_zeros() as usize;
                if self.room[t][z] == 1 {
                    mask &= !(1 << z)
                }
                m &= m - 1;
            }
        }
        (limits, finish)
    }

    /// A valid child must cost strictly less than upper. Width and tiers
    /// bound the intermediate terms. The final result is exempt from the
    /// tier limit, as it often needs to live in a distant output address.
    pub fn run<const TRACE: bool>(
        &self,
        width: usize,
        tiers: usize,
        upper: u32,
        bans: &[Ban],
    ) -> Plan {
        let mut ans = Plan {
            cost: upper,
            ..Default::default()
        };
        let mut from = 0;
        let (limits, finish) = self.limits(bans);
        let final_extra = finish.last().unwrap() - 1;
        let mut current = vec![Layer::new(); width + 1];
        let mut pending = current.clone();
        let mut links = vec![Link::default()];
        current[0].insert(0, (0, 0));
        let mut remaining = self.count;
        let (mut previous, mut last_finish) = (0, TIERS as u32);
        for t in self.first..self.room.len() {
            let mut cap = 0;
            for z in 1..=tiers {
                cap |= (self.room[t][z] as u64).min(width as u64) << (4 * (z - 1))
            }
            let birth = self.product[t] != 0;
            let terminal = finish[t];
            let force = limits[t] != [0, 0] || limits[t - 1] != [0, 0];
            if !force && !birth && cap == previous && terminal == last_finish {
                continue;
            }
            // With only lost slots, additions could have been performed before
            // the loss. Filter the stock without repeating the closure.
            let gain = force || !fits(cap, previous) || terminal < last_finish;
            previous = cap;
            last_finish = terminal;
            let mut cut = [cap, cap];
            for (side, row) in cut.iter_mut().enumerate() {
                let mut blocked = limits[t][side];
                while blocked != 0 {
                    let z = blocked.trailing_zeros() as usize;
                    blocked &= blocked - 1;
                    if z <= tiers && self.room[t][z] <= width as u8 {
                        *row -= 1 << (4 * (z - 1))
                    }
                }
            }
            if birth {
                remaining -= 1;
                pending[0].clear();
                for n in 0..width {
                    let dst = &mut pending[n + 1];
                    dst.clear();
                    for (&q, &(c, tail)) in &current[n] {
                        if !fits(q, cut[0]) {
                            continue;
                        }
                        let mut available = choices(q, cut[0]);
                        while available != 0 {
                            let x = first(available);
                            available ^= x;
                            let price = c + tier(x) as u32;
                            // Each of the remaining r products and r+n additions
                            // costs at least one, plus the final tier premium.
                            if price + (remaining * 2 + n) as u32 + final_extra >= ans.cost {
                                break;
                            }
                            put::<TRACE>(
                                dst,
                                &mut links,
                                q + (x >> 3),
                                price,
                                Link {
                                    time: t,
                                    x: 0,
                                    y: 0,
                                    z: tier(x),
                                    tail,
                                },
                            );
                        }
                    }
                }
                std::mem::swap(&mut pending, &mut current);
            } else {
                for layer in &mut current[1..] {
                    layer.retain(|&q, _| fits(q, cut[0]));
                }
            }
            let mut count = 0;
            if birth || gain {
                // Descending cardinality closes the gap under every ordered
                // sequence of binary reductions. The two inputs are unordered.
                for n in (2..=width).rev() {
                    let (left, right) = current.split_at_mut(n);
                    let dst = &mut left[n - 1];
                    let src = &right[0];
                    count += src.len();
                    for (&q, &(c, tail)) in src {
                        if n == 2 && remaining == 0 {
                            if terminal < TIERS as u32 && c + terminal < ans.cost {
                                ans.cost = c + terminal;
                                if TRACE {
                                    let x = first(occupied(q));
                                    let y = first(occupied(q - (x >> 3)));
                                    from = links.len();
                                    links.push(Link {
                                        time: t,
                                        x: tier(x),
                                        y: tier(y),
                                        z: terminal as usize,
                                        tail,
                                    });
                                }
                            }
                            continue;
                        }
                        let mut xs = occupied(q);
                        while xs != 0 {
                            let x = first(xs);
                            xs ^= x;
                            let r = q - (x >> 3);
                            let mut ys = occupied(r) & !(x - 1);
                            while ys != 0 {
                                let y = first(ys);
                                ys ^= y;
                                let s = r - (y >> 3);
                                let mut zs = choices(s, cap);
                                while zs != 0 {
                                    let out = first(zs);
                                    zs ^= out;
                                    let price = c + tier(out) as u32;
                                    if price + (remaining * 2 + n - 2) as u32 + final_extra
                                        >= ans.cost
                                    {
                                        break;
                                    }
                                    put::<TRACE>(
                                        dst,
                                        &mut links,
                                        s + (out >> 3),
                                        price,
                                        Link {
                                            time: t,
                                            x: tier(x),
                                            y: tier(y),
                                            z: tier(out),
                                            tail,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if limits[t][1] != 0 {
                for layer in &mut current[1..] {
                    layer.retain(|&q, _| fits(q, cut[1]));
                }
            }
            ans.states += count;
            ans.peak = ans.peak.max(count);
            if current.iter().all(Layer::is_empty)
                || remaining == 0 && current[2..].iter().all(Layer::is_empty)
            {
                break;
            }
        }
        while from != 0 {
            let link = links[from];
            ans.actions.push(link);
            from = link.tail
        }
        ans.actions.reverse();
        ans
    }
}
