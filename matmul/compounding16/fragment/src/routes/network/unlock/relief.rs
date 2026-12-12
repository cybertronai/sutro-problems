//! Given an overdrawn cut at tier z, find short time intervals around
//! that cut on which displacement into another tier can release a slot.
//! The arc closing each path is virtual. Its exact resulting deficits
//! are reconstructed after composing all changes, including shared tiers.
use super::{Graph, Search, Trace};
use crate::{routes::unlock::Options, NIL};

pub(in crate::routes) struct Relief {
    g: Graph,
    tree: Search,
}
impl Relief {
    pub(in crate::routes) fn new(g: Graph) -> Self {
        Self {
            tree: Search::new(g.time.len()),
            g,
        }
    }
    pub(in crate::routes) fn tiers(&self) -> [usize; 2] {
        [self.g.lo, self.g.hi]
    }
    pub(in crate::routes) fn paths(
        &mut self,
        t: &Trace<'_>,
        cut: usize,
        z: usize,
        c: Options,
        out: &mut Vec<Vec<(usize, usize)>>,
    ) -> usize {
        let g = &self.g;
        let reverse = g.hi == z;
        let middle = g.time.partition_point(|&v| v <= cut) - 1;
        let mut visited = 0;
        for i in ((middle + 1).saturating_sub(c.hops)..=middle).rev() {
            if g.time[middle + 1] - g.time[i] > c.length {
                break;
            }
            if reverse {
                self.tree.from::<true>(g, i, c.budget, i32::MAX / 4);
            } else {
                self.tree.from::<false>(g, i, c.budget, i32::MAX / 4);
            }
            visited += self.tree.closed.len();
            for j in middle + 1..=(i + c.hops).min(g.time.len() - 1) {
                if g.time[j] - g.time[i] > c.length {
                    break;
                }
                if self.tree.dist[j] == i32::MAX {
                    continue;
                }
                let mut v = j;
                let mut flips = vec![];
                let mut change = 0i32;
                while v != i {
                    let e = g.arcs[self.tree.prev[v]];
                    if e.id != NIL {
                        let (s, q, _) = t.live[e.id];
                        let old = t.p.tiers[e.id];
                        if s <= cut && cut < q {
                            change += if old == z { 1 } else { -1 }
                        }
                        flips.push((e.id, g.lo + g.hi - old));
                    }
                    v = if reverse { e.v } else { e.u };
                }
                if change > 0 {
                    flips.sort_unstable();
                    out.push(flips);
                }
            }
        }
        visited
    }
}
