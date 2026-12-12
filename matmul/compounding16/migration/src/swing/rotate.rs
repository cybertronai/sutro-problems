//! An add consumed by another add gives two alternatives for the first
//! pair of summands. One summand may be created after the old first add,
//! so the scheduler must discover a new topological order.
use super::{Motion, Settings, Trace, N};
use sutro16::{Code, Op};
use sutro_copy_search::Mt;

#[derive(Clone, Copy, Debug)]
pub(super) struct Rotate {
    pub early: usize,
    pub late: usize,
    pub bring: usize,
    pub send: usize,
}
impl Rotate {
    pub fn edit(self, i: usize, op: &mut Op) {
        let (old, new) = if i == self.early {
            (self.send, self.bring)
        } else if i == self.late {
            (self.bring, self.send)
        } else {
            return;
        };
        if op.a == old {
            op.a = new;
        } else {
            debug_assert_eq!(op.b, old);
            op.b = new;
        }
    }
}

pub(super) fn candidates(
    t: &Trace<'_>,
    s: &Settings,
    products: &[usize],
    sites: &[usize],
    rng: &mut Mt,
) -> Vec<Motion> {
    if s.pin == 0 || s.flex == 0 {
        return vec![];
    }
    let mut list = vec![];
    for (early, op) in t.p.ops.iter().enumerate() {
        if op.code != Code::Add {
            continue;
        }
        let late = t.life[early + N].1 - 1;
        if late >= t.p.ops.len() || late - early >= 32 {
            continue;
        }
        let consumer = t.p.ops[late];
        if consumer.code != Code::Add {
            continue;
        }
        let bring = if consumer.a == early + N {
            consumer.b
        } else {
            consumer.a
        };
        let rank = products.partition_point(|&i| i < early);
        let near = sites.iter().map(|&r| r.abs_diff(rank)).min().unwrap_or(0);
        for send in [op.a, op.b] {
            let rotate = Rotate {
                early,
                late,
                bring,
                send,
            };
            list.push((
                (near, rng.seed32()),
                Motion {
                    rank,
                    at: early,
                    width: 0,
                    by: 0,
                    pinned: None,
                    feed: None,
                    tail: None,
                    rotate: Some(rotate),
                    route: None,
                    stage: false,
                    excise: None,
                },
            ));
        }
    }
    list.sort_unstable_by_key(|x| x.0);
    list.into_iter().take(s.count).map(|x| x.1).collect()
}
