//! A second objective for equal-cost dynamic-programming paths. It is
//! additive so that extending two paths from the same state preserves
//! their ordering. It never enters the primary beam or the lower bound.
use super::{avalanche, Node, Route};

/// Choose among equal-cost paths using the low three bits of the seed.
/// OR this flag into Config.mode for a single solve or a neutral walk.
/// All comparisons on the primary objective retain priority.
pub const VARIED: usize = 1 << 63;

#[inline]
fn copies(x: Route) -> i32 {
    i32::from(x.stage != 0) + i32::from(x.write != 0) + i32::from(x.second != 0) + i32::from(x.fork)
}

pub(super) fn value(node: &Node, products: usize, seed: u64) -> i32 {
    let m = &node.step.action;
    let f = &node.free;
    let space = || 8 * f[1] as i32 + 3 * f[2] as i32 + f[3] as i32;
    let count = || copies(m.x) + copies(m.y) + i32::from(m.hold);
    match seed & 7 {
        0 => space(),
        1 => -space(),
        2 => -count(),
        3 => count(),
        4 => {
            if m.job < products {
                let position = products - node.key.todo.count_ones() as usize - 1;
                m.job.abs_diff(position) as i32
            } else {
                0
            }
        }
        5 => {
            // Make room for a selected more expensive price class.
            let z = 4 + ((seed >> 3) % 12) as usize;
            f[z] as i32
        }
        _ => {
            // Prefer a seeded permutation of product and tail events.
            let event = m.job as u64 | (m.dst as u64) << 8 | (m.prod as u64) << 16;
            let remaining = node.key.todo as u64 | (node.key.tails as u64) << 32;
            (avalanche(event ^ seed ^ remaining.rotate_left(21)) >> 48) as i32
        }
    }
}
