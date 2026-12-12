//! Free tiers after each original operation. Removing a raw name gives
//! back all of its original intervals. New transfers may use a gap
//! immediately before any operation, including a removed copy slot.
use super::{N, TIERS};
use sutro16::{Code, Program};

#[derive(Default, Clone)]
pub(super) struct Input {
    pub cost: u32,
    pub intervals: Vec<(usize, usize, u32)>,
    pub reads: Vec<usize>,
}
pub(super) struct Index<'a> {
    pub p: &'a Program,
    pub tags: Vec<u32>,
    pub free: Vec<u32>,
    pub room: Vec<[u8; TIERS]>,
    pub inputs: Vec<Input>,
}

impl<'a> Index<'a> {
    /// Tier zero is a sentinel. An extra tier just beyond the largest
    /// existing tier suffices as an uncongested fallback for this search.
    pub fn new(p: &'a Program, removed: &[usize]) -> Result<Self, String> {
        let tags = p.tags()?;
        let high = p.tiers.iter().max().copied().unwrap() + 1;
        if high >= TIERS || removed.iter().any(|&r| r >= N) {
            return Err(
                "Physical relay search needs valid raw names and original tiers up to 30".into(),
            );
        }
        let mut delta = vec![[0i32; TIERS]; p.ops.len() + 2];
        let mut inputs = vec![Input::default(); N];
        for (i, (a, b, w)) in p.lives().into_iter().enumerate() {
            let z = p.tiers[i];
            let external = !removed.iter().any(|&r| tags[i] == tags[r]);
            if external {
                delta[a][z] += 1;
                delta[b][z] -= 1;
            }
            if tags[i] >> 31 != 0 {
                let x = &mut inputs[tags[i] as usize & 511];
                if external {
                    x.intervals.push((a, b, 1 << z))
                }
                x.cost += (z * w) as u32;
            }
        }
        for (i, op) in p.ops.iter().enumerate() {
            if op.code == Code::Mul {
                for x in [op.a, op.b] {
                    inputs[tags[x] as usize & 511].reads.push(i + 1)
                }
            }
        }
        if inputs.iter().any(|x| x.reads.len() != 16) {
            return Err("Expected exactly sixteen product reads per input".into());
        }
        let mut count = [0i32; TIERS];
        let mut free = Vec::with_capacity(delta.len());
        let mut room = Vec::with_capacity(delta.len());
        for changes in delta {
            let mut one = 0;
            let mut available = [0; TIERS];
            for z in 1..=high {
                count[z] += changes[z];
                let cap = (2 * z - 1) as i32;
                if !(0..=cap).contains(&count[z]) {
                    return Err(format!("Excess exterior occupancy in tier {z}"));
                }
                if count[z] < cap {
                    one |= 1 << z;
                }
                available[z] = (cap - count[z]) as u8;
            }
            free.push(one);
            room.push(available);
        }
        Ok(Self {
            p,
            tags,
            free,
            room,
            inputs,
        })
    }
}
