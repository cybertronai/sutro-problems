//! An optional relaxation proposes orders with every selected pair of
//! storage tiers represented by its low or high endpoint. The proposals
//! need fresh physical prices and cannot be submitted directly.
use super::{search_inner, Config, Engine, Index, Results, Z};
pub fn search(t: &Index<'_>, e: &mut Engine, c: &Config, target: i32) -> Results {
    let rescue = c.chunks.rescue;
    if rescue == 0 {
        return search_inner(t, None, e, c, target);
    }
    if rescue == 1 {
        return search_inner(t, Some(t), e, c, target);
    }
    let mut p = t.p.clone();
    let mut free = t.free.clone();
    let mut map: [usize; Z] = std::array::from_fn(|z| z);
    for (a, b) in c.loan.pairs() {
        let (use_tier, empty) = if rescue == 2 { (a, b) } else { (b, a) };
        map[empty] = use_tier;
        for row in &mut free {
            row[use_tier] += row[empty];
            row[empty] = 0;
        }
    }
    for z in &mut p.tiers {
        *z = map[*z];
    }
    let relaxed = Index {
        p: &p,
        free,
        tags: t.tags.clone(),
        rank: t.rank.clone(),
        lives: t.lives.clone(),
    };
    search_inner(&relaxed, Some(t), e, c, target)
}
