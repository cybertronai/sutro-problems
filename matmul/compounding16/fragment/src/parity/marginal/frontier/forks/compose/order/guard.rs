//! Cheap rejection of impossible starts for the ordinary dense solve.
//! The full transition still validates all surviving choices.
use super::{sources, Flexibility, Inventory, Node, Trace, N, T, UNSET};

pub(super) struct Guard {
    /// Bit 63 - d denotes a required instruction d positions earlier.
    preceding: u64,
    /// A necessary first canonical token, even for a two-input add.
    token: usize,
    /// Zero if some operand could free the destination. T for the pool.
    target: usize,
}

impl Guard {
    pub fn build(
        t: &Trace<'_>,
        inv: &Inventory,
        mobile: &[bool; T],
        f: Flexibility,
        sparse: bool,
    ) -> Vec<Self> {
        // Any rule that can change dependencies or fixed placement must
        // run its usual checks. Sparse clocks use nonconsecutive bits.
        if sparse
            || f.term_swaps != 0
            || f.raw_swaps != 0
            || f.handoff_gap != 0
            || f.share_gap != 0
            || f.cover.gap != 0
            || f.alias_reads
            || f.bridges
            || f.bypass
            || f.hold_gap != 0
            || f.raw_hold_gap != 0
            || f.pivot_gap != 0
            || f.redirect_gap != 0
            || f.group_gap != 0
            || f.sum_groups.max_gap != 0
            || f.exterior.width != 0
        {
            return vec![];
        }
        let tier = |v: usize| {
            let z = t.p.tiers[v];
            if mobile[z] {
                T
            } else {
                z
            }
        };
        let mut guards = Vec::with_capacity(t.p.ops.len());
        for (i, &op) in t.p.ops.iter().enumerate() {
            let at = N + i;
            let mut gate = Self {
                preceding: 0,
                token: UNSET,
                target: tier(at),
            };
            for v in sources(op) {
                if tier(v) == gate.target {
                    gate.target = 0;
                }
                if inv.contains(v) {
                    let output = (t.tags[v] >> 16) as usize;
                    gate.token = inv.sample(output).expect("mobile token family");
                } else if v >= N && at - v < 64 {
                    gate.preceding |= 1 << (63 - (at - v));
                }
            }
            guards.push(gate);
        }
        guards
    }

    #[inline]
    pub fn blocks(&self, choice: usize, bits: u64, state: &Node, cap: usize) -> bool {
        // The sliding mask starts at position at - lag. After shifting,
        // dependencies earlier than its start vanish, already executed.
        self.preceding >> (63 - choice) & !bits != 0
            || self.target != 0
                && if self.target == T {
                    state.row.live.len() == cap
                } else {
                    state.free[self.target] == 0
                }
            || self.token != UNSET && !state.row.live.contains(&self.token)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Row;
    use super::*;

    fn state() -> Node {
        Node {
            row: Row {
                live: vec![5],
                raw: 0,
                prices: vec![],
                path: vec![],
            },
            free: [1; T],
        }
    }

    #[test]
    fn predecessors_leave_the_window_exactly_at_its_left_edge() {
        let s = state();
        let g = Guard {
            preceding: (1 << 62) | (1 << 1),
            token: UNSET,
            target: 0,
        };
        // At offset zero every predecessor is forced complete. At offset
        // 62 a predecessor at distance 62 is still in the active set.
        assert!(!g.blocks(0, 0, &s, 4));
        for offset in 1..=62 {
            let recent = 1u64 << (offset - 1);
            assert!(g.blocks(offset, 0, &s, 4));
            assert_eq!(g.blocks(offset, recent, &s, 4), offset == 62);
            assert!(!g.blocks(offset, recent | 1, &s, 4));
        }
    }

    #[test]
    fn a_token_and_space_must_both_be_available() {
        let mut s = state();
        let mut g = Guard {
            preceding: 0,
            token: 5,
            target: T,
        };
        assert!(!g.blocks(0, 0, &s, 2));
        assert!(g.blocks(0, 0, &s, 1));
        g.target = 3;
        assert!(!g.blocks(0, 0, &s, 1));
        s.free[3] = 0;
        assert!(g.blocks(0, 0, &s, 1));
        g.target = 0;
        assert!(!g.blocks(0, 0, &s, 1));
        s.row.live.clear();
        assert!(g.blocks(0, 0, &s, 1));
    }
}
