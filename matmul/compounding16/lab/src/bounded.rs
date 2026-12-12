//! Alternate an exact, small-displacement topological sort with local
//! repairs. The displacement bound applies separately on each pass after
//! removing internal copies. An entire sequence can leave the first band.
//! A seed changes only ties in each order solve. A different amount of
//! storage may be free at the same product on the resulting trajectory.
use super::{arm::Trial, subsets::Alternative, turns};
use serde_json::{json, Value};
use sutro16::{flow, sha256, Program};
use sutro_copy_search::Mt;
use sutro_fragment::{
    parity::marginal::frontier::forks::{
        order,
        triple::{loans, shared},
    },
    walk, Trace,
};

const FAST: [[usize; 2]; 6] = [[1, 2], [1, 3], [1, 4], [1, 2], [1, 5], [1, 3]];
const CROSS: [[usize; 2]; 7] = [[2, 3], [1, 4], [1, 2], [2, 4], [1, 3], [1, 5], [2, 3]];

#[derive(Clone, Copy)]
struct Plan {
    pair: [usize; 2],
    opts: order::Options,
    exchanges: usize,
    steps: usize,
    check: bool,
    bias: usize,
}

fn sample(arm: &str, round: usize, len: usize, draw: &mut Mt) -> Plan {
    let mut pair = FAST[draw.below(FAST.len())];
    let mut side = 3 + draw.below(2);
    let mut exchanges = 0;
    let mut steps = 2;
    let mut check = false;
    let mut bias = 0;
    let mut lo = 0;
    let mut hi = usize::MAX;
    let mut skew = 0;
    match arm {
        name if name.starts_with("bounded_shelf_") => {
            pair = [1, 2];
            side = match name {
                "bounded_shelf_repair"
                | "bounded_shelf_detour"
                | "bounded_shelf_cover"
                | "bounded_shelf_retire" => 2,
                "bounded_shelf_pair" => 5,
                "bounded_shelf_late" | "bounded_shelf_trail" => 4,
                _ => 3,
            };
            exchanges = 1 + draw.below(3);
            steps = 1 + draw.below(3);
            check = round % 3 == 0;
            if name == "bounded_shelf_late" {
                lo = len.saturating_sub(2700)
            }
            if name == "bounded_shelf_detour" || name == "bounded_shelf_repair" {
                check = true;
                steps = 4;
            }
            bias = walk::CIRCULATION | walk::FRONTIER;
        }
        name if name.starts_with("bounded_multi_") => {
            pair = [1, 2];
            side = 3;
            exchanges = draw.below(3);
            steps = 1 + draw.below(3);
            bias = walk::CIRCULATION;
            check = round % 3 == 1 || name == "bounded_multi_recheck";
        }
        name if name.starts_with("bounded_jump_") => {
            pair = [1, 2];
            side = 2;
            if name == "bounded_jump_raw" || name == "bounded_jump_hold" {
                pair = CROSS[draw.below(CROSS.len())];
                if name == "bounded_jump_raw" {
                    side = 3;
                }
            } else if name == "bounded_jump_pair" || name == "bounded_jump_free" {
                side = 2 + draw.below(2);
            }
            if matches!(
                name,
                "bounded_jump_delayed" | "bounded_jump_edges" | "bounded_jump_signals"
            ) {
                side = 3 + draw.below(2);
            } else if name == "bounded_jump_handoff" || name == "bounded_jump_sharing" {
                pair = CROSS[draw.below(CROSS.len())];
                side = 3;
            }
            if matches!(
                name,
                "bounded_jump_park"
                    | "bounded_jump_tier3"
                    | "bounded_jump_route"
                    | "bounded_jump_reuse3"
                    | "bounded_jump_reuse4"
                    | "bounded_jump_span"
                    | "bounded_jump_last"
                    | "bounded_jump_extra"
                    | "bounded_jump_parked"
                    | "bounded_jump_source"
                    | "bounded_jump_handover"
                    | "bounded_jump_spare"
            ) {
                side = 3 + draw.below(2);
                if matches!(name, "bounded_jump_parked" | "bounded_jump_extra") {
                    pair = CROSS[draw.below(CROSS.len())];
                    side = 3;
                } else if name == "bounded_jump_handover" {
                    side = 4;
                }
                if name == "bounded_jump_span" {
                    side = 3;
                }
            }
            exchanges = draw.below(3);
            bias = walk::CIRCULATION;
            steps = 1 + draw.below(3);
            check = round % 3 == 1;
        }
        name if name.starts_with("bounded_rank_") => {
            pair = [1, 2];
            side = [3, 4, 4][draw.below(3)];
            steps = 1 + draw.below(2);
            bias = walk::CIRCULATION;
            match name {
                "bounded_rank_pair" => {
                    pair = CROSS[draw.below(CROSS.len())];
                    side = 3;
                    exchanges = 2;
                }
                "bounded_rank_sweep" | "bounded_rank_outer" => {
                    let width = 32 + draw.below(52);
                    let edge = name.ends_with("outer");
                    lo = if !edge {
                        draw.below(len - width)
                    } else if draw.below(2) == 0 {
                        draw.below(1970)
                    } else {
                        len - width - draw.below(1970)
                    };
                    hi = lo + width;
                    side = 5 + draw.below(4);
                    check = true;
                }
                "bounded_rank_width" | "bounded_rank_blend" => {
                    exchanges = 1 + draw.below(2);
                    check = round % 3 == 2;
                }
                "bounded_rank_bridge" | "bounded_rank_hold" | "bounded_rank_bypass" => {
                    side = 3;
                    bias |= walk::FRONTIER | walk::FRONTIER_POOL;
                }
                _ => {}
            }
        }
        name if name.starts_with("bounded_loan") => {
            pair = [1, 2];
            side = 2 + draw.below(2);
            steps = 1;
            bias = walk::CIRCULATION;
            match name {
                "bounded_loan_pair" | "bounded_loan_two" => {
                    side = 2;
                    steps = 0;
                }
                "bounded_loan_ends"
                | "bounded_loan_last"
                | "bounded_loan_window"
                | "bounded_loan_spare" => {
                    let width = 27 + draw.below(69);
                    let region = match name {
                        "bounded_loan_ends" if draw.below(2) == 0 => 0..1600,
                        "bounded_loan_ends" | "bounded_loan_last" => {
                            len.saturating_sub(2050)..len.saturating_sub(142)
                        }
                        _ => 0..len.saturating_sub(156),
                    };
                    lo = region.start + draw.below(region.len().saturating_sub(width).max(1));
                    hi = lo + width;
                    side = 6 + draw.below(5);
                    steps = 1;
                    check = draw.below(3) == 0;
                }
                "bounded_loan_walk" => {
                    steps = 4;
                    exchanges = 2;
                }
                "bounded_loan_frontier" => {
                    steps = 2;
                    bias |= walk::FRONTIER | walk::FRONTIER_JOINT | walk::FRONTIER_POOL;
                }
                _ => {}
            }
        }
        "bounded_flex"
        | "bounded_bridges"
        | "bounded_bypass"
        | "bounded_hold"
        | "bounded_promote"
        | "bounded_complete"
        | "bounded_complete_edges"
        | "bounded_complete_walk"
        | "bounded_complete_sweep"
        | "bounded_complete_recheck"
        | "bounded_complete_deep"
        | "bounded_complete_jump" => {
            pair = [1, [2, 2, 2, 3, 3, 4, 5][draw.below(7)]];
            side = 2 + draw.below(2);
            steps = 1;
            bias = walk::CIRCULATION;
            match arm {
                "bounded_complete_edges" => {
                    let width = 1450 + draw.below(990);
                    if draw.below(2) == 0 {
                        lo = len.saturating_sub(width + 550)
                    } else {
                        hi = width
                    }
                    side = 4;
                    check = true;
                }
                "bounded_complete_walk" => {
                    steps = 4;
                    bias = walk::SMOOTH_MIN
                        | walk::FRONTIER
                        | walk::FRONTIER_POOL
                        | walk::FRONTIER_JOINT;
                }
                "bounded_complete_sweep" => {
                    pair = [1, 2 + round % 4];
                    steps = 0;
                }
                "bounded_complete_recheck" => {
                    check = true;
                    exchanges = 1 + draw.below(3);
                }
                "bounded_complete_deep" => {
                    pair = [1, 2];
                    side = 4 + draw.below(2);
                }
                "bounded_complete_jump" => {
                    pair = [1, 3 + draw.below(5)];
                    side = 2;
                    exchanges = 3;
                }
                _ => {}
            }
        }
        "bounded_sweep" => {
            pair = [[1, 2], [1, 3], [1, 4], [1, 5]][round % 4];
            side = 4;
            steps = 0;
        }
        "bounded_deep" => {
            pair = [1, 2 + draw.below(2)];
            side = 5;
            steps = 1;
        }
        "bounded_walk" => {
            steps = 5;
            bias = walk::SMOOTH_MIN;
        }
        "bounded_ends" | "bounded_outer" => {
            let width = 1450 + draw.below(1260);
            if draw.below(2) == 0 {
                lo = len.saturating_sub(width + 550)
            } else {
                hi = width
            }
            side = if arm == "bounded_ends" { 5 } else { 4 };
            check = true;
            exchanges = if arm == "bounded_outer" { 3 } else { 0 };
            steps = 1;
        }
        "bounded_level" => {
            bias = walk::CIRCULATION;
            steps = 1;
            exchanges = 1 + draw.below(3);
            check = true;
        }
        "bounded_slots" => {
            bias = walk::CIRCULATION | walk::FRONTIER | walk::FRONTIER_POOL | walk::FRONTIER_JOINT;
            pair = if draw.below(3) == 0 { [1, 2] } else { [1, 3] };
            side = 3;
            exchanges = 3;
            steps = 2;
        }
        "bounded_exchange" => {
            exchanges = 2 + draw.below(4);
            steps = 1;
            bias = walk::SMOOTH;
        }
        "bounded_recheck" => {
            steps = 1;
            check = true;
        }
        "bounded_core" => {
            pair = [1, 2];
            side = 4;
            steps = 0;
            check = true;
        }
        "bounded_mix" => {
            pair = CROSS[draw.below(CROSS.len())];
            side = 3;
            exchanges = 2;
        }
        "bounded_skew" => {
            pair = [1, 2 + draw.below(3)];
            side = 4;
            skew = [-2, -1, 1, 2][draw.below(4)];
        }
        "bounded_fork" => {
            bias = walk::FRONTIER | walk::FRONTIER_JOINT | walk::FRONTIER_POOL | walk::SMOOTH_MIN;
            steps = 3;
        }
        _ => {}
    }
    let opts = order::Options {
        lead: (side as i32 + skew) as usize,
        lag: (side as i32 - skew) as usize,
        lo,
        hi,
        seed: 1 + draw.next() as u64,
    };
    Plan {
        pair,
        opts,
        steps,
        check,
        exchanges,
        bias,
    }
}

// Try different sources for the same value while sorting. The
// solver charges every change and can leave the original plan intact.
fn flexibility(name: &str, seed: u64) -> Option<order::Flexibility> {
    let gap = [8, 12, 16][(seed % 3) as usize];
    if let Some(policy) = name.strip_prefix("bounded_rank_") {
        let mut f = order::Flexibility {
            terms: true,
            group_gap: 8,
            redirect_gap: 12,
            tie_mask: 4,
            ..Default::default()
        };
        match policy {
            "shift" => f.group_gap = 0,
            "group" => {
                f.redirect_gap = 0;
                f.group_gap = gap;
                f.tie_mask = 8;
            }
            "blend" => {
                f.group_gap = gap;
                f.redirect_gap = gap;
                f.tie_mask = 12;
            }
            "reach" => {
                f.redirect_gap = 24;
                f.group_gap = 0;
            }
            "width" => {
                f.redirect_size = 1 + ((seed >> 8) % 3) as usize;
                f.redirect_gap = gap;
            }
            "outer" => {
                f.group_gap = gap;
                f.pivot_gap = gap;
                f.redirect_gap = 16;
                f.group_limit = 2;
            }
            "bridge" => {
                f.bridges = true;
                f.tie_mask = 20;
            }
            "hold" => {
                f.hold_gap = gap;
                f.max_tier = 5;
                f.tie_mask = 68;
            }
            "pair" => {
                f.pivot_gap = gap;
                f.group_gap = gap;
            }
            "sweep" => {
                f.redirect_gap = gap;
                f.group_gap = gap;
                f.tie_mask = [4, 8, 12, 16, 128][((seed >> 4) % 5) as usize];
                f.bridges = f.tie_mask == 16;
            }
            "bypass" => {
                f.bridges = true;
                f.bypass = true;
                f.tie_mask = 32;
            }
            "ranks" => {
                f.tie_mask = 128;
                f.raw_swaps = gap;
                f.term_swaps = gap;
            }
            _ => return None,
        }
        return Some(f);
    }
    let full = name.starts_with("bounded_complete");
    let swaps = full || name == "bounded_flex";
    let bridges = full || name == "bounded_bridges" || name == "bounded_bypass";
    let reassign = full || name == "bounded_hold" || name == "bounded_promote";
    if !(swaps || bridges || reassign) {
        return None;
    }
    Some(order::Flexibility {
        terms: true,
        alias_reads: swaps,
        raw_swaps: if swaps { gap } else { 0 },
        term_swaps: if swaps { gap } else { 0 },
        bridges,
        bypass: full || name == "bounded_bypass",
        hold_gap: if reassign { gap } else { 0 },
        max_tier: if reassign && name != "bounded_promote" {
            5
        } else {
            0
        },
        ..Default::default()
    })
}

// A shared slot can hold a product while the two cheapest tiers are
// full. Restrict its lifetime and record the precise eligibility rules.
fn shared(name: &str, seed: u64) -> (loans::Loans, order::Flexibility) {
    let mut coin = Mt::python(seed ^ 87283097);
    let mut resources = loans::Loans {
        seed,
        ..Default::default()
    };
    let mut extra = order::Flexibility {
        terms: true,
        ..Default::default()
    };
    match name {
        "bounded_loan_pair" => {
            resources.width = 2;
            resources.mask = 3;
        }
        "bounded_loan_two" => {
            resources.last = 4;
            resources.mask = 3;
        }
        "bounded_loan_short" => {
            resources.age = 2;
            resources.mask = 17;
        }
        "bounded_loan_sum" => {
            resources.mask = 3;
            resources.age = 7;
        }
        "bounded_loan_raw" => {
            resources.mask = 5;
            resources.age = 5;
        }
        "bounded_loan_promotion" => {
            extra.hold_gap = 8;
            extra.max_tier = 5;
        }
        "bounded_loan_pivot" => {
            extra.pivot_gap = 16;
            resources.first = 3 + coin.below(2);
            resources.mask = coin.below(2);
        }
        "bounded_loan_spare" => {
            extra.pivot_gap = 16;
            resources.first = 4;
            resources.mask = 0;
        }
        "bounded_loan_ends" | "bounded_loan_window" | "bounded_loan_last" => {
            resources.first = if coin.below(3) == 0 { 4 } else { 3 };
            resources.mask = [0, 1, 1, 1, 3, 17][coin.below(6)];
            if coin.below(2) == 0 {
                extra.pivot_gap = 12 + 4 * coin.below(2);
            }
        }
        "bounded_loan_walk" | "bounded_loan_frontier" => {
            resources.first = 3 + coin.below(3);
            resources.mask = [1, 3, 5, 17, 19][coin.below(5)];
            if coin.below(2) == 0 {
                extra.pivot_gap = 12;
            }
        }
        _ => {}
    }
    (resources, extra)
}

// Optimize several separated instruction ranges with one storage
// assignment. Choose targets again after every accepted order.
fn bands(
    t: &Trace<'_>,
    name: &str,
    mut opts: order::Options,
) -> Result<(order::Outcome, Value), String> {
    let mut draw = Mt::python(opts.seed ^ 7410685);
    let mut resources = loans::Loans {
        seed: opts.seed,
        ..Default::default()
    };
    let mut flex = order::Flexibility {
        terms: true,
        ..Default::default()
    };
    let mut sweep = loans::Sweep {
        pad: 1 + draw.below(8),
        width: 28 + draw.below(9),
        limit: 5 + draw.below(6),
        sites: 3,
        gap: 16,
        seed: opts.seed,
    };
    let mut links = order::jumps::Links::default();
    let mut radius = 8 + draw.below(3);
    match name {
        "bounded_loan_bands_swap" => {
            sweep.sites = 1;
            sweep.limit = 6;
            resources.first = 4;
            resources.mask = 0;
            flex.pivot_gap = 16;
            radius = 12 + draw.below(2);
        }
        "bounded_loan_bands_supply" => {
            sweep.sites = 1;
            resources.first = 3 + draw.below(2);
            resources.mask = [0, 1, 3][draw.below(3)];
            flex.pivot_gap = 12 + 4 * draw.below(3);
        }
        "bounded_loan_bands_term" => {
            sweep.sites = 2;
            sweep.limit = 9;
            resources.mask = 1;
            resources.age = [3, 4, 4, 5, 6][draw.below(5)];
        }
        "bounded_loan_bands_copies" => {
            sweep.sites = 4;
            sweep.pad = sweep.width / 2;
            resources.mask = [1, 3, 5, 17][draw.below(4)];
            resources.first = 3 + draw.below(3);
        }
        "bounded_loan_bands_idle" => {
            sweep.sites = 8;
            resources.first = 3 + draw.below(3);
            resources.mask = 0;
            flex.pivot_gap = 16;
        }
        "bounded_loan_bands_many" => {
            sweep.sites = [1, 2, 4, 7, 10, 16][draw.below(6)];
            radius = 6;
            sweep.limit = 28;
            sweep.width = 26;
            flex.pivot_gap = 12;
        }
        "bounded_loan_bands_mix" => {
            sweep.sites = [2, 3, 7, 12, 16][draw.below(5)];
            flex.pivot_gap = 16;
            flex.alias_reads = true;
            resources.first = 3 + draw.below(2);
            resources.mask = [1, 3, 5, 17, 19][draw.below(5)];
        }
        "bounded_loan_bands_edges" => {
            sweep.sites = 19;
            sweep.limit = 120;
            flex.pivot_gap = 16;
            resources.first = 3 + draw.below(2);
        }
        "bounded_loan_bands_short" => {
            radius = 7;
            resources.mask = 17;
            resources.age = 2;
            sweep.width = 19;
            sweep.limit = 19;
        }
        "bounded_loan_bands_two" => {
            radius = 6;
            sweep.limit = 5;
            resources.mask = 3;
            resources.last = 4;
        }
        "bounded_loan_bands_free" => {
            sweep.sites = 16;
            radius = 11;
            resources.mask = 1;
        }
        "bounded_loan_bands_delayed"
        | "bounded_loan_bands_pivot"
        | "bounded_loan_bands_alias"
        | "bounded_loan_bands_share"
        | "bounded_loan_bands_remap"
        | "bounded_loan_bands_multiple" => {
            // Select a few promising neighborhoods. Within them the
            // schedule solver may also reach beyond the ordinary band
            // for operations identified by the same features.
            let (sites, mask, reward) = match name {
                "bounded_loan_bands_delayed" => (32, 4096, 4096),
                "bounded_loan_bands_pivot" => (64, 8192, 2048),
                "bounded_loan_bands_alias" => (128, 16384, 1024 | 4),
                "bounded_loan_bands_share" => (96, 12288, 2048 | 4096),
                "bounded_loan_bands_remap" => (132, 32768, 2048 | 4),
                _ => (224, 28672, 512),
            };
            sweep.sites = sites;
            sweep.limit = 7 + draw.below(5);
            radius = 6 + draw.below(4);
            resources.first = 3 + draw.below(2);
            resources.mask = [1, 3, 20, 23, 31][draw.below(5)];
            resources.age = if resources.mask & 4 != 0 {
                // Raw values can stay resident for hundreds of
                // operations. A small age cutoff would exclude them.
                0
            } else {
                4 + draw.below(4)
            };
            flex.pivot_gap = 16;
            flex.tie_mask = reward;
            if reward & 4 != 0 {
                flex.handoff_gap = 8;
                flex.redirect_gap = 12;
            }
            links.policy = order::jumps::Policy {
                mask: mask | 65536,
                min_gap: radius + 1,
                max_gap: radius + 4 + draw.below(6),
                width: 3 + draw.below(3),
                pad: 0,
                limit: 0,
            };
        }
        "bounded_loan_bands_sum" => {
            sweep.sites = 6;
            resources.mask = 3;
            resources.age = 6;
            flex.term_swaps = 12;
            radius = 7;
        }
        _ => return Err(format!("Unknown band selection {name}")),
    }
    opts.lead = radius;
    opts.lag = radius;
    let mut ranges = resources.bands(t, sweep)?;
    if name == "bounded_loan_bands_edges" {
        ranges.retain(|&[a, b]| a < 1740 || b > 8460);
        ranges.sort_unstable_by_key(|r| (r[0] as u64 ^ opts.seed).wrapping_mul(0x9e3779b97f4a7c15));
        ranges.truncate(9);
        ranges.sort_unstable();
    }
    let targeted = !ranges.is_empty();
    if !targeted {
        sweep.sites = 16;
        ranges = resources.bands(t, sweep)?;
        if ranges.is_empty() {
            return Err("No product windows found".into());
        }
    }
    let x = loans::reorder_linked(t, resources, opts, flex, &ranges, links)?;
    let detail = json!({"first":resources.first,"last":resources.last,"mask":resources.mask,"age":resources.age,
        "width":resources.width,"pivot":flex.pivot_gap,"sites":sweep.sites,"pad":sweep.pad,
        "targeted":targeted,"radius":radius,"ranges":ranges});
    Ok((x, detail))
}

// Recompute the ordinary displacement problem with explicit additional
// legal positions for a sparse set of operations. Charge a tie reward only
// after minimizing the actual read cost. The unedited order stays feasible.
fn jumps(
    t: &Trace<'_>,
    mode: &str,
    pair: [usize; 2],
    opts: order::Options,
) -> Result<(order::Outcome, Value), String> {
    let mut coin = Mt::python(opts.seed ^ 914772);
    let mut f = order::Flexibility {
        terms: true,
        tie_mask: 512,
        ..Default::default()
    };
    let mut p = order::jumps::Policy {
        mask: 128,
        min_gap: 3 + coin.below(8),
        max_gap: [24, 36, 48, 64, 96][coin.below(5)],
        width: 2,
        pad: 0,
        limit: 110 + coin.below(100),
    };
    match mode {
        "raw" => {
            f.raw_hold_gap = 12 + coin.below(6);
            f.max_tier = 5;
            f.tie_mask = 64;
            p.mask = 0;
        }
        "sweep" => {
            p.width = 1 + coin.below(3);
            p.max_gap = 18 + coin.below(48);
        }
        "term" => {
            p.mask = 256;
            p.width = 1 + coin.below(2);
            p.max_gap = 22 + coin.below(23);
        }
        "pair" => {
            p.mask = 64 + [1, 2, 8, 16, 32][coin.below(5)];
            p.min_gap = 14;
            p.max_gap = 68 + coin.below(96);
            p.width = 1 + coin.below(2);
        }
        "match" => {
            p.mask = 80;
            p.min_gap = 16;
            p.max_gap = 96;
            f.redirect_gap = 12;
            f.tie_mask |= 4;
        }
        "retire" => {
            p.mask = 1024 + 128;
            p.width = 3;
        }
        "later" => {
            p.mask = 2048 + 128;
            p.width = 3;
        }
        "hold" => {
            f.raw_hold_gap = 16;
            f.max_tier = 5;
            f.tie_mask |= 64;
        }
        "joint" => {
            p.mask = 128 + 256;
            f.pivot_gap = 16;
            f.redirect_gap = 12;
            f.tie_mask |= 4;
        }
        "bridge" => {
            p.mask = 128;
            f.bridges = true;
            f.bypass = true;
            f.tie_mask |= 48;
        }
        "new" => {
            p.mask = 128 + 256;
            p.max_gap = 20 + coin.below(44);
            p.width = 3;
        }
        "free" => {
            p.mask = 128 + 256 + 512;
            p.min_gap = 5;
            p.width = 1;
            p.max_gap = 62 + coin.below(104);
        }
        "delayed" | "edges" | "alias" | "handoff" | "signals" | "sharing" => {
            (p.mask, f.tie_mask) = match mode {
                "delayed" => (4096, 4096),
                "edges" => (8192, 2048),
                "alias" => (16384, 1024 | 4),
                "handoff" => (0, 4),
                "signals" => (12288, 2048 | 4096),
                _ => (32768, 2048 | 1024 | 4),
            };
            p.min_gap = opts.lead + 1;
            p.max_gap = 11 + coin.below(11);
            p.width = 3 + coin.below(3);
            p.limit = 0;
            f.pivot_gap = 16;
            if matches!(mode, "alias" | "handoff" | "sharing") {
                f.handoff_gap = 6 + coin.below(5);
                f.redirect_gap = 12;
                f.group_gap = 8;
            }
        }
        "park" | "tier3" | "route" | "reuse3" | "reuse4" | "span" | "last" | "extra" | "parked"
        | "source" | "handover" | "spare" => {
            // Reserve a small number of new carrier windows, then decide
            // whether a transfer pays for itself at each selected product.
            let (cover, shift, reward) = match mode {
                "park" => (223, 12288, 16384),
                "tier3" => (3392 | 512, 131072, 18432),
                "route" => (3392, 393216 | 1048576, 18432),
                "reuse3" => (3392, 393216, 18432),
                "reuse4" => (3392, 262144, 16384),
                "span" => (3392, 393216 | 2097152, 16384),
                "last" => (223 | 512, 131072 | 1048576, 16384 | 4096),
                "extra" => (3392, 917504 | 4194304, 18432),
                "parked" => (320 | 2048, 8192 | 16384, 16384),
                "source" => (31, 16384, 16384),
                "handover" => (31, 12288, 16384 | 4096),
                _ => (223, 28672, 16384 | 1024 | 8),
            };
            let direct = shift & (131072 | 262144 | 524288) != 0;
            p.mask = shift;
            p.min_gap = opts.lead + 1;
            p.max_gap = if direct {
                24 + coin.below(19)
            } else {
                12 + coin.below(9)
            };
            p.pad = usize::from(direct);
            p.width = if mode == "span" {
                2
            } else {
                3 + usize::from(!direct) * coin.below(2)
            };
            p.limit = 0;
            f.cover = order::Cover {
                gap: p.max_gap,
                width: 2,
                mask: cover,
            };
            if !direct || mode == "last" {
                f.group_gap = 8;
            }
            f.tie_mask = reward;
        }
        _ => return Err(format!("Unknown sparse placement {mode}")),
    }
    let links = order::jumps::Links {
        extra: &[],
        policy: p,
    };
    let bands = [[opts.lo, opts.hi]];
    let outcome = order::reorder_linked(t, pair, opts, f, &bands, links)?;
    Ok((
        outcome,
        json!({"mask":p.mask,"min_gap":p.min_gap,"max_gap":p.max_gap,
        "width":p.width,"limit":p.limit,"reward":f.tie_mask,"raw_hold":f.raw_hold_gap,"cover":f.cover.mask}),
    ))
}

// Price all eligible exterior placements for one borrowed slot, charging
// every transfer. Short groups can also change the ownership of a sum
// or have a product skip a copy during the same schedule solve.
fn multiple(
    t: &Trace<'_>,
    mode: &str,
    mut opts: order::Options,
) -> Result<(order::Outcome, Value), String> {
    let mut draw = Mt::python(opts.seed ^ 7568821);
    let mut shared = shared::Shared {
        tiers: &[3, 4],
        first: 0,
        mask: 7,
        age: 4,
        seed: opts.seed,
    };
    let mut flex = order::Flexibility {
        terms: true,
        pivot_gap: 16,
        tie_mask: 3072,
        ..Default::default()
    };
    let mut jumps = order::jumps::Policy {
        mask: 12288,
        min_gap: 5,
        max_gap: 11 + draw.below(5),
        width: 3 + draw.below(3),
        pad: 0,
        limit: 0,
    };
    let mut sample = loans::Sweep {
        pad: 1 + draw.below(5),
        width: 27 + draw.below(10),
        limit: 6 + draw.below(5),
        sites: 224,
        gap: 16,
        seed: opts.seed,
    };
    let mut radius = 3;
    let mut local = true;
    match mode {
        "free" => {
            local = false;
            shared.tiers = &[3, 4, 5];
        }
        "sum" => {
            local = false;
            flex.tie_mask |= 8;
            jumps.mask = 28672;
        }
        "reuse" => {
            local = false;
            shared.tiers = &[3, 4, 6];
            flex.share_gap = 4;
            flex.tie_mask = 8192;
        }
        "move" => {
            shared.tiers = &[3, 4, 5, 6];
            shared.mask = 0;
            sample.sites = 72;
            radius = 8;
        }
        "pair" => {
            shared.first = 3;
            shared.tiers = &[4, 5, 6];
            shared.mask = 1;
            sample.sites = 96;
            radius = 6;
        }
        "edges" => {
            shared.mask = 23;
            shared.age = 0;
            sample.sites = 128;
            flex.share_gap = 5;
            flex.tie_mask = 8192;
            radius = 7;
        }
        "gaps" => {
            sample.sites = 32;
            flex.tie_mask = 8 | 4096;
            jumps.mask = 4096;
            radius = 7;
        }
        "raw" => {
            shared.mask = [20, 23, 31][draw.below(3)];
            shared.age = 0;
            shared.tiers = &[3, 4, 5];
            sample.sites = 132;
            radius = 8;
        }
        "select" | "skip" => {
            local = mode == "select";
            radius = if local { 7 } else { 3 };
            flex.pivot_gap = 0;
            flex.cover = order::Cover {
                gap: 8 + draw.below(12),
                width: 2,
                mask: 7,
            };
            sample.sites = 132;
            jumps.mask = 16384 | 8192;
        }
        "swap" => {
            shared.first = 3;
            shared.tiers = &[4, 5];
            sample.sites = 96;
            radius = 6;
            flex.tie_mask = 8 | 512;
        }
        "recheck" => {
            shared.tiers = &[3, 5, 6];
            sample.sites = 160;
            radius = 7;
            flex.redirect_gap = 12;
            flex.tie_mask = 4 | 8 | 512;
        }
        _ => return Err(format!("Unknown shared tier policy {mode}")),
    }
    opts.lead = radius;
    opts.lag = radius;
    jumps.min_gap = radius + 1;
    if matches!(mode, "sum" | "gaps" | "swap" | "recheck") {
        flex.sum_groups = order::SumGroups {
            min_gap: 8,
            max_gap: 32 + draw.below(49),
            size: 2 + draw.below(2),
            width: 3,
        };
        flex.group_limit = 2;
    }
    let ranges = if local {
        jumps.mask |= 65536;
        let mut r = shared.bands(t, sample)?;
        if r.is_empty() {
            sample.sites = 16;
            r = shared.bands(t, sample)?
        }
        if r.is_empty() {
            return Err("No eligible operations".into());
        }
        r
    } else {
        vec![[opts.lo, opts.hi]]
    };
    let links = order::jumps::Links {
        extra: &[],
        policy: jumps,
    };
    let x = shared::reorder_linked(t, shared, opts, flex, &ranges, links)?;
    let detail = json!({"tiers":shared.tiers,"first":shared.first,"age":shared.age,"mask":shared.mask,
        "radius":radius,"ranges":ranges,"jump":jumps.mask,"group":flex.sum_groups.max_gap,
        "share":flex.share_gap,"cover":flex.cover.gap,"reward":flex.tie_mask});
    Ok((x, detail))
}

/// Assign several non-mobile tiers jointly with the mobile pair.
/// A small change in cost is allowed only on the two explicit detours.
/// Their proposed order has to recover that cost during local repair.
fn exterior(
    t: &Trace<'_>,
    mode: &str,
    pair: [usize; 2],
    opts: order::Options,
) -> Result<(order::Outcome, Value, usize), String> {
    let mut draw = Mt::python(opts.seed ^ 826143);
    let mut f = order::Flexibility {
        terms: true,
        tie_mask: 280576,
        exterior: order::Exterior {
            tiers: [3, 6],
            width: 2,
            mask: 455,
            sample: 3,
        },
        ..Default::default()
    };
    let mut bands = vec![[opts.lo, opts.hi]];
    let mut trail = 0usize;
    match mode {
        "broad" => {}
        "source" => {
            f.exterior.mask = 257;
            f.exterior.sample = 1;
            f.exterior.tiers = [3, 5 + draw.below(3)];
        }
        "sum" => {
            f.exterior.tiers = [4, 6 + draw.below(2)];
            f.exterior.mask = 260;
            f.exterior.sample = 2;
            f.tie_mask = 262400;
        }
        "retire" => {
            f.exterior.tiers = [3, 4 + draw.below(2)];
            f.exterior.mask = 7;
            f.exterior.sample = 2;
            f.tie_mask = 262400;
            f.cover = order::Cover {
                gap: 36,
                width: 2,
                mask: 3392,
            };
        }
        "out" => {
            f.exterior.tiers = [5 + draw.below(2), 7 + draw.below(3)];
            f.exterior.mask = 1540;
            f.exterior.sample = 1;
            f.exterior.width = 1;
        }
        "trail" | "late" | "pair" => {
            f.exterior.tiers = if mode == "pair" {
                [4, 5]
            } else {
                [3, 5 + draw.below(2)]
            };
            f.exterior.mask = 455;
            f.exterior.sample = 1;
            f.local_terms = true;
            f.terms = false;
            f.tie_mask = 262400;
            trail = if mode == "pair" {
                12
            } else {
                6 + draw.below(8)
            };
            let cuts = order::CopyBands {
                radius: 3 + draw.below(3),
                mask: [1, 3, 7][draw.below(3)],
                trail,
                limit: if mode == "pair" {
                    12
                } else {
                    30 + draw.below(35)
                },
            };
            bands = f.exterior.copy_bands(t, pair, opts, cuts)?;
            if bands.is_empty() {
                bands.push([opts.lo, opts.hi.min(opts.lo + 12)]);
            }
        }
        "cover" => {
            f.exterior.mask = 273;
            f.exterior.sample = 1;
            f.exterior.width = 3;
            f.cover = order::Cover {
                gap: 48,
                width: 3,
                mask: 3392,
            };
        }
        "repair" | "detour" => {
            f.exterior.tiers = [3, 4 + draw.below(2)];
            f.exterior.mask = 7;
            f.exterior.sample = 3;
            f.tie_mask = if mode == "repair" { 262400 } else { 280576 };
            f.order_slack = if mode == "repair" { 2 } else { 1 };
        }
        "term" => {
            f.exterior.mask = 6;
            f.exterior.tiers = [3, 4 + draw.below(2)];
            f.exterior.sample = 2;
            f.tie_mask = 262400;
            f.term_swaps = 12;
        }
        _ => return Err(format!("unknown exterior choice {mode}")),
    }
    let out = order::reorder_bands(t, pair, opts, f, &bands)?;
    let detail = json!({"tiers":f.exterior.tiers,"width":f.exterior.width,"sample":f.exterior.sample,"mask":f.exterior.mask,"trail":trail,"ranges":bands.len(),"cover":f.cover.mask,"allowance":f.order_slack,"reward":f.tie_mask,"exterior":out.counts.reassigned});
    Ok((out, detail, f.order_slack))
}

pub fn propose(name: &str, old: &Program, seed: u64, size: usize) -> Result<Trial, String> {
    let regroup = name.starts_with("bounded_sum");
    let policy = name.replacen("bounded_sum", "bounded", 1);
    let name = policy.as_str();
    let mut rng = Mt::python(seed ^ 8038837);
    let rounds = (size / 62).clamp(1, 55);
    let mut p = old.clone();
    let before = old.verify()?;
    let mut log = vec![];
    let mut transitions = 0;
    let mut moved = 0;
    let mut probes = 0;
    let mut signal = "tie";
    for i in 0..rounds {
        let c = sample(name, i, p.ops.len(), &mut rng);
        let mut opts = c.opts;
        let solve = if regroup {
            order::reorder_terms
        } else {
            order::reorder
        };
        let t = Trace::new(&p)?;
        let mut allocation = Value::Null;
        let mut slack = 0;
        let x = if let Some(mode) = name.strip_prefix("bounded_shelf_") {
            let (x, s, allow) = exterior(&t, mode, c.pair, opts)?;
            slack = allow;
            allocation = s;
            x
        } else if let Some(mode) = name.strip_prefix("bounded_multi_") {
            let (x, s) = multiple(&t, mode, opts)?;
            opts.lead = s["radius"].as_u64().unwrap() as usize;
            opts.lag = opts.lead;
            allocation = s;
            x
        } else if let Some(policy) = name.strip_prefix("bounded_jump_") {
            let (x, s) = jumps(&t, policy, c.pair, opts)?;
            allocation = s;
            x
        } else if name.starts_with("bounded_loan_bands_") {
            let (x, s) = bands(&t, name, opts)?;
            opts.lead = s["radius"].as_u64().unwrap() as usize;
            opts.lag = opts.lead;
            allocation = s;
            x
        } else if name.starts_with("bounded_loan") {
            let (s, f) = shared(name, opts.seed);
            allocation = json!({"first":s.first,"last":s.last,"age":s.age,"mask":s.mask,"width":s.width,"pivot":f.pivot_gap,"hold":f.hold_gap});
            loans::reorder(&t, s, opts, f)?
        } else if let Some(f) = flexibility(name, opts.seed) {
            if f.tie_mask != 0 {
                allocation = json!({"reward":f.tie_mask, "group":f.group_gap, "redirect":f.redirect_gap,
                    "products":f.redirect_size,"pivot":f.pivot_gap});
            }
            order::reorder_with(&t, c.pair, opts, f)?
        } else {
            solve(&t, c.pair, opts)?
        };
        let mut counters = x.counts.json();
        if !allocation.is_null() {
            counters["shared"] = allocation;
        }
        moved += x.changes.len();
        transitions += x.counts.transitions;
        let some = x.assignment.program;
        let a = some.verify()?;
        if a != x.counts.score || a > before + slack {
            return Err("Invalid displacement assignment".into());
        }
        let mut b = some.clone();
        let mut count = 0;
        for _ in 0..c.exchanges {
            let z = 1 + rng.below(7);
            let w = z + 1 + rng.below(3);
            count += flow::pooled::assign(&mut b, z, w, rng.next() as u64, 1 + rng.below(2))?;
        }
        let reallocated = b.score();
        let adjustment = flow::improve(&mut b, 1, 31, 2)?;
        let cost = b.verify()?;
        if cost + adjustment.savings != reallocated || reallocated > a {
            return Err("Invalid tier exchange after reorder".into());
        }
        let next_seed = seed ^ (rng.next() as u64);
        let mut q = b.clone();
        let mut cfg = turns::settings(next_seed, c.steps.max(1));
        cfg.mask |= c.bias;
        let mut steps = 0;
        let mut checked = Value::Null;
        if a < before {
            signal = "order"
        } else if cost < before {
            signal = "assignment"
        }
        if cost >= before && c.steps > 0 {
            let (y, report) = walk::search(&b, cfg)?;
            q = y;
            steps = report["steps"].as_u64().ok_or("Missing walk count")? as usize;
            if q.score() < cost {
                signal = "walk";
            }
        }
        if q.score() >= before && c.check {
            let g = [Alternative {
                pass: i + 1,
                original: &p,
                some,
                priced: b,
                after: &q,
            }];
            let strategy = if matches!(name, "bounded_outer" | "bounded_complete_edges") {
                "turns_edges"
            } else {
                "sets_all"
            };
            let (y, report) = turns::Trajectory::alternatives(&g, &q)?.run(cfg, strategy)?;
            probes += report["probes"].as_u64().unwrap_or(0) as usize;
            checked = report;
            q = y;
            if q.score() < cost {
                signal = "recheck";
            }
        }
        let end = q.verify()?;
        if end > cost {
            return Err("A bounded walk lost a cheaper program".into());
        }
        if end < before {
            counters["start"] = json!(sha256(&p.emit()?));
            counters["changes"] = json!(&x.changes);
        }
        log.push(json!({"pair":c.pair,"seed":opts.seed,"lo":opts.lo,"hi":opts.hi.min(p.ops.len()),
          "lead":opts.lead,"lag":opts.lag,"moved":x.changes.len(),"search":counters,
          "assigned":count,"after_order":a,"after_flow":cost,"steps":steps,"end":end,"recheck":checked}));
        if end > before {
            if slack == 0 {
                return Err("Unexpected positive order change".into());
            }
            signal = "restored";
            continue;
        }
        p = q;
        if end < before {
            break;
        }
    }
    p.addresses()?;
    let saving = before - p.score();
    let note=format!("Checked {transitions} legal transitions across {} order solves, {moved} changed positions and {probes} extra windows. Saved {saving} at seed {seed}.",log.len());
    Ok(Trial {
        child: p,
        note,
        stats: json!({"steps":log.len(),"regroup":regroup,"passes":log,"transitions":transitions,"moves":moved,"probes":probes,"signal":signal,"saving":saving}),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeatable_ranges() {
        for arm in [
            "bounded",
            "bounded_ends",
            "bounded_sweep",
            "bounded_walk",
            "bounded_deep",
            "bounded_level",
            "bounded_slots",
            "bounded_exchange",
            "bounded_recheck",
            "bounded_mix",
            "bounded_skew",
            "bounded_fork",
            "bounded_core",
            "bounded_outer",
            "bounded_flex",
            "bounded_bridges",
            "bounded_bypass",
            "bounded_hold",
            "bounded_promote",
            "bounded_complete",
            "bounded_complete_edges",
            "bounded_complete_sweep",
            "bounded_complete_walk",
            "bounded_complete_recheck",
            "bounded_complete_deep",
            "bounded_complete_jump",
            "bounded_loan",
            "bounded_loan_pair",
            "bounded_loan_short",
            "bounded_loan_sum",
            "bounded_loan_raw",
            "bounded_loan_ends",
            "bounded_loan_last",
            "bounded_loan_window",
            "bounded_loan_pivot",
            "bounded_loan_spare",
            "bounded_loan_promotion",
            "bounded_loan_two",
            "bounded_loan_walk",
            "bounded_loan_frontier",
            "bounded_loan_bands_swap",
            "bounded_loan_bands_supply",
            "bounded_loan_bands_term",
            "bounded_loan_bands_copies",
            "bounded_loan_bands_idle",
            "bounded_loan_bands_many",
            "bounded_loan_bands_edges",
            "bounded_loan_bands_short",
            "bounded_loan_bands_mix",
            "bounded_loan_bands_two",
            "bounded_loan_bands_free",
            "bounded_loan_bands_sum",
        ] {
            let mut rng = Mt::python(189);
            let mut alt = Mt::python(189);
            for j in 0..30 {
                let c = sample(arm, j, 10485, &mut rng);
                let d = sample(arm, j, 10485, &mut alt);
                assert!(c.pair[0] < c.pair[1]);
                assert_eq!(c.pair, d.pair);
                assert_eq!(c.opts.seed, d.opts.seed);
                assert!(
                    c.opts.lead + c.opts.lag
                        <= if arm.starts_with("bounded_loan") {
                            20
                        } else {
                            10
                        }
                );
                assert!(c.opts.lo < c.opts.hi);
                assert!(c.opts.seed > 0);
            }
        }
    }
}
