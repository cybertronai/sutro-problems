//! One proposal per expansion. An arm is allowed to increase cost within
//! the declared budget. Repair passes are separate, verified descendants.
use crate::regions;
use serde_json::{json, Value};
use sutro16::Program;
use sutro_copy_moves as copies;
use sutro_copy_search::Mt;
use sutro_windows::{experiment, native, pack, rng::Rng};

pub struct Trial {
    pub child: Program,
    pub note: String,
    pub stats: Value,
}
pub fn propose(
    name: &str,
    old: &Program,
    seed: u64,
    loss: i32,
    size: usize,
) -> Result<Trial, String> {
    if name.starts_with("bounded") {
        return crate::bounded::propose(name, old, seed, size);
    }
    if name.starts_with("detour") {
        return crate::detour::propose(name, old, seed, size);
    }
    // Each named variant changes only its extra price flags and reuses an
    // existing walk. The assignment still has to pay the exact read cost.
    use sutro_fragment::walk::{
        CIRCULATION, FRONTIER, FRONTIER_FORK, FRONTIER_JOINT, FRONTIER_POOL, FRONTIER_READS,
        FRONTIER_RELAY, SMOOTH, SMOOTH_MIN,
    };
    // Repeat the same sampling policy with an exact minimum-variation
    // price vector. Keep the two flags distinct for archived runs.
    let alternate = name
        .strip_prefix("level")
        .map(|suffix| format!("ramp{suffix}"));
    let name = alternate.as_deref().unwrap_or(name);
    let (name, mut price_flags) = match name {
        "ramp" => ("project_priced", SMOOTH_MIN),
        "ramp_edges" => ("turns_edges", SMOOTH_MIN),
        "ramp_joint" => (
            "turns_frontier",
            SMOOTH_MIN | FRONTIER_POOL | FRONTIER_JOINT,
        ),
        "ramp_turns" => ("turns", SMOOTH_MIN),
        "ramp_plain" => ("projection_priced", SMOOTH_MIN),
        "ramp_cross" => ("sets_cross", SMOOTH_MIN),
        "ramp_frontier" => (
            "turns_frontier",
            SMOOTH_MIN | FRONTIER_POOL | FRONTIER_RELAY | FRONTIER_FORK,
        ),
        "ramp_rare" => ("similar_rare", SMOOTH_MIN),
        "ramp_both" => (
            "turns",
            SMOOTH_MIN | FRONTIER | FRONTIER_POOL | FRONTIER_JOINT,
        ),
        "ramp_flow" => ("pack_flow", SMOOTH_MIN),
        "smooth" => ("project_priced", SMOOTH),
        "smooth_turns" => ("turns", SMOOTH),
        "smooth_edges" => ("turns_edges", SMOOTH),
        "smooth_plain" => ("projection_priced", SMOOTH),
        "smooth_frontier" => (
            "turns_frontier",
            SMOOTH | FRONTIER_POOL | FRONTIER_READS | FRONTIER_RELAY | FRONTIER_FORK,
        ),
        "smooth_joint" => ("turns_frontier", SMOOTH | FRONTIER_POOL | FRONTIER_JOINT),
        "joint_frontier" => ("turns_frontier", FRONTIER_POOL | FRONTIER_JOINT),
        "smooth_similar" => ("similar_frontier", SMOOTH | FRONTIER_FORK),
        "smooth_relays" => ("turns_relays", SMOOTH),
        "smooth_both" => ("turns", SMOOTH | FRONTIER | FRONTIER_POOL | FRONTIER_JOINT),
        "smooth_sets" => ("sets_cross", SMOOTH),
        "smooth_sparse" => ("similar_sparse", SMOOTH),
        _ => (name, 0),
    };
    if alternate.is_some() {
        if price_flags & SMOOTH_MIN == 0 {
            return Err(format!("Unknown price calculation {name}"));
        }
        price_flags = price_flags & !SMOOTH_MIN | CIRCULATION;
    }
    if matches!(
        name,
        "paired_alias"
            | "paired_beam"
            | "paired_long"
            | "paired_high"
            | "paired_low"
            | "paired_double"
    ) {
        return crate::merges::propose(name, old, seed, size);
    }
    if matches!(
        name,
        "migrate"
            | "assign"
            | "roam"
            | "compact"
            | "pressure"
            | "flat"
            | "opposite"
            | "pulse"
            | "trimmed"
            | "conserve"
            | "pocket"
            | "forecast"
            | "pairedtime"
            | "clustered"
            | "adaptive"
            | "mobile"
            | "loaded"
            | "contract"
    ) {
        let steps = match name {
            "contract" => (size / 92).clamp(1, 12),
            "compact" | "pressure" | "flat" | "opposite" | "pulse" | "trimmed" | "conserve"
            | "pocket" | "forecast" | "pairedtime" | "clustered" | "adaptive" | "mobile"
            | "loaded" => (size / 22).clamp(1, 125),
            _ => (size / 56).clamp(1, 25),
        };
        let mut rng = Mt::native(seed as u32);
        let options = match name {
            "contract" => {
                let mode = [6, 7, 7, 7][rng.below(4)];
                let tail = [0, 0, 1, 2][rng.below(4)];
                format!("--bare --lines 0 --swing {} --swing-pack --swing-mode {mode} --pin {} --pin-flex 3 --pin-tail {tail} --pin-margin {}",
                    [1190,2072,3200,4096][rng.below(4)],[12,16,24,32][rng.below(4)], [3,4,5,7][rng.below(4)])
            }
            "mobile" | "loaded" => {
                let targets = if name == "loaded" {
                    [
                        "69,66,74,631,649,3548",
                        "1363,3447,3465,1394,3387",
                        "1360,1363,1456,1458,2131,2419,2702,2704",
                        "3548,1363,1122,1284,1554,3117,1229",
                    ][rng.below(4)]
                } else {
                    "69,66,3548,1363,3117,631,649,2824,3447,3465"
                };
                format!("{} --sum-relays {} --raw-relays {} --pool-outputs --sites {targets} --cluster {} --fork {} --pulse {} --beam {} --pending {} --pause {} --bias {} --boost {}",
                    sutro_migration::ADAPTIVE_OPTIONS,1+rng.below(3),rng.below(3),if name=="loaded"{[28,56,104,235][rng.below(4)]}else{0},
                    [0,8,12,16][rng.below(4)],1+rng.below(4),[122,161,211,256][rng.below(4)],(1+rng.below(4)).min(3),2+rng.below(4),
                    [-1,8,12,12][rng.below(4)],[20,70,120,190][rng.below(4)])
            }
            "compact" => sutro_migration::MIXED_OPTIONS.into(),
            "adaptive" => sutro_migration::ADAPTIVE_OPTIONS.into(),
            "forecast" | "pairedtime" | "clustered" => {
                // Ranked on 57f02c9c. The last row uses the active
                // fractional shifts, for comparison with the single ones.
                let groups = [
                    "3548,69,66,1363,1284,1358,1458,1555,2704",
                    "66,69,3548,3551,3553,3597,3877,3907",
                    "1284,1356,1360,1363,1391,1395,1456,1458,1555",
                    "3548,1363,1360,1122,1284,1554,3117,1229",
                    "1360,1363,1456,1458,2131,2419,2702,2704",
                ];
                let sites = if name == "pairedtime" {
                    groups[4]
                } else {
                    groups[rng.below(4)]
                };
                let cluster = if name == "clustered" {
                    [48, 80, 128, 245, 360][rng.below(5)]
                } else {
                    0
                };
                format!(
                    "{} --sites {sites} --cluster {cluster} --beam {} --boost {} --timing {} --pulse {} --contract {} --delay {}",
                    sutro_migration::ADAPTIVE_OPTIONS,
                    [145,180,201,240,285][rng.below(5)], [40,110,180,350][rng.below(4)],
                    [1,1,2,2,3][rng.below(5)], [1,2,2,3,7][rng.below(5)],
                    [0,0,0,2,3,6][rng.below(6)],rng.below(4)
                )
            }
            "trimmed" | "conserve" | "pocket" => {
                let centers = [1363, 3117, 1363, 1394, 1554, 3117, 1122, 1284, 3420, 3989];
                let center = centers[rng.below(centers.len())];
                let radius = [28, 48, 80, 120, 180][rng.below(5)];
                let contract = if name == "pocket" {
                    0
                } else {
                    [1, 3, 3, 4, 5][rng.below(5)]
                };
                let extra = if name == "conserve" {
                    ""
                } else {
                    " --joint --edges --timing 2 --partials 1 --pulse 3 --compress 2 --sites 1122,1284,1363,1394,1554,3117,3420"
                };
                format!(
                    "{} --band {}-{} --boost {} --beam {} --lean --contract {}{}",
                    sutro_migration::MIXED_OPTIONS,
                    center - radius,
                    (center + radius).min(4096),
                    [10, 25, 50, 100][rng.below(4)],
                    [145, 165, 190, 225, 270][rng.below(5)],
                    contract,
                    extra
                )
            }
            "pulse" => {
                let critical = [
                    "1363,1394,1552",
                    "1122,1284,1363,1554",
                    "631,649,1363,2824,3447,3465",
                    "1363",
                    "1363,1394,1552,3420,3989",
                ];
                let sites = critical[rng.below(critical.len())];
                let r = [22, 41, 90, 145][rng.below(4)];
                format!("{} --band {}-{} --sites {} --boost {} --beam {} --pulse {} --joint --edges --timing {} --partials {} --compress {} --probe {}",
                    sutro_migration::MIXED_OPTIONS,1363-r,1363+r,sites,
                    [5,13,35,86][rng.below(4)],[138,160,185,225][rng.below(4)],[2,4,7,17][rng.below(4)],
                    [0,1,2,2,3][rng.below(5)],rng.below(2),rng.below(3),rng.below(3))
            }
            "pressure" | "flat" | "opposite" => {
                let center = if name == "opposite" {
                    1363 + 2048
                } else {
                    1363
                }; // product rank shared by three price-proof conflicts
                let radius = [24, 48, 80, 150, 240][rng.below(5)];
                let boost = [18, 45, 90, 160][rng.below(4)];
                format!(
                    "{} --band {}-{} --boost {} --beam {}",
                    sutro_migration::MIXED_OPTIONS,
                    center - radius,
                    center + radius,
                    if name == "flat" { 1 } else { boost },
                    [150, 185, 225, 270][rng.below(4)]
                )
            }
            "assign" => "--targets 0 --rotate 0".into(),
            "roam" => {
                let left = rng.below(4000);
                let right = (left + 240 + rng.below(690)).min(4096);
                format!(
                    "--band {left}-{right} --width {} --span {} --delay {}",
                    5 + rng.below(7),
                    [0, 6, 9, 12][rng.below(4)],
                    rng.below(4)
                )
            }
            _ => String::new(),
        };
        let (child, c) = sutro_migration::migrate_with(old, seed as u32, steps, &options)?;
        let note = format!("Move product groups over {} passes with {} single updates, {} grouped rows or columns and {} local repairs",c.steps,c.stitched,c.bundled,c.windows);
        let stats = json!({"steps":c.steps,"scans":c.scans,"stitched":c.stitched,"bundled":c.bundled,"tables":c.tables,"rotations":c.rotations,"windows":c.windows,"options":options});
        return Ok(Trial { child, note, stats });
    }
    if matches!(
        name,
        "relocate"
            | "coupled"
            | "cross"
            | "motion"
            | "regroup"
            | "passage"
            | "permutation"
            | "outside"
            | "outside_pairs"
    ) {
        return crate::motion::search(old, name, seed, size, loss);
    }
    if matches!(name, "outer" | "drift" | "deep" | "escape") {
        return crate::rescue::exterior(old, seed, size, loss, name);
    }
    if name == "rescue" || name == "reslot" {
        return crate::rescue::search(old, seed, size, loss, name == "rescue");
    }
    let mut rng = Mt::native(seed as u32);
    let width = [2, 3, 4, 5, 7, 9, 13, 16][rng.below(8)];
    let pref = [0, 1, -1][rng.below(3)];
    let policy = rng.below(3);
    let neutral = [0.35, 0.65, 0.9, 1.][rng.below(4)];
    let (child, note, stats) = match name {
        "walk" | "stages" | "twins" | "fork" | "transport" | "split" | "stretchfork"
        | "deepfork" | "reserve" => {
            use sutro_fragment::{walk, Config};
            let mask = match name {
                "twins" => 28,
                "stages" => 14,
                "transport" => [44, 46, 60, 62, 63][rng.below(5)],
                "split" | "reserve" => [12, 14, 15, 28, 30, 31][rng.below(6)],
                _ => [12, 14, 14, 14, 28, 30, 31][rng.below(7)],
            };
            let moves = (size / 21).clamp(2, 70);
            let targets = [72, 95, 124, 145][rng.below(4)];
            let width = if name == "reserve" {
                7 + rng.below(5)
            } else {
                5 + rng.below(4)
            };
            let varied = matches!(
                name,
                "split" | "transport" | "stretchfork" | "deepfork" | "reserve"
            );
            let cfg = Config {
                width: if name == "deepfork" {
                    [210, 270, 380, 550][rng.below(4)]
                } else {
                    [120, 150, 185, 225][rng.below(4)]
                },
                span: if varied {
                    [0, 6, 7, 9, 12][rng.below(5)]
                } else {
                    6
                },
                choices: 3,
                jitter: 15,
                seed,
                extra: -1,
                guide: 90,
                pressure: 30,
                mode: if name == "reserve" {
                    sutro_fragment::reserve::JOINT_BOUND
                } else {
                    0
                },
            };
            let c = walk::Options {
                forks: name == "fork" || varied,
                focus: if varied {
                    [7, 4, 6, 15, 12, 71, 135, 143, 263, 391, 7][rng.below(11)]
                } else {
                    7
                },
                cfg,
                width,
                mask,
                steps: moves,
                targets,
                flow: 7,
                rotate: 60,
                polish: 0,
                delay: if varied { rng.below(4) as u8 } else { 0 },
                late: true,
                through: varied,
                ..Default::default()
            };
            let (q, mut report) = walk::search(old, c)?;
            report["config"] = json!({"width":width,"beam":cfg.width,"mask":mask,"moves":moves,"targets":targets,"span":cfg.span});
            let note=format!("Replan {width}-product regions across {} changes, {} storage exchanges and {} follow-ups",report["steps"],report["exchanges"],report["focused"]);
            (q, note, report)
        }
        "sampled" | "bands" | "seams" => {
            use sutro_fragment::{reserve, timing, transfer, walk, Config};
            let mask = [0, 8, 12, 14, 14, 28, 30][rng.below(7)];
            let steps = (size / 24).clamp(2, 70);
            let center = [1363, 3117, 3117, 1363, 1394, 1554, 1122, 1284][rng.below(8)];
            let radius = [42, 80, 120, 240][rng.below(4)];
            let mode = reserve::OCCUPIED
                | timing::BOUNDARY_COPIES
                | [0, transfer::COPY_MODES, transfer::ALL, transfer::ALL][rng.below(4)]
                | if name == "sampled" {
                    walk::sample(3 + rng.below(5))
                } else {
                    walk::band(center - radius, center + radius)
                };
            // A transfer-only walk still needs an enabled transfer
            // when the mode draw turns it off. Use the paired move then.
            let mask = if mode & transfer::ALL == 0 && mask == 0 {
                8
            } else {
                mask
            };
            let width = if name == "seams" {
                9 + rng.below(3)
            } else {
                6 + rng.below(3)
            };
            let cfg = Config {
                width: [120, 145, 170, 205][rng.below(4)],
                span: [0, 6, 6, 9][rng.below(4)],
                choices: 3,
                jitter: 15,
                seed,
                extra: -1,
                guide: 90,
                pressure: 30,
                mode,
            };
            let c = walk::Options {
                cfg,
                mask,
                steps,
                width,
                polish: 7 + rng.below(4),
                targets: [64, 82, 96, 118][rng.below(4)],
                delay: rng.below(4) as u8,
                forks: true,
                through: true,
                late: true,
                focus: 7,
                ..Default::default()
            };
            let (q, mut report) = walk::search(old, c)?;
            report["config"] = json!({"width":width,"beam":cfg.width,"mask":mask,"moves":steps,"span":cfg.span,"mode":mode,"center":center,"radius":radius});
            let region = if name == "sampled" {
                "sampled blocks".to_string()
            } else {
                format!("products {}–{}", center - radius, center + radius - 1)
            };
            let note=format!("Replan {width} products at a time over {region}. Applied {} changes and checked {} follow-ups",report["steps"],report["focused"]);
            (q, note, report)
        }
        "parity" | "parity_long" | "crossings" | "circuit" | "reassign" | "vacancies" | "hunt"
        | "rotate_lines" | "forests" | "priorities" | "hunt_late" | "hunt_earlier" | "hunt_all"
        | "late_flow" | "carrier_walk" | "sliding" | "revisit" | "revisit_even"
        | "revisit_spread" | "revisit_wide" | "revisit_final" | "rescan" | "rescan_even"
        | "rescan_carry" | "rescan_first" | "rescan_deep" | "rescan_varied" | "rescan_far"
        | "rescan_flat" | "alias_lines" | "triple_lines" | "projected" | "paired_debt"
        | "batch_debt" | "mix_lines" | "look_projected" | "look_alias" | "look_batch"
        | "strands" | "retired" | "unseen" | "project_begin" | "look_unseen" | "look_priced"
        | "price_lines" | "plain_project" | "project_priced" | "project_rescan"
        | "strand_rescan" | "matrix_lines" | "aliases_priced" | "pack_core" | "pack_priced"
        | "pack_alias" | "pack_unseen" | "pack_strands" | "pack_matrix" | "pack_rotate"
        | "pack_jitter" | "pack_flow" | "pack_focus" | "turns" | "turns_even" | "turns_edits"
        | "turns_deep" | "turns_wide" | "turns_quick" | "turns_edges" | "turns_relays"
        | "turns_plain" | "turns_pack" | "turns_frontier" | "sets_all" | "sets_tiers"
        | "sets_bands" | "sets_interleave" | "sets_copies" | "sets_cross" | "sets_cycle"
        | "sets_half" | "sets_plain" | "similar" | "similar_plain" | "similar_ends"
        | "similar_edits" | "similar_sparse" | "similar_cross" | "similar_frontier"
        | "similar_only" | "similar_rare" | "projection_priced" => {
            let strategy = name;
            let name = match name {
                "revisit_spread" | "alias_lines" | "triple_lines" | "projected" | "paired_debt"
                | "batch_debt" | "mix_lines" | "strands" | "retired" | "unseen"
                | "project_begin" | "price_lines" | "plain_project" | "project_priced"
                | "project_rescan" | "strand_rescan" | "matrix_lines" | "aliases_priced"
                | "pack_core" | "pack_priced" | "pack_alias" | "pack_unseen" | "pack_strands"
                | "pack_matrix" | "pack_rotate" | "pack_jitter" | "pack_flow" | "pack_focus"
                | "turns" | "turns_even" | "turns_edits" | "turns_deep" | "turns_wide"
                | "turns_quick" | "turns_edges" | "turns_relays" | "turns_plain" | "turns_pack"
                | "turns_frontier" | "sets_all" | "sets_tiers" | "sets_bands"
                | "sets_interleave" | "sets_copies" | "sets_cross" | "sets_cycle" | "sets_half"
                | "sets_plain" | "similar" | "similar_plain" | "similar_ends" | "similar_edits"
                | "similar_sparse" | "similar_cross" | "similar_frontier" | "similar_only"
                | "similar_rare" | "projection_priced" => "hunt_all",
                "look_projected" | "look_alias" | "look_batch" | "look_unseen" | "look_priced" => {
                    "hunt_late"
                }
                n if n.starts_with("revisit") || n.starts_with("rescan") => "hunt_late",
                _ => name,
            };
            use sutro_fragment::{reserve, timing, walk, Config, VARIED};
            // Reuse two successful walks as starting distributions. Crossing
            // experiments release more raw or partial transfers and vary beam
            // widths. Keep all choices deterministic from the proposal seed.
            let custom = matches!(name, "priorities" | "sliding");
            let varied = name == "crossings" || custom || strategy == "pack_jitter";
            let trim = name == "vacancies" || (custom && rng.below(3) == 0);
            let extra = match name {
                "reassign" => walk::REASSIGN,
                "carrier_walk" => {
                    walk::CARRIERS | walk::ROUTE_PROBES | walk::ROUTES | walk::REASSIGN
                }
                "late_flow" => walk::CARRIERS | walk::ROUTE_PROBES | walk::VACANCIES | walk::HUNT,
                "vacancies" => walk::VACANCIES,
                "hunt" | "hunt_late" | "hunt_earlier" | "hunt_all" => walk::HUNT | walk::VACANCIES,
                "rotate_lines" => walk::ROTATE_LINES | walk::REASSIGN,
                "forests" => walk::FORESTS | walk::REASSIGN | walk::HUNT,
                "priorities" | "sliding" => {
                    let allocation = [walk::REASSIGN, walk::VACANCIES][rng.below(2)];
                    let structure = [
                        0,
                        walk::HUNT,
                        walk::ROTATE_LINES,
                        walk::FORESTS,
                        walk::FORESTS | walk::ROTATE_LINES,
                        walk::ROTATE_LINES | walk::HUNT,
                    ][rng.below(6)];
                    allocation | structure
                }
                _ => 0,
            };
            let long = matches!(
                name,
                "parity_long"
                    | "hunt"
                    | "hunt_late"
                    | "hunt_earlier"
                    | "hunt_all"
                    | "late_flow"
                    | "rotate_lines"
                    | "forests"
            ) || (varied && rng.below(2) == 0);
            let steps = (size / 20).clamp(2, 60);
            let width = if varied {
                [5, 6, 6, 6, 7, 8][rng.below(6)]
            } else {
                6
            };
            let copies = if varied { 1 + rng.below(2) } else { 1 };
            let raw = if varied { rng.below(3) } else { 0 };
            // Fixed width control. Pick the alternate band from the earlier
            // products using a separate stream from all proposal choices.
            let band = if strategy == "pack_focus" {
                let mut draw = Mt::python(seed ^ 18822511);
                let width = [384usize, 640, 1024, 1800][draw.below(4)];
                let lo = match draw.below(6) {
                    0 | 1 => 0,
                    2 | 3 | 4 => 4096 - width,
                    _ => draw.below(4097 - width),
                };
                Some((lo, lo + width))
            } else if strategy == "project_begin" {
                Some((0, 768))
            } else {
                match name {
                    "hunt_late" | "late_flow" => Some((3328, 4096)),
                    "sliding" => {
                        let mut draw = Mt::python(seed ^ 19943289);
                        let width = [384usize, 640, 896, 1280, 1728][draw.below(5)];
                        let start = match draw.below(9) {
                            0 | 1 | 2 => 4096 - width,
                            3 | 4 => 0,
                            _ => draw.below(4097 - width),
                        };
                        Some((start, start + width))
                    }
                    "hunt_earlier" => {
                        let lo = Mt::python(seed ^ 19023529).below(2561);
                        Some((lo, lo + 768))
                    }
                    _ => None,
                }
            };
            let mode = VARIED
                | band.map_or(0, |(a, b)| walk::band(a, b))
                | reserve::JOINT_BOUND
                | timing::BOUNDARY_COPIES
                | timing::POOL_OUTPUTS
                | walk::sample(if varied { 4 + rng.below(5) } else { 6 })
                | timing::sum_relays(copies)
                | timing::relays(raw)
                | if trim { walk::TRIM } else { walk::CHAIN };
            let base = if name == "circuit" || (custom && rng.below(4) == 0) {
                0
            } else {
                8
            };
            let advanced = match strategy {
                "sets_plain" => walk::PROJECT | walk::ALIASES,
                s if s.starts_with("sets_") => {
                    walk::PROJECT | walk::ALIASES | walk::MARGINAL | walk::SHORTLIST
                }
                "turns_plain" | "similar_plain" => walk::PROJECT | walk::ALIASES,
                "similar_frontier" => {
                    walk::FRONTIER
                        | walk::FRONTIER_POOL
                        | walk::FRONTIER_READS
                        | walk::FRONTIER_RELAY
                        | walk::PROJECT
                        | walk::ALIASES
                }
                "turns_pack" => walk::PACK | walk::PROJECT | walk::ALIASES,
                "turns_frontier" => walk::FRONTIER | walk::PROJECT | walk::ALIASES,
                s if s.starts_with("turns") || s.starts_with("similar") => {
                    walk::PROJECT | walk::ALIASES | walk::MARGINAL | walk::SHORTLIST
                }
                "pack_core" => walk::PROJECT | walk::ALIASES | walk::PACK,
                "pack_priced" => {
                    walk::PROJECT | walk::ALIASES | walk::PACK | walk::SHORTLIST | walk::MARGINAL
                }
                "pack_alias" => {
                    walk::PROJECT
                        | walk::ALIASES
                        | walk::PACK
                        | walk::SHORTLIST
                        | walk::MARGINAL
                        | walk::alias_slots(8)
                }
                "pack_unseen" => {
                    walk::PROJECT | walk::ALIASES | walk::PACK | walk::UNSEEN | walk::alias_slots(4)
                }
                "pack_strands" => {
                    walk::PROJECT
                        | walk::ALIASES
                        | walk::PACK
                        | walk::STRANDS
                        | walk::SHORTLIST
                        | walk::MARGINAL
                        | walk::alias_slots(4)
                }
                "pack_matrix" => {
                    walk::PROJECT | walk::ALIASES | walk::PACK | walk::MATRIX | walk::alias_slots(4)
                }
                "pack_rotate" => {
                    walk::ROTATE_LINES
                        | walk::ALIASES
                        | walk::PACK
                        | walk::FORESTS
                        | walk::SHORTLIST
                        | walk::MARGINAL
                }
                "pack_flow" => {
                    walk::PROJECT
                        | walk::ALIASES
                        | walk::PACK
                        | walk::SADDLE
                        | walk::TWINS
                        | walk::SHORTLIST
                        | walk::MARGINAL
                }
                "pack_jitter" | "pack_focus" => {
                    let mut draw = Mt::python(seed ^ 23454567);
                    walk::PROJECT
                        | walk::ALIASES
                        | walk::PACK
                        | walk::alias_slots([1, 4, 8][draw.below(3)])
                        | [
                            0,
                            walk::FORESTS,
                            walk::TRIPLE,
                            walk::ROTATE_LINES,
                            walk::STRANDS,
                            walk::UNSEEN,
                        ][draw.below(6)]
                        | [
                            walk::MARGINAL,
                            walk::MARGINAL | walk::SHORTLIST,
                            walk::MARGINAL | walk::SHORTLIST,
                            0,
                        ][draw.below(4)]
                }
                "alias_lines" | "look_alias" => walk::ALIASES,
                "projected" | "look_projected" | "project_begin" | "project_rescan" => {
                    walk::PROJECT | walk::ALIASES
                }
                "plain_project" => walk::PROJECT,
                "strands" | "strand_rescan" => walk::STRANDS | walk::PROJECT | walk::ALIASES,
                "unseen" | "look_unseen" => walk::UNSEEN | walk::PROJECT | walk::ALIASES,
                "retired" => walk::RETIRE | walk::PROJECT | walk::ALIASES,
                "matrix_lines" => walk::MATRIX | walk::PROJECT | walk::ALIASES,
                "price_lines" => walk::MARGINAL | walk::SHORTLIST,
                "aliases_priced" => walk::ALIASES | walk::MARGINAL | walk::SHORTLIST,
                "projection_priced" => walk::PROJECT | walk::MARGINAL | walk::SHORTLIST,
                "project_priced" | "look_priced" => {
                    walk::PROJECT | walk::ALIASES | walk::MARGINAL | walk::SHORTLIST
                }
                "triple_lines" => walk::TRIPLE | walk::ROTATE_LINES,
                "paired_debt" => walk::SADDLE | walk::TWINS,
                "batch_debt" | "look_batch" => walk::REPRICE | walk::BATCH | walk::TRIPLE,
                "mix_lines" => {
                    let mut draw = Mt::python(seed ^ 19943218);
                    [
                        walk::ROTATE_LINES,
                        walk::FORESTS,
                        walk::PICKS,
                        walk::PROJECT,
                    ][draw.below(4)]
                        | [
                            walk::TRIPLE,
                            walk::ALIASES,
                            walk::DOTS,
                            walk::SADDLE,
                            walk::SADDLE | walk::TWINS,
                            walk::REPRICE | walk::BATCH,
                        ][draw.below(6)]
                }
                _ => 0,
            };
            let mask = base
                | price_flags
                | advanced
                | extra
                | walk::PARITY
                | walk::WIDE_FLOW
                | walk::SETTLE
                | walk::BOTH_SIDES
                | walk::FINAL_FLOW
                | if varied {
                    [
                        0,
                        4,
                        walk::EXCHANGE,
                        walk::DISPLACE,
                        walk::PARTITION,
                        walk::ROUTES,
                    ][rng.below(6)]
                } else {
                    0
                };
            let cfg = Config {
                width: if varied {
                    [126, 150, 170, 195, 225][rng.below(5)]
                } else if trim {
                    165
                } else if long {
                    170
                } else {
                    160
                },
                span: if varied {
                    [0, 0, 6, 7, 9, 13][rng.below(6)]
                } else if trim {
                    9
                } else if long {
                    0
                } else {
                    7
                },
                pressure: 30,
                seed,
                mode,
                ..Config::default()
            };
            let c = walk::Options {
                cfg,
                mask,
                steps,
                width,
                polish: if trim { 9 } else { 10 },
                through: true,
                late: true,
                forks: true,
                targets: if trim || long {
                    115
                } else if name == "circuit" {
                    124
                } else {
                    128
                },
                delay: if varied { rng.below(4) as u8 } else { 1 },
                flow: if trim || name == "circuit" {
                    7
                } else if long {
                    6
                } else {
                    9
                },
                // The original hunt only repairs the final third. For all
                // region controls, enable all thirds before intersecting
                // the test band, keeping the diversity flag identical.
                focus: if matches!(name, "hunt_late" | "hunt_earlier" | "hunt_all" | "sliding") {
                    263
                } else if trim {
                    7
                } else if name == "circuit" {
                    4
                } else if long {
                    260
                } else {
                    135
                },
                ..Default::default()
            };
            let (q, mut report) = if strategy.starts_with("sets_") {
                crate::subsets::search(old, c, strategy)?
            } else if strategy.starts_with("turns") || strategy.starts_with("similar") {
                crate::turns::search(old, c, strategy)?
            } else if strategy.ends_with("_rescan") {
                crate::rescan::search(old, c, "rescan")?
            } else if strategy.starts_with("look_") {
                crate::rescan::search(
                    old,
                    c,
                    if seed & 1 == 0 {
                        "rescan_even"
                    } else {
                        "rescan"
                    },
                )?
            } else if strategy.starts_with("rescan") {
                crate::rescan::search(old, c, strategy)?
            } else if strategy.starts_with("revisit") {
                crate::revisit::search(old, c, strategy)?
            } else {
                walk::search(old, c)?
            };
            report["config"] = json!({"width":width,"beam":cfg.width,"mask":mask,"moves":steps,"span":cfg.span,"mode":mode.to_string(),"targets":c.targets,"delay":c.delay,"focus":c.focus,"flow":c.flow});
            if let Some((lo, hi)) = band {
                report["band"] = json!([lo, hi]);
            }
            let note = if let Some(v) = report
                .get("rescan")
                .or_else(|| report.get("turns"))
                .or_else(|| report.get("sets"))
            {
                format!(
                    "Checked {} windows around {} walk steps. Saved {} extra weighted reads",
                    v["probes"], report["steps"], v["gain"]
                )
            } else if let Some(v) = report.get("revisit") {
                format!("After {} walk steps, rechecked {} windows across {} repaired programs and saved {} extra",report["steps"],v["probes"],v["frames"],v["gain"])
            } else {
                format!("Combine coordinated row or column exchanges with {width}-product repairs. Applied {} changes and checked {} follow-ups",report["steps"],report["focused"])
            };
            (q, note, report)
        }
        "unlock" | "residual" | "partition" | "displace" | "reroute" => {
            use sutro_fragment::{reserve, timing, transfer, walk, Config};
            let steps = (size / 24).clamp(4, 64);
            let width = 5 + rng.below(4);
            let (extra, method) = match name {
                "unlock" => (
                    walk::UNLOCK | walk::ROUTES,
                    "Repair overfull tier intervals",
                ),
                "partition" => (
                    walk::PARTITION | walk::PARTITION_PROBES | walk::BOTH_SIDES,
                    "Move terms between two partial sums",
                ),
                "displace" => (
                    walk::DISPLACE | walk::UNLOCK | walk::ROUTES,
                    "Clear a full tier by shifting other live values",
                ),
                "reroute" => (
                    walk::DISPLACE
                        | walk::PARTITION
                        | walk::EXCHANGE
                        | walk::ROUTE_PROBES
                        | walk::PARTITION_PROBES
                        | walk::EXCHANGE_PROBES
                        | walk::BOTH_SIDES,
                    "Reassign terms and their tier reservations",
                ),
                _ => (
                    walk::ROUTES | walk::ROUTE_PROBES | walk::BOTH_SIDES,
                    "Reassign live values across the window boundary",
                ),
            };
            let mask = [4, 8, 12, 14, 15][rng.below(5)]
                | walk::WIDE_FLOW
                | walk::FINAL_FLOW
                | extra
                | if rng.below(3) == 0 {
                    walk::PORTS | walk::PRICE_PORTS
                } else {
                    0
                }
                | if rng.below(4) == 0 { walk::SETTLE } else { 0 };
            let copies = 1 + rng.below(3);
            let transfers = rng.below(3);
            let mode = reserve::OCCUPIED
                | timing::BOUNDARY_COPIES
                | timing::POOL_OUTPUTS
                | timing::sum_relays(copies)
                | timing::relays(transfers)
                | [0, transfer::COPY_MODES, transfer::ALL][rng.below(3)]
                | if rng.below(2) == 0 {
                    walk::CHAIN
                } else {
                    walk::TRIM
                };
            let cfg = Config {
                width: [105, 130, 155, 185, 225][rng.below(5)],
                span: [0, 6, 7, 8, 12][rng.below(5)],
                choices: 3,
                jitter: 15,
                seed,
                extra: -1,
                guide: 90,
                pressure: 30,
                mode,
            };
            let c = walk::Options {
                cfg,
                mask,
                steps,
                width,
                polish: 6 + rng.below(5),
                targets: [42, 58, 78, 95][rng.below(4)],
                delay: rng.below(4) as u8,
                forks: true,
                through: true,
                late: true,
                flow: 7,
                rotate: 60,
                focus: [7, 4, 6, 15, 12, 71, 135, 143, 263, 391, 7][rng.below(11)],
                ..Default::default()
            };
            let (q, mut report) = walk::search(old, c)?;
            report["config"] = json!({"width":width,"beam":cfg.width,"mask":mask,"moves":steps,"span":cfg.span,"mode":mode.to_string()});
            let note = format!(
                "{method} around {width} products. Applied {} changes and checked {} follow-ups",
                report["steps"], report["focused"]
            );
            (q, note, report)
        }
        "retier" | "handoff" | "staged" => {
            use sutro_fragment::{reserve, timing, transfer, walk, Config};
            let steps = (size / 21).clamp(2, 70);
            let width = 5 + rng.below(4);
            let mask = [12, 14, 15, 28, 30, 31][rng.below(6)];
            let copies = if name == "retier" {
                1 + rng.below(2)
            } else {
                1 + rng.below(4)
            };
            let transfers = if name == "retier" { 0 } else { rng.below(3) };
            let mode = reserve::OCCUPIED
                | timing::BOUNDARY_COPIES
                | timing::POOL_OUTPUTS
                | timing::sum_relays(copies)
                | timing::relays(transfers)
                | [0, transfer::COPY_MODES, transfer::ALL][rng.below(3)]
                | if name == "staged" {
                    walk::sample(3 + rng.below(6))
                } else {
                    0
                };
            let cfg = Config {
                width: [112, 145, 170, 200][rng.below(4)],
                span: [0, 6, 7, 9, 12][rng.below(5)],
                choices: 3,
                jitter: 15,
                seed,
                extra: -1,
                guide: 90,
                pressure: 30,
                mode,
            };
            let c = walk::Options {
                cfg,
                mask,
                steps,
                width,
                polish: if name == "retier" {
                    0
                } else {
                    7 + rng.below(4)
                },
                targets: [64, 85, 110, 145][rng.below(4)],
                delay: rng.below(4) as u8,
                forks: true,
                through: true,
                late: true,
                flow: 7,
                rotate: 60,
                focus: [7, 4, 6, 15, 12, 71, 135, 143, 263, 391, 7][rng.below(11)],
                ..Default::default()
            };
            let (q, mut report) = walk::search(old, c)?;
            report["config"] = json!({"width":width,"beam":cfg.width,"mask":mask,"moves":steps,"span":cfg.span,"mode":mode});
            let note=format!("Schedule {width} products with up to {copies} sum and {transfers} input transfers. Applied {} changes and checked {} follow-ups",report["steps"],report["focused"]);
            (q, note, report)
        }
        "carry" | "boundary" => {
            use sutro_fragment::{reserve, timing, transfer, walk, Config};
            let mask = [0, 8, 12, 14][rng.below(4)];
            let steps = (size / 21).clamp(2, 70);
            let mode = reserve::JOINT_BOUND
                | timing::BOUNDARY_COPIES
                | if name == "boundary" {
                    transfer::COPY_MODES
                } else {
                    transfer::ALL
                };
            let cfg = Config {
                width: [140, 155, 170][rng.below(3)],
                span: 6 + rng.below(2),
                choices: 3,
                jitter: 15,
                seed,
                extra: -1,
                guide: 90,
                pressure: 30,
                mode,
            };
            let c = walk::Options {
                cfg,
                mask,
                steps,
                width: 6,
                polish: 8 + rng.below(3),
                targets: [75, 96, 118][rng.below(3)],
                delay: 1,
                forks: true,
                through: true,
                late: true,
                focus: [7, 15, 12, 71, 135, 263, 7][rng.below(7)],
                ..Default::default()
            };
            let (q, mut report) = walk::search(old, c)?;
            report["config"] = json!({"width":6,"beam":cfg.width,"mask":mask,"moves":steps,"span":cfg.span,"mode":mode});
            let note=format!("Move copies and partial sums across six-product regions. Applied {} changes and checked {} follow-ups",report["steps"],report["focused"]);
            (q, note, report)
        }
        "rotate" | "hot" | "long" => {
            let end = if name == "hot" {
                7
            } else if name == "long" {
                22
            } else {
                13
            };
            let start = if name == "long" { 6 } else { 1 };
            let d = if name == "hot" { 2 } else { 1 + rng.below(3) };
            let mut candidates = vec![];
            for lo in start..end {
                for hi in lo + 1..=(lo + d).min(end) {
                    candidates.push((lo, hi))
                }
            }
            rng.shuffle(&mut candidates);
            candidates.truncate(1 + rng.below(candidates.len()));
            let budget = [3, 9, 20, 50, 100][rng.below(5)];
            let mut p = old.clone();
            let edits = sutro16::flow::walk(&mut p, &candidates, budget, |n| rng.below(n))?;
            let count = edits.iter().map(|t| t.2).sum::<usize>();
            (
                p,
                format!(
                    "Exchange {count} interval placements across {} pairs of tiers",
                    edits.len()
                ),
                json!({"pairs":candidates,"budget":budget,"edits":edits}),
            )
        }
        "trio" | "joint" | "pair" => {
            let mode = if name == "joint" { "shift" } else { name };
            let params = sutro_joint::dots::Params {
                span: rng.below(3),
                maximum: 3 + rng.below(2),
                breadth: 5 + rng.below(6),
                choices: 2 + rng.below(2),
            };
            let cfg = sutro_joint::Options {
                params,
                width,
                pref,
                policy,
                loss,
                limit: 8,
                ..Default::default()
            };
            let (q, mut data) = sutro_joint::sweep(old.clone(), mode, seed, &cfg, neutral, size)?;
            data.as_object_mut().unwrap().remove("events");
            let what = match name {
                "trio" => "Reroute both inputs and reschedule all sums for the output",
                "joint" => "Move a product and reschedule both inputs and every output sum",
                _ => "Rebuild one input and its related additions",
            };
            (
                q,
                format!(
                    "{what}. Accepted {} of {} proposals",
                    data["accepted"], data["attempts"]
                ),
                data,
            )
        }
        "fold" | "shift" | "short" | "chain" | "raw" | "tight" | "stretch" | "slide" | "share" => {
            let direction = match name {
                "short" | "chain" | "shift" => ["earlier", "later", "end"][rng.below(3)],
                x => x,
            };
            let cfg = copies::Config {
                seed,
                direction: direction.into(),
                width,
                mode: policy,
                pref,
                count: size,
                neutral,
                blockers: usize::from(matches!(name, "short" | "chain")),
                kind: name.into(),
                spend: loss,
                trials: 1,
                limit: 9,
                ..Default::default()
            };
            let (q, s) = copies::sweep(old.clone(), &cfg);
            let d = json!({"tested":s.tested,"offers":s.offers,"solves":s.solves,"placements":s.placements,
                 "nodes":s.nodes,"width":width,"direction":direction,"accepted":s.events.len()});
            let what = match name {
                "fold" => "Replace input trees with compact routes",
                "short" => "Move products and displace short-lived partial sums",
                "chain" => "Free a nearby value and reroute inputs",
                "shift" => "Shift products and replace their input trees",
                "raw" => "Reschedule all uses of each input",
                _ => "Reorder products and their additions",
            };
            let note = if name == "raw" {
                format!("{what}. Tested {} inputs", s.tested)
            } else {
                format!("{what}. Tested {} placements", s.placements)
            };
            (q, note, d)
        }
        "windows" => {
            let w = [11, 13, 15, 17, 19][rng.below(5)];
            let count = (size / 2).clamp(50, 600);
            let intervals = regions::intervals(old, old, "uniform", count, w, seed)?;
            let settings = native::Settings {
                budget: 6000,
                seed: (seed & i32::MAX as u64) as usize,
                jitter: 1,
                extra: i32::from(loss > 0),
                policy: experiment::UP.replace("SPAN", &(w - 3).to_string()),
            };
            let (offers, stat) = native::search(old, &intervals, &settings, 1)?;
            let selected = pack::select(
                offers.iter(),
                &mut Rng::new(seed),
                if loss > 0 { loss as usize } else { 40 },
            );
            let (p, n) = if selected.is_empty() {
                (old.clone(), 0)
            } else {
                let (candidate, used) = pack::compatible(old, selected)?;
                (candidate.program, used.len())
            };
            (
                p,
                format!("Rewrite {w} instructions at a time. Kept {n} of {count} regions"),
                stat.json(),
            )
        }
        _ => return Err(format!("invalid arm {name}")),
    };
    if child.verify()? as i32 > old.score() as i32 + loss {
        return Err(format!("arm {name} exceeded its declared cost budget"));
    }
    Ok(Trial { child, note, stats })
}

pub fn repair(
    base: &Program,
    parent: &Program,
    mode: &str,
    seed: u64,
    width: usize,
    count: usize,
    budget: usize,
) -> Result<Trial, String> {
    let locations = regions::intervals(base, parent, mode, count, width, seed)?;
    let policy = experiment::DOWN.replace("SPAN", &(width - 3).min(20).to_string());
    let cfg = native::Settings {
        budget,
        seed: (seed & i32::MAX as u64) as usize,
        jitter: 0,
        extra: -1,
        policy,
    };
    let (patches, stats) = native::search(parent, &locations, &cfg, 1)?;
    let chosen = pack::select(patches.iter(), &mut Rng::new(seed), 0);
    let (child, used) = if chosen.is_empty() {
        (parent.clone(), 0)
    } else {
        let (q, parts) = pack::compatible(parent, chosen)?;
        (q.program, parts.len())
    };
    if child.verify()? > parent.score() {
        return Err("repair increased cost".into());
    }
    let label = match mode {
        "cost" => "near increases in read cost",
        "changed" => "near changed instructions",
        "decrease" => "near decreases in read cost",
        "hotdots" => "near costly output reductions",
        "burden" => "near products with above-average total charges",
        "shared" => "where a product's share of read costs increased",
        "capture" => "where a product's share of input copy costs increased",
        _ => "across the program",
    };
    Ok(Trial {
        child,
        note: format!(
            "Test {count} windows of {width} instructions {label}. Applied {used} {}",
            if used == 1 { "repair" } else { "repairs" }
        ),
        stats: stats.json(),
    })
}
