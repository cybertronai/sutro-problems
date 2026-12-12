//! A resident crossing a packet boundary carries a three-bit tier. The
//! subset DP remembers these fields only until the last consumer runs.
//! Assignments of completed residents may then merge, preserving the best
//! weighted cost for the remaining consumers of every unfinished packet.
use super::{
    random, rebuild, Code, Config, Index, Piece, Results, Slice, State, FAR, N, NONE, ORIGINAL,
    SHUFFLE, Z,
};
use std::cmp::Reverse;

#[derive(Clone, Copy, Default)]
struct Pattern {
    fields: u128,
    gain: i32,
    // At most three new bindings in this packet. Zero is a sentinel.
    changed: [(u8, u8, u8); 3],
}

fn patterns(t: &Index<'_>, pieces: &mut [Piece], end: usize, c: &Config) -> Vec<Vec<Pattern>> {
    let cfg = c.chunks;
    let mut names = vec![];
    let mut patterns = Vec::with_capacity(pieces.len());
    for piece in pieces.iter_mut() {
        let mut options = vec![];
        for &(pos, z) in &piece.fixed {
            if piece.bound >> pos & 1 != 0 {
                continue;
            }
            let at = piece.lo + pos;
            let v = N + at;
            let (_, last, w) = piece.edit.life(t, v);
            if z > cfg.slots || last > end {
                continue;
            }
            let bit = match t.p.ops[at].code {
                Code::Copy => 1,
                Code::Mul => 2,
                Code::Add => 4,
            };
            if cfg.terms & bit == 0 {
                continue;
            }
            let priority = if cfg.enabled(SHUFFLE) { 0 } else { w * z };
            options.push((
                Reverse(priority),
                random(c.stream.seed as u64 ^ v as u64),
                v,
                pos,
                z,
                w,
            ));
        }
        options.sort_unstable();
        let mut choices = vec![Pattern::default()];
        for (index, (_, _, v, pos, z, w)) in options.into_iter().take(cfg.cross).enumerate() {
            let slot = names.len();
            names.push((v, (slot + 1) as u8));
            piece.channels[pos] = (slot + 1) as u8;
            let mut next = Vec::with_capacity(cfg.slots * choices.len());
            for old in choices {
                for tier in 1..=cfg.slots {
                    let mut pattern = old;
                    pattern.fields |= (tier as u128) << (3 * slot);
                    pattern.gain += (z as i32 - tier as i32) * w as i32;
                    if z != tier {
                        pattern.changed[index] = (z as u8, tier as u8, slot as u8);
                    }
                    next.push(pattern);
                }
            }
            choices = next;
        }
        patterns.push(choices);
    }
    names.sort_unstable();
    for piece in pieces {
        for input in &mut piece.incoming {
            if let Ok(k) = names.binary_search_by_key(&input.input, |&(v, _)| v) {
                input.channel = names[k].1;
            }
        }
    }
    patterns
}

#[derive(Clone, Copy, Default)]
struct History {
    stamp: super::rate::Stamp,
    open: u128,
    state: State,
    live: u128,
    back: usize,
}
fn trim(list: &mut Vec<History>, width: usize, far: bool, results: &mut Results) {
    if list.len() < 2 {
        return;
    }
    let n = list.len();
    list.sort_unstable_by_key(|e| (e.live, e.open, Reverse(e.state.key(far))));
    list.dedup_by_key(|e| (e.live, e.open));
    results.merged += n - list.len();
    if list.len() > width {
        results.clipped_states += list.len() - width;
        list.select_nth_unstable_by_key(width, |e| (Reverse(e.state.key(far)), e.live, e.open));
        list.truncate(width);
    }
}
fn feasible(mut next: [i8; Z], pattern: Pattern, temporary: u128) -> Option<[i8; Z]> {
    for (prior, new, slot) in pattern.changed {
        if prior > 0 && temporary & (7u128 << (3 * slot)) == 0 {
            next[prior as usize] += 1;
            next[new as usize] -= 1;
        }
    }
    (!next.iter().any(|&v| v < 0)).then_some(next)
}

pub(super) fn solve(
    t: &Index<'_>,
    pieces: &mut [Piece],
    cut: &[usize],
    c: &Config,
    results: &mut Results,
    fields: &[super::super::pricing::Prices],
) -> Option<Slice> {
    let n = pieces.len();
    let meter = super::rate::Meter::new(t, fields, cut, pieces[0].edit, c.chunks.price);
    let end = cut[n];
    if c.chunks.local > 0 {
        super::inventory::Inventory::expand(t, pieces, c.chunks.local);
    }
    let exit = pieces[0].edit.exit;
    if exit.enabled() {
        exit.install(t, pieces, cut)?;
    }
    let patterns = patterns(t, pieces, end, c);
    let pool = if c.chunks.inventory > 0 {
        super::inventory::Inventory::new(t, pieces, cut, results)
    } else {
        Default::default()
    };
    if exit.enabled() {
        if !pool.contains(exit.promote) {
            return None;
        }
        results.activated += 1;
    }
    let mut draws = vec![];
    let far = c.chunks.enabled(FAR);
    let width = c.chunks.width;
    let full = (1 << n) - 1;
    let mut paths = vec![Vec::<History>::new(); 1 << n];
    paths[0].push(History {
        stamp: meter.start(pieces[0].edit),
        open: pool.initial,
        state: State {
            free: t.free[cut[0]],
            priority: c.stream.seed as u64,
            ..Default::default()
        },
        ..Default::default()
    });
    for done in 0usize..full {
        if paths[done].is_empty() {
            continue;
        }
        trim(&mut paths[done], width, far, results);
        let rank = done.count_ones() as usize;
        let mut remaining = if c.chunks.enabled(ORIGINAL) {
            1 << rank
        } else {
            full ^ done
        };
        let (before, after) = paths.split_at_mut(done + 1);
        results.states += before[done].len();
        while remaining != 0 {
            let k = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let piece = &mut pieces[k];
            if piece.needs & !done != 0 {
                continue;
            }
            if !piece.roles.is_empty() {
                super::chain::prepare(t, piece, done);
            }
            let dest = &mut after[(1 << k) - 1];
            for (back, current) in before[done].iter().enumerate() {
                results.edges += 1;
                piece
                    .ports
                    .draws(current.open, c.chunks.inventory, &mut draws, results);
                for &draw in &draws {
                    pool.prepare(piece, draw);
                    let (mut base, mut next) = piece.profile(done, current.state.free);
                    let mut live = current.live;
                    let mut temporary = 0u128;
                    for (j, e) in piece.incoming.iter().enumerate() {
                        if e.channel == 0 || base.release >> j & 1 == 0 {
                            continue;
                        }
                        let mask = 7u128 << (3 * (e.channel - 1));
                        if live & mask == 0 {
                            // A term born and consumed in this packet pays
                            // the chosen tier but leaves no live slot.
                            debug_assert!(c.chunks.local > 0);
                            temporary |= mask;
                            continue;
                        }
                        base.links |= live & mask;
                        live &= !mask;
                        next[e.tier] -= 1;
                        next[base.tier(e.tier, e.channel)] += 1;
                    }
                    for &option in &patterns[k] {
                        results.colors += 1;
                        let Some(free) = feasible(next, option, temporary) else {
                            continue;
                        };
                        let mut profile = base;
                        profile.links |= option.fields;
                        profile.credit = option.gain;
                        let assignment = piece.assign(profile, c, results);
                        if assignment.gain == NONE {
                            continue;
                        }
                        results.affordable += 1;
                        let mut state = State {
                            rank: [0, 0],
                            projected: 0,
                            code: draw.code,
                            gain: current.state.gain + assignment.gain,
                            moved: current.state.moved + k.abs_diff(rank),
                            reward: current.state.reward
                                + if c.chunks.enabled(super::PREFER_TURNS) {
                                    piece.reward
                                } else {
                                    0
                                },
                            priority: random(
                                current.state.priority
                                    ^ draw.code as u64
                                    ^ (draw.code >> 64) as u64
                                    ^ (((done << 6) | (k + 1)) as u64)
                                    ^ option.fields as u64
                                    ^ ((option.fields >> 64) as u64),
                            ),
                            free,
                            via: k,
                            assignment,
                        };
                        let stamp = meter.step(current.stamp, piece, done, profile, &mut state);
                        dest.push(History {
                            stamp,
                            open: draw.open,
                            state,
                            live: live | (option.fields & !temporary),
                            back,
                        });
                        if dest.len() > 4 * width {
                            trim(dest, width, far, results);
                        }
                    }
                }
            }
        }
    }
    trim(&mut paths[full], width, far, results);
    let best = paths[full].first()?;
    debug_assert_eq!(best.live, 0);
    debug_assert_eq!(best.open, 0);
    debug_assert_eq!(best.state.free, t.free[end]);
    let mut visits = Vec::with_capacity(n);
    let mut done = full;
    let mut i = 0;
    while done != 0 {
        let entry = paths[done][i];
        visits.push(entry.state);
        done ^= 1 << entry.state.via;
        i = entry.back;
    }
    Some(rebuild(pieces, visits, best.state, &pool))
}
