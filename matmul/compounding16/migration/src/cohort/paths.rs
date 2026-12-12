//! Include a remote tier exchange in a packet rewrite. The shared
//! exterior circulation solver prices paths outside the frame. Pin the
//! resulting boundary tiers and re-price local reads in the group DP.
use super::{feasible, Frame, Gap, Packet, Settings};
use crate::trace::Trace;
use std::collections::{BTreeMap, BTreeSet};
use sutro16::flow::exterior::{collect, Offer, Options};

#[derive(Default)]
pub(super) struct Index {
    offers: BTreeMap<(usize, usize), Vec<Offer>>,
}
impl Index {
    pub fn new(
        t: &Trace<'_>,
        s: &Settings,
        groups: &[Vec<Packet>],
        second: &[usize],
    ) -> Result<Self, String> {
        let mut out = Self::default();
        if s.paths == 0 {
            return Ok(out);
        }
        let mut windows = BTreeSet::new();
        for group in groups.iter().take(s.groups) {
            let Some(f) = Frame::extract(t, group, second, s) else {
                continue;
            };
            if !f.gaps.is_empty() && f.removed.len() == f.hi - f.lo {
                windows.insert((f.lo, f.hi));
                if windows.len() == s.paths {
                    break;
                }
            }
        }
        if windows.is_empty() {
            return Ok(out);
        }
        let options = Options {
            budget: 200,
            allowance: 1,
            cap: 24000,
            pairs: (1..=15)
                .map(|a| (a, a + 1))
                .chain((1..=5).map(|a| (a, a + 2)))
                .collect(),
            windows: windows.into_iter().collect(),
        };
        let (offers, _) = collect(t.p, &options)?;
        for offer in offers {
            out.offers
                .entry((offer.first, offer.stop))
                .or_default()
                .push(offer);
        }
        Ok(out)
    }
    pub fn expand(&self, t: &Trace<'_>, f: &mut Frame) -> usize {
        if f.gaps.is_empty() || f.removed.len() != f.hi - f.lo {
            return 0;
        }
        let Some(options) = self.offers.get(&(f.lo, f.hi)) else {
            return 0;
        };
        let before = f.gaps.len();
        for offer in options {
            if let Some(g) = apply(t, f, offer) {
                f.gaps.push(g);
            }
        }
        f.gaps.len() - before
    }
}
fn apply(t: &Trace<'_>, f: &Frame, offer: &Offer) -> Option<Gap> {
    let mut g = f.gaps[0].clone();
    let mut channels = f.channels;
    g.delta -= offer.gain;
    for &v in &offer.flips {
        let old = t.p.tiers[v];
        let z = if old == offer.lo { offer.hi } else { offer.lo };
        let delta = z as i32 - old as i32;
        let (start, end, _) = t.life[v];
        // An internal temporary has neither boundary endpoint. Its
        // lifetime is decided in the DP and cannot have a pinned flip.
        if start > f.lo && end <= f.hi {
            return None;
        }
        g.path.push((v, z));
        for (cut, room) in [(f.lo, &mut g.room), (f.hi, &mut g.after)] {
            if start <= cut && cut < end {
                room[old] += 1;
                room[z] -= 1;
            }
        }
        for c in &mut channels {
            if c.input == v || c.output == v {
                if c.input == v {
                    c.z = z;
                } else {
                    c.terminal = z;
                }
                // These shared input reads are already repriced by
                // the new sequence. Leave only exterior reads here.
                let local = t.p.ops[f.lo..f.hi]
                    .iter()
                    .filter(|op| op.a == v || op.b == v)
                    .count();
                g.delta -= local as i32 * delta;
            }
        }
        for (i, row) in g.rows.iter_mut().enumerate() {
            if row.src == v {
                row.entry = z;
            }
            if row.dest == v {
                row.exit = z;
                g.delta -= delta;
            }
            for k in 0..2 {
                if row.left[k] == v && row.release[k] > 0 {
                    row.release[k] = z;
                }
                if let Some(lock) = g.locked.get_mut(i) {
                    if lock.right[k] == v && lock.release[k] > 0 {
                        lock.release[k] = z;
                    }
                }
            }
        }
        for item in &mut g.fixed {
            if item.line.0 == v {
                item.line.2 = z;
            }
            for (k, x) in [item.line.1.a, item.line.1.b].into_iter().enumerate() {
                if x == v && item.release[k] > 0 {
                    item.release[k] = z;
                }
            }
        }
    }
    if !feasible(&g.room) || !feasible(&g.after) {
        return None;
    }
    g.channels = Some(channels);
    Some(g)
}
