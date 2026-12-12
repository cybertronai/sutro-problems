//! Exact secondary objectives on two fixed price tiers. Positive
//! weight favors putting a value into the cheap tier. Every allocation
//! still minimizes the original integer read bill first.
use super::{regions, Draw, Options, VACANCIES};
use crate::{parity, Trace};
use sutro16::Program;

/// Build signed changes of desired cheap occupancy around column turns.
/// Reversing the sign swaps which of two adjacent groups should gain
/// free slots. Prefix sums turn each live interval into one edge price.
fn preferences(t: &Trace<'_>, c: Options, r: &mut Draw) -> Vec<i16> {
    let radius = r.choose(&[1, 2, 3, 4, 6, 8]);
    let requested = regions::interval(c.cfg).unwrap_or((0, t.mul.len()));
    let mut wave = vec![0i32; t.free.len()];
    let reverse = r.number(2);
    let varying = r.number(2) != 0;
    for i in 1..t.mul.len() {
        let a = t.mul[i - 1];
        let b = t.mul[i];
        if i < requested.0 || i >= requested.1 || a.col == b.col || a.pair != b.pair {
            continue;
        }
        let sign = if (if varying { r.number(2) } else { reverse }) == 0 {
            1
        } else {
            -1
        };
        let lo = t.mul[i.saturating_sub(radius)].at + 1;
        let hi = t.mul[(i + radius - 1).min(t.mul.len() - 1)].at + 1;
        let split = b.at;
        wave[lo] += sign;
        wave[split] -= 2 * sign;
        wave[hi] += sign;
    }
    let mut slope = 0;
    let mut sum = 0;
    for w in &mut wave {
        slope += *w;
        *w = sum;
        sum += slope;
    }
    let criterion = r.number(5);
    t.live
        .iter()
        .enumerate()
        .map(|(id, &(a, b, _))| {
            let term = t.tags[id];
            let arithmetic = term >> 31 == 0;
            let terminal = arithmetic && (term as u16) == u16::MAX;
            let occupancy = wave[b] - wave[a];
            let birth = wave[a + 1] - wave[a];
            let value = match criterion {
                0 | 1 => occupancy,
                2 if arithmetic => birth,
                3 if terminal => {
                    if reverse == 0 {
                        1
                    } else {
                        -1
                    }
                }
                4 if arithmetic => occupancy.signum(),
                _ => 0,
            };
            value.clamp(i16::MIN as i32, i16::MAX as i32) as i16
        })
        .collect()
}
pub(super) fn exchange(
    p: &mut Program,
    c: Options,
    r: &mut Draw,
    witness: &mut Option<&mut super::PriceTrace<'_>>,
) -> Result<usize, String> {
    let before = p.score();
    let mut gain = 0;
    let mut flips = 0;
    let rounds = r.choose(&[1, 1, 2, 2, 3]);
    for _ in 0..rounds {
        let weighted = c.mask & VACANCIES != 0;
        let lo = match r.number(10) {
            0..=2 => 1 + r.number(5),
            3..=6 => 4 + r.number(5),
            7 | 8 => 8 + r.number(8),
            _ => 15 + r.number(8),
        };
        let hi = lo + r.choose(&[1, 1, 2, 2, 3]);
        let t = Trace::new(p)?;
        let preference = if weighted {
            preferences(&t, c, r)
        } else {
            vec![]
        };
        let fix = if c.mask & super::ALIASES != 0 {
            parity::aliases::ranked(&t, lo, hi, &preference, r.0)
        } else if c.mask & super::DOTS != 0 {
            parity::dots::ranked(&t, lo, hi, &preference, r.0).map(Into::into)
        } else {
            parity::ranked(&t, lo, hi, &preference).map(|v| {
                parity::aliases::Plan::from(parity::dots::Plan {
                    pair: v.pair,
                    edits: v.edits,
                    savings: v.savings,
                    reads: vec![],
                })
            })
        };
        let Some(fix) = fix else { continue };
        if fix.savings < 0 {
            return Err("ranked assignment raised the primary bill".into());
        }
        gain += fix.savings as usize;
        flips += fix.changes();
        fix.apply(p);
        if let Some(record) = witness.as_deref_mut() {
            record(lo, hi, p)
        }
    }
    if before != p.score() + gain {
        return Err("ranked assignment accounting mismatch".into());
    }
    Ok(flips)
}
