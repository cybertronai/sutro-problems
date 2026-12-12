//! Secondary minimization of input copies with a fixed arithmetic schedule.
//! SCALE exceeds the total number of deletable operations. All tree
//! choices use subsets of the original copy times. In an integer schedule
//! any one-point energy improvement therefore dominates all copy savings.
//! These are search prices. They never enter the energy proof directory.
use super::*;
use std::path::Path;
use sutro_pack::lex;
pub(super) use sutro_pack::lex::SCALE;

pub(super) fn validate(mode: &mut Mode) -> Result<(), String> {
    if mode.motion.count != 0
        || !mode.sites.mode.is_empty()
        || mode.site_file.is_some()
        || !mode.relays.is_empty()
        || mode.dots
        || mode.blocks
        || !mode.branch.is_empty()
        || mode.inputs.kind != Kind::Fixed
        || mode.dive != 0
        || mode.save_every != 0
    {
        return Err(
            "--compact uses a fixed arithmetic schedule and the original input copy sites".into(),
        );
    }
    if mode.mip == 0. {
        mode.mip = 45.;
    }
    if !(0.1..=86400.).contains(&mode.mip) {
        return Err("Invalid --mip seconds".into());
    }
    Ok(())
}

pub(super) fn skip_sum_transfers(p: &Program, skip: &mut [bool]) -> Result<(), String> {
    let tags = p.tags()?;
    if p.ops.len() != skip.len() || skip.iter().any(|&v| v) || p.lives().iter().any(|x| x.2 == 0) {
        return Err("Secondary optimization requires a live schedule without placeholders".into());
    }
    if copies(p) >= SCALE {
        return Err("Increase score weight for this schedule".into());
    }
    for (i, op) in p.ops.iter().enumerate() {
        // Leave partial copies in the scalar allocation model.
        skip[i] = op.code == Code::Copy && tags[op.a] >> 31 == 0;
    }
    Ok(())
}

fn copies(p: &Program) -> i64 {
    p.ops.iter().filter(|x| x.code == Code::Copy).count() as i64
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish(
    rent: &[f64],
    columns: &Columns,
    p: &Program,
    live: &[Life],
    prices: &Prices,
    x: &[f64],
    rc: &[f64],
    gain: f64,
    mode: &Mode,
    key: &str,
    out: &Path,
    clock: Instant,
    rounds: usize,
) -> Result<(), String> {
    let mut ticks = Vec::new();
    if rent.len() != prices.nodes.len() {
        return Err("Wrong count of compact prices".into());
    }
    for (&(z, t), &d) in prices.nodes.iter().zip(rent) {
        let w = (d.max(0.) * lex::READ as f64).round() as i64;
        if w > 0 {
            ticks.push((z, t, w));
        }
    }
    ticks.sort_unstable();
    let mut proof = json!({"ir_sha256":key,"modeled_tiers":prices.k,"energy_weight":SCALE,
        "ticks_per_copy":lex::COPY,"ticks":ticks});
    let exact = lex::evaluate(p, &proof)?;
    proof["result"] = exact.clone();
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    std::fs::write(
        out.join(format!("{}.compact.json", &key[..16])),
        format!("{proof}\n"),
    )
    .map_err(|e| e.to_string())?;
    let fractional = x.iter().filter(|&&v| (v - v.round()).abs() > 1e-6).count();
    let mut trials = Vec::new();
    let (choice, value) = if fractional == 0 {
        (x.to_vec(), (gain * SCALE as f64).round() as i64)
    } else {
        let r = columns.integral(p, live, prices, x, rc, gain, mode.mip)?;
        trials = r.trials;
        (r.x, r.savings)
    };
    let score = p.verify()?;
    let before = copies(p);
    let mut child = json!(null);
    if value > 0 {
        let (candidate, assignments, _, links) = columns.recover(p, live, &choice)?;
        let actual = candidate.verify()?;
        let after = copies(&candidate);
        if after > before
            || actual > score
            || (score as i64 - actual as i64) * SCALE + before - after != value
        {
            return Err("Reconstructed integer objective mismatch".into());
        }
        let ir = candidate.emit()?;
        let sha = sutro16::sha256(&ir);
        let mut db = Archive::open()?;
        if mode.submit {
            let note = format!("Optimize input trees and storage at fixed arithmetic order. Changed {assignments} tier assignments and {links} input bindings. Removed {} copies.",before-after);
            let rec = db.submit(
                &ir,
                key,
                "rust_compact",
                &note,
                clock.elapsed().as_secs_f64(),
            )?;
            if rec.sha != sha || rec.score != actual {
                return Err("Wrong compact receipt".into());
            }
        } else if db.official(&ir)?["score"] != actual {
            return Err("Independent score disagrees".into());
        }
        std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
        std::fs::write(out.join(format!("{}.compact.ir", &key[..16])), ir)
            .map_err(|e| e.to_string())?;
        child =
            json!({"sha":sha,"score":actual,"copies":after,"changes":assignments,"links":links});
    }
    println!(
        "{}",
        json!({"sha":key,"score":score,"copies":before,"bound":exact,"rounds":rounds,"scale":SCALE,
        "fractional":fractional,"scaled_relaxation":gain*SCALE as f64,"scaled_gain":value,
        "tree_columns":columns.trees.variants.len(),"columns":columns.items.len(),"trials":trials,
        "child":child,"seconds":clock.elapsed().as_secs_f64()})
    );
    Ok(())
}
