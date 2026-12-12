//! Remove neutral edits and check strict single-window alternatives for
//! an improving part of a paired sweep or a path of inventory changes.
use crate::{apply, solve, Config, Patch, Trace};
use serde_json::{json, Value};
use sutro16::Program;

/// Name a value by its mathematical content before the edit.
pub(crate) fn describe(t: &Trace<'_>, v: usize) -> Value {
    let tag = t.tags[v];
    let mut entry = json!({"id":v,"tier":t.p.tiers[v]});
    if tag >> 31 != 0 {
        let label = if tag & 256 == 0 { "A" } else { "B" };
        entry[label] = json!([(tag >> 4) & 15, tag & 15]);
    } else {
        entry["output"] = json!([tag >> 20, (tag >> 16) & 15]);
        entry["inner"] = json!((0..16).filter(|k| tag & (1 << k) != 0).collect::<Vec<_>>());
    }
    entry
}

pub(crate) fn check(
    t: &Trace<'_>,
    patches: Vec<&Patch>,
    cfg: Config,
    w: usize,
    mask: usize,
    edit: Value,
) -> Result<(Value, Program), String> {
    let control = |lo, hi, cfg: Config| -> Result<Value, String> {
        let mode = if edit.get("frozen").is_some()
            || edit.get("ports").is_some()
            || edit.get("routes").is_some()
            || edit.get("bad").is_some()
            || edit.get("sent").is_some()
            || edit.get("ends").is_some()
        {
            cfg.mode
        } else {
            0
        };
        let Some(f) = t.slice_with(lo, hi, mode) else {
            return Ok(Value::Null);
        };
        let (p, stats) = solve(&f, Config { extra: -1, ..cfg })?;
        let saving = if let Some(q) = p {
            apply(t.p, vec![&q])?;
            Some(q.gain)
        } else {
            None
        };
        Ok(
            json!({"saving":saving,"limited":stats.limited,"expanded":stats.expanded,"products":f.size()}),
        )
    };
    let lo = patches.first().ok_or("no isolated patch")?.lo;
    let hi = patches.last().unwrap().hi;
    let fixed = if let Some(v) = edit.get("frozen") {
        vec![
            control(lo, v[0].as_u64().unwrap() as usize, cfg)?,
            control(v[1].as_u64().unwrap() as usize, hi, cfg)?,
        ]
    } else {
        patches
            .iter()
            .map(|p| control(p.lo, p.hi, cfg))
            .collect::<Result<Vec<_>, _>>()?
    };
    let merged = control(lo, hi, cfg)?;
    // Vary the beam size and order restriction independently. Limit
    // extra diagnostic work to small merged intervals.
    let (free_order, large_beam, wider) = if merged["products"].as_u64().is_some_and(|n| n <= 12) {
        let wide = Config {
            width: cfg.width.saturating_mul(4),
            ..cfg
        };
        (
            control(lo, hi, Config { span: 0, ..cfg })?,
            control(lo, hi, wide)?,
            control(lo, hi, Config { span: 0, ..wide })?,
        )
    } else {
        (Value::Null, Value::Null, Value::Null)
    };
    let child = apply(t.p, patches)?;
    Ok((
        json!({
            "edit":edit,"fixed":fixed,"merged":merged,"wider":wider,
            "free_order":free_order,"large_beam":large_beam,
            "before":sutro16::sha256(&t.p.emit()?),
            "isolated":sutro16::sha256(&child.emit()?),
            "score":child.score(),"mask":mask,"width":w,
            "seed":cfg.seed,"jitter":cfg.jitter,
            "pressure":cfg.pressure,"mode":cfg.mode
        }),
        child,
    ))
}
