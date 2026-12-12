//! An isolated positive control for joint pricing. Start with a feasible
//! program. Rotate two or three adjacent instructions and pay one additional
//! read to make the new order fit. Require the price table to distinguish
//! the two orders even with arbitrary transfers. Nothing is submitted.
use super::*;
use std::path::Path;

/// Move the first instruction to the end of the run. The caller
/// excludes copies and checks that none of the other members reads it.
fn rotated(p: &Program, i: usize, n: usize) -> Program {
    let mut q = p.clone();
    q.ops[i..i + n].rotate_left(1);
    let v = 512 + i;
    q.tiers[v..v + n].rotate_left(1);
    let flip = |x: usize| {
        if x == v {
            v + n - 1
        } else if (v + 1..v + n).contains(&x) {
            x - 1
        } else {
            x
        }
    };
    for op in &mut q.ops[i..] {
        op.a = flip(op.a);
        op.b = flip(op.b);
    }
    for o in &mut q.outputs {
        *o = flip(*o);
    }
    q
}

pub(super) fn write(
    book: &Book,
    p: &Program,
    table: &Value,
    dir: &str,
    skip: usize,
    triple: bool,
) -> Result<Value, String> {
    let baseline = order(p)?;
    let paths = schedules(&baseline)?;
    let fee = paths
        .iter()
        .map(|path| book.lookup(path))
        .collect::<Result<Vec<_>, _>>()?;
    let unit = book.price.unit;
    let base = fee.iter().sum::<i64>() - book.price.deduction;
    let score = p.verify()? as i64;
    if -(-base).div_euclid(unit) != score {
        return Err("control needs a tight parent".into());
    }
    let mut n = 0usize;
    let mut found = 0usize;
    let lives = p.lives();
    let length = if triple { 3 } else { 2 };
    for (i, run) in p.ops.windows(length).enumerate() {
        if run[0].code == Code::Copy {
            continue;
        }
        n += 1;
        if run[1..]
            .iter()
            .any(|op| op.code == Code::Copy || op.a == 512 + i || op.b == 512 + i)
        {
            continue;
        }
        let labels = &baseline[n - 1..n - 1 + length];
        if (!triple && labels[0] / 17 == labels[1] / 17)
            || labels.iter().collect::<BTreeSet<_>>().len() != length
        {
            continue;
        }
        let mut next = baseline.clone();
        next[n - 1..n - 1 + length].rotate_left(1);
        let after = schedules(&next)?;
        let mut extra = 0;
        for (r, pattern) in after.iter().enumerate() {
            if pattern != &paths[r] {
                extra += book.lookup(pattern)? - fee[r];
            }
        }
        let lb = base + extra;
        if -(-lb).div_euclid(unit) != score + 1 {
            continue;
        }
        let mut q = rotated(p, i, length);
        for at in (512 + i..512 + i + length - 1).chain([run[0].a, run[0].b]) {
            if q.tiers[at] >= book.price.k || (at < 512 + i && lives[at].2 != 1) {
                continue;
            }
            q.tiers[at] += 1;
            let ir = q.emit();
            q.tiers[at] -= 1;
            let Ok(ir) = ir else {
                continue;
            };
            let child = Program::parse(&ir)?;
            if child.verify()? as i64 != score + 1 || order(&child)? != next {
                return Err("control changed".into());
            }
            found += 1;
            if found <= skip {
                break;
            }
            let key = sha256(&ir);
            let mut prices = table.clone();
            prices["ir_sha256"] = json!(key);
            prices["control_only"] = json!(true);
            let arithmetic = (n..n + length).collect::<Vec<_>>();
            let slots = arithmetic
                .iter()
                .map(|&r| book.times[r] / 2)
                .collect::<Vec<_>>();
            let field = if triple { "cycles" } else { "exchanges" };
            let choices = json!({"sha":key,(field):[slots]});
            let summary = json!({"source":table["ir_sha256"],"control":key,"score":score+1,"arithmetic":arithmetic,
                "slots":slots,"unit":unit,"base":base,"bound":lb,"variable":at});
            let dir = Path::new(dir);
            let save = |name: &str, text: String| {
                std::fs::write(dir.join(name), text).map_err(|e| e.to_string())
            };
            std::fs::create_dir(dir).map_err(|e| e.to_string())?;
            save("control.ir", ir)?;
            save("prices.json", prices.to_string())?;
            save("choices.json", choices.to_string())?;
            save("control.json", summary.to_string())?;
            return Ok(summary);
        }
    }
    Err(format!("Only {found} controls"))
}
