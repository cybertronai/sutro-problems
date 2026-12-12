//! Rebuild input trees against the free tiers of a concrete program.
use serde_json::json;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_layout::physical::{self, dot, paired};

const HELP: &str = r#"physical --parent SHA|seed [--width N] [--order N | --input R]
  --width N     At most N simultaneous input carriers, 1..16 (default 16)
  --order N     Greedily install strict gains until no change. Zero in order,
                one alternating, larger values seed a shuffle
  --input R     Check just this input name 0..511
physical --parent SHA|seed --dot D|all [--terms N] [--tiers Z]
  --dot D        Rebuild every reduction for output D or all outputs
  --terms N      Restrict the number of live terms, 2..7 (default 4)
  --tiers Z      Restrict intermediate results to 1..Z, Z<=16 (default 8)
  --radius N     Move one product by up to N original slots in either
                 direction, excluding identity. Zero keeps all dates fixed
  --switch D     Allow changing a supplier to one at most D tiers dearer
  --joint B      Rebuild one input too, trying up to B conflict branches
  --input R      In joint mode, consider only this input
  --value V      Consider just the product defined at value V
  --gap S        Consider only insertion after S original instructions
physical --parent SHA|seed --pair A,B|all [--terms N] [--tiers Z]
  --pair A,B     Jointly rebuild all reductions of two outputs, A < B
                 At most seven total terms and twelve intermediate tiers
  --radius N     Restrict product separation to at most N original slots
  --swap         Swap two product slots within --radius
  --insert       Move a product to an old addition slot within --radius
  --retime D     Move all 32 products by up to D slots and release each
                 supplier on its last read. Supports tiers 1..8
  --switch D     Permit an alternate alias at most D tiers dearer.
                 With --retime, try one changed supplier at a time
  --input R      After retiming a pair, rebuild input R, even on a tie
  --seed S       With --input and --retime, vary the choice among ties
  --cap N        Stop a proposal after a gap with more than N states
                 (default 16000, zero for no state limit)
  --expect SHA  Require this best child digest prefix
  --submit      Send strict gains for independent checking and storage
"#;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut parent = None;
    let mut expect = None;
    let mut width = None;
    let mut cfg = dot::Limits::default();
    let mut paired_cfg = paired::Limits::default();
    let mut both = false;
    let mut pair_only = false;
    let mut outputs = false;
    let mut needs_dot = false;
    let mut order = None;
    let mut input = None;
    let mut submit = false;
    while let Some(k) = args.next() {
        macro_rules! text {
            () => {
                args.next()
                    .ok_or_else(|| format!("Missing value for {k}"))?
            };
        }
        macro_rules! read {
            () => {
                text!()
                    .parse()
                    .map_err(|_| format!("Invalid value for {k}"))?
            };
        }
        match k.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            "--parent" => parent = Some(text!()),
            "--width" => width = Some(read!()),
            "--pair" => {
                let v = text!();
                if v != "all" {
                    let (a, b) = v.split_once(',').ok_or("Expected two outputs or all")?;
                    paired_cfg.pair = Some([
                        a.parse().map_err(|_| "Invalid first output")?,
                        b.parse().map_err(|_| "Invalid second output")?,
                    ]);
                }
                both = true;
            }
            "--swap" | "--insert" | "--retime" => {
                if paired_cfg.change != paired::Change::None {
                    return Err(HELP.into());
                }
                paired_cfg.change = match k.as_str() {
                    "--swap" => paired::Change::Swap,
                    "--insert" => paired::Change::Insert,
                    _ => paired::Change::Retime(read!()),
                };
                pair_only = true;
            }
            "--cap" => {
                paired_cfg.cap = read!();
                pair_only = true
            }
            "--seed" => {
                paired_cfg.seed = read!();
                pair_only = true
            }
            "--dot" => {
                let v = text!();
                if v != "all" {
                    cfg.first = v.parse().map_err(|_| "Expected output id or all")?;
                    cfg.last = cfg.first;
                }
                outputs = true;
            }
            "--terms" | "--tiers" | "--radius" | "--switch" | "--joint" | "--value" | "--gap" => {
                needs_dot = true;
                match k.as_str() {
                    "--terms" => cfg.width = read!(),
                    "--tiers" => cfg.tiers = read!(),
                    "--radius" => cfg.radius = read!(),
                    "--switch" => cfg.switch = Some(read!()),
                    "--joint" => cfg.branches = Some(read!()),
                    "--value" => cfg.product = Some(read!()),
                    "--gap" => cfg.gap = Some(read!()),
                    _ => unreachable!(),
                }
            }
            "--order" => order = Some(read!()),
            "--input" => input = Some(read!()),
            "--expect" => expect = Some(text!()),
            "--submit" => submit = true,
            _ => return Err(format!("Unknown option {k}")),
        }
    }
    let parent = parent.ok_or(HELP)?;
    let schedule = outputs || both;
    if needs_dot && !schedule
        || pair_only && !both
        || both && (outputs || cfg.branches.is_some() || cfg.product.is_some() || cfg.gap.is_some())
        || schedule && (order.is_some() || width.is_some())
    {
        return Err(HELP.into());
    }
    let width = width.unwrap_or(16);
    cfg.input = input;
    paired_cfg.width = cfg.width;
    paired_cfg.tiers = cfg.tiers;
    paired_cfg.radius = cfg.radius;
    paired_cfg.switch = cfg.switch;
    paired_cfg.input = input;
    let mut db = Archive::open()?;
    let key = db.identify(if parent == "seed" {
        "f975e0d3ef376c5a"
    } else {
        &parent
    })?;
    let p = Program::parse(&db.fetch(&key)?)?;
    let before = p.verify()?;
    let now = Instant::now();
    let result = if both {
        paired::run(&p, paired_cfg)?
    } else if outputs {
        dot::run(&p, cfg)?
    } else {
        physical::scan(&p, width, order, input)?
    };
    let mut row = json!({"parent": key, "before":before, "result":result.report, "best":before});
    if let Some(q) = result.best {
        let ir = q.emit()?;
        let score = q.verify()?;
        if score >= before {
            return Err("Expected a strict gain".into());
        }
        let digest = sha256(&ir);
        if expect
            .as_ref()
            .is_some_and(|s: &String| s.is_empty() || !digest.starts_with(s))
        {
            return Err(format!("Unexpected child {digest}"));
        }
        row["best"] = json!(score);
        row["sha"] = json!(digest);
        if submit {
            let note = if both {
                format!("Rebuild all reductions of two outputs. {paired_cfg:?}")
            } else if outputs {
                format!(
                    "Reschedule reductions and input transfers under physical capacity. {cfg:?}"
                )
            } else {
                format!("Rebuild full raw trees under physical capacity. Width {width}, order {order:?}, input {input:?}.")
            };
            let r = db.submit(&ir, &key, "rust_layout", &note, now.elapsed().as_secs_f64())?;
            if r.sha != digest || r.score != score {
                return Err("Bad archive receipt".into());
            }
            row["receipt"] = json!(r.seq);
        } else if db.official(&ir)?["score"] != score {
            return Err("Independent score disagrees".into());
        }
    } else if expect.is_some() {
        return Err("No strict gain".into());
    }
    row["seconds"] = json!(now.elapsed().as_secs_f64());
    println!("{row}");
    Ok(())
}
