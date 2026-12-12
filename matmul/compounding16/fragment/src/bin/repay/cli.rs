use super::*;
pub(super) struct Command {
    pub args: Vec<String>,
    pub parent: String,
    pub file: Option<String>,
    pub save: Option<PathBuf>,
    pub out: Option<String>,
    pub repeat: usize,
    pub stride: u64,
    pub check: bool,
    pub submit: bool,
    pub c: Options,
}
pub(super) fn read() -> Result<Option<Command>, String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let has = |k: &str| args.iter().any(|a| a == k);
    if has("--help") || has("-h") {
        println!("repay --parent best|seed|HASH [--file FILE] --seed 1 --repeat 1 --stride 7");
        println!("      [--pair ID] [--variant N] --lines 360 --limit 8 --debt 1");
        println!("      --roots 12 --attempts 4 --cap 2 --width 11 --length 128 --steps 4");
        println!("      --mask 532480 --axes 2051 --bases 2 --reassign 2 --delta 2");
        println!("      [--no-defects] [--no-project] [--no-protect] [--at PRODUCT]");
        println!("      --rounds 4 --hold 1 --carry 8 --probes 80 --min 6 --max 12 --gap 2");
        println!("      [--chain] [--reserve] --retouch 0 --credit 0 --close 0");
        println!("      --support 0 --reach 3");
        println!("      [--overdraw D] --radius 12 --contacts 2 --tries 1 --flex 3 --gain 1");
        println!("      --lend 0 --donor 0 --lend-mask 15");
        println!("      --balance 0 --layers 1 --shift 0");
        println!("      [--lift PRODUCT_GAP] --lift-price 2 --lift-depth 3 --lift-mask 59");
        println!("      [--origin RECEIVER,MOVED] --overdraw 4 --radius 10 --flex 3 --pool 1,2");
        println!("      --joint 0 --every 0 --extra 0 [--pool 1,2]");
        println!("      Joint 1 fixed, 2 aliases, 3 relays, 4 forks, 5 alternate");
        println!("      --sites 23 --beam 160 --slots 6 --delay 1 --flow 0 --pre-flow 0");
        println!("      [--drop ROUND] [--check] [--check-all] [--detail] [--save DIR]");
        println!("      [--out FILE] [--submit]");
        println!("Site bits   1 projected contacts, 2 higher prices, 4 earlier repayments,");
        println!("            8 displacement, 16 side windows, 32 uniform, 64 centered");
        return Ok(None);
    }
    let val = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let uint = |k: &str, d: usize| match val(k) {
        None if !has(k) => Ok(d),
        v => v
            .unwrap_or_default()
            .parse::<usize>()
            .map_err(|_| format!("invalid {k}")),
    };
    let optional = |k: &str| has(k).then(|| uint(k, 0)).transpose();
    let request = charge::Request {
        debt: uint("--debt", 1)?,
        roots: uint("--roots", 12)?,
        attempts: uint("--attempts", 4)?,
        deficits: !has("--no-defects"),
        complete: !has("--no-project"),
        protect: !has("--no-protect"),
        target: optional("--at")?,
    };
    let axes = uint("--axes", 2051)?;
    let parity = parity::Options {
        mask: axes
            | 124
            | parity::DOTS
            | parity::ALIASES
            | uint("--mask", parity::BRANCH | parity::PICK)?,
        width: uint("--width", 11)?,
        cap: uint("--cap", 2)?,
        length: uint("--length", 128)?,
        steps: uint("--steps", 4)?,
        slack: 1,
        budget: 8,
        bases: uint("--bases", 2)?,
        reassign: uint("--reassign", 2)?,
        delta: uint("--delta", 2)?,
        cfg: Config::default(),
    };
    let mode = uint(
        "--mode",
        VARIED
            | timing::POOL_OUTPUTS
            | reserve::JOINT_BOUND
            | timing::BOUNDARY_COPIES
            | timing::sum_relays(1),
    )?;
    let mut c = Options {
        recovery: None,
        lift: None,
        seed: uint("--seed", 1)? as u64,
        request,
        parity,
        mode,
        lines: uint("--lines", 360)?,
        limit: uint("--limit", 8)?,
        pair: optional("--pair")?,
        variant: optional("--variant")?,
        pre: uint("--pre-flow", 0)?,
        flow: uint("--flow", 0)?,
        joint: joint::Settings {
            method: uint("--joint", 0)?,
            every: uint("--every", 0)?,
            extra: uint("--extra", 0)?,
            pair: if let Some(spec) = val("--pool") {
                let (a, b) = spec.split_once(',').ok_or("expected --pool A,B")?;
                let [a, b] = [
                    a.parse::<usize>().map_err(|_| "invalid pool")?,
                    b.parse::<usize>().map_err(|_| "invalid pool")?,
                ];
                if a == 0 || b <= a || b > 5 || a + b > 6 {
                    return Err("unsupported repayment pool".into());
                }
                Some([a, b])
            } else {
                None
            },
        },
        chain: has("--chain"),
        reserve: has("--reserve"),
        retouch: uint("--retouch", 0)?,
        close: uint("--close", 0)?,
        credit: uint("--credit", 0)?,
        rounds: uint("--rounds", 4)?,
        hold: uint("--hold", 1)?,
        carry: uint("--carry", 8)?,
        probes: uint("--probes", 80)?,
        support: uint("--support", 0)?,
        reach: uint("--reach", 3)?,
        sites: uint("--sites", 23)?,
        min: uint("--min", 6)?,
        max: uint("--max", 12)?,
        stride: uint("--gap", 2)?,
        beam: uint("--beam", 160)?,
        alias: uint("--slots", 6)?,
        delay: uint("--delay", 1)?
            .try_into()
            .map_err(|_| "invalid delay")?,
        drop: uint("--drop", 0)?,
        detail: has("--detail"),
        check_all: has("--check-all"),
    };
    if let Some(displacement) = optional("--overdraw")? {
        if has("--no-defects") {
            return Err("overdraw requires capacity defects".into());
        }
        c.recovery = Some(charge::repair::Settings {
            displacement,
            radius: uint("--radius", 12)?,
            contacts: uint("--contacts", 2)?,
            tries: uint("--tries", 1)?,
            mode: uint("--flex", 3)?,
            gain: val("--gain")
                .unwrap_or_else(|| "1".into())
                .parse()
                .map_err(|_| "invalid gain")?,
            pair: c.joint.pair,
            balance: charge::repair::Balance {
                lines: uint("--balance", 0)?,
                depth: uint("--layers", usize::from(uint("--balance", 0)? > 0))?,
                mask: uint("--shift", 0)?,
            },
            lend: charge::repair::Lending {
                width: uint("--lend", 0)?,
                donor: uint("--donor", 0)?,
                mask: uint("--lend-mask", 15)?,
            },
        });
    }
    if let Some(gap) = optional("--lift")? {
        use sutro_fragment::parity::marginal::frontier::forks::order;
        let displacement = uint("--overdraw", 4)?;
        let flex = uint("--flex", 3)?;
        if [
            "--balance",
            "--lend",
            "--layers",
            "--shift",
            "--gain",
            "--tries",
            "--contacts",
            "--donor",
            "--lend-mask",
        ]
        .iter()
        .any(|flag| has(flag))
        {
            return Err("line overdraw settings cannot be combined with --lift".into());
        }
        if flex > 15 || displacement > 31 {
            return Err("invalid product lift flex or displacement".into());
        }
        let pair = c.joint.pair.unwrap_or([1, 2]);
        let target = if let Some(spec) = val("--origin") {
            let (a, b) = spec
                .split_once(',')
                .ok_or("expected --origin RECEIVER,MOVED")?;
            Some([
                a.parse().map_err(|_| "invalid receiver")?,
                b.parse().map_err(|_| "invalid remote")?,
            ])
        } else {
            None
        };
        c.lift = Some(charge::lift::Settings {
            gap,
            price: uint("--lift-price", 2)?,
            depth: uint("--lift-depth", 3)?,
            mask: uint("--lift-mask", 59)?,
            target,
            tiers: pair,
            order: order::Options {
                lag: displacement,
                lead: displacement,
                ..Default::default()
            },
            flex: order::Flexibility {
                local_terms: flex & 1 != 0,
                alias_reads: flex & 2 != 0,
                bridges: flex & 4 != 0,
                tie_mask: if flex & 8 != 0 { 257 } else { 0 },
                ..Default::default()
            },
            radius: uint("--radius", 10)?,
            debt: request.debt,
        });
    }
    if !has("--lift")
        && ["--origin", "--lift-price", "--lift-depth", "--lift-mask"]
            .iter()
            .any(|flag| has(flag))
    {
        return Err("product placement requires --lift".into());
    }
    if c.min == 0
        || c.credit > 8
        || c.joint.method > 5
        || c.min > c.max
        || c.max > 32
        || c.stride == 0
        || c.beam == 0
        || c.delay > 3
        || c.sites > 127
        || c.reach > 32
        || c.probes == 0 && c.support == 0
        || c.lines == 0
        || axes == 0
        || axes & !2051 != 0
    {
        return Err("invalid repayment search settings".into());
    }
    if has("--submit") && has("--file") {
        return Err("select an archived parent when submitting".into());
    }
    let repeat = uint("--repeat", 1)?;
    if repeat == 0 {
        return Err("expected at least one repetition".into());
    }
    Ok(Some(Command {
        c,
        repeat,
        stride: uint("--stride", 7)? as u64,
        check: has("--check"),
        submit: has("--submit"),
        parent: val("--parent").unwrap_or_else(|| "best".into()),
        file: val("--file"),
        save: val("--save").map(PathBuf::from),
        out: val("--out"),
        args,
    }))
}
