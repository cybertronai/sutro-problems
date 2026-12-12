//! Try to order transfers from a relaxed allocation at identical cost.
use serde_json::{json, Value};
use std::{fs, time::Instant};
use sutro16::{sha256, Archive, Code, Program};
use sutro_pack::serialize::{conflicts, read_proposal as read, repair};

fn arithmetic(p: &Program) -> Result<Vec<(Code, u32)>, String> {
    let tags = p.tags()?;
    Ok(p.ops
        .iter()
        .zip(&tags[512..])
        .filter_map(|(op, &v)| match op.code {
            Code::Copy => None,
            Code::Mul => Some((Code::Mul, v)),
            Code::Add => Some((Code::Add, v >> 16)),
        })
        .collect())
}
fn label(tag: u32) -> String {
    if tag >> 31 != 0 {
        let v = tag & 511;
        format!(
            "{}[{},{}]",
            if v < 256 { "A" } else { "B" },
            (v / 16) % 16,
            v % 16
        )
    } else {
        format!("C[{},{}]", (tag >> 20) % 16, (tag >> 16) % 16)
    }
}

/// Keep the overfull provisional allocation separate from admitted programs.
/// The same rule (read, retire final operands, then write) is used for all.
fn timeline(p: &Program, id: Option<&str>, start: usize, end: usize) -> Result<Value, String> {
    let tags = p.tags()?;
    let lives = p.lives();
    let mut occupied = vec![0usize; p.tiers.iter().copied().max().unwrap_or_default().max(17) + 1];
    let mut cost = [0usize; 4];
    let mut copies = 0;
    for &z in &p.tiers[..512] {
        occupied[z] += 1;
    }
    let mut trace = vec![];
    let mut bad = vec![];
    for (i, op) in p.ops.iter().enumerate() {
        let (index, code) = match op.code {
            Code::Copy => (0, "copy"),
            Code::Mul => (1, "mul"),
            Code::Add => (2, "add"),
        };
        copies += usize::from(index == 0);
        let mut sources = vec![];
        for v in [op.a, op.b]
            .into_iter()
            .take(if index == 0 { 1 } else { 2 })
        {
            let tier = p.tiers[v];
            cost[index] += tier;
            if lives[v].1 == i + 1 {
                occupied[tier] -= 1;
            }
            if (start..end).contains(&i) {
                sources.push(json!([label(tags[v]), tier]));
            }
        }
        let dest = 512 + i;
        let tier = p.tiers[dest];
        occupied[tier] += 1;
        if occupied[tier] > 2 * tier - 1 {
            bad.push((i, tier));
        }
        if (start..end).contains(&i) {
            trace.push(json!({"step":i+1,"op":code,"sources":sources,"tier":tier,
                "name":label(tags[dest]),"slots":[occupied[1],occupied[17]],"output":lives[dest].1==p.ops.len()+1}));
        }
    }
    cost[3] = p.outputs.iter().map(|&v| p.tiers[v]).sum();
    if cost.iter().sum::<usize>() != p.verify()? || (id.is_some() && !bad.is_empty()) {
        return Err("inconsistent read history".into());
    }
    Ok(
        json!({"sha":id,"conflicts":bad,"cost":cost,"copies":copies,"score":p.score(),"trace":trace}),
    )
}

fn study(args: &[String]) -> Result<(), String> {
    if args.len() != 5 && !(args.len() == 7 && args[5] == "--check") {
        return Err("serialize --study RELAXED.json PARENT FIRST BEST [--check STUDY.json]".into());
    }
    let mut db = Archive::open()?;
    let provisional = read(&args[1])?;
    let failures = conflicts(&provisional);
    if failures.len() != 1 || failures[0].1 != 1 {
        return Err("expected one tier 1 conflict".into());
    }
    let first = failures[0].0;
    let (lo, hi) = (first.checked_sub(7).ok_or("short prefix")?, first + 9);
    let mut data = vec![];
    let mut changes = vec![];
    let order = arithmetic(&provisional)?;
    for arg in &args[2..5] {
        let id = db.identify(arg)?;
        let text = db.fetch(&id)?;
        let p = Program::parse(&text)?;
        if p.ops.len() < hi || sha256(&text) != id || db.official(&text)?["score"] != p.verify()? {
            return Err("unverified witness".into());
        }
        p.addresses()?;
        let roles = arithmetic(&p)?;
        if roles.len() != order.len() {
            return Err("operation count changed".into());
        }
        changes.push(order.iter().zip(&roles).filter(|(a, b)| a != b).count());
        data.push(timeline(&p, Some(&id), lo, hi)?);
    }
    if changes[0] != 0
        || changes[2] == 0
        || data[0]["score"] != provisional.score() + 1
        || data[1]["score"] != provisional.score()
        || data[2]["score"] != provisional.score() - 1
    {
        return Err("unexpected repair relationship".into());
    }
    data.insert(1, timeline(&provisional, None, lo, hi)?);
    changes.insert(1, 0);
    let digest = sha256(&fs::read_to_string(&args[1]).map_err(|e| e.to_string())?);
    let report = json!({"source":digest,"programs":data,"positions":changes,"step":first+1,"start":lo+1,"end":hi});
    if args.len() == 7 {
        let target: Value = serde_json::from_slice(&fs::read(&args[6]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if report != target {
            return Err("repair history changed".into());
        }
        println!("Verified three programs and one provisional storage conflict");
    } else {
        println!("{}", report);
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    if arguments.first().is_some_and(|s| s == "--study") {
        return study(&arguments);
    }
    if !(arguments.len() == 3 || arguments.len() == 4 && arguments[3] == "--submit") {
        return Err("serialize PARENT RELAXED.json OUTPUT.ir [--submit]".into());
    }
    let mut db = Archive::open()?;
    let parent = db.identify(&arguments[0])?;
    let original = Program::parse(&db.fetch(&parent)?)?;
    let mark = Instant::now();
    let p = read(&arguments[1])?;
    if arithmetic(&p)? != arithmetic(&original)? {
        return Err("arithmetic differs from parent".into());
    }
    let trouble = conflicts(&p);
    eprintln!(
        "checking {} conflicts at {:?}",
        trouble.len(),
        trouble.iter().take(12).collect::<Vec<_>>()
    );
    let q = repair(&p, 400_000)?;
    if arithmetic(&p)? != arithmetic(&q)? {
        return Err("reordered arithmetic".into());
    }
    let ir = q.emit()?;
    let mut proof = db.official(&ir)?;
    if proof["score"] != q.score() || proof["sha256"] != sha256(&ir) {
        return Err("checker mismatch".into());
    }
    fs::write(&arguments[2], &ir).map_err(|e| e.to_string())?;
    if arguments.len() == 4 {
        let rec=db.submit(&ir,&parent,"rust_serialize","Fit the relaxed input transfers into real storage by reordering copies at unchanged prices and fixed arithmetic order.",mark.elapsed().as_secs_f64())?;
        proof["receipt"] = json!(rec.seq);
    }
    println!(
        "{}",
        json!({"parent":parent,"proof":proof,"conflicts":trouble,"seconds":mark.elapsed().as_secs_f64()})
    );
    Ok(())
}
