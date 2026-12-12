//! Replay an accepted improvement at the exact same RNG state, then
//! minimize the preceding neutral proposals by deleting blocks. Every
//! replay starts from a fresh copy of the archived program.
use crate::{conflict::Solver, frame::Frame, Options};
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_copy_search::Mt;

struct Edit {
    t: usize,
    trial: usize,
    allowance: i32,
    state: Mt,
}
fn step(
    f: &mut Frame,
    s: &mut Solver,
    t: usize,
    allowance: i32,
    cfg: &Options,
    rng: &mut Mt,
) -> Option<i32> {
    let (a, b, g) = f.ports(t);
    let price = f.ins[a].cost + f.ins[b].cost + f.outs[g].cost;
    f.book_input(a, true);
    f.book_input(b, true);
    f.book_output(g, true);
    let choice = s.solve(f, &[a, b], g, price + allowance, cfg, rng);
    let result = choice.map(|chosen| {
        let gain = price - chosen.cost();
        f.assign_input(a, chosen.ins[0].clone());
        f.assign_input(b, chosen.ins[1].clone());
        f.assign_output(g, chosen.out);
        gain
    });
    f.book_input(a, false);
    f.book_input(b, false);
    f.book_output(g, false);
    result
}
pub fn explain(
    db: &mut Archive,
    parent: &str,
    seed: u64,
    neutral: f64,
    cfg: &Options,
    publish: bool,
) -> Result<Value, String> {
    let start = Instant::now();
    let mut rng = Mt::python(seed);
    let key = db.identify(parent)?;
    let p = Program::parse(&db.fetch(&key)?)?;
    let mut base = Frame::new(p.clone(), 1)?;
    let mut s = Solver::new(base.room.n);
    let mut order = base.products.clone();
    rng.shuffle(&mut order);
    let mut edits = vec![];
    let mut target = None;
    for (trial, t) in order.into_iter().enumerate() {
        let allowance = if rng.chance() < neutral { 0 } else { -1 };
        let edit = Edit {
            t,
            trial,
            allowance,
            state: rng.clone(),
        };
        if let Some(gain) = step(&mut base, &mut s, t, allowance, cfg, &mut rng) {
            if gain > 0 {
                target = Some(edit);
                break;
            }
            edits.push(edit);
        }
    }
    let win = target.ok_or("no accepted improvement in this pass")?;
    let reference = base.price();
    let mut calls = 0usize;
    let mut replay = |which: &[usize]| -> Result<bool, String> {
        calls += 1;
        let mut f = Frame::new(p.clone(), 1)?;
        for &i in which {
            let edit = &edits[i];
            if step(
                &mut f,
                &mut s,
                edit.t,
                edit.allowance,
                cfg,
                &mut edit.state.clone(),
            ) != Some(0)
            {
                return Ok(false);
            }
        }
        let gain = step(
            &mut f,
            &mut s,
            win.t,
            win.allowance,
            cfg,
            &mut win.state.clone(),
        );
        Ok(gain.is_some() && f.price() <= reference)
    };
    let direct = replay(&[])?;
    let mut keep = if direct {
        vec![]
    } else {
        (0..edits.len()).collect::<Vec<_>>()
    };
    // Start by retaining half the accepted edits. If neither half works
    // remove smaller blocks, ending with all single-edit deletions.
    let mut chunk = keep.len().div_ceil(2);
    while chunk > 0 {
        let mut i = 0;
        while i < keep.len() {
            let mut short = keep.clone();
            short.drain(i..(i + chunk).min(keep.len()));
            if replay(&short)? {
                keep = short
            } else {
                i += chunk
            }
        }
        chunk /= 2;
    }
    // A prior deletion can make an earlier edit redundant.
    loop {
        let n = keep.len();
        for j in (0..n).rev() {
            let mut short = keep.clone();
            short.remove(j);
            if replay(&short)? {
                keep = short
            }
        }
        if n == keep.len() {
            break;
        }
    }
    assert!(replay(&keep)?);
    let mut subsets = vec![];
    if keep.len() <= 10 {
        for mask in 0..(1 << keep.len()) {
            let selected = keep
                .iter()
                .enumerate()
                .filter(|(j, _)| mask & (1usize << j) != 0)
                .map(|(_, i)| *i)
                .collect::<Vec<_>>();
            subsets.push(replay(&selected)?);
        }
    }
    let mut f = Frame::new(p.clone(), 1)?;
    let mut previous = key.clone();
    let mut chain = vec![];
    for edit in keep.iter().map(|&i| &edits[i]).chain(std::iter::once(&win)) {
        let (a, b, g) = f.ports(edit.t);
        let before = [f.ins[a].cost, f.ins[b].cost, f.outs[g].cost];
        let now = Instant::now();
        let delta = step(
            &mut f,
            &mut s,
            edit.t,
            edit.allowance,
            cfg,
            &mut edit.state.clone(),
        )
        .unwrap();
        let after = [f.ins[a].cost, f.ins[b].cost, f.outs[g].cost];
        let q = f.build()?;
        let ir = q.emit()?;
        let sha = sha256(&ir);
        let elapsed = now.elapsed().as_secs_f64();
        if publish {
            let note=format!("Replay a reduced sequence at the original random state. Product {}, output {}, pass seed {seed}.",edit.t,g);
            db.submit(&ir, &previous, "rust_witness", &note, elapsed)?;
        } else if db.official(&ir)?["score"] != q.score() {
            return Err("verification failed".into());
        }
        chain.push(json!({"index":edit.trial,"product":edit.t,"inputs":[a,b],"output":g,
             "allowance":edit.allowance,"before":before,"after":after,"gain":delta,"sha":sha,"score":q.score()}));
        previous = sha;
    }
    Ok(
        json!({"seed":seed,"parent":key,"neutral":neutral,"start":p.score(),"accepted_before":edits.len(),
      "trial":win.trial,"direct":direct,"retained":keep.len(),"tests":calls,"score":f.price(),
      "chain":chain,"subsets":subsets,"elapsed":start.elapsed().as_secs_f64()}),
    )
}
