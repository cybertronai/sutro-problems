//! Exercise the fragment solver across varied settings. Pipe the output
//! to sha256sum to compare two builds. Each line contains a solve trace
//! and the hash of the rebuilt program when the solver found a patch.
use sutro16::{sha256, Archive, Program};
use sutro_fragment::{apply, reserve, solve, solve_at, timing, Config, Trace, VARIED};

const INPUTS: [&str; 8] = [
    "f975e0d3", "ef617f63", "7347543d", "a5d2ea64", "06170491", "30319ac6", "5330b63d", "1784a97a",
];

fn main() -> Result<(), String> {
    let n = std::env::args()
        .nth(1)
        .map(|s| s.parse::<usize>().map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or(1024);
    let mut db = Archive::open()?;
    let mut state = 8095311713_u64;
    let mut hits = 0;
    let mut extracted = 0;
    for prefix in INPUTS {
        let key = db.identify(prefix)?;
        let p = Program::parse(&db.fetch(&key)?)?;
        let base = p.verify()? as i32;
        println!("input {key} {base}");
        for limit in 0..4 {
            let t = Trace::new(&p)?
                .with_delay(limit)
                .with_late_exports(limit != 0)
                .with_alias_slots(3 * limit as usize)
                .with_forks(limit != 3);
            for j in (limit as usize..n).step_by(4) {
                let mut draw = |m: usize| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state as usize) % m
                };
                let width = 2 + draw(14);
                let a = draw(4097 - width);
                let mut mode =
                    [0, reserve::RESERVE, reserve::JOINT_BOUND, reserve::OCCUPIED][draw(4)];
                if draw(2) > 0 {
                    mode |= VARIED;
                }
                if draw(2) > 0 {
                    mode |= timing::POOL_OUTPUTS;
                }
                if draw(2) > 0 {
                    mode |= timing::BOUNDARY_COPIES;
                }
                mode |= timing::sum_relays(draw(3))
                    | timing::relays(draw(2))
                    | timing::partials(draw(2));
                let exact = draw(4) == 0;
                let cfg = Config {
                    width: [3, 17, 45, 128, 193, 271, 440][draw(7)],
                    span: [0, 0, 6, 9, 13][draw(5)],
                    choices: 1 + draw(5),
                    seed: draw(usize::MAX) as u64,
                    jitter: [0, 19, 40][draw(3)],
                    pressure: draw(120) as i32,
                    extra: draw(4) as i32 - 1,
                    mode,
                    ..Config::default()
                };
                let Some(f) = t.extract_with(a, a + width, mode) else {
                    println!("{j} skip");
                    continue;
                };
                extracted += 1;
                let (patch, stats) = if exact {
                    solve_at(&f, cfg)
                } else {
                    solve(&f, cfg)
                }?;
                let result = if let Some(e) = patch {
                    let q = apply(&p, vec![&e])?;
                    let actual = q.verify()? as i32;
                    if base - actual != e.gain {
                        return Err(format!("wrong charge {prefix} {j}"));
                    }
                    hits += 1;
                    format!("{} {}", actual, sha256(&q.emit()?))
                } else {
                    String::from("-")
                };
                println!("{j} {a} {width} {stats:?} {result}");
            }
        }
    }
    eprintln!(
        "{} trials, {extracted} extracted, {hits} patches",
        n * INPUTS.len()
    );
    Ok(())
}
