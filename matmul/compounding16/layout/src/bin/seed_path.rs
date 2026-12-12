//! Print the final 16x16 program to stdout. Report each verified stage on stderr.
use sutro_layout::strip::{rebuild_physical, rebuild_seed};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let observe = |name: &str, score: usize, sha: &str| eprintln!("{name} {score} {sha}");
    let ir = match &args[..] {
        [] => rebuild_seed(observe)?,
        [flag] if flag == "--physical" => rebuild_physical(observe)?,
        [flag] if matches!(flag.as_str(), "-h" | "--help") => {
            println!("seed_path [--physical] writes the program to stdout. Use --physical to include full input routing and later scheduling stages.");
            return Ok(());
        }
        _ => return Err("Use seed_path [--physical]".into()),
    };
    print!("{ir}");
    Ok(())
}
