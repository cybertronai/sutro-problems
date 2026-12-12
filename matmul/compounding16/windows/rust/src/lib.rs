//! Native physical-window optimization for Sutro 16×16.
pub mod experiment;
pub mod native;
pub mod pack;
pub mod rng;

use sutro16::Program;

/// Search every requested half-open SSA interval and pack compatible strict
/// improvements. The first operation has SSA id 512. The caller owns archive
/// submission and the outer experiment budget.
pub fn repair(
    p: &Program,
    intervals: &[(usize, usize)],
    budget: usize,
    seed: usize,
    jobs: usize,
    policy: &str,
) -> Result<Option<Program>, String> {
    let cfg = native::Settings {
        budget,
        seed,
        jitter: 0,
        extra: -1,
        policy: policy.to_owned(),
    };
    let (offers, _) = native::search(p, intervals, &cfg, jobs)?;
    let chosen = pack::select(offers.iter(), &mut rng::Rng::new(seed as u64), 0);
    if chosen.is_empty() {
        return Ok(None);
    }
    let (result, _) = pack::compatible(p, chosen)?;
    Ok(Some(result.program))
}
