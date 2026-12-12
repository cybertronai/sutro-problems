//! Optional subsampling of expensive proposals and fixed product bands.
//! Neither operation changes legality or scoring. The cycle solver still
//! checks occupancy outside these regions using the unedited order.
use super::{Config, Draw};

const SAMPLE: usize = 15 << 27;
const BAND: u64 = ((1 << 25) - 1) << 31;
pub(super) const MODES: usize = SAMPLE | BAND as usize;

/// Evaluate on average one contiguous block in each group of this many
/// for inventory and cycle replanning. Use 1 for the original full pass.
/// Also reduce paired candidate and paired repair counts.
pub fn sample(divisor: usize) -> usize {
    (divisor.clamp(1, 16) - 1) << 27
}

/// Focus the walk on a half-open product interval [lo, hi). Encoded
/// settings require the 64-bit platform used for the experiments.
pub fn band(lo: usize, hi: usize) -> usize {
    if lo >= hi || hi > 4096 {
        return 0;
    }
    (((lo as u64) << 31) | ((hi as u64) << 43)) as usize
}
pub(super) fn divisor(cfg: Config) -> usize {
    1 + ((cfg.mode & SAMPLE) >> 27)
}
pub(crate) fn interval(cfg: Config) -> Option<(usize, usize)> {
    let v = cfg.mode as u64;
    let lo = ((v >> 31) & 4095) as usize;
    let hi = ((v >> 43) & 8191) as usize;
    (lo < hi && hi <= 4096).then_some((lo, hi))
}
pub(super) fn draw(cfg: Config, r: &mut Draw, stop: usize) -> usize {
    if let Some((lo, hi)) = interval(cfg) {
        let start = lo.min(stop - 1);
        start + r.number(hi.min(stop) - start)
    } else {
        r.number(stop)
    }
}
pub(crate) fn enabled(cfg: Config, start: usize) -> bool {
    if let Some((lo, hi)) = interval(cfg) {
        if start < lo || start >= hi {
            return false;
        }
    }
    let n = divisor(cfg);
    if n == 1 {
        return true;
    }
    // One run of 48 products per sampled group. At a region edge,
    // the final partial group can receive no draw.
    let block = start / 48;
    let salt = (block / n) as u64;
    let mut r = Draw(cfg.seed ^ salt.wrapping_mul(0x9e3779b97f4a7c15));
    r.number(n) == block % n
}
