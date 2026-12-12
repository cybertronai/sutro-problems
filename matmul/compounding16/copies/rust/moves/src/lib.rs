//! Shift or exchange product operations while preserving each output reduction.
mod chain;
mod color;
mod eject;
mod exchange;
mod fold;
mod pair;
mod route;
mod timeline;
pub use timeline::sweep;
#[derive(Clone, Debug)]
pub struct Config {
    pub seed: u64,
    pub direction: String,
    pub region: String,
    pub span: usize,
    pub count: usize,
    pub width: usize,
    pub pref: i32,
    pub mode: usize,
    pub live: usize,
    pub add: usize,
    pub loss: usize,
    pub trials: usize,
    pub limit: usize,
    pub neutral: f64,
    pub blockers: usize,
    pub kind: String,
    pub resolver: String,
    pub spend: i32,
    /// Number of subintervals per base scheduling tick.
    pub resolution: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 343747,
            direction: "end".into(),
            region: "all".into(),
            span: 80,
            count: 1200,
            width: 5,
            pref: 0,
            mode: 0,
            live: 4,
            add: 4,
            loss: 2,
            trials: 2,
            limit: 9,
            neutral: 0.85,
            blockers: 0,
            kind: "cheap".into(),
            resolver: "cbs".into(),
            spend: 0,
            resolution: 1,
        }
    }
}

#[derive(Default, Debug)]
pub struct Stats {
    pub offers: usize,
    pub tested: usize,
    pub placements: usize,
    pub solves: usize,
    pub visits: u64,
    pub promising: usize,
    pub nodes: usize,
    pub capped: usize,
    pub gain: i32,
    pub events: Vec<(usize, usize, i32)>,
    /// SSA indices near both ends of a shift in the returned program.
    pub anchors: Vec<usize>,
}

#[cfg(test)]
mod tests;
