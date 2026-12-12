//! Optional early exit for local exchange searches only.
//!
//! The LP maximizes gain, so omitting cuts and allowing nonzero
//! stabilization slacks relaxes it. Missing columns move the other way.
//! At the current dual prices, increase the owner dual for each original
//! value by the largest positive reduced cost of a missing replacement
//! assigned to that owner. Its RHS is one. An output exchange occupies
//! every member of its block, so assigning the entire deficit to just one
//! of these members also suffices. Read plans share the same root row.
//! This is a floating search filter. We never write a price certificate
//! from this estimate or report it as a new score.
use super::*;

#[derive(Default)]
pub(super) struct Screen {
    deficit: Vec<f64>,
}
impl Screen {
    pub fn reset(&mut self, n: usize) {
        self.deficit.resize(n, 0.);
        self.deficit.fill(0.);
    }
    #[inline]
    pub fn include(&mut self, v: usize, delta: f64) {
        if let Some(d) = self.deficit.get_mut(v) {
            assert!(delta.is_finite());
            *d = d.max(delta);
        }
    }
    pub fn missing_cost(&self) -> f64 {
        self.deficit.iter().sum()
    }
}
impl Columns {
    pub fn screen_inputs(
        &mut self,
        p: &Program,
        live: &[Life],
        dual: &[f64],
        prefix: &[Vec<f64>],
        extra: &[(usize, usize)],
    ) {
        for &(kind, index) in extra {
            if kind != trees::TREE {
                continue;
            }
            let alt = &self.trees.variants[index];
            let g = &self.trees.group[alt.root];
            let old = g
                .members
                .iter()
                .map(|&v| {
                    let (a, b, w) = live[v];
                    let z = p.tiers[v];
                    (z * w) as f64 + prefix[z][b] - prefix[z][a] - dual[v]
                })
                .sum::<f64>();
            let cost = alt
                .values
                .iter()
                .map(|&(_, z, a, b, w)| (z * w) as f64 + prefix[z][b] - prefix[z][a])
                .sum::<f64>();
            let links = self.trees.binding[index]
                .iter()
                .map(|&(i, _)| dual[i] * self.trees.sign(g.root, i))
                .sum::<f64>();
            self.screen.include(g.root, old - cost - links);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_price_per_owner() {
        let mut s = Screen::default();
        s.reset(10);
        s.include(2, 0.125);
        s.include(2, 0.25);
        s.include(3, -1.0);
        s.include(8, 0.125);
        assert_eq!(s.missing_cost(), 0.375);
        s.reset(10);
        assert_eq!(s.missing_cost(), 0.);
    }
}
