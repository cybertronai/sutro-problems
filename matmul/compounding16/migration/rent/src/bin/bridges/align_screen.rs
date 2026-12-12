//! Bound an extension by the latest available sequence of free cuts.
//! Count even mutually exclusive releases as available. An empty cut
//! in this optimistic inventory rules out the proposed extension.
use super::{Index, Prices, Run, Site, SIZE};
use crate::Z;

pub(super) struct Screen {
    next: Vec<[usize; Z]>,
    releases: [Vec<(usize, usize)>; Z],
    pub allowed: [u16; SIZE],
}

fn support(mut rows: [u16; SIZE], n: usize) -> [u16; SIZE] {
    // Every nontrivial edge in a permutation belongs to a cycle.
    let mut through = rows;
    for k in 0..n {
        let reach = through[k];
        for row in &mut through[..n] {
            if *row >> k & 1 != 0 {
                *row |= reach;
            }
        }
    }
    for (i, mask) in rows.iter_mut().enumerate().take(n) {
        for (j, paths) in through.iter().enumerate().take(n) {
            if paths >> i & 1 == 0 {
                *mask &= !(1 << j);
            }
        }
    }
    rows
}
impl Screen {
    pub fn new(t: &Index<'_>, enabled: bool) -> Self {
        let mut next = vec![];
        if enabled {
            let n = t.free.len();
            next.resize(n, [n; Z]);
            let mut first = [n; Z];
            for i in (0..n).rev() {
                for (z, k) in first.iter_mut().enumerate().skip(1) {
                    if t.free[i][z] == 0 {
                        *k = i;
                    }
                }
                next[i] = first;
            }
        }
        Self {
            next,
            releases: Default::default(),
            allowed: [u16::MAX; SIZE],
        }
    }
    pub fn permits(&self, z: usize, old_end: usize, at: usize) -> bool {
        if at < old_end || self.next.is_empty() {
            return true;
        }
        let mut k = self.next[old_end][z];
        while k <= at {
            let mut end = k;
            for &(a, b) in &self.releases[z] {
                if a <= k {
                    end = end.max(b);
                }
            }
            if end == k {
                return false;
            }
            k = self.next[end][z];
        }
        true
    }
}
impl Run<'_, '_> {
    pub(super) fn screen(&mut self, sites: &[Site]) {
        let t = self.t;
        let n = sites.len();
        self.screen.allowed = [u16::MAX; SIZE];
        let mut lower = [[usize::MAX; SIZE + 1]; SIZE];
        for (j, src) in sites.iter().enumerate() {
            for (p, q) in src.ports.iter().enumerate() {
                let v = q.src;
                lower[j][p] = self.prior[v].max(t.lives[v].0 + 1);
            }
        }
        let prices = Prices::default();
        for round in 1..=self.c.align_prune {
            for s in &mut self.screen.releases {
                s.clear();
            }
            for (j, src) in sites.iter().enumerate() {
                for (p, q) in src.ports.iter().enumerate() {
                    let v = q.src;
                    let end = t.lives[v].1;
                    if end == q.at + 1 && lower[j][p] < end {
                        self.screen.releases[super::slot(self.c.align_pool, t.p.tiers[v])]
                            .push((lower[j][p], end));
                    }
                }
            }
            if round == self.c.align_prune {
                break;
            }
            let mut active = [0u16; SIZE];
            for (i, dst) in sites.iter().enumerate() {
                for (j, src) in sites.iter().enumerate() {
                    if self.screen.allowed[i] >> j & 1 != 0
                        && self.edge(dst, src, &prices).is_some()
                    {
                        active[i] |= 1 << j;
                    }
                }
            }
            self.screen.allowed = support(active, n);
            let mut changed = false;
            for (j, src) in sites.iter().enumerate() {
                for (p, q) in src.ports.iter().enumerate() {
                    let v = q.src;
                    if t.lives[v].1 != q.at + 1 {
                        continue;
                    }
                    // A non-mandatory operand might use an alternative
                    // alias. Then the old source can retire immediately
                    // after its last unaffected read.
                    if t.lives[v].2 > 1 && self.c.align_mode & 1 == 0 {
                        continue;
                    }
                    let at = sites
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| self.screen.allowed[*i] >> j & 1 != 0)
                        .map(|(_, dst)| dst.ports[p].at + 1)
                        .min()
                        .expect("identity arc");
                    if at > lower[j][p] {
                        lower[j][p] = at;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn supported_edges_lie_on_a_cycle() {
        let mut a = [0u16; SIZE];
        a[..4].copy_from_slice(&[0b0011, 0b1110, 0b0101, 0b1000]);
        let kept = support(a, 4);
        assert_eq!(&kept[..4], &[0b0011, 0b0110, 0b0101, 0b1000]);
    }
}
