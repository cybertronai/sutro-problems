//! Remove the two domains at a crossing, then quotient the remaining
//! solutions by the ordinary zero-cost moves. A projected vector records
//! exactly which parity tests the missing pair of domains would fail.
//! A representative still includes all 256 decisions for reconstruction.
use super::{Form, Hull, System, VARS};
use crate::weave::{mix, Board, Problem, Settings, Solution};

#[derive(Default, Copy, Clone)]
struct Move {
    defect: u32,
    rows: [u16; 16],
}
impl Move {
    fn xor(&mut self, b: Self) {
        self.defect ^= b.defect;
        for (r, s) in self.rows.iter_mut().zip(b.rows) {
            *r ^= s;
        }
    }
    fn column(&self, m: usize) -> u16 {
        let mut v = 0;
        for (i, &r) in self.rows.iter().enumerate() {
            v |= ((r >> m) & 1) << i;
        }
        v
    }
    fn line(&self, i: usize) -> u16 {
        if i < 16 {
            self.rows[i]
        } else {
            self.column(i - 16)
        }
    }
    fn weight(&self) -> u32 {
        let n: u32 = self.rows.iter().map(|r| r.count_ones()).sum();
        n.min(256 - n)
    }
    fn solution(self) -> Solution {
        let mut mask = [0; 32];
        mask[..16].copy_from_slice(&self.rows);
        for j in 0..16 {
            mask[16 + j] = self.column(j);
        }
        let mut s = Solution { mask, delta: 0 };
        if s.flips() > 128 {
            s.mask = s.mask.map(|m| !m);
        }
        s
    }
}
impl Hull {
    // Canonical remainder is linear over GF(2), so two representatives
    // have equal remainders precisely when their difference is allowed.
    fn residue(&self, mut mask: u16) -> u16 {
        for j in (0..16).rev() {
            if mask >> j & 1 != 0 {
                mask ^= self.basis[j];
            }
        }
        mask
    }
}

pub struct Projection {
    pub board: Board,
    domains: [Hull; 32],
    pub restricted: usize,
}

#[derive(Default)]
pub struct Classes {
    pub rank: usize,
    pub kernel: usize,
    pub examined: usize,
    pub single: u32,
    pub proposals: Vec<(u32, Solution)>,
}
impl Projection {
    pub fn new(problem: &Problem, id: usize) -> Result<Self, String> {
        let board = Board::new(problem, id, Settings::default())?;
        let mut restricted = 0;
        let domains = std::array::from_fn(|i| {
            let mut h = Hull::default();
            h.extend(u16::MAX);
            let mut n = 0;
            let mut zero = false;
            for &(m, d) in &board.costs[i].masks {
                if d <= 0 {
                    h.extend(m);
                    n += 2;
                    zero |= m == 0;
                }
            }
            if !zero || n != 1 << h.dim {
                // A non-affine table is restricted to no swap or full reversal, never relaxed
                // to its hull. Unchanged and fully reversed labels always
                // have a valid replay on the original schedule.
                restricted += 1;
                h = Hull::default();
                h.extend(u16::MAX);
            }
            h
        });
        Ok(Self {
            board,
            domains,
            restricted,
        })
    }
    pub(crate) fn code(&self, k: usize, m: usize) -> Code {
        Code::new(&self.domains, [k, m + 16], false)
    }
    pub(crate) fn pinned(&self, k: usize, m: usize) -> Code {
        Code::new(&self.domains, [k, m + 16], true)
    }
    pub(crate) fn parallel(&self, pair: [usize; 2]) -> Code {
        Code::new(&self.domains, pair.map(|m| m + 16), false)
    }
    pub fn classes(&self, k: usize, m: usize, limit: super::Limits, vary: bool) -> Classes {
        classes(&self.domains, k, m, limit, vary)
    }
}
fn quotient(domains: &[Hull; 32], [k, n]: [usize; 2]) -> (Vec<Move>, Vec<Move>, u32) {
    let mut system = System::new();
    system.add(Form::variable(255));
    for (i, &h) in domains.iter().enumerate() {
        if i != k && i != n {
            assert!(h.require(&mut system, i));
        }
    }
    let mut directions = [Move::default(); VARS];
    for (v, f) in system.reduce().iter().enumerate() {
        f.visit(|i| directions[i].rows[v / 16] |= 1 << (v % 16));
    }
    let residue = |a, b| {
        let x = domains[k].residue(a);
        let y = domains[n].residue(b);
        x as u32 | ((y as u32) << 16)
    };
    let mut basis = [Move::default(); 32];
    let mut kernel = Vec::new();
    for mut d in directions {
        if d.rows == [0; 16] {
            continue;
        }
        d.defect = residue(d.line(k), d.line(n));
        loop {
            if d.defect == 0 {
                kernel.push(d);
                break;
            }
            let i = d.defect.trailing_zeros() as usize;
            if basis[i].defect == 0 {
                basis[i] = d;
                break;
            }
            d.xor(basis[i]);
        }
    }
    let basis = basis
        .into_iter()
        .filter(|m| m.defect != 0)
        .collect::<Vec<_>>();
    let single = if k < 16 {
        residue(1 << (n - 16), 1 << k)
    } else {
        0
    };
    (basis, kernel, single)
}
fn classes(domains: &[Hull; 32], k: usize, m: usize, limit: super::Limits, vary: bool) -> Classes {
    let (basis, kernel, single) = quotient(domains, [k, m + 16]);
    let mut out = Classes {
        rank: basis.len(),
        kernel: kernel.len(),
        single,
        ..Classes::default()
    };
    let size = 1u64 << out.rank;
    let stride = mix(limit.seed) | 1;
    let mut choices = Vec::new();
    for i in 0..size.min(limit.nodes as u64) {
        let mut bits = if size <= limit.nodes as u64 {
            i
        } else {
            i.wrapping_mul(stride).wrapping_add(limit.seed) & (size - 1)
        };
        let mut v = Move::default();
        while bits != 0 {
            v.xor(basis[bits.trailing_zeros() as usize]);
            bits &= bits - 1;
        }
        if v.defect == 0 || v.defect == out.single {
            continue;
        }
        out.examined += 1;
        let salt = mix(limit.seed ^ v.defect as u64);
        for (j, &u) in kernel.iter().enumerate() {
            let mut q = v;
            q.xor(u);
            if if vary {
                mix(salt ^ j as u64) & 1 != 0
            } else {
                q.weight() < v.weight()
            } {
                v = q;
            }
        }
        let weight = v.weight();
        if weight < limit.minimum as u32 {
            continue;
        }
        let key = (if vary { 0 } else { weight }, salt);
        choices.push((key, v));
    }
    choices.sort_unstable_by_key(|v| v.0);
    out.proposals.extend(
        choices
            .into_iter()
            .take(limit.draws)
            .map(|(_, v)| (v.defect, v.solution())),
    );
    out
}

/// Binary code on the two active 16-bit masks. The two occurrences of
/// the crossing itself share one decision. Retain witnesses to lift
/// any codeword back to a complete grid after the joint scheduling pass.
#[derive(Clone, Copy, Default)]
pub(crate) struct Span {
    rows: [u32; 32],
    pub rank: usize,
}
impl Span {
    pub fn reduce(&self, mut v: u32) -> u32 {
        let mut left = 0;
        while v != 0 {
            let i = v.trailing_zeros() as usize;
            if self.rows[i] == 0 {
                left |= 1 << i;
                v &= v - 1;
            } else {
                v ^= self.rows[i];
            }
        }
        left
    }
    pub fn insert(&mut self, mut v: u32) {
        while v != 0 {
            let i = v.trailing_zeros() as usize;
            if self.rows[i] == 0 {
                self.rows[i] = v;
                self.rank += 1;
                return;
            }
            v ^= self.rows[i];
        }
    }
}
pub(crate) struct Code {
    pub full: Span,
    pub ordinary: Span,
    pub single: u32,
    pub class: u32,
    lifts: [Move; 32],
    silent: Vec<Move>,
}
impl Code {
    fn new(domains: &[Hull; 32], [k, n]: [usize; 2], pinned: bool) -> Self {
        let (basis, kernel, class) = quotient(domains, [k, n]);
        let m = n - 16;
        let mut full = Span::default();
        let mut ordinary = Span::default();
        let mut lifts = [Move::default(); 32];
        let mut silent = Vec::new();
        for mut d in kernel.into_iter().chain(basis) {
            // Mobile products choose their own order, so this orientation
            // can be fixed at the crossing by complementing all labels.
            if pinned && d.rows[k] >> m & 1 != 0 {
                d.rows = d.rows.map(|v| !v);
            }
            let mut active = d.line(k) as u32 | ((d.line(n) as u32) << 16);
            if d.defect == 0 {
                ordinary.insert(active);
            }
            loop {
                if active == 0 {
                    silent.push(d);
                    break;
                }
                let i = active.trailing_zeros() as usize;
                if full.rows[i] == 0 {
                    full.insert(active);
                    lifts[i] = d;
                    break;
                }
                active ^= full.rows[i];
                d.xor(lifts[i]);
            }
        }
        let mut single = if k < 16 {
            (1 << m) | (1 << (k + 16))
        } else {
            0
        };
        if pinned || k == 15 && m == 15 {
            single = !single;
        }
        debug_assert_eq!(full.reduce(single), 0);
        Self {
            full,
            ordinary,
            single,
            class,
            lifts,
            silent,
        }
    }
    pub fn lift(&self, mut bits: u32, seed: u64) -> Result<(u32, Solution), String> {
        let mut v = Move::default();
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            if self.full.rows[i] == 0 {
                return Err("active masks have no full grid extension".into());
            }
            v.xor(self.lifts[i]);
            bits ^= self.full.rows[i];
        }
        for (i, &d) in self.silent.iter().enumerate() {
            let mut q = v;
            q.xor(d);
            let take = if seed == 0 {
                q.weight() < v.weight()
            } else {
                mix(seed ^ i as u64) & 1 != 0
            };
            if take {
                v = q;
            }
        }
        Ok((v.defect, v.solution()))
    }
}

#[cfg(test)]
impl Code {
    pub fn words(&self) -> Vec<u32> {
        assert!(self.full.rank <= 8);
        let mut words = vec![0];
        for &v in &self.full.rows {
            if v != 0 {
                for j in 0..words.len() {
                    words.push(words[j] ^ v);
                }
            }
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_single_crossing_survives_when_no_other_move_is_allowed() {
        let mut h = Hull::default();
        h.extend(u16::MAX);
        let c = super::super::Limits {
            nodes: 1000,
            draws: 1000,
            ..Default::default()
        };
        let d = classes(&[h; 32], 2, 4, c, false);
        assert_eq!((d.rank, d.kernel), (1, 0));
        assert!(d.proposals.is_empty());
    }
    #[test]
    fn remaining_thirty_domains_are_preserved_by_every_lift() {
        let mut h = Hull::default();
        h.extend(u16::MAX);
        let mut domains = [h; 32];
        domains[4].extend(1 << 2);
        domains[8].extend(1 << 2);
        domains[16].extend(1 << 1);
        let c = super::super::Limits {
            nodes: 1000,
            draws: 1000,
            seed: 777,
            ..Default::default()
        };
        for vary in [false, true] {
            let d = classes(&domains, 1, 2, c, vary);
            assert_eq!(d.rank, 4);
            assert_eq!(d.proposals.len(), 14);
            let mut seen = std::collections::BTreeSet::new();
            for (defect, s) in d.proposals {
                assert!(seen.insert(defect));
                let mut expected = 0;
                for (i, domain) in domains.iter().enumerate() {
                    let r = domain.residue(s.mask[i]);
                    match i {
                        1 => expected |= r as u32,
                        18 => expected |= (r as u32) << 16,
                        _ => assert_eq!(r, 0),
                    }
                }
                assert_eq!(expected, defect);
            }
        }
    }
}
