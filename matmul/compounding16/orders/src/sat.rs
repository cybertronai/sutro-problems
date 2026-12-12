//! CNF builder. Literal 1 is true. Cardinality constraints only need
//! the upward implications of a balanced unary counting tree.
use cadical::Solver;
pub type Lit = i32;
pub const YES: Lit = 1;
pub const NO: Lit = -1;
pub struct Formula {
    s: Solver,
    pub vars: i32,
    pub clauses: usize,
    captured: Option<Vec<i32>>,
}
impl Default for Formula {
    fn default() -> Self {
        let mut f = Formula {
            s: Solver::new(),
            vars: 1,
            clauses: 0,
            captured: None,
        };
        f.s.add_clause([YES]);
        f
    }
}
impl Formula {
    /// Record the actual zero-terminated input clauses including the
    /// constant literal. Normal searches do not pay for this buffer.
    pub fn capture(&mut self) {
        assert_eq!((self.vars, self.clauses), (1, 0));
        self.captured = Some(vec![YES, 0]);
    }
    pub fn cnf(&self) -> Option<&[i32]> {
        self.captured.as_deref()
    }
    pub fn var(&mut self) -> Lit {
        self.vars += 1;
        self.vars
    }
    pub fn clause(&mut self, lits: &[Lit]) {
        if lits.contains(&YES) {
            return;
        }
        if let Some(raw) = &mut self.captured {
            raw.extend(lits.iter().copied().filter(|&v| v != NO));
            raw.push(0);
        }
        self.s.add_clause(lits.iter().copied().filter(|&v| v != NO));
        self.clauses += 1;
    }
    pub fn and(&mut self, x: Lit, y: Lit) -> Lit {
        if x == y || y == YES {
            return x;
        }
        if x == YES {
            return y;
        }
        if x == NO || y == NO || x == -y {
            return NO;
        }
        let z = self.var();
        self.clause(&[-z, x]);
        self.clause(&[-z, y]);
        self.clause(&[z, -x, -y]);
        z
    }
    pub fn or(&mut self, x: Lit, y: Lit) -> Lit {
        -self.and(-x, -y)
    }
    pub fn solve(&mut self, conflicts: i32) -> Result<Option<bool>, String> {
        if conflicts > 0 {
            self.s
                .set_limit("conflicts", conflicts)
                .map_err(|e| e.to_string())?;
        }
        Ok(self.s.solve())
    }
    pub fn get(&self, lit: Lit) -> bool {
        self.s.value(lit.abs()).unwrap_or(false) == (lit > 0)
    }
    pub fn one_of(&mut self, xs: &[Lit]) {
        self.clause(xs);
        self.at_most(xs, 1)
    }
    /// Forbid every selection of cap+1 literals. Duplicated literals are
    /// allowed and implement small integer weights.
    pub fn at_most(&mut self, xs: &[Lit], cap: i32) {
        let n = xs.len() as i32;
        if cap >= n {
            return;
        }
        if cap < 0 {
            self.clause(&[]);
            return;
        }
        if cap == 0 {
            for &x in xs {
                self.clause(&[-x]);
            }
            return;
        }
        if cap + 1 == n {
            self.clause(&xs.iter().map(|x| -*x).collect::<Vec<_>>());
            return;
        }
        if cap == 1 && n <= 9 {
            for (i, &x) in xs.iter().enumerate() {
                for &y in &xs[..i] {
                    self.clause(&[-x, -y])
                }
            }
            return;
        }
        let k = cap as usize;
        let (a, b) = xs.split_at(xs.len() / 2);
        let x = self.count(a, k + 1);
        let y = self.count(b, k + 1);
        if x.len() > k {
            self.clause(&[-x[k]])
        }
        if y.len() > k {
            self.clause(&[-y[k]])
        }
        for i in 1..=x.len().min(k) {
            if k + 1 - i <= y.len() {
                self.clause(&[-x[i - 1], -y[k - i]])
            }
        }
    }
    fn count(&mut self, terms: &[Lit], stop: usize) -> Vec<Lit> {
        if terms.len() < 2 || terms.iter().all(|&x| x == terms[0]) {
            return terms[..terms.len().min(stop)].to_vec();
        }
        let (a, b) = terms.split_at(terms.len() / 2);
        let x = self.count(a, stop);
        let y = self.count(b, stop);
        let z = (0..terms.len().min(stop))
            .map(|_| self.var())
            .collect::<Vec<_>>();
        for (i, &v) in x.iter().enumerate() {
            self.clause(&[-v, z[i]]);
            for (j, &w) in y.iter().take(z.len() - i - 1).enumerate() {
                self.clause(&[-v, -w, z[i + j + 1]])
            }
        }
        for (j, &w) in y.iter().enumerate() {
            self.clause(&[-w, z[j]])
        }
        for a in z.windows(2) {
            self.clause(&[-a[1], a[0]])
        }
        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weighted_and_signed() {
        for n in 1..=7 {
            for k in -1..=2 * n + 1 {
                let mut f = Formula::default();
                let mut vars = vec![];
                let mut terms = vec![];
                for i in 0..n {
                    let v = f.var();
                    vars.push(v);
                    terms.extend(std::iter::repeat_n(
                        if i % 2 == 0 { v } else { -v },
                        (1 + i % 3) as usize,
                    ));
                }
                f.at_most(&terms, k);
                for mask in 0..(1 << n) {
                    let truth = |v: Lit| ((mask & (1 << (v.abs() - 2))) != 0) == (v > 0);
                    let count = terms.iter().filter(|&&x| truth(x)).count() as i32;
                    let answers = vars.iter().map(|&x| if truth(x) { x } else { -x });
                    assert_eq!(f.s.solve_with(answers), Some(count <= k), "{n} {k} {mask}");
                }
            }
        }
    }
}
pub mod load;
