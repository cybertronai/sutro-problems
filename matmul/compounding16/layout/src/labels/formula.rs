//! Gate encoding for the reassignment model. DIMACS variables are positive.
//! Variable one is pinned true so both constants can be simplified eagerly.
use std::io::Write;
use std::process::{Command, Stdio};
pub(super) type Lit = i32;
pub(super) const T: Lit = 1;
pub(super) const F: Lit = -1;

pub(super) struct Cnf {
    pub(super) n: usize,
    pub(super) clauses: Vec<Vec<Lit>>,
}
impl Cnf {
    pub(super) fn new() -> Self {
        Self {
            n: 1,
            clauses: vec![vec![1]],
        }
    }
    pub(super) fn var(&mut self) -> Lit {
        self.n += 1;
        self.n as Lit
    }
    pub(super) fn clause(&mut self, terms: impl IntoIterator<Item = Lit>) {
        let mut q = Vec::new();
        for v in terms {
            if v == T {
                return;
            }
            if v != F {
                q.push(v)
            }
        }
        self.clauses.push(q)
    }
    pub(super) fn or(&mut self, a: Lit, b: Lit) -> Lit {
        if a == T || b == T || a == -b {
            return T;
        }
        if a == F {
            return b;
        }
        if b == F || b == a {
            return a;
        }
        let v = self.var();
        self.clause([v, -a]);
        self.clause([v, -b]);
        self.clause([-v, a, b]);
        v
    }
    pub(super) fn and(&mut self, a: Lit, b: Lit) -> Lit {
        -self.or(-a, -b)
    }
    // A pairwise encoding is smaller on short vectors. For long vectors,
    // the prefix OR excludes any true literal after the first.
    pub(super) fn one(&mut self, a: &[Lit]) {
        self.clause(a.iter().copied());
        if a.len() <= 8 {
            for (i, &v) in a.iter().enumerate() {
                for &w in &a[..i] {
                    self.clause([-v, -w])
                }
            }
        } else {
            let mut lead = F;
            for &v in a {
                self.clause([-v, -lead]);
                lead = self.or(lead, v)
            }
        }
    }
    // The last choice always means a vacancy. A false literal prohibits it.
    pub(super) fn color(&mut self, n: usize, optional: bool) -> Vec<Lit> {
        let mut y = (0..n).map(|_| self.var()).collect::<Vec<_>>();
        y.push(if optional { self.var() } else { F });
        self.one(&y);
        y
    }
    pub(super) fn distinct(&mut self, all: &[Vec<Lit>], group: &[usize]) {
        for (j, _) in group.iter().enumerate() {
            let v = group.iter().map(|&i| all[i][j]).collect::<Vec<_>>();
            self.one(&v)
        }
    }
    // Entry k means at least k+1 true literals. The prefix of a merge
    // depends only on the same prefixes of its two child counters.
    pub(super) fn counts(&mut self, values: &[Lit], limit: usize) -> Vec<Lit> {
        if values.len() <= 1 {
            return values.to_vec();
        }
        let n = values.len() / 2;
        let a = self.counts(&values[..n], limit);
        let b = self.counts(&values[n..], limit);
        let mut total = vec![F; values.len().min(limit)];
        for i in 0..=a.len() {
            for j in 0..=b.len() {
                if i + j == 0 || i + j > total.len() {
                    continue;
                }
                let u = if i == 0 { T } else { a[i - 1] };
                let v = if j == 0 { T } else { b[j - 1] };
                let w = self.and(u, v);
                total[i + j - 1] = self.or(total[i + j - 1], w);
            }
        }
        total
    }
    fn write_dimacs(&self, mut out: impl Write) -> std::io::Result<()> {
        writeln!(out, "p cnf {} {}", self.n, self.clauses.len())?;
        for c in &self.clauses {
            for &v in c {
                write!(out, "{v} ")?
            }
            writeln!(out, "0")?;
        }
        out.flush()
    }
    pub(super) fn solve(&self, seconds: u32) -> Result<Solution, String> {
        let mut child = Command::new("z3")
            .args(["-in", "-dimacs", &format!("-T:{seconds}")])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Cannot run z3 from PATH ({e})"))?;
        let written = self.write_dimacs(std::io::BufWriter::new(child.stdin.take().unwrap()));
        let result = child.wait_with_output().map_err(|e| e.to_string())?;
        let found = String::from_utf8(result.stdout).map_err(|e| e.to_string())?;
        // A wall timeout can close the input pipe before the formula finishes.
        if found.lines().any(|s| s == "timeout" || s == "s UNKNOWN") {
            return Ok(Solution::Timeout);
        }
        written.map_err(|e| e.to_string())?;
        if !result.status.success() {
            return Err(format!("z3 exited with {}", result.status));
        }
        if found.lines().any(|s| s == "s UNSATISFIABLE") {
            return Ok(Solution::Unsat);
        }
        if !found.lines().any(|s| s == "s SATISFIABLE") {
            return Err(format!("Unexpected z3 output {:?}", found.lines().next()));
        }
        let mut model = vec![false; self.n + 1];
        for row in found.lines().filter_map(|s| s.strip_prefix("v ")) {
            for word in row.split_whitespace() {
                let literal = word.parse::<Lit>().map_err(|e| e.to_string())?;
                let value = model
                    .get_mut(literal.unsigned_abs() as usize)
                    .ok_or("z3 returned an unknown variable")?;
                *value = literal > 0;
            }
        }
        if !self
            .clauses
            .iter()
            .all(|cl| cl.iter().any(|&v| yes(&model, v)))
        {
            return Err("Assignment from z3 violates at least one original clause".into());
        }
        Ok(Solution::Sat(model))
    }
}
pub(super) enum Solution {
    Sat(Vec<bool>),
    Unsat,
    Timeout,
}
pub(super) fn yes(m: &[bool], v: Lit) -> bool {
    m[v.unsigned_abs() as usize] == (v > 0)
}
/// One class in one tier at a particular point in the program.
/// Cell [k][j] asks if more than k copies of name j are alive.
/// Push in descending order and pop in ascending order to read the
/// preceding time step from the same buffer.
#[derive(Clone, Default)]
pub(super) struct Stock(pub(super) Vec<Vec<Lit>>);
impl Stock {
    pub(super) fn first(&self, j: usize) -> Lit {
        self.0.first().map_or(F, |v| v[j])
    }
    pub(super) fn push(&mut self, y: &[Lit], f: &mut Cnf) {
        let n = self.0.len();
        self.0.push(vec![F; y.len()]);
        for k in (0..=n).rev() {
            for (j, &x) in y.iter().enumerate() {
                let a = self.0[k][j];
                let b = if k == 0 {
                    x
                } else {
                    f.and(x, self.0[k - 1][j])
                };
                self.0[k][j] = f.or(a, b);
            }
        }
    }
    pub(super) fn pop(&mut self, y: &[Lit], f: &mut Cnf) {
        let n = self.0.len();
        assert!(n > 0);
        for (j, &x) in y.iter().enumerate() {
            f.clause([-x, self.0[0][j]])
        }
        for k in 0..n - 1 {
            for (j, &x) in y.iter().enumerate() {
                let a = self.0[k + 1][j];
                let b = f.and(-x, self.0[k][j]);
                self.0[k][j] = f.or(a, b);
            }
        }
        self.0.pop();
    }
}
