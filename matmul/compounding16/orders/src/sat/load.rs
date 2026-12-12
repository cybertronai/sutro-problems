//! Consecutive cuts share most active intervals. Maintain the exact
//! unary load, removing ending reservations before starting new ones.
//! This costs O(tier capacity × interval endpoints) even at the long
//! shared boundaries near the beginning and end of the program.
use super::*;

pub struct Count {
    at_least: Vec<Lit>,
    capacity: usize,
}
impl Count {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            at_least: Vec::with_capacity(capacity),
        }
    }
    pub fn value(&self, n: usize) -> Lit {
        if n == 0 {
            YES
        } else {
            self.at_least.get(n - 1).copied().unwrap_or(NO)
        }
    }
    fn trim(&mut self) {
        while self.at_least.last() == Some(&NO) {
            self.at_least.pop();
        }
    }
    pub fn insert(&mut self, f: &mut Formula, x: Lit) {
        let size = self.at_least.len();
        if size == self.capacity {
            f.clause(&[-x, -self.value(size)])
        } else {
            self.at_least.push(NO)
        }
        for j in (0..self.at_least.len()).rev() {
            let above = f.and(x, self.value(j));
            self.at_least[j] = f.or(self.at_least[j], above);
        }
        self.trim()
    }
    pub fn remove(&mut self, f: &mut Formula, x: Lit) {
        f.clause(&[-x, self.value(1)]);
        for j in 0..self.at_least.len() {
            let old = f.and(-x, self.at_least[j]);
            self.at_least[j] = f.or(self.value(j + 2), old);
        }
        self.trim()
    }
    pub fn constrain(&mut self, f: &mut Formula, cap: usize, exact: bool) {
        f.clause(&[-self.value(cap + 1)]);
        self.at_least.truncate(cap);
        if exact {
            f.clause(&[self.value(cap)]);
            self.at_least.resize(cap, YES);
            self.at_least.fill(YES);
        }
    }
}
