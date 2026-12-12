//! Multiple complete routes for each of the 512 inputs and 256 outputs.
//! A column stores differences from the existing schedule. Its reservation
//! is constant on each of its half-open runs.
use std::collections::BTreeMap;
use std::rc::Rc;
use sutro_copy_search::{Cell, Plan, Room};
use sutro_joint::{dots::Tree, frame::Frame};

pub const GROUPS: usize = 768;
#[derive(Clone, Debug)]
pub enum PlanEdit {
    Raw(Rc<Plan>),
    Dot(Rc<Tree>),
    Price { v: usize, z: usize },
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Run {
    pub z: usize,
    pub a: usize,
    pub b: usize,
    pub diff: i32,
}
#[derive(Clone)]
pub struct Candidate {
    pub group: usize,
    pub price: i32,
    pub action: PlanEdit,
    pub runs: Vec<Run>,
    pub pressure: i32,
}
impl Candidate {
    pub fn apply(&self, f: &mut Frame) {
        match &self.action {
            PlanEdit::Raw(p) => f.assign_input(self.group, p.clone()),
            PlanEdit::Dot(tree) => f.assign_output(self.group - 512, tree.clone()),
            PlanEdit::Price { v, z } => {
                if self.group < 512 {
                    f.ins[self.group].cost += self.price
                } else {
                    f.outs[self.group - 512].cost += self.price
                }
                f.p.tiers[*v] = *z;
            }
        }
    }
}

fn changes(old: &[Cell], new: &[Cell]) -> Vec<Run> {
    let mut events = Vec::with_capacity((old.len() + new.len()) * 2);
    for (cells, sign) in [(old, -1), (new, 1)] {
        for &Cell { z, a, b } in cells {
            events.push((z, a, sign));
            events.push((z, b, -sign));
        }
    }
    events.sort_unstable();
    let mut runs = Vec::<Run>::new();
    let (mut diff, mut a) = (0, 0);
    for (z, t, delta) in events {
        if diff != 0 && a < t {
            if let Some(last) = runs
                .last_mut()
                .filter(|r| r.b == a && r.diff == diff && r.z == z)
            {
                last.b = t;
            } else {
                runs.push(Run { z, a, b: t, diff })
            }
        }
        diff += delta;
        a = t;
    }
    assert_eq!(diff, 0);
    runs
}

pub struct Pool {
    options: Vec<BTreeMap<Vec<Run>, Candidate>>,
    pub tried: usize,
    pub n: usize,
}
impl Pool {
    pub fn new() -> Self {
        Self {
            options: vec![BTreeMap::new(); GROUPS],
            tried: 0,
            n: 0,
        }
    }
    pub fn insert(
        &mut self,
        room: &Room,
        group: usize,
        price: i32,
        old: &[Cell],
        new: &[Cell],
        action: PlanEdit,
    ) {
        self.tried += 1;
        let runs = changes(old, new);
        if runs.is_empty() && price >= 0 {
            return;
        }
        if price > 0 && runs.iter().all(|r| r.diff >= 0) {
            return;
        }
        let map = &mut self.options[group];
        if map.get(&runs).is_some_and(|p| p.price <= price) {
            return;
        }
        let mut pressure = 0;
        for r in &runs {
            if r.diff > 0 && room.minimum(r.z, r.a, r.b, r.diff as usize) < r.diff as usize {
                pressure += 1
            }
        }
        let c = Candidate {
            group,
            price,
            action,
            pressure,
            runs: runs.clone(),
        };
        self.n += usize::from(map.insert(runs, c).is_none());
    }
    pub fn finish(self, cap: usize) -> Vec<Candidate> {
        let mut chosen = Vec::new();
        for row in self.options {
            let mut candidates = row.into_values().collect::<Vec<_>>();
            // Keep compact changes near the incumbent as well as very cheap
            // but difficult-to-pack proposals.
            if cap > 0 && candidates.len() > cap {
                candidates.sort_by_key(|x| (x.price + x.pressure, x.price, x.runs.len()));
                candidates[cap / 2..].sort_by_key(|x| (x.pressure, x.runs.len(), x.price));
                candidates.truncate(cap);
            }
            chosen.extend(candidates)
        }
        chosen
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn delta_and_peak() {
        let a = [Cell { z: 2, a: 1, b: 20 }, Cell { z: 2, a: 4, b: 12 }];
        let b = [Cell { z: 1, a: 3, b: 5 }, Cell { z: 2, a: 6, b: 20 }];
        assert_eq!(
            changes(&a, &b),
            vec![
                Run {
                    z: 1,
                    a: 3,
                    b: 5,
                    diff: 1
                },
                Run {
                    z: 2,
                    a: 1,
                    b: 4,
                    diff: -1
                },
                Run {
                    z: 2,
                    a: 4,
                    b: 6,
                    diff: -2
                },
                Run {
                    z: 2,
                    a: 6,
                    b: 12,
                    diff: -1
                }
            ]
        );
    }
}
