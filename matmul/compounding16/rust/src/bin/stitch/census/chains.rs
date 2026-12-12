//! Find the cheapest chain using all shared boundaries and any number
//! of donor switches. Each single-visit state has only one continuation
//! and hence can be suppressed. A run along a donor has exactly the
//! difference of its two original prefix costs.
use super::Cut;

const START: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Visit {
    at: u16,
    spent: u16,
    id: u32,
}

#[derive(Clone, Copy)]
struct Origin {
    pred: u32,
    donor: u16,
    left: u16,
    right: u16,
}
impl Origin {
    fn start(donor: u16) -> Self {
        Self {
            pred: START,
            donor,
            left: 0,
            right: 0,
        }
    }
}

pub(super) struct Chains {
    routes: Vec<Vec<Visit>>,
    cost: Vec<u16>,
    origin: Vec<Origin>,
}
#[derive(Default)]
pub(super) struct Path {
    pub gain: usize,
    pub passes: usize,
    pub updates: usize,
    pub changed: usize,
    pub sections: Vec<(usize, usize, usize)>,
}

impl Chains {
    pub fn new(count: usize) -> Self {
        Self {
            routes: vec![Vec::new(); count],
            cost: vec![],
            origin: vec![],
        }
    }

    pub fn register(&mut self, group: &[Cut]) -> Result<(), String> {
        if group.len() <= 1 {
            return Ok(());
        }
        let id = u32::try_from(self.cost.len()).map_err(|_| "Too many shared states")?;
        if id == START {
            return Err("Reserved state id".into());
        }
        let low = group[0]; // Sorted on spent within a signature.
        self.cost.push(low.spent);
        self.origin.push(Origin {
            right: low.at,
            ..Origin::start(low.donor)
        });
        for &c in group {
            self.routes[c.donor as usize].push(Visit {
                at: c.at,
                spent: c.spent,
                id,
            });
        }
        Ok(())
    }

    pub fn solve(mut self, donors: &[(String, usize)], target: usize) -> Result<Path, String> {
        for route in &mut self.routes {
            route.sort_unstable();
        }
        let mut path = Path::default();
        let mut winner = None;
        let mut best = target;
        // Minimum known prefix cost is always <= the expense of the
        // donor itself. The discount from switching to a cheaper prefix
        // carries through to all remaining positions on the same donor.
        loop {
            let previous = path.updates;
            for (d, route) in self.routes.iter().enumerate() {
                let mut discount = 0u16;
                let mut entry = Origin::start(d as u16);
                for &Visit { id, at, spent } in route {
                    let i = id as usize;
                    let old = spent
                        .checked_sub(self.cost[i])
                        .ok_or("Prefix cost increased")?;
                    if old > discount {
                        entry.left = at;
                        entry.pred = id;
                        discount = old;
                    } else if old < discount {
                        self.cost[i] = spent.checked_sub(discount).ok_or("Negative cost")?;
                        self.origin[i] = Origin { right: at, ..entry };
                        path.updates += 1;
                    }
                }
                let score = donors[d]
                    .1
                    .checked_sub(discount as usize)
                    .ok_or("Negative terminal cost")?;
                if score < best {
                    best = score;
                    winner = Some(entry);
                }
            }
            path.passes += 1;
            // Each update strictly decreases a nonnegative integer.
            if path.updates == previous {
                break;
            }
        }
        path.changed = self.origin.iter().filter(|o| o.pred != START).count();
        if let Some(last) = winner {
            path.gain = target - best;
            path.sections
                .push((last.donor as usize, last.left as usize, usize::MAX));
            let mut id = last.pred;
            while id != START {
                let o = self.origin[id as usize];
                if o.left != o.right {
                    path.sections
                        .push((o.donor as usize, o.left as usize, o.right as usize));
                }
                // Costs strictly increase over any nonempty donor segment.
                if o.pred != START && self.cost[o.pred as usize] >= self.cost[id as usize] {
                    return Err("Invalid predecessor chain".into());
                }
                id = o.pred;
            }
            path.sections.reverse();
        }
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn c(donor: u16, at: u16, spent: u16) -> Cut {
        Cut {
            donor,
            at,
            spent,
            excess: u16::from(donor != 0),
            hash: [0; 2],
        }
    }
    #[test]
    fn two_switches_save_one_even_when_each_single_switch_ties() {
        // Donor 0 pays 10 to reach A. Donor 2 pays 11 to reach A,
        // then 9 from A to B. Donor 1 pays 21 to reach B and 10
        // to finish. A single switch costs 30, both cost 29.
        let donors = [
            (String::new(), 30),
            (String::new(), 31),
            (String::new(), 31),
        ];
        let mut x = Chains::new(3);
        x.register(&[c(2, 8, 20), c(1, 7, 21)]).unwrap();
        x.register(&[c(0, 3, 10), c(2, 4, 11)]).unwrap();
        let p = x.solve(&donors, 30).unwrap();
        assert_eq!((p.gain, p.changed, p.updates, p.passes), (1, 1, 1, 2));
        assert_eq!(p.sections, [(0, 0, 3), (2, 4, 8), (1, 7, usize::MAX)]);
    }

    #[test]
    fn equal_prefixes_need_no_update() {
        let mut x = Chains::new(3);
        x.register(&[c(1, 6, 18), c(2, 5, 18)]).unwrap();
        x.register(&[c(0, 3, 10), c(2, 4, 10)]).unwrap();
        let p = x.solve(&vec![(String::new(), 30); 3], 30).unwrap();
        assert_eq!((p.gain, p.changed, p.updates, p.passes), (0, 0, 0, 1));
        assert!(p.sections.is_empty());
    }
}
