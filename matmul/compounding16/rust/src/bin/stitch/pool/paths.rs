//! Paths with arbitrarily many switches, including switches while the
//! cheap slot is occupied. Represent each lifetime by a time arc that
//! earns the discount w-1 at every use. Shared states split these arcs.
//! Prices are relative to using the expensive tier for the entire donor.
use super::{Archive, Choice, Code, Donor, Program, INF, NONE};
use serde_json::{json, Value};

const ROOT: u32 = u32::MAX;
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Visit {
    at: u16,
    cheap: u16,
    id: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Segment {
    pub donor: u16,
    pub left: u16,
    pub right: u16,
    pub initial: u16,
    pub final_owner: u16,
}
impl Segment {
    pub fn first(a: Choice) -> Self {
        Self {
            donor: a.donor,
            left: 0,
            right: a.at,
            initial: NONE,
            final_owner: a.cheap,
        }
    }
    pub fn last(a: Choice) -> Self {
        Self {
            donor: a.donor,
            left: a.at,
            right: NONE,
            initial: a.cheap,
            final_owner: NONE,
        }
    }
}
#[derive(Clone, Copy)]
struct Prefix {
    cost: i32,
    id: u32,
    at: u16,
    cheap: u16,
}
impl Prefix {
    const START: Self = Self {
        cost: 0,
        id: ROOT,
        at: 0,
        cheap: NONE,
    };
    fn end(&self, d: usize, t: u16, owner: u16) -> (u32, Segment) {
        (
            self.id,
            Segment {
                donor: d as u16,
                left: self.at,
                right: t,
                initial: self.cheap,
                final_owner: owner,
            },
        )
    }
    fn relax(&mut self, entry: Self, difference: i32) {
        if entry.cost + difference < self.cost {
            *self = Self {
                cost: entry.cost + difference,
                ..entry
            };
        }
    }
}

pub(super) struct Network {
    routes: Vec<Vec<Visit>>,
    distance: Vec<i32>,
    path: Vec<(u32, Segment)>,
    best: i32,
    end: Option<(u32, Segment)>,
    updates: u64,
}
impl Network {
    pub fn new(size: usize, base: usize) -> Self {
        Self {
            routes: vec![vec![]; size],
            distance: vec![],
            path: vec![],
            best: base as i32,
            end: None,
            updates: 0,
        }
    }
    pub fn add(&mut self, group: &[Choice]) -> Result<(), String> {
        let id = u32::try_from(self.distance.len()).map_err(|_| "Too many shared states")?;
        if id == ROOT {
            return Err("Reserved vertex".into());
        }
        let a = group[0]; // Cheapest direct prefix.
        self.distance.push(a.left);
        self.path.push((ROOT, Segment::first(a)));
        for &c in group {
            self.routes[c.donor as usize].push(Visit {
                at: c.at,
                cheap: c.cheap,
                id,
            });
        }
        Ok(())
    }

    fn extend(&mut self, d: usize, p: &Program, w: usize) -> Result<(), String> {
        // clock[t] includes all uses up to boundary t. It is the cheapest
        // cost of being ready to start a new interval there, minus the
        // expense of the same prefix at the expensive tier throughout.
        let route = &self.routes[d];
        let lives = p.lives();
        let n = p.ops.len() + 1;
        let delta = w as i32 - 1;
        let mut clock = vec![
            Prefix {
                cost: INF,
                ..Prefix::START
            };
            n + 1
        ];
        let mut credit = vec![
            Prefix {
                cost: INF,
                ..Prefix::START
            };
            lives.len()
        ];
        let mut reads = vec![0i32; lives.len()];
        let mut b = 0;
        let mut j = 0;
        let mut total = 0;
        let mut active = 0usize;
        let price = |v: usize| {
            if p.tiers[v] == 1 {
                w as i32
            } else {
                p.tiers[v] as i32
            }
        };
        clock[0] = Prefix::START;
        for t in 0..n {
            while b < lives.len() && lives[b].0 == t {
                if matches!(p.tiers[b],z if z==1 || z==w) {
                    let (_, stop, count) = lives[b];
                    active += 1;
                    credit[b] = clock[t];
                    if credit[b].cost < INF {
                        clock[stop].relax(credit[b], -delta * count as i32);
                    }
                }
                b += 1;
            }
            let mut idle = clock[t];
            while j < route.len() && route[j].at as usize == t {
                let Visit { at, cheap, id } = route[j];
                let i = id as usize;
                j += 1;
                let empty = cheap == NONE;
                let v = cheap as usize;
                let (state, read) = if empty {
                    (&mut idle, 0)
                } else {
                    (&mut credit[v], reads[v])
                };
                let offset = total - delta * read;
                let candidate = if state.cost >= INF {
                    INF
                } else {
                    offset + state.cost
                };
                if candidate < self.distance[i] {
                    if candidate < 0 {
                        return Err("Negative path cost".into());
                    }
                    self.distance[i] = candidate;
                    self.path[i] = state.end(d, at, cheap);
                    self.updates += 1;
                } else if self.distance[i] < candidate {
                    *state = Prefix {
                        cost: self.distance[i] - offset,
                        id,
                        at,
                        cheap,
                    };
                    if !empty {
                        let (_, stop, count) = lives[v];
                        clock[stop].relax(*state, -delta * count as i32);
                    }
                }
            }
            if active < 2 * w {
                clock[t + 1].relax(idle, 0);
            }
            let mut charge = |v: usize| {
                total += price(v);
                reads[v] += 1;
                if lives[v].1 == t + 1 && (p.tiers[v] == 1 || p.tiers[v] == w) {
                    active -= 1;
                }
            };
            if let Some(op) = p.ops.get(t) {
                charge(op.a);
                if op.code != Code::Copy {
                    charge(op.b);
                }
            } else {
                for &v in &p.outputs {
                    charge(v);
                }
            }
        }
        if active != 0 || j != route.len() || clock[n].cost + total < 0 {
            return Err("Bad terminal state".into());
        }
        if clock[n].cost + total < self.best {
            self.best = clock[n].cost + total;
            self.end = Some(clock[n].end(d, NONE, NONE));
        }
        Ok(())
    }
    pub fn solve(
        mut self,
        db: &mut Archive,
        list: &[Donor],
        w: usize,
        submit: bool,
    ) -> Result<(Value, usize, Vec<Segment>), String> {
        for r in &mut self.routes {
            r.sort_unstable();
        }
        let mut passes = 0;
        let mut changes = vec![];
        loop {
            let last = self.updates;
            passes += 1;
            for (d, (key, _)) in list.iter().enumerate() {
                if d % 2000 == 0 {
                    eprintln!(
                        "Pass {passes} step {d}/{} with {} decreases",
                        list.len(),
                        self.updates
                    );
                    if submit {
                        db.brief("rust_bridge","active",&format!("Pass {passes} over {} schedules. Reassigned tiers 1 and {w} at any number of joins.",list.len()),Some(key))?;
                    }
                }
                self.extend(d, &Program::parse(&db.fetch(key)?)?, w)?;
            }
            changes.push(self.updates - last);
            if self.updates == last {
                break;
            }
        }
        let mut next = self.end;
        let mut chain = Vec::new();
        let mut limit = self.best + 1;
        while let Some((id, s)) = next {
            if s.left != s.right {
                chain.push(s);
            }
            if id == ROOT {
                break;
            }
            if self.distance[id as usize] >= limit {
                return Err("Invalid sequence of boundary costs".into());
            }
            limit = self.distance[id as usize];
            next = Some(self.path[id as usize]);
        }
        chain.reverse();
        let result = json!({"updates":self.updates,"passes":passes,"decreases":changes,"vertices":self.distance.len(),"best":self.best});
        Ok((result, self.best as usize, chain))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{choices, Site};
    use super::*;

    #[test]
    fn split_arcs_reproduce_every_direct_prefix_and_carry_savings() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let sites = (0..=p.ops.len())
            .map(|i| Site {
                at: i as u16,
                id: i as u32,
            })
            .collect::<Vec<_>>();
        for w in [2, 3, 7, 15] {
            let mut network = Network::new(1, p.score() + 1);
            let mut offers = Vec::new();
            let best = choices(&p, w, 0, &sites, |c| offers.push(c)).unwrap() as i32;
            for c in &offers {
                network.add(&[*c]).unwrap();
            }
            network.routes[0].sort_unstable();
            // Derive every direct distance again from the empty prefix,
            // including unreachable placements and the idle state.
            let expected = network.distance.clone();
            network.distance.fill(INF);
            network.extend(0, &p, w).unwrap();
            assert_eq!(network.best, best);
            assert_eq!(network.distance, expected);
            network.updates = 0;
            network.extend(0, &p, w).unwrap();
            assert_eq!(network.updates, 0);
            let id = offers
                .iter()
                .position(|c| {
                    let t = c.at as usize;
                    c.cheap != NONE && t > p.ops.len() / 3 && c.left + c.right == best
                })
                .unwrap();
            network.distance[id] -= 1;
            network.extend(0, &p, w).unwrap();
            assert_eq!(network.best, best - 1);
            assert!(network.updates > 0);
            let (origin, segment) = network.end.unwrap();
            assert_eq!(origin, id as u32);
            assert_eq!(segment.initial, offers[id].cheap);
            assert_eq!(segment.left, offers[id].at);
        }
    }
}
