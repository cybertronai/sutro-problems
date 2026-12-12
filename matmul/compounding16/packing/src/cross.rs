//! Exchange the output labels of two product slots, optionally also
//! exchanging a following nonterminal addition on each side. Times are
//! measured in the stripped instruction stream with an intervening
//! transfer slot. Tokens that belong to an output are interchangeable
//! before their unique use in a later addition.
use crate::clock::{Dot, Event};
use sutro16::{Code, Program};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Term {
    pub time: usize,
    pub output: usize,
    pub k: usize,
    pub add: usize,
}
impl Term {
    pub fn raw(self, axis: usize) -> usize {
        if axis == 0 {
            self.output / 16 * 16 + self.k
        } else {
            256 + self.k * 16 + self.output % 16
        }
    }
}
pub struct Catalog {
    pub groups: Vec<Vec<Event>>,
    pub terms: Vec<Term>,
    pub exit: usize,
}
impl Catalog {
    pub fn new(p: &Program, live: &[(usize, usize, usize)]) -> Result<Self, String> {
        let tags = p.tags()?;
        let mut groups = vec![vec![]; 256];
        let mut terms = vec![];
        for (i, op) in p.ops.iter().enumerate() {
            if op.code == Code::Copy {
                continue;
            }
            let t = i + 1;
            let tag = tags[512 + i];
            let output = (tag >> 16) as usize;
            if t % 2 != 0 || output >= 256 || live[512 + i].2 != 1 {
                return Err("Expected single-use arithmetic in even slots".into());
            }
            let product = op.code == Code::Mul;
            groups[output].push(Event {
                time: t,
                product,
                choices: vec![t],
                paired: false,
            });
            if product {
                let bits = tag & 65535;
                if !bits.is_power_of_two() {
                    return Err("Non-atomic multiplication".into());
                }
                terms.push(Term {
                    time: t,
                    output,
                    k: bits.trailing_zeros() as usize,
                    add: 0,
                });
            }
        }
        if groups
            .iter()
            .any(|g| g.len() != 31 || g.iter().filter(|e| e.product).count() != 16)
            || terms.len() != 4096
        {
            return Err("Missing arithmetic slots".into());
        }
        // Keep the terminal operation of every output in place. A
        // following addition can be separated by slots of other outputs.
        for term in &mut terms {
            let group = &groups[term.output];
            let at = group.iter().position(|e| e.time == term.time).unwrap();
            let next = group.get(at + 1).ok_or("Product cannot be last")?;
            if !next.product && at + 2 < group.len() {
                term.add = next.time;
            }
        }
        Ok(Self {
            groups,
            terms,
            exit: p.ops.len() + 1,
        })
    }
    pub fn shifted(&self, from: Term, to: Term, carry: bool) -> Result<Dot, String> {
        if from.output == to.output || carry && (from.add == 0 || to.add == 0) {
            return Err("Incompatible slots".into());
        }
        let mut events = self.groups[from.output].clone();
        for e in &mut events {
            if e.time == from.time {
                e.time = to.time;
            } else if carry && e.time == from.add {
                e.time = to.add;
            }
            e.choices[0] = e.time;
        }
        events.sort_unstable_by_key(|e| e.time);
        if events.last().unwrap().time != self.groups[from.output].last().unwrap().time {
            return Err("Changed terminal slot".into());
        }
        Dot::spaced(events, self.exit, 2)
    }
}
