//! An arithmetic transfer has one predecessor and one future consumer.
//! If enabled, its input retires at the copy and the new value covers
//! the suffix. Otherwise the predecessor occupies a single interval all
//! the way to that future consumer and the copy has no cost or slot.
//! Both intervals participate in the same tier capacities and local
//! schedule as the surrounding, ordinary values.
use crate::{elastic::occupy, model::Event, paths::Paths, Bounds, Config, Life, Prices, N, Z};
use highs::{Col, RowProblem};
use sutro16::{Code, Program};

/// Rank candidate stages after a newly computed product, partial or
/// result. The terminal must be external to every scheduling window.
pub fn plans(
    p: &Program,
    r: &Prices,
    windows: &[Bounds],
    c: &Config,
    plans: &mut Vec<(usize, usize, usize, usize)>,
) {
    let lives = p.lives();
    for (region, &(lo, hi)) in windows.iter().enumerate() {
        let room = 32usize.saturating_sub(hi - lo + plans.iter().filter(|x| x.1 == region).count());
        let mut options = vec![];
        for i in lo..hi {
            let v = N + i;
            let (a, b, w) = lives[v];
            if p.ops[i].code == Code::Copy
                || w != 1
                || b <= hi
                || a >= hi
                || windows.iter().any(|&(l, h)| l < b && b <= h)
                || b <= p.ops.len() && p.ops[b - 1].code == Code::Copy
            {
                continue;
            }
            let mut best = (f64::NEG_INFINITY, 0);
            let old = r.cheapest((a, b, 1));
            for cut in a + 1..=hi.min(a + c.delay) {
                let mut first = f64::INFINITY;
                let mut second = f64::INFINITY;
                for z in 1..Z {
                    let fee = r.total((cut, cut + 1), z);
                    first = first.min(z as f64 + r.total((a, cut), z) + c.phase * fee);
                    second = second.min(z as f64 + r.total((cut + 1, b), z) + (1. - c.phase) * fee);
                }
                let score = old - first - second;
                if score > best.0 {
                    best = (score, cut);
                }
            }
            if best.1 != 0 {
                options.push((best.0, b - a, v, best.1));
            }
        }
        options.sort_by(|x, y| y.0.total_cmp(&x.0).then(y.1.cmp(&x.1)).then(x.2.cmp(&y.2)));
        for (_, _, v, cut) in options.into_iter().take(room.min(c.carriers)) {
            plans.push((cut, region, v, v));
        }
    }
}

#[derive(Clone, Copy)]
pub struct Switch {
    v: usize,
    w: usize,
    end: usize,
    pub disabled: Col,
    pub charge: f64,
}
impl Switch {
    pub fn operation(self) -> usize {
        self.w - N
    }
    pub fn source(self) -> usize {
        self.v
    }
    pub fn assign(
        self,
        db: &mut RowProblem,
        paths: &mut [(Bounds, Paths)],
        events: &mut [Vec<Event>],
        value: (usize, Life, usize),
        menu: &[(usize, Col)],
    ) {
        let (v, (a, b, weight), old) = value;
        debug_assert_eq!(weight, 1);
        let mut tiers = vec![(old, db.add_column(0., 0..=1))];
        tiers.extend_from_slice(menu);
        let mut row = tiers.iter().map(|&(_, x)| (x, 1.)).collect::<Vec<_>>();
        if v == self.w {
            row.push((self.disabled, 1.));
            db.add_row(1..=1, row);
            occupy(paths, events, v, a, b, &tiers);
        } else {
            debug_assert_eq!(v, self.v);
            db.add_row(1..=1, row);
            let mut before = vec![];
            let mut direct = vec![];
            for (z, choice) in tiers {
                let x = db.add_column(0., 0..=1);
                let y = db.add_column(0., 0..=1);
                db.add_row(0..=0, [(x, 1.), (y, 1.), (choice, -1.)]);
                before.push((z, x));
                direct.push((z, y));
            }
            db.add_row(
                0..=0,
                direct
                    .iter()
                    .map(|&(_, x)| (x, 1.))
                    .chain([(self.disabled, -1.)]),
            );
            occupy(paths, events, v, a, b, &before);
            occupy(paths, events, v, a, self.end, &direct);
        }
    }
}

#[derive(Default)]
pub struct Transfers {
    pub list: Vec<Switch>,
    pub index: Vec<Option<Switch>>,
}
impl Transfers {
    pub fn new(db: &mut RowProblem, p: &Program, windows: &[Bounds], c: &Config) -> Self {
        if !c.transfers {
            return Self::default();
        }
        let mut index = vec![None; p.tiers.len()];
        let mut list = vec![];
        let lives = p.lives();
        for &(lo, hi) in windows {
            for i in lo..hi {
                let op = p.ops[i];
                let v = op.a;
                let w = N + i;
                let end = lives[w].1;
                if op.code != Code::Copy
                    || v < N
                    || p.ops[v - N].code == Code::Copy
                    || lives[v].2 != 1
                    || lives[w].2 != 1
                    || end <= hi
                    || windows.iter().any(|&(l, h)| l < end && end <= h)
                {
                    continue;
                }
                let charge = -(p.tiers[w] as f64);
                let disabled =
                    db.add_column_with_integrality(charge + c.carrier_credit, 0..=1, c.integer);
                let item = Switch {
                    v,
                    w,
                    end,
                    disabled,
                    charge,
                };
                list.push(item);
                index[v] = Some(item);
                index[w] = Some(item);
            }
        }
        Self { list, index }
    }
}
/// Reconnect every retired transfer. The ordinary copy compactor then
/// removes it without changing unrelated operands.
pub fn reconnect(p: &mut Program, idle: &[bool]) {
    let mut next = (0..p.tiers.len()).collect::<Vec<_>>();
    for (i, &skip) in idle.iter().enumerate() {
        let op = &mut p.ops[i];
        op.a = next[op.a];
        op.b = next[op.b];
        if skip {
            next[N + i] = op.a;
        }
    }
    for v in &mut p.outputs {
        *v = next[*v];
    }
}
