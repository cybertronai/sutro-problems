//! Reprice local capacities without changing exterior prices.  The
//! total rent of each tier over the window stays fixed.  Each local
//! prefix can redistribute that rent, monotonically, to expose an
//! expensive overlap even if the operations have changed order.
use crate::{rates::Rates, Z};
use highs::{Col, HighsModelStatus, RowProblem, Sense};

pub(super) type Life = (usize, usize, usize);

pub(super) struct Clock<'a> {
    rates: &'a Rates,
    pub a: usize,
    pub b: usize,
    pub d: usize,
    pub frozen: Option<[usize; 2]>,
    pub local: Vec<[f64; Z]>,
}

impl<'a> Clock<'a> {
    pub fn new(rates: &'a Rates, lo: usize, hi: usize, n: usize, pad: usize) -> Self {
        let old = rates.fees.len() - 1;
        let a = lo.saturating_sub(pad);
        let b = (hi + pad).min(old);
        let d = n - (old - b);
        assert!(d > a && b > a);
        let local = (0..=d - a)
            .map(|i| rates.fees[a + i * (b - a) / (d - a)])
            .collect();
        Self {
            rates,
            a,
            b,
            d,
            local,
            frozen: None,
        }
    }
    // Each optional transfer adds an actual capacity cut. It initially
    // has zero rent. Retain the old price on the following original cut.
    pub fn insert(&self, n: usize, sites: &[usize]) -> Self {
        let start = sites.first().copied().unwrap_or(self.a).min(self.a);
        let end = sites.last().map_or(self.d, |&i| i + 1).max(self.d).min(n);
        let mut local = Vec::with_capacity(end - start + sites.len() + 1);
        let mut k = 0;
        for i in start..=end {
            while sites.get(k) == Some(&i) {
                local.push(*self.at(i));
                k += 1;
            }
            local.push(*self.at(i));
        }
        assert_eq!(k, sites.len());
        Self {
            rates: self.rates,
            a: start,
            b: self.b + end - self.d,
            d: end + sites.len(),
            local,
            frozen: self.frozen.map(|[a, b]| {
                [
                    a + sites.partition_point(|&i| i < a),
                    b + sites.partition_point(|&i| i < b),
                ]
            }),
        }
    }
    pub fn join(
        rates: &'a Rates,
        a: usize,
        middle: [usize; 2],
        b: usize,
        left: &[[f64; Z]],
        right: &[[f64; Z]],
    ) -> Self {
        let [l, r] = middle;
        let mut local = left.to_vec();
        let first = a + left.len() - 1;
        local.extend_from_slice(&rates.fees[l + 1..=r]);
        local.extend_from_slice(&right[1..]);
        let d = a + local.len() - 1;
        Self {
            rates,
            a,
            b,
            d,
            local,
            frozen: Some([first, first + r - l]),
        }
    }
    #[inline]
    pub fn at(&self, i: usize) -> &[f64; Z] {
        if i <= self.a {
            &self.rates.fees[i]
        } else if i >= self.d {
            &self.rates.fees[self.b + i - self.d]
        } else {
            &self.local[i - self.a]
        }
    }
    #[inline]
    pub fn rent(&self, i: usize, z: usize) -> f64 {
        self.at(i + 1)[z] - self.at(i)[z]
    }
    pub fn bound(&self, lives: &[Life]) -> f64 {
        let mut x = 0.;
        let end = self.rates.fees.last().unwrap();
        for (z, &r) in end.iter().enumerate().skip(1) {
            x -= r * (2 * z - 1) as f64
        }
        for &(s, e, r) in lives {
            if r == 0 {
                continue;
            }
            let (a, b) = (self.at(s), self.at(e));
            let mut min = f64::INFINITY;
            for z in 1..Z {
                min = min.min((z * r) as f64 + b[z] - a[z]);
            }
            x += min;
        }
        x
    }
    pub fn tighten(&mut self, lives: &[Life]) -> Result<bool, String> {
        let mut db = RowProblem::new();
        let k = self.d - self.a;
        let total = std::array::from_fn::<_, Z, _>(|z| self.rates.total(self.a, self.b, z));
        let mut cols = vec![[None::<Col>; Z]; k + 1];
        for (z, &budget) in total.iter().enumerate().skip(1) {
            if budget <= 1e-8 {
                continue;
            }
            for i in 1..k {
                let x = db.add_column(0., 0.0..=budget);
                cols[i][z] = Some(x);
                if let Some(y) = cols[i - 1][z] {
                    db.add_row(..=0., [(y, 1.), (x, -1.)]);
                }
            }
        }
        let mut terms = 0;
        for &(s, e, r) in lives {
            if r == 0 || e <= self.a || s >= self.d || s <= self.a && e >= self.d {
                continue;
            }
            let i = s.max(self.a) - self.a;
            let j = e.min(self.d) - self.a;
            let prefix = self.at(s.min(self.a));
            let suffix = self.at(e.max(self.d));
            let c = std::array::from_fn::<_, Z, _>(|z| {
                (r * z) as f64 + (self.at(self.a)[z] - prefix[z]) + (suffix[z] - self.at(self.d)[z])
            });
            let bound = (1..Z)
                .map(|z| c[z] + total[z])
                .fold(f64::INFINITY, f64::min);
            if !(1..Z).any(|z| c[z] < bound - 1e-8) {
                continue;
            }
            let v = db.add_column(1., 0.0..=bound);
            for z in 1..Z {
                if c[z] >= bound - 1e-8 {
                    continue;
                }
                let mut row = vec![(v, 1.)];
                let mut h = c[z];
                if let Some(x) = cols[i][z] {
                    row.push((x, 1.))
                }
                if let Some(x) = cols[j][z] {
                    row.push((x, -1.))
                } else if j == k {
                    h += total[z]
                }
                db.add_row(..=h, row);
                terms += 1;
            }
        }
        if terms == 0 {
            return Ok(false);
        }
        let mut h = db
            .try_optimise(Sense::Maximise)
            .map_err(|e| format!("clock model {e:?}"))?;
        h.make_quiet();
        h.set_option("threads", 1);
        h.set_option("presolve", "off");
        let done = h.try_solve().map_err(|e| format!("clock solve {e:?}"))?;
        if done.status() != HighsModelStatus::Optimal {
            return Err(format!("clock status {:?}", done.status()));
        }
        let solved = done.get_solution();
        // Re-evaluate the exact dual expression after clamping. The solver
        // objective is not used to accept or reject an allocation.
        for (i, tier) in cols.iter().enumerate().take(k).skip(1) {
            for (z, &x) in tier.iter().enumerate().skip(1) {
                if let Some(x) = x {
                    self.local[i][z] = (self.local[0][z] + solved.columns()[x.index()])
                        .clamp(self.local[i - 1][z], self.local[k][z]);
                }
            }
        }
        Ok(true)
    }
}
