//! Rebuild a product's reads jointly with its position. A product can
//! follow another use through a shared input capture, optionally moving
//! its consuming addition as well. Neighbours are chosen by data identity.
use crate::{
    offers::redirect,
    rents::Prices,
    trace::{birth, Change, Patch, Trace, N, STEP},
    Config,
};
use sutro16::{Code, Op};

struct Pool<'a> {
    f: &'a Trace,
    prices: &'a Prices,
    limit: f64,
    keep: usize,
    seed: u64,
    list: Vec<(f64, u64, Patch)>,
}

impl Pool<'_> {
    fn offer(&mut self, kind: &'static str, changes: Vec<Change>) {
        let Some(patch) = self.f.patch(kind, changes) else {
            return;
        };
        let old = patch
            .retire
            .iter()
            .map(|&v| self.prices.fee(self.f.lives[v], self.f.p.tiers[v]))
            .sum::<f64>();
        let new = patch
            .create
            .iter()
            .map(|&q| self.prices.best(q))
            .sum::<f64>();
        let delta = new - old;
        if delta > self.limit + 1e-7 {
            return;
        }
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.list.push((delta, self.seed, patch))
    }
    fn finish(&mut self, out: &mut impl FnMut(Patch)) {
        if self.keep > 0 && self.list.len() > self.keep {
            self.list
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            self.list[self.keep / 2..].sort_unstable_by_key(|q| q.1);
            self.list.truncate(self.keep)
        }
        for (_, _, patch) in self.list.drain(..) {
            out(patch)
        }
    }
}

pub fn generate(f: &Trace, prices: &Prices, cfg: &Config, out: &mut impl FnMut(Patch)) {
    let n = f.lives.len();
    let mut pool = Pool {
        f,
        prices,
        limit: cfg.limit,
        keep: cfg.keep,
        seed: cfg.seed,
        list: vec![],
    };
    let (redirected, together, split, swap) = (
        cfg.moves.contains('p'),
        cfg.moves.contains('j'),
        cfg.moves.contains('k'),
        cfg.moves.contains('x'),
    );
    let mut places = vec![];
    for v in N..n {
        let j = v + 1 - N;
        if !(cfg.first..cfg.stop).contains(&j) {
            continue;
        }
        let base = f.original(v);
        if base.op.code != Code::Mul {
            continue;
        }
        let prod = base.op;
        let add = f.original(f.uses[v][0]);
        places.clear();
        // Insert into nearby gaps, preserving the old event order otherwise.
        for gap in (j - 1).saturating_sub(cfg.width)..=(j + cfg.width).min(f.exit / STEP - 1) {
            if gap + 1 != j && gap != j {
                places.push(gap * STEP + 2)
            }
        }
        places.push(base.at);
        if redirected {
            for x in [prod.a, prod.b] {
                for &u in &f.groups[f.owner[x]] {
                    if x == u || u < N || birth(v).abs_diff(birth(u)) > cfg.distance * STEP {
                        continue;
                    }
                    places.push(birth(u) + 2);
                    places.push(f.lives[u].b - 2);
                }
            }
        }
        places.sort_unstable();
        places.dedup();
        for &at in &places {
            let aliases = |x: usize| {
                f.groups[f.owner[x]].iter().copied().filter(move |&u| {
                    birth(u) < at
                        && (x == u
                            || (redirected && f.lives[u].b.saturating_add(cfg.width * STEP) >= at))
                })
            };
            if redirected || together {
                for a in aliases(prod.a) {
                    for b in aliases(prod.b) {
                        let c = Change {
                            v,
                            at,
                            op: Op {
                                code: Code::Mul,
                                a,
                                b,
                            },
                        };
                        let different = a != prod.a || b != prod.b;
                        if different {
                            pool.offer("retarget", vec![c])
                        }
                        if together && at % STEP != 0 {
                            pool.offer("advance-sum", vec![c, Change { at: at + 1, ..add }])
                        }
                    }
                }
            }
            if split {
                for (x, y) in [(prod.a, prod.b), (prod.b, prod.a)] {
                    if birth(y) >= at {
                        continue;
                    }
                    for &w in &f.uses[x] {
                        if w == v
                            || birth(w).abs_diff(birth(v)) > cfg.distance * STEP
                            || birth(w).abs_diff(at) > (1 + cfg.width) * STEP
                        {
                            continue;
                        }
                        let t = at.min(birth(w)) - 1;
                        if t <= birth(x) {
                            continue;
                        }
                        let mut p = redirect(f, v, x, n);
                        p.at = at;
                        let next = redirect(f, w, x, n);
                        let capture = Change {
                            v: n,
                            at: t,
                            op: Op {
                                code: Code::Copy,
                                a: x,
                                b: x,
                            },
                        };
                        pool.offer("paired-copy", vec![capture, next, p]);
                        if together && at % STEP != 0 {
                            pool.offer(
                                "paired-sum",
                                vec![capture, next, p, Change { at: at + 1, ..add }],
                            )
                        }
                    }
                }
            }
        }
        if swap {
            for w in v + 1..=(v + cfg.width).min(n - 1) {
                let other = f.original(w);
                if other.op.code != Code::Mul {
                    continue;
                }
                let early = Change {
                    at: base.at + 1,
                    ..other
                };
                let late = Change {
                    at: other.at + 1,
                    ..base
                };
                pool.offer("exchange", vec![early, late]);
                let other_add = f.original(f.uses[w][0]);
                if add.v != other_add.v {
                    pool.offer(
                        "exchange-sums",
                        vec![
                            early,
                            late,
                            Change {
                                at: early.at + 1,
                                ..other_add
                            },
                            Change {
                                at: late.at + 1,
                                ..add
                            },
                        ],
                    );
                }
            }
        }
        pool.finish(out)
    }
}
