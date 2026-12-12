//! Permute the contraction index in any subset of local product slots
//! belonging to one result. Each old term is supplied once, possibly
//! in another window. Assignment columns link both raw readers to one
//! index. The partial additions outside the windows remain valid because
//! every leaf still belongs to the same output, with all terms unique.
use crate::{Bounds, Config, N};
use highs::{Col, RowProblem};
use sutro16::{Code, Program};

#[derive(Clone, Copy)]
pub struct Assignment {
    pub raw: [usize; 2],
    pub choice: Col,
    pub source: usize,
}
#[derive(Default)]
pub struct Roles {
    pub items: Vec<Vec<Assignment>>,
    pub options: usize,
}
impl Roles {
    pub fn new(
        db: &mut RowProblem,
        p: &Program,
        windows: &[Bounds],
        c: &Config,
    ) -> Result<Self, String> {
        if !c.rotate {
            return Ok(Self::default());
        }
        let tags = p.tags()?;
        let mut pools = vec![vec![]; 256];
        for &(lo, hi) in windows {
            for i in lo..hi {
                if p.ops[i].code == Code::Mul {
                    pools[(tags[N + i] >> 16) as usize].push(i);
                }
            }
        }
        let mut items = vec![vec![]; p.ops.len()];
        let mut options = 0;
        for pool in pools {
            if pool.len() < 2 {
                continue;
            }
            let mut columns = vec![vec![]; pool.len()];
            for &i in &pool {
                for (j, &source) in pool.iter().enumerate() {
                    let op = p.ops[source];
                    let mut raw = [tags[op.a] as usize % N, tags[op.b] as usize % N];
                    if (tags[p.ops[i].a] as usize % N < 256) != (raw[0] < 256) {
                        raw.reverse();
                    }
                    let credit = if i == source { 0. } else { -c.rotate_credit };
                    let choice = db.add_column(credit, 0..=1);
                    columns[j].push((choice, 1.));
                    items[i].push(Assignment {
                        raw,
                        choice,
                        source,
                    });
                    options += usize::from(i != source);
                }
                db.add_row(1..=1, items[i].iter().map(|x| (x.choice, 1.)));
            }
            for column in columns {
                db.add_row(1..=1, column);
            }
        }
        Ok(Self { items, options })
    }
    pub fn changes(&self, values: &[f64]) -> Vec<(usize, usize)> {
        self.items
            .iter()
            .enumerate()
            .flat_map(|(i, group)| {
                group.iter().filter_map(move |x| {
                    (x.source != i && values[x.choice.index()] > 0.5).then_some((i, x.source))
                })
            })
            .collect()
    }
}
