//! A carrier transition ignores the SSA names and is equivariant
//! under uniform shifts of the finite input prices. This direct-mapped
//! cache compares every input price after a signature hit. Collisions
//! only affect speed. Predecessors, tie order, and logical state-visit
//! counts are exactly those of the original engine.
use super::super::super::super::super::super::search::mix;
use super::super::{Engine, Event, INF};

struct Entry {
    event: Event,
    pressure: usize,
    width: usize,
    raw: usize,
    source: Vec<i32>,
    cost: Vec<i32>,
    links: Vec<usize>,
    visits: usize,
}
pub(super) struct Memo<'a, C> {
    engine: &'a mut C,
    entries: Vec<Option<Box<Entry>>>,
    pub hits: usize,
    pub misses: usize,
}
fn shift(x: i32, delta: i32) -> i32 {
    if x == INF {
        INF
    } else {
        x + delta
    }
}
impl<'a, C: Engine> Memo<'a, C> {
    pub fn new(engine: &'a mut C) -> Self {
        let n = if engine.members().len() <= 2 {
            if engine.members()[0] == 1 {
                16384
            } else {
                4096
            }
        } else if engine.capacity() <= 7 {
            4096
        } else if engine.capacity() <= 9 {
            2048
        } else {
            512
        };
        Self {
            engine,
            entries: (0..n).map(|_| None).collect(),
            hits: 0,
            misses: 0,
        }
    }
}
impl<C: Engine> Engine for Memo<'_, C> {
    fn members(&self) -> &[usize] {
        self.engine.members()
    }
    fn capacity(&self) -> usize {
        self.engine.capacity()
    }
    fn pressure(&mut self, free: &[i8; crate::T]) {
        self.engine.pressure(free);
    }
    fn pressure_code(&self) -> usize {
        self.engine.pressure_code()
    }
    fn start(&mut self, live: &[usize], raw: usize) -> Vec<i32> {
        self.engine.start(live, raw)
    }
    fn remap(&self, n: usize, id: usize, permute: impl Fn(usize) -> usize) -> Option<usize> {
        self.engine.remap(n, id, permute)
    }
    fn final_price(&self, n: usize, id: usize, mask: usize) -> usize {
        self.engine.final_price(n, id, mask)
    }
    fn advance(
        &mut self,
        event: Event,
        live: &[usize],
        raw: usize,
        old: &[i32],
        visits: &mut usize,
    ) -> Result<(Vec<i32>, Vec<usize>), String> {
        let base = old.iter().copied().find(|&x| x != INF).unwrap_or(0);
        let pressure = self.pressure_code();
        let mut h = (event.reads as u64).rotate_left(7)
            ^ (pressure as u64).rotate_left(56)
            ^ (event.deaths as u64).rotate_left(17)
            ^ (raw as u64).rotate_left(29)
            ^ (live.len() as u64).rotate_left(48)
            ^ u64::from(event.birth);
        // Long vectors are sampled only to find a location. Equality
        // still checks every entry, including unreachable states.
        let stride = 1 + old.len() / 24;
        for &v in old.iter().step_by(stride) {
            h = h.wrapping_mul(0x9e3779b97f4a7c15) ^ (shift(v, -base) as u64);
        }
        let index = mix(h) as usize & (self.entries.len() - 1);
        let slot = &mut self.entries[index];
        if let Some(q) = slot.as_ref() {
            if q.raw == raw
                && q.pressure == pressure
                && q.width == live.len()
                && q.event.reads == event.reads
                && q.event.deaths == event.deaths
                && q.event.birth == event.birth
                && q.source.len() == old.len()
                && old
                    .iter()
                    .zip(&q.source)
                    .all(|(&x, &y)| shift(x, -base) == y)
            {
                self.hits += 1;
                *visits += q.visits;
                let delta = base + event.fixed;
                return Ok((
                    q.cost.iter().map(|&z| shift(z, delta)).collect(),
                    q.links.clone(),
                ));
            }
        }
        self.misses += 1;
        let before = *visits;
        let (cost, links) = self.engine.advance(event, live, raw, old, visits)?;
        let delta = base + event.fixed;
        *slot = Some(Box::new(Entry {
            event,
            pressure,
            width: live.len(),
            raw,
            source: old.iter().map(|&v| shift(v, -base)).collect(),
            cost: cost.iter().map(|&v| shift(v, -delta)).collect(),
            links: links.clone(),
            visits: *visits - before,
        }));
        Ok((cost, links))
    }
}
