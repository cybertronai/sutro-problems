//! Arithmetic on a mobile tier is single-use. The needed number of
//! live terms per output depends only on the executed instructions,
//! even if each add can consume any matching terms. Canonical labels
//! keep one carrier state space per order mask. We store the chosen
//! source ranks on each winning arc so the emitted arithmetic graph
//! can differ from the original one.
use super::{sources, Op, Program, Roots, Row, Trace, N, T, UNSET};
use sutro16::Code;
pub(super) struct Inventory {
    class: Vec<usize>,
    ids: Vec<Vec<usize>>,
}
impl Inventory {
    pub fn new(t: &Trace<'_>, mobile: &[bool; T], enabled: bool) -> Self {
        let mut class = vec![UNSET; t.live.len()];
        let mut ids = vec![vec![]; 256];
        if enabled {
            for (v, &tag) in t.tags.iter().enumerate() {
                if tag >> 31 == 0 && mobile[t.p.tiers[v]] {
                    let output = (tag >> 16) as usize;
                    class[v] = output;
                    ids[output].push(v);
                }
            }
        }
        Self { class, ids }
    }
    /// Keep a token interchangeable only if it was both born and
    /// consumed in a band. The two endpoints may be in different bands.
    pub fn restrict(&mut self, t: &Trace<'_>, lo: usize, hi: usize, bands: &[[usize; 2]]) {
        let n = t.p.ops.len();
        let mut selected = vec![false; n];
        for &[a, b] in bands {
            let start = a.max(lo);
            let stop = b.min(hi).min(n);
            if start < stop {
                selected[start..stop].fill(true);
            }
        }
        for ids in &mut self.ids {
            ids.retain(|&v| {
                let allowed = selected[v - N]
                    && !t.reads[v].is_empty()
                    && t.reads[v].iter().all(|&u| selected[u]);
                if !allowed {
                    self.class[v] = UNSET;
                }
                allowed
            });
        }
    }
    pub fn contains(&self, v: usize) -> bool {
        self.class[v] != UNSET
    }
    pub fn sample(&self, output: usize) -> Option<usize> {
        self.ids[output].first().copied()
    }
    pub fn targets(&self, t: &Trace<'_>, roots: &mut Roots) {
        for &v in &t.p.outputs {
            if self.contains(v) {
                roots.root[v] = self.ids[self.class[v]][0];
            }
        }
    }
    /// Renumber the survivors and any new term in their stable order.
    /// This happens before the carrier-state permutation in normalize.
    pub fn relabel(&self, row: &mut Row, op: Op, v: usize) {
        let class = if self.contains(v) {
            self.class[v]
        } else if self.contains(op.a) {
            self.class[op.a]
        } else {
            self.class[op.b]
        };
        if class == UNSET {
            return;
        }
        let mut i = 0;
        for id in &mut row.live {
            if self.class[*id] == class {
                *id = self.ids[class][i];
                i += 1;
            }
        }
    }
    pub fn alternatives(&self, row: &Row, data: [usize; 2]) -> Choices<'_> {
        let uses = data.map(|v| v != UNSET && self.contains(v));
        let m = usize::from(uses[0]) + usize::from(uses[1]);
        let mut available = 0;
        let mut group = &[][..];
        if m != 0 {
            let class = self.class[data[usize::from(!uses[0])]];
            group = &self.ids[class];
            for &v in &row.live {
                available += usize::from(self.class[v] == class);
            }
        }
        Choices {
            data,
            uses,
            m,
            available,
            i: 0,
            j: 1,
            group,
        }
    }
    pub fn produce(
        &self,
        t: &Trace<'_>,
        edits: &[[usize; 2]],
        picks: &[usize],
        operations: &[Op],
        specials: &[usize],
        member: usize,
    ) -> Result<(Program, usize), String> {
        let mut order = (0..t.p.ops.len()).collect::<Vec<_>>();
        for &[at, id] in edits {
            order[at] = id;
        }
        let mut map = vec![UNSET; t.live.len()];
        let mut p = Program {
            ops: Vec::with_capacity(order.len()),
            tiers: t.p.tiers[..N].to_vec(),
            outputs: vec![],
        };
        for (i, v) in map.iter_mut().enumerate().take(N) {
            *v = i;
        }
        let mut live = vec![Vec::<usize>::new(); 256];
        let mut rewired = 0;
        let mut temporary = vec![UNSET; t.live.len()];
        let mut bridge = super::bridges::Restore::default();
        let mut holding = super::holding::Restore::default();
        for (at, id) in order.into_iter().enumerate() {
            let v = N + id;
            if specials[at] == super::cover::OMIT {
                continue;
            }
            let op = operations[id];
            let mut args = [op.a, op.b];
            let (tier, special_port, source) =
                holding.apply(specials[at], v, t.p.tiers[v], member)?;
            let tier = super::exterior::destination(specials[at]).unwrap_or(tier);
            let mut chosen = 0;
            let mut class = UNSET;
            let rank = [picks[at] & 15, 1 + (picks[at] >> 4)];
            for (port, x) in sources(op).enumerate() {
                if port == special_port {
                    args[port] = source;
                    rewired += usize::from(source != x);
                } else if self.contains(x) {
                    class = self.class[x];
                    args[port] = *live[class]
                        .get(rank[chosen])
                        .ok_or("lost arithmetic operand")?;
                    rewired += usize::from(args[port] != x);
                    chosen += 1;
                }
            }
            if op.code == Code::Copy {
                args[1] = args[0];
            }
            for &i in rank[..chosen].iter().rev() {
                live[class].remove(i);
            }
            let Some(mut inputs) =
                bridge.resolve(specials[at], v, args, &mut map, &mut p, member)?
            else {
                continue;
            };
            for index in 0..2 {
                let port = index ^ usize::from(super::cover::reverse(specials[at]));
                let code = super::cover::port_code(specials[at], port);
                if super::cover::temp_port(code) != Some(port) {
                    continue;
                }
                let raw = args[port];
                if super::cover::opens(code) {
                    let source = inputs[port];
                    if source == UNSET {
                        return Err("lost temporary raw source".into());
                    }
                    temporary[raw] = p.tiers.len();
                    p.ops.push(Op {
                        code: Code::Copy,
                        a: source,
                        b: source,
                    });
                    p.tiers.push(member);
                }
                inputs[port] = temporary[raw];
            }
            let [a, b] = inputs;
            if map[v] != UNSET || a == UNSET || b == UNSET {
                return Err("non-topological order from displacement solve".into());
            }
            if matches!(
                specials[at],
                super::holding::DROP_EXPORT | super::holding::FOLD
            ) {
                map[v] = a;
                continue;
            }
            map[v] = p.tiers.len();
            p.ops.push(Op {
                code: op.code,
                a,
                b,
            });
            p.tiers.push(tier);
            if self.contains(v) && tier == t.p.tiers[v] {
                live[self.class[v]].push(v);
            }
        }
        for &v in &t.p.outputs {
            let target = if self.contains(v) {
                let x = live[self.class[v]]
                    .pop()
                    .ok_or("missing arithmetic output")?;
                rewired += usize::from(x != v);
                x
            } else {
                v
            };
            p.outputs.push(map[target]);
        }
        if bridge.active() || holding.active() {
            return Err("unfinished order transaction".into());
        }
        if live.iter().any(|r| !r.is_empty()) {
            return Err("unspent arithmetic terms".into());
        }
        p.verify()?;
        Ok((p, rewired))
    }
}
pub(super) struct Choices<'a> {
    data: [usize; 2],
    uses: [bool; 2],
    m: usize,
    available: usize,
    i: usize,
    j: usize,
    group: &'a [usize],
}
impl Iterator for Choices<'_> {
    type Item = ([usize; 2], usize);
    fn next(&mut self) -> Option<Self::Item> {
        let mut data = self.data;
        match self.m {
            0 if self.i == 0 => {
                self.i += 1;
                Some((data, 0))
            }
            1 if self.i < self.available => {
                let code = self.i;
                data[usize::from(!self.uses[0])] = self.group[self.i];
                self.i += 1;
                Some((data, code))
            }
            2 if self.j < self.available => {
                let code = self.i | ((self.j - 1) << 4);
                data = [self.group[self.i], self.group[self.j]];
                self.j += 1;
                if self.j == self.available {
                    self.i += 1;
                    self.j = self.i + 1;
                }
                Some((data, code))
            }
            _ => None,
        }
    }
}
