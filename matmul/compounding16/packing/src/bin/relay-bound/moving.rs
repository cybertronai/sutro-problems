//! Price both ports of a moved product independently. The matching
//! negative credit is applied once to the execution time of its product.
//! Under any consistent schedule the signed prices cancel exactly.
use super::*;
use sutro_pack::clock::{
    exact::Row,
    requests::{shifted, Binding},
};

#[derive(PartialEq, Eq, Clone, Debug)]
pub(super) struct Scope {
    pub slots: Vec<Site>,
    pub products: bool,
    pub carry: bool,
    pub limit: usize,
}
impl Default for Scope {
    fn default() -> Self {
        Self {
            slots: vec![],
            products: false,
            carry: false,
            limit: 1,
        }
    }
}
impl Scope {
    pub fn parse(spec: &Value) -> Result<(Self, Vec<Row>), String> {
        let Some(m) = spec.get("motion") else {
            return Ok((Self::default(), vec![]));
        };
        if spec["scope"] != "sums"
            || spec["owners"] != json!([])
            || spec.get("fork_inputs").is_some()
            || spec.get("input_paths").is_some()
            || m.as_object()
                .ok_or("timing input is not an object")?
                .keys()
                .any(|k| {
                    !matches!(
                        k.as_str(),
                        "slots" | "products" | "carry" | "traffic" | "moves_per_input"
                    )
                })
        {
            return Err("unsupported joint scope".into());
        }
        let slots: Vec<Site> =
            serde_json::from_value(m["slots"].clone()).map_err(|e| e.to_string())?;
        let products = m["products"].as_bool().ok_or("unknown operation kind")?;
        let carry = m["carry"].as_bool().ok_or("unspecified pair mode")?;
        let limit = match m.get("moves_per_input") {
            None => 1,
            Some(v) if products => v.as_u64().ok_or("invalid read limit")? as usize,
            _ => return Err("only products can shift input uses".into()),
        };
        if slots.is_empty() || !(1..=16).contains(&limit) {
            return Err("empty or invalid motion domain".into());
        }
        let links: Vec<Row> =
            serde_json::from_value(m["traffic"].clone()).map_err(|e| e.to_string())?;
        Ok((
            Self {
                slots,
                products,
                carry,
                limit,
            },
            links,
        ))
    }
}
pub(super) struct Moves {
    pub scope: Scope,
    pub groups: Vec<Vec<(Vec<Binding>, Group)>>,
    pub options: Vec<Vec<usize>>,
    // Physical times where the ordinary operation is a private product.
    pub product: BTreeSet<usize>,
}
impl Moves {
    pub fn prepare(
        scope: Scope,
        times: &[usize],
        timeline: &Timeline,
        skip: &mut [bool],
    ) -> Result<Self, String> {
        let mut options = vec![vec![]; timeline.program.ops.len() + 2];
        let mut product = BTreeSet::new();
        for (&(gap, op), &t) in scope.slots.iter().zip(times) {
            let at = timeline.lift[op];
            if t <= timeline.lift[gap] || t >= timeline.lift[gap + 1] || t % 2 != 0 || skip[t - 1] {
                return Err("private event overlaps another operation".into());
            }
            options[at].push(t);
            skip[t - 1] = true;
            if timeline.program.ops[at - 1].code == Code::Mul {
                product.insert(t);
            }
        }
        Ok(Self {
            scope,
            groups: vec![],
            options,
            product,
        })
    }
    pub fn setup(&mut self, inputs: &[Group]) -> Result<(), String> {
        self.groups = inputs
            .iter()
            .map(|g| shifted(g, &self.options, self.scope.limit))
            .collect::<Result<_, String>>()?;
        Ok(())
    }
    pub fn fees(&self, unit: i64, links: &[Row]) -> Result<(Vec<[i64; 2]>, Vec<i64>), String> {
        let mut charges = vec![[0i64; 2]; self.options.len()];
        let mut credit = vec![0; self.options.len()];
        let mut seen = BTreeSet::new();
        for &(slot, port, x, d) in links {
            let t = slot.checked_mul(2).ok_or("private position overflow")?;
            if !self.product.contains(&t)
                || port > 1
                || !seen.insert((t, port))
                || d <= 0
                || unit % d != 0
            {
                return Err("invalid or duplicate shifted port".into());
            }
            charges[t][port] = x * (unit / d);
            credit[t] += charges[t][port];
        }
        Ok((charges, credit))
    }
    /// A signed bonus on one private product time imposes a conditional
    /// lower bound. On a schedule obeying the branch the constant addition
    /// exactly cancels the bonus.
    pub fn condition(
        &self,
        branch: &[(usize, bool)],
        unit: i64,
        weight: i64,
        lift: &[usize],
        credits: &mut [i64],
    ) -> Result<i64, String> {
        let mut seen = BTreeSet::new();
        let mut constant = 0;
        for &(owner, required) in branch {
            if owner == 0 || owner >= lift.len() - 1 || !seen.insert(owner) {
                return Err("invalid branch operand".into());
            }
            let opts = &self.options[lift[owner]];
            if opts.len() != 1 || !self.product.contains(&opts[0]) {
                return Err("expected one private product time".into());
            }
            let bonus = weight * unit;
            if required {
                credits[opts[0]] += bonus;
                constant += bonus
            } else {
                credits[opts[0]] -= bonus
            }
        }
        Ok(constant)
    }
}
