//! Compact, replayable evidence. Keep a digest of every deterministic
//! comparison, including the complete per-step parity details and the
//! outputs of all counterfactual trajectories.
use super::*;

fn first(stages: &Value) -> Option<(u64, &'static str)> {
    for step in stages.as_array()? {
        for (i, key) in ["before", "edited", "priced"].iter().enumerate() {
            if step[i + 2][0].as_i64().is_some_and(|gain| gain > 0) {
                return Some((step[0].as_u64()?, *key));
            }
        }
    }
    None
}
impl Study {
    pub fn summary(&self) -> Value {
        let r = &self.report;
        let mut arms = serde_json::Map::new();
        let mut mutations = vec![];
        let mut probes = vec![];
        let mut outcomes = vec![];
        for item in r["matched"].as_array().into_iter().flatten() {
            let name = item["omitted"].as_str().unwrap();
            let won = item["score"] == r["score"];
            match name {
                "one mutation" if won => mutations.push(item["step"].clone()),
                "one follow-up" if won => probes.push(item["step"].clone()),
                "one mutation" | "one follow-up" => (),
                _ => {
                    arms.insert(name.to_owned(), item["score"].clone());
                }
            }
        }
        let direct = &r["direct_study"];
        if direct.is_object() {
            outcomes.push(
                json!({"pair":direct["pair"],"first":first(&direct["stages"]),
                "isolated":direct["isolated"]}),
            );
        }
        for item in r["window_study"]["windows"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let mut short = json!({"region":item["region"],"products":item["products"],
               "first":first(&item["stages"]),"gain":item["gain"],
               "before":r["window_study"]["before"],"after":item["isolated"][0]["costs"]});
            if !item["pricing"].is_null() {
                short["pricing"] = item["pricing"].clone()
            }
            outcomes.push(short)
        }
        let mut sections = json!([
            r["window_study"],
            r["direct_study"],
            r["parity_steps"],
            r["matched"],
            r["last_probe"]
        ]);
        if r["settlement"].is_object() {
            let s = &r["settlement"];
            sections.as_array_mut().unwrap().push(s.clone());
            outcomes.push(json!({"settlement":s["full"]["cycles"],"tested":s["tested"],"singles":s["singles"],"reduced":s["reduced"]}))
        }
        json!({"seed":r["seed"],"score":r["score"],"frames":self.frames.len(),
            "digest":sha256(&sections.to_string()),"controls":self.controls.len(),"omitted":arms,
            "omit_mutation_same_score":mutations,"omit_probe_same_score":probes,
            "outcomes":outcomes})
    }
}
