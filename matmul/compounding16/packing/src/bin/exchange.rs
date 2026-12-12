//! Positive controls for paired output exchanges. Check product identities
//! and output labels in arithmetic order after ignoring every copy. A
//! program must realize exactly the requested exchange. Scores are verified
//! separately from any bonus used in optimization.
use serde_json::{json, Value};
use sutro16::{sha256, Archive, Code, Program};
use sutro_pack::clock::exact::strip;

fn read(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| e.to_string())
}
fn load(path: &str) -> Result<Value, String> {
    serde_json::from_str(&read(path)?).map_err(|e| e.to_string())
}
fn sequence(p: &Program) -> Result<Vec<[usize; 2]>, String> {
    let tags = p.tags()?;
    Ok(p.ops
        .iter()
        .enumerate()
        .filter(|(_, op)| op.code != Code::Copy)
        .map(|(i, op)| {
            let t = tags[i + 512];
            [
                (t >> 16) as usize,
                if op.code == Code::Mul {
                    (t & 65535).trailing_zeros() as usize
                } else {
                    16
                },
            ]
        })
        .collect())
}
fn positions(p: &Program) -> Result<Vec<Option<usize>>, String> {
    let (stripped, _) = strip(p)?;
    let mut position = vec![None; stripped.ops.len() + 1];
    let mut index = 0;
    for (i, op) in stripped.ops.iter().enumerate() {
        if op.code != Code::Copy {
            position[i + 1] = Some(index);
            index += 1;
        }
    }

    Ok(position)
}
fn compare(parent: &str, child: &str, cycle: &[usize]) -> Result<Value, String> {
    let p = Program::parse(parent)?;
    let q = Program::parse(child)?;
    let cost = p.verify()?;
    let score = q.verify()?;
    p.addresses()?;
    q.addresses()?;
    let mut expected = sequence(&p)?;
    let positions = positions(&p)?;
    let mut arithmetic = vec![];
    if !cycle.is_empty() {
        let &[a, b, c] = cycle else {
            return Err("expected three slots".into());
        };
        if a >= b || a >= c || b == c {
            return Err("cycle must begin at its smallest slot".into());
        }
        let at = |x: usize| {
            positions
                .get(x)
                .copied()
                .flatten()
                .ok_or("missing arithmetic slot")
        };
        let (i, j, k) = (at(a)?, at(b)?, at(c)?);
        if expected[i] == expected[j] || expected[i] == expected[k] || expected[j] == expected[k] {
            return Err("expected three distinct labels".into());
        }
        let temp = expected[k];
        expected[k] = expected[j];
        expected[j] = expected[i];
        expected[i] = temp;
        arithmetic.extend([i + 1, j + 1, k + 1]);
    }
    if expected != sequence(&q)? || expected.len() != 7936 {
        return Err("unexpected product order or addition labels".into());
    }
    Ok(
        json!({"parent":sha256(parent),"child":sha256(child),"cost":cost,"score":score,
        "slots":cycle,"ranks":arithmetic,"checked":expected.len()}),
    )
}
fn resolve(key: &str) -> Result<String, String> {
    if let Some(path) = key.strip_prefix('@') {
        read(path)
    } else {
        Archive::read_only()?.fetch(key)
    }
}
fn verify(parent: &str, child: &str, exchange: [usize; 4]) -> Result<Value, String> {
    let p = Program::parse(parent)?;
    let q = Program::parse(child)?;
    let cost = p.verify()?;
    let score = q.verify()?;
    let mut expected = sequence(&p)?;
    let position = positions(&p)?;
    let at = |t: usize| {
        position
            .get(t)
            .copied()
            .flatten()
            .ok_or("missing arithmetic slot")
    };
    let [x, y, a, b] = exchange;
    let (i, j) = (at(x)?, at(y)?);
    let [first, second] = [expected[i], expected[j]];
    if x >= y
        || first[0] == second[0]
        || ((a != 0 || b != 0) && (first[1] >= 16 || second[1] >= 16))
    {
        return Err("invalid arithmetic exchange".into());
    }
    expected.swap(i, j);
    if a != 0 || b != 0 {
        let (u, v) = (at(a)?, at(b)?);
        if expected[u] != [first[0], 16] || expected[v] != [second[0], 16] || a <= x || b <= y {
            return Err("wrong addition slots".into());
        }
        expected.swap(u, v);
    }
    if expected != sequence(&q)? {
        return Err("unexpected product order or addition labels".into());
    }
    p.addresses()?;
    q.addresses()?;
    let mut row = json!({"parent":sha256(parent),"child":sha256(child),"cost":cost,"score":score,
        "slots":exchange,"arithmetic":[i,j]});
    let field = if first[1] < 16 && second[1] < 16 {
        "products"
    } else {
        "instructions"
    };
    row[field] = json!([first, second]);
    Ok(row)
}
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if (args.len() == 3 && args[0] == "--same") || (args.len() == 6 && args[0] == "--cycle") {
        let slots = args[3..]
            .iter()
            .map(|s| s.parse::<usize>().map_err(|_| "slot"))
            .collect::<Result<Vec<_>, _>>()?;
        let row = compare(&resolve(&args[1])?, &resolve(&args[2])?, &slots)?;
        println!("{row}");
        return Ok(());
    }
    if args.len() == 5 && args[0] == "--pair" {
        let source = resolve(&args[1])?;
        let dest = resolve(&args[2])?;
        let row = verify(
            &source,
            &dest,
            [
                args[3].parse().map_err(|_| "left")?,
                args[4].parse().map_err(|_| "right")?,
                0,
                0,
            ],
        )?;
        println!("{row}");
        return Ok(());
    }
    if args.len() == 2 && args[0] == "--check" {
        let mut db = Archive::read_only()?;
        let rows = load(&args[1])?;
        let cases = rows
            .as_array()
            .filter(|t| !t.is_empty())
            .ok_or("expected exchange list")?;
        for entry in cases {
            let parent = db.fetch(entry["parent"].as_str().ok_or("parent")?)?;
            let child = db.fetch(entry["child"].as_str().ok_or("child")?)?;
            let slots =
                serde_json::from_value(entry["slots"].clone()).map_err(|e| e.to_string())?;
            if verify(&parent, &child, slots)? != *entry {
                return Err("changed exchange replay".into());
            }
        }
        println!("Verified {} complete exchanges.", cases.len());
        return Ok(());
    }
    if args.len() != 3 && !(args.len() == 4 && args[3] == "--submit") {
        return Err("Supply CHOICES RESULT CHILD_IR [--submit], --check REPLAYS, --same A B, --pair A B X Y or --cycle A B X Y Z. Use @FILE for a local program.".into());
    }
    let choices = load(&args[0])?;
    let result = load(&args[1])?;
    let child = read(&args[2])?;
    let key = choices["sha"].as_str().ok_or("parent")?;
    let mut db = Archive::open()?;
    let parent = db.fetch(key)?;
    let slots = if let Some(v) = choices.get("exchanges") {
        let [[a, b]]: [[usize; 2]; 1] =
            serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
        [a, b, 0, 0]
    } else {
        let [v]: [[usize; 4]; 1] =
            serde_json::from_value(choices["crossings"].clone()).map_err(|e| e.to_string())?;
        v
    };
    let row = verify(&parent, &child, slots)?;
    if row["child"] != result["assignment"]["sha"]
        || row["score"] != result["assignment"]["score"]
        || row["parent"] != choices["sha"]
        || result["sha"] != choices["sha"]
        || row["cost"] != result["score"]
    {
        return Err("forced assignment differs from the solver receipt".into());
    }
    if args.len() == 4 {
        let rec=db.submit(&child,key,"rust_twist",&format!("Exchange arithmetic instructions at stripped slots {} and {}. Rebuild both output reductions and all affected inputs. The reported cost excludes the search bonus.",slots[0],slots[1]),result["seconds"].as_f64().ok_or("elapsed")?)?;
        if rec.score != row["score"].as_u64().unwrap() as usize || rec.sha != sha256(&child) {
            return Err("invalid submission".into());
        }
    }
    println!("{row}");
    Ok(())
}
