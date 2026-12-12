//! Store a program by cost tiers and symbolic references. Small local
//! edits usually recolor many physical addresses. Numbering copies and
//! partial sums within their input or output makes unaffected regions
//! identical in the stream. Standard XZ does the actual compression.
//!
//! Each record has an ASCII SHA-256, space, byte length, newline and the
//! payload. A leading 0 stores the exact IR for noncanonical programs.
//! Version 1 stores 512 tier bytes, five bytes per instruction, and 256
//! output references. Operand ranks are zero-based from the latest
//! birth with the same input or output label. Both directions check the
//! SHA of the original text. The database is unnecessary for decoding.
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use sutro16::{sha256, Archive, Code, Op, Program};

fn label(tag: u32) -> usize {
    if tag >> 31 != 0 {
        tag as usize & 511
    } else {
        512 + (tag >> 16) as usize
    }
}
fn symbolic(text: &str) -> Result<Vec<u8>, String> {
    let p = Program::parse(text)?;
    let tags = p.tags()?;
    if p.tiers.iter().any(|&v| v > 255) || p.emit()? != text {
        return Err("noncanonical".into());
    }
    let mut buffer = Vec::with_capacity(769 + 5 * p.ops.len());
    buffer.push(1);
    buffer.extend(p.tiers[..512].iter().map(|&z| z as u8));
    let mut counts = [0usize; 768];
    counts[..512].fill(1);
    let mut local = vec![0usize; p.tiers.len()];
    let back = |v: usize, n: &[usize; 768], offset: &[usize]| -> Result<u8, String> {
        let id = n[label(tags[v])] - 1 - offset[v];
        id.try_into().map_err(|_| "operand rank overflow".into())
    };
    for (i, op) in p.ops.iter().enumerate() {
        let v = 512 + i;
        let group = label(tags[v]);
        let id = match op.code {
            Code::Copy => 4096 + group,
            Code::Add => 4864 + (group - 512),
            Code::Mul => {
                if label(tags[op.a]) >= 256 {
                    return Err("noncanonical operands".into());
                }
                (group - 512) * 16 + label(tags[op.a]) % 16
            }
        };
        buffer.extend_from_slice(&(id as u16).to_le_bytes());
        buffer.push(back(op.a, &counts, &local)?);
        buffer.push(if op.code == Code::Copy {
            0
        } else {
            back(op.b, &counts, &local)?
        });
        buffer.push(p.tiers[v] as u8);
        local[v] = counts[group];
        counts[group] += 1;
    }
    for &v in &p.outputs {
        buffer.push(back(v, &counts, &local)?);
    }
    Ok(buffer)
}
fn encode(text: &str) -> Vec<u8> {
    symbolic(text).unwrap_or_else(|_| {
        let mut out = vec![0];
        out.extend_from_slice(text.as_bytes());
        out
    })
}
fn decode(data: &[u8]) -> Result<String, String> {
    match data.first() {
        Some(0) => return String::from_utf8(data[1..].to_vec()).map_err(|e| e.to_string()),
        Some(1) if data.len() >= 769 && (data.len() - 769) % 5 == 0 => {}
        _ => return Err("invalid schedule record".into()),
    }
    let mut table = (0..768)
        .map(|id| if id < 512 { vec![id] } else { vec![] })
        .collect::<Vec<_>>();
    let mut p = Program {
        ops: Vec::with_capacity((data.len() - 769) / 5),
        tiers: data[1..513].iter().map(|&v| v as usize).collect(),
        outputs: vec![],
    };
    let read = |list: &[usize], idx: u8| -> Result<usize, String> {
        if idx as usize >= list.len() {
            return Err("invalid source reference".into());
        }
        Ok(list[list.len() - 1 - idx as usize])
    };
    for chunk in data[513..data.len() - 256].chunks_exact(5) {
        let key = u16::from_le_bytes([chunk[0], chunk[1]]) as usize;
        let (owner, op) = match key {
            0..=4095 => {
                let g = key / 16;
                let k = key % 16;
                let a = read(&table[g / 16 * 16 + k], chunk[2])?;
                let b = read(&table[256 + k * 16 + g % 16], chunk[3])?;
                (
                    512 + g,
                    Op {
                        code: Code::Mul,
                        a,
                        b,
                    },
                )
            }
            4096..=4863 if chunk[3] == 0 => {
                let group = key - 4096;
                let a = read(&table[group], chunk[2])?;
                (
                    group,
                    Op {
                        code: Code::Copy,
                        a,
                        b: a,
                    },
                )
            }
            4864..=5119 => {
                let group = 512 + key - 4864;
                let a = read(&table[group], chunk[2])?;
                let b = read(&table[group], chunk[3])?;
                (
                    group,
                    Op {
                        code: Code::Add,
                        a,
                        b,
                    },
                )
            }
            _ => return Err("bad instruction code".into()),
        };
        table[owner].push(p.tiers.len());
        p.ops.push(op);
        p.tiers.push(chunk[4] as usize);
    }
    for (j, &idx) in data[data.len() - 256..].iter().enumerate() {
        p.outputs.push(read(&table[j + 512], idx)?);
    }
    p.verify()?;
    p.emit()
}
fn frame(w: &mut impl Write, key: &str, data: &[u8]) -> std::io::Result<()> {
    writeln!(w, "{key} {}", data.len())?;
    w.write_all(data)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let flag = std::env::args()
        .nth(1)
        .ok_or("choose --export, --encode or --decode")?;
    let mut input = BufReader::new(std::io::stdin().lock());
    let mut out = BufWriter::with_capacity(262144, std::io::stdout().lock());
    let mut raw = 0;
    let mut count = 0;
    if flag == "--export" {
        let mut list = String::new();
        input.read_to_string(&mut list)?;
        let mut db = Archive::read_only()?;
        for key in list.lines() {
            if key.len() != 64 || !key.bytes().all(|v| v.is_ascii_hexdigit()) {
                return Err("invalid digest".into());
            }
            let text = db.fetch(key)?;
            let data = encode(&text);
            if sha256(&decode(&data)?) != key {
                return Err("round trip failed".into());
            }
            frame(&mut out, key, &data)?;
            raw += usize::from(data[0] == 0);
            count += 1;
        }
    } else if flag == "--encode" || flag == "--decode" {
        let mut line = String::new();
        loop {
            line.clear();
            if input.read_line(&mut line)? == 0 {
                break;
            }
            let (key, len) = line.trim_end().split_once(' ').ok_or("bad header")?;
            let n = len.parse::<usize>()?;
            if !(1..=1_000_000).contains(&n) || key.len() != 64 {
                return Err("bad record size or digest".into());
            }
            let mut data = vec![0; n];
            input.read_exact(&mut data)?;
            if flag == "--encode" {
                let text = std::str::from_utf8(&data)?;
                let body = encode(text);
                if sha256(&decode(&body)?) != key {
                    return Err("encoded digest mismatch".into());
                }
                frame(&mut out, key, &body)?;
                raw += usize::from(body[0] == 0);
            } else {
                let text = decode(&data)?;
                if sha256(&text) != key {
                    return Err("decoded digest mismatch".into());
                }
                frame(&mut out, key, text.as_bytes())?;
                raw += usize::from(data[0] == 0);
            }
            count += 1;
        }
    } else {
        return Err("unknown mode".into());
    }
    out.flush()?;
    eprintln!("Verified {count} records, including {raw} literal programs.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_bytes() {
        let text = include_str!("../../../seeds/best_62036.ir");
        let p = Program::parse(text).unwrap();
        let body = p.emit().unwrap();
        let mut packed = encode(&body);
        assert_eq!(packed[0], 1);
        assert_eq!(decode(&packed).unwrap(), body);
        packed[515] = 255;
        assert!(decode(&packed).is_err());
        assert!(decode(&packed[..packed.len() - 1]).is_err());
        let custom = format!("{body}\n");
        assert_eq!(encode(&custom)[0], 0);
        assert_eq!(decode(&encode(&custom)).unwrap(), custom);
    }
    #[test]
    fn partial_copy() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let mut q = p.clone();
        let a = q.outputs[0];
        q.ops.push(Op {
            code: Code::Copy,
            a,
            b: a,
        });
        q.outputs[0] = q.tiers.len();
        q.tiers.push(29);
        let text = q.emit().unwrap();
        let payload = encode(&text);
        assert_eq!(payload[0], 1);
        assert_eq!(decode(&payload).unwrap(), text);
    }
}
