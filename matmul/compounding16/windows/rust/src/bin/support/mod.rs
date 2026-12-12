//! Read a small collection of verified inputs from the local checkpoint.
use std::io::{BufRead, BufReader, Read};
use std::process::{Command, Stdio};
use sutro16::{Archive, home, sha256};

pub fn load(keys: &[&str], live: bool) -> Vec<String> {
    let mut inputs = vec![None; keys.len()];
    if live {
        let mut archive = Archive::open().unwrap();
        for (i, key) in keys.iter().enumerate() {
            inputs[i] = Some(archive.fetch(key).unwrap());
        }
    } else {
        let mut child = Command::new("xz")
            .arg("-dc")
            .arg(home().join("results/programs.xz"))
            .stdout(Stdio::piped())
            .spawn()
            .expect("xz for the frozen input");
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        let mut bytes = Vec::new();
        loop {
            line.clear();
            if reader.read_line(&mut line).unwrap() == 0 {
                break;
            }
            let (sha, len) = line.trim().split_once(' ').expect("input header");
            let len = len.parse::<usize>().unwrap();
            assert!((1..=1_000_000).contains(&len));
            bytes.resize(len, 0);
            reader.read_exact(&mut bytes).unwrap();
            for (i, &key) in keys.iter().enumerate() {
                if sha == key {
                    inputs[i] = Some(String::from_utf8(bytes.clone()).unwrap());
                }
            }
        }
        assert!(child.wait().unwrap().success());
    }
    keys.iter()
        .zip(inputs)
        .map(|(&key, input)| {
            let text = input.unwrap_or_else(|| panic!("missing archived parent {key}"));
            assert_eq!(sha256(&text), key);
            text
        })
        .collect()
}
