use std::path::Path;
use std::{fs, io};

const NOT_PROGRAM: [&str; 2] = ["tests", "profiling.rs"];
const JUDGE: [&str; 2] = ["kernel/src", "metrics/src"];

pub struct Program {
    pub id: String,
    pub bytes: usize,
    pub judge: String,
}

impl Program {
    pub fn read(root: &Path) -> io::Result<Self> {
        let source = program_source(&root.join("universe/src"))?;
        Ok(Self {
            id: hash(&source),
            bytes: source.len(),
            judge: judge(root)?,
        })
    }
}

pub fn program_source(path: &Path) -> io::Result<String> {
    read_tree(path, &NOT_PROGRAM, without_tests)
}

fn judge(root: &Path) -> io::Result<String> {
    let mut text = String::new();
    for folder in JUDGE {
        text += &read_tree(&root.join(folder), &[], str::to_owned)?;
    }
    let lockfile = fs::read_to_string(root.join("Cargo.lock"))?;
    text.extend(lockfile.lines().filter(|line| !line.starts_with('#')));
    Ok(hash(&text))
}

fn read_tree(path: &Path, skip: &[&str], clean: fn(&str) -> String) -> io::Result<String> {
    if path.is_file() {
        return Ok(clean(&fs::read_to_string(path)?));
    }
    let mut paths: Vec<_> = fs::read_dir(path)?
        .map(|entry| Ok(entry?.path()))
        .collect::<io::Result<_>>()?;
    paths.retain(|path| !skip.iter().any(|name| path.ends_with(name)));
    paths.sort();
    paths
        .iter()
        .map(|path| read_tree(path, skip, clean))
        .collect()
}

fn without_tests(source: &str) -> String {
    let mut kept = String::with_capacity(source.len());
    let mut lines = source.lines();
    while let Some(line) = lines.next() {
        let Some(indent) = line.strip_suffix("#[cfg(test)]") else {
            kept.push_str(line);
            kept.push('\n');
            continue;
        };
        let end = format!("{indent}}}");
        lines.find(|line| *line == end || line.ends_with(';') && line.starts_with("mod "));
    }
    kept
}

pub fn hash(text: &str) -> String {
    const OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let mix = |hash: u64, byte: u8| (hash ^ u64::from(byte)).wrapping_mul(PRIME);
    format!("{:016x}", text.bytes().fold(OFFSET, mix))
}
