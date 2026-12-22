use std::{fs, path::Path};

const UNIVERSE: &str = "../universe/src";
const NOT_PROGRAM: [&str; 2] = ["tests", "profiling.rs"];

fn main() {
    println!("cargo:rerun-if-changed={UNIVERSE}");
    println!("cargo:rerun-if-changed=build.rs");
    let bytes = program_bytes(Path::new(UNIVERSE));
    println!("cargo:rustc-env=UNIVERSE_BYTES={bytes}");
}

fn program_bytes(path: &Path) -> usize {
    if path.is_file() {
        return source_bytes(&fs::read_to_string(path).expect("universe source"));
    }
    fs::read_dir(path)
        .expect("universe directory")
        .map(|entry| entry.expect("universe entry").path())
        .filter(|path| !NOT_PROGRAM.iter().any(|name| path.ends_with(name)))
        .map(|path| program_bytes(&path))
        .sum()
}

fn source_bytes(source: &str) -> usize {
    let mut bytes = 0;
    let mut lines = source.lines();
    while let Some(line) = lines.next() {
        let Some(indent) = line.strip_suffix("#[cfg(test)]") else {
            bytes += line.len() + 1;
            continue;
        };
        let end = format!("{indent}}}");
        lines.find(|line| *line == end || line.ends_with(';') && line.starts_with("mod "));
    }
    bytes
}
