#[path = "src/program.rs"]
mod program;

use std::path::Path;

fn main() {
    let root = Path::new("..");
    let program = program::Program::read(root).expect("program source");
    for path in ["universe/src", "kernel/src", "metrics/src", "Cargo.lock"] {
        println!("cargo:rerun-if-changed=../{path}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/program.rs");
    println!("cargo:rustc-env=PROGRAM_ID={}", program.id);
    println!("cargo:rustc-env=PROGRAM_BYTES={}", program.bytes);
    println!("cargo:rustc-env=PROGRAM_JUDGE={}", program.judge);
}
