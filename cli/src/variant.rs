use crate::program::{hash, program_source, Program};
use crate::records::{copy_tree, place, program_folder};
use crate::root;
use anyhow::{bail, ensure, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SHARED: [&str; 7] = [
    "Cargo.toml",
    "Cargo.lock",
    "kernel",
    "metrics",
    "views",
    "cli",
    "sim-server",
];
const MIN_ID: usize = 4;

pub fn resolve(records: &Path, name: &str) -> Result<String> {
    if let Some(id) = kept(records, name)? {
        return Ok(id);
    }
    let staged = program_folder(records, &format!("git.{}", std::process::id()));
    fs::create_dir_all(&staged)?;
    let found = extract(name, &staged).and_then(|()| {
        let source = program_source(&staged.join("universe/src"))?;
        Ok(hash(&source))
    });
    match found {
        Ok(id) => {
            place(&staged, &program_folder(records, &id))?;
            Ok(id)
        }
        Err(e) => {
            fs::remove_dir_all(&staged)?;
            Err(e)
        }
    }
}

fn kept(records: &Path, name: &str) -> Result<Option<String>> {
    let Ok(entries) = fs::read_dir(records.join("programs")) else {
        return Ok(None);
    };
    if name.len() < MIN_ID {
        return Ok(None);
    }
    let names = entries.filter_map(|entry| entry.ok()?.file_name().into_string().ok());
    let mut ids: Vec<_> = names.filter(|id| id.starts_with(name)).collect();
    ensure!(ids.len() < 2, "`{name}` matches several programs");
    Ok(ids.pop())
}

fn extract(revision: &str, to: &Path) -> Result<()> {
    let mut archive = Command::new("git")
        .arg("-C")
        .arg(root())
        .args(["archive", "--format=tar", "--end-of-options", revision])
        .arg("universe")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("running git")?;
    let tar = Command::new("tar")
        .arg("-x")
        .arg("-C")
        .arg(to)
        .stdin(archive.stdout.take().expect("piped output"))
        .stderr(Stdio::null())
        .status()
        .context("running tar")?;
    ensure!(
        archive.wait()?.success() && tar.success(),
        "`{revision}` is neither a scored program nor a Git revision with a universe"
    );
    Ok(())
}

pub fn build(records: &Path, program: &str, judge: &str) -> Result<PathBuf> {
    let variants = root().join("target/variants");
    let home = variants.join(program);
    let binary = home.join(format!("cli-{judge}"));
    if binary.exists() {
        return Ok(binary);
    }
    for path in SHARED.iter().copied().chain(["universe"]) {
        match fs::remove_dir_all(home.join(path)) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) if home.join(path).is_dir() => return Err(e.into()),
            _ => {}
        }
    }
    fs::create_dir_all(&home)?;
    for path in SHARED {
        copy_tree(&root().join(path), &home.join(path))?;
    }
    let source = program_folder(records, program).join("universe");
    copy_tree(&source, &home.join("universe"))?;

    let target = variants.join("build");
    let output = Command::new("cargo")
        .args(["build", "--locked", "--release", "--quiet", "-p", "cli"])
        .current_dir(&home)
        .env("CARGO_TARGET_DIR", &target)
        .output()
        .context("running cargo")?;
    if !output.status.success() {
        let log = String::from_utf8_lossy(&output.stderr);
        let log: Vec<_> = log.lines().take(40).collect();
        bail!(
            "program {program} does not build with this kernel and CLI:\n{}",
            log.join("\n")
        );
    }
    let built = Program::read(&home)?;
    ensure!(
        built.id == program && built.judge == judge,
        "the kernel changed while building; run the command again"
    );
    fs::copy(target.join("release/cli"), &binary)?;
    Ok(binary)
}
