//! Checkpoint I/O shared by the CLI, interactive terminal and server.
//! The sidecar names the exact CBOR bytes it accompanies. Forks can have
//! equal turns and seeds, and paths can change without changing identity.
use crate::{sibling_metrics_path, Recorder};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;
use world_sim::Simulation;

#[derive(Serialize, Deserialize)]
struct Sidecar<T> {
    world_sha256: [u8; 32],
    recorder: T,
}

// Put buffering *above* the digest to hash large chunks in the same pass
// that reads or writes the world, with no extra copy of a large population.
struct HashedFile<'a> {
    file: &'a mut File,
    hash: Sha256,
}

impl Read for HashedFile<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
}

impl Write for HashedFile<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.file.write(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

fn validate_history(sim: &Simulation, recorder: &Recorder) -> Result<()> {
    ensure!(
        recorder.recorded_through_turn == sim.turn()
            && sim.turn().checked_sub(recorder.started_turn) == Some(recorder.samples.len() as u64),
        "metrics history does not cover the saved world through turn {}",
        sim.turn()
    );
    Ok(())
}

/// Absence is allowed for unrecorded worlds. A present, unrelated or corrupt
/// history must never feed a read, a continuation, or a fork.
pub fn load_checkpoint(
    world: &str,
    metrics: Option<&str>,
) -> Result<(Simulation, Option<Recorder>)> {
    let mut file = File::open(world).with_context(|| format!("cannot open world '{world}'"))?;
    let sidecar = match metrics {
        Some(path) => match File::open(path) {
            Ok(file) => Some((path, file)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => return Err(err).with_context(|| format!("cannot open metrics '{path}'")),
        },
        None => None,
    };
    let Some((path, sidecar)) = sidecar else {
        let mut reader = BufReader::new(file);
        let sim =
            Simulation::load(&mut reader).with_context(|| format!("loading world '{world}'"))?;
        ensure!(
            reader.fill_buf()?.is_empty(),
            "trailing data in world '{world}'"
        );
        return Ok((sim, None));
    };
    let mut reader = BufReader::new(HashedFile {
        file: &mut file,
        hash: Sha256::new(),
    });
    let sim = Simulation::load(&mut reader).with_context(|| format!("loading world '{world}'"))?;
    ensure!(
        reader.fill_buf()?.is_empty(),
        "trailing data in world '{world}'"
    );
    let digest: [u8; 32] = reader.into_inner().hash.finalize().into();
    let mut history = BufReader::new(sidecar);
    let saved: Sidecar<Recorder> =
        ciborium::from_reader(&mut history).with_context(|| format!("loading metrics '{path}'"))?;
    ensure!(
        history.fill_buf()?.is_empty(),
        "trailing data in metrics '{path}'"
    );
    ensure!(saved.world_sha256 == digest,
        "metrics '{path}' do not match world '{world}' at turn {}. Restore the matching pair or move the metrics file aside to start a partial history.",
        sim.turn());
    validate_history(&sim, &saved.recorder)?;
    Ok((sim, Some(saved.recorder)))
}

// Resolve parent aliases before comparing rename destinations. A path
// containing e.g. `../` can still name the same file as a sibling.
fn output_path(path: &Path) -> Result<PathBuf> {
    let name = path
        .file_name()
        .context("expected a checkpoint file name")?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let parent = parent.canonicalize()?;
    Ok(parent.join(name))
}

/// Keep a custom sidecar for an in-place advance. A fork owns its own sibling,
/// even if recording is disabled and an older destination history must go.
pub fn destination_metrics(
    source: &str,
    metrics: Option<&str>,
    dest: &str,
) -> Result<Option<String>> {
    let from = output_path(Path::new(source))?;
    let to = output_path(Path::new(dest))?;
    if from == to {
        return Ok(metrics.map(str::to_owned));
    }
    let sibling = to.with_extension("metrics");
    let overlaps = |path: &Path| path == to || path == sibling;
    ensure!(
        !overlaps(&from) && !overlaps(&from.with_extension("metrics")),
        "fork would overwrite the source checkpoint. Use a different output stem"
    );
    if let Some(path) = metrics {
        ensure!(
            !overlaps(&output_path(Path::new(path))?),
            "fork would overwrite the input metrics"
        );
    }
    Ok(metrics.map(|_| sibling_metrics_path(dest)))
}

fn stage(path: &Path) -> Result<NamedTempFile> {
    ensure!(
        !path.is_dir(),
        "cannot replace directory '{}'",
        path.display()
    );
    NamedTempFile::new_in(path.parent().expect("resolved output path"))
        .with_context(|| format!("staging '{}'", path.display()))
}

/// Stage both files before replacing either. Each rename is atomic. If a
/// reader straddles the renames, it rejects the mismatched pair above.
pub fn save_checkpoint(
    sim: &Simulation,
    world_path: &str,
    recording: Option<(&Recorder, &str)>,
) -> Result<()> {
    let world = output_path(Path::new(world_path))?;
    let sibling = world.with_extension("metrics");
    ensure!(
        world != sibling,
        "world and metrics must have different paths"
    );
    let mut staged_world = stage(&world)?;
    let staged_metrics = if let Some((recorder, path)) = recording {
        validate_history(sim, recorder)?;
        let path = output_path(Path::new(path))?;
        let mut staged = stage(&path)?;
        ensure!(world != path, "world and metrics must have different paths");
        let mut hashed = HashedFile {
            file: staged_world.as_file_mut(),
            hash: Sha256::new(),
        };
        {
            let mut writer = BufWriter::new(&mut hashed);
            sim.save(&mut writer)?;
            writer.flush()?;
        }
        let saved = Sidecar {
            world_sha256: hashed.hash.finalize().into(),
            recorder,
        };
        {
            let mut writer = BufWriter::new(staged.as_file_mut());
            ciborium::into_writer(&saved, &mut writer)?;
            writer.flush()?;
        }
        Some((staged, path))
    } else {
        let mut writer = BufWriter::new(staged_world.as_file_mut());
        sim.save(&mut writer)?;
        writer.flush()?;
        None
    };

    // In particular, a --no-metrics fork must invalidate a previous
    // destination history. The source pair remains untouched.
    let replaces_sibling = match &staged_metrics {
        Some((_, path)) => *path == sibling,
        None => false,
    };
    if !replaces_sibling && sibling.is_dir() {
        bail!("expected a file at '{}'", sibling.display());
    }
    staged_world
        .persist(world)
        .with_context(|| format!("saving world '{world_path}'"))?;
    if let Some((staged, path)) = staged_metrics {
        staged
            .persist(&path)
            .with_context(|| format!("saving metrics '{}'", path.display()))?;
    }
    if !replaces_sibling {
        match fs::remove_file(&sibling) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("removing stale metrics '{}'", sibling.display()))
            }
        }
    }
    Ok(())
}
