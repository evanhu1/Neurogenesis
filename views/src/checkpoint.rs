use crate::Recorder;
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

struct HashedFile<'a> {
    file: &'a mut File,
    hash: Sha256,
}

impl<'a> HashedFile<'a> {
    fn new(file: &'a mut File) -> Self {
        Self {
            file,
            hash: Sha256::new(),
        }
    }

    fn digest(self) -> [u8; 32] {
        self.hash.finalize().into()
    }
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

fn read_world(file: impl Read, path: &str) -> Result<Simulation> {
    let mut reader = BufReader::new(file);
    let sim = Simulation::load(&mut reader).with_context(|| format!("loading world '{path}'"))?;
    ensure!(
        reader.fill_buf()?.is_empty(),
        "trailing data in world '{path}'"
    );
    Ok(sim)
}

fn write_world(sim: &Simulation, file: impl Write) -> Result<()> {
    let mut writer = BufWriter::new(file);
    sim.save(&mut writer)?;
    writer.flush()?;
    Ok(())
}

pub(super) fn load_checkpoint(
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
        return Ok((read_world(file, world)?, None));
    };
    let mut hashed = HashedFile::new(&mut file);
    let sim = read_world(&mut hashed, world)?;
    let mut history = BufReader::new(sidecar);
    let saved: Sidecar<Recorder> =
        ciborium::from_reader(&mut history).with_context(|| format!("loading metrics '{path}'"))?;
    ensure!(
        history.fill_buf()?.is_empty(),
        "trailing data in metrics '{path}'"
    );
    ensure!(
        saved.world_sha256 == hashed.digest(),
        "metrics '{path}' do not match world '{world}' at turn {}. Restore the matching pair or move the metrics file aside to start a partial history.",
        sim.turn()
    );
    validate_history(&sim, &saved.recorder)?;
    Ok((sim, Some(saved.recorder)))
}

pub fn resolve_metrics_path(
    world_path: &str,
    explicit: Option<&str>,
    no_metrics: bool,
) -> Option<String> {
    if no_metrics {
        return None;
    }
    if let Some(p) = explicit {
        return Some(p.to_string());
    }
    Some(sibling_metrics_path(world_path))
}

pub fn sibling_metrics_path(world_path: &str) -> String {
    PathBuf::from(world_path)
        .with_extension("metrics")
        .to_string_lossy()
        .into_owned()
}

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

pub(super) fn save_checkpoint(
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
        let mut hashed = HashedFile::new(staged_world.as_file_mut());
        write_world(sim, &mut hashed)?;
        let saved = Sidecar {
            world_sha256: hashed.digest(),
            recorder,
        };
        {
            let mut writer = BufWriter::new(staged.as_file_mut());
            ciborium::into_writer(&saved, &mut writer)?;
            writer.flush()?;
        }
        Some((staged, path))
    } else {
        write_world(sim, staged_world.as_file_mut())?;
        None
    };

    let replaces_sibling = staged_metrics
        .as_ref()
        .is_some_and(|(_, path)| *path == sibling);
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
