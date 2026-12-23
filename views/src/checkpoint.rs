use crate::Recorder;
use anyhow::{ensure, Context, Result};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use tempfile::NamedTempFile;
use universe::Simulation;

pub(super) fn load(path: &str) -> Result<(Simulation, Option<Recorder>)> {
    let file = File::open(path).with_context(|| format!("cannot open world '{path}'"))?;
    let mut reader = BufReader::new(file);
    let sim = Simulation::load(&mut reader).with_context(|| format!("loading world '{path}'"))?;
    if reader.fill_buf()?.is_empty() {
        return Ok((sim, None));
    }
    let recorder: Recorder = ciborium::from_reader(&mut reader)
        .with_context(|| format!("loading the history in '{path}'"))?;
    ensure!(
        reader.fill_buf()?.is_empty(),
        "trailing data in world '{path}'"
    );
    ensure!(
        recorder.covers(&sim),
        "the history in '{path}' does not reach turn {}",
        sim.turn()
    );
    Ok((sim, Some(recorder)))
}

pub(super) fn save(sim: &Simulation, recorder: &Recorder, path: &str) -> Result<()> {
    let path = Path::new(path);
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty());
    let folder = folder.unwrap_or(Path::new("."));
    fs::create_dir_all(folder)?;
    let mut staged = NamedTempFile::new_in(folder)
        .with_context(|| format!("cannot write in '{}'", folder.display()))?;
    let mut writer = BufWriter::new(staged.as_file_mut());
    sim.save(&mut writer)?;
    ciborium::into_writer(recorder, &mut writer)?;
    writer.flush()?;
    drop(writer);
    staged
        .persist(path)
        .with_context(|| format!("saving world '{}'", path.display()))?;
    Ok(())
}
