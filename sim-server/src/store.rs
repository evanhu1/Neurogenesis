use crate::AppError;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use views::{OpenMode, World};

pub(super) struct WorldStore {
    root: PathBuf,
    writers: Mutex<HashSet<String>>,
    running: Mutex<HashMap<String, Arc<Mutex<World>>>>,
}

pub(super) struct RunningWorld {
    world: Arc<Mutex<World>>,
    writer: Writer,
}

impl RunningWorld {
    pub fn lock(&self) -> MutexGuard<'_, World> {
        self.world.lock().unwrap()
    }

    pub fn save(self) -> Result<(), AppError> {
        self.writer.save(&self.lock())
    }
}

impl Drop for RunningWorld {
    fn drop(&mut self) {
        let mut running = self.writer.store.running.lock().unwrap();
        running.remove(&self.writer.name);
    }
}

pub(super) struct Writer {
    name: String,
    store: Arc<WorldStore>,
}

pub(super) async fn worker<T: Send + 'static>(
    task: &'static str,
    run: impl FnOnce() -> Result<T, AppError> + Send + 'static,
) -> Result<T, AppError> {
    tokio::task::spawn_blocking(run)
        .await
        .map_err(|e| AppError::Internal(format!("{task} worker join error: {e}")))?
}

impl WorldStore {
    pub fn new(root: PathBuf) -> Result<Self, AppError> {
        std::fs::create_dir_all(&root).map_err(|err| {
            AppError::Internal(format!(
                "failed to create world root {}: {err}",
                root.display()
            ))
        })?;
        Ok(Self {
            root,
            writers: Mutex::default(),
            running: Mutex::default(),
        })
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(format!("{name}.bin"))
    }

    pub async fn list(self: Arc<Self>) -> Result<Vec<String>, AppError> {
        worker("list", move || {
            let entries = match std::fs::read_dir(&self.root) {
                Ok(entries) => entries,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
                Err(err) => return Err(AppError::Internal(err.to_string())),
            };
            let mut names: Vec<_> = entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.extension().is_some_and(|ext| ext == "bin"))
                .filter_map(|path| Some(path.file_stem()?.to_str()?.to_owned()))
                .collect();
            names.sort();
            Ok(names)
        })
        .await
    }

    fn load(&self, name: &str, mode: OpenMode) -> Result<World, AppError> {
        let path = self.path(name);
        if !path.exists() {
            return Err(AppError::NotFound(format!("world '{name}' not found")));
        }
        let path = path.to_string_lossy();
        World::open(&path, Some(&views::sibling_metrics_path(&path)), mode)
            .map_err(|e| AppError::BadRequest(format!("loading world '{name}': {e:#}")))
    }

    pub async fn read<T: Send + 'static>(
        self: Arc<Self>,
        name: String,
        task: &'static str,
        render: impl FnOnce(&World) -> Result<T, AppError> + Send + 'static,
    ) -> Result<T, AppError> {
        valid_world_name(&name)?;
        worker(task, move || {
            let running = self.running.lock().unwrap().get(&name).cloned();
            match running {
                Some(world) => render(&world.lock().unwrap()),
                None => render(&self.load(&name, OpenMode::Read)?),
            }
        })
        .await
    }

    pub fn writer(self: &Arc<Self>, name: &str) -> Result<Writer, AppError> {
        valid_world_name(name)?;
        if !self.writers.lock().unwrap().insert(name.to_owned()) {
            return Err(AppError::Conflict(format!(
                "world `{name}` is already running or saving"
            )));
        }
        Ok(Writer {
            name: name.to_owned(),
            store: self.clone(),
        })
    }
}

impl Writer {
    pub fn create(
        &self,
        build: impl FnOnce() -> Result<World, AppError>,
    ) -> Result<World, AppError> {
        if self.store.path(&self.name).exists() {
            return Err(AppError::Conflict(format!(
                "world `{}` already exists",
                self.name
            )));
        }
        let world = build()?;
        self.save(&world)?;
        Ok(world)
    }

    pub fn open(&self) -> Result<World, AppError> {
        self.store.load(&self.name, OpenMode::Update)
    }

    pub fn run(self) -> Result<RunningWorld, AppError> {
        let world = Arc::new(Mutex::new(self.open()?));
        let mut running = self.store.running.lock().unwrap();
        running.insert(self.name.clone(), world.clone());
        drop(running);
        Ok(RunningWorld {
            world,
            writer: self,
        })
    }

    pub fn save(&self, world: &World) -> Result<(), AppError> {
        let path = self.store.path(&self.name);
        let path = path.to_string_lossy();
        world
            .save(&path, Some(&views::sibling_metrics_path(&path)))
            .map_err(|e| AppError::Internal(format!("saving world '{}': {e:#}", self.name)))
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.store.writers.lock().unwrap().remove(&self.name);
    }
}

fn valid_world_name(name: &str) -> Result<(), AppError> {
    if name.is_empty() || name.len() > 128 {
        return Err(AppError::BadRequest(
            "world name must be 1..=128 chars".to_owned(),
        ));
    }
    if name.contains("..") {
        return Err(AppError::BadRequest(
            "world name may not contain `..`".to_owned(),
        ));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(AppError::BadRequest(
            "world name may only contain [A-Za-z0-9._-]".to_owned(),
        ));
    }
    Ok(())
}
