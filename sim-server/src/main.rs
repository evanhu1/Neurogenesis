//! sim-server — a thin, stateless file-server over `world.bin` files.
//!
//! A world is a file on disk under `--world-root`; every request loads it, runs
//! one command (mirroring the cli verbs via the shared `views` crate),
//! and — for mutating commands — saves it back. The one stateful surface is the
//! `/worlds/{name}/stream` WebSocket, which holds a world resident only for the
//! duration of a live animation feed and persists it on disconnect. There is no
//! session registry: the file IS the durable state.

use axum::extract::ws::{Message, WebSocket};
use axum::extract::{Path, Query, State, WebSocketUpgrade};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use sim_server::protocol::{
    ApiError, OrganismDetail, StreamControl, StreamFrame, TickDeltaView, WorldSnapshotView,
};
use std::collections::HashSet;
use std::path::{Path as FsPath, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tower_http::cors::CorsLayer;
use tracing::{error, info, warn};
use types::OrganismGenome;
use uuid::Uuid;
use views::{ReadCtx, Recorder};
use world_sim::{SimError, Simulation};

/// Default report interval for new worlds and worlds missing a sidecar.
/// Matches the CLI default.
const DEFAULT_REPORT_EVERY: u64 = 10_000;

#[derive(Clone)]
struct AppState {
    world_root: Arc<PathBuf>,
    founder_genome_pool: Arc<Vec<OrganismGenome>>,
    writers: Arc<Mutex<HashSet<String>>>,
}

// Keep the lease until the blocking save finishes, even if the browser goes
// away. Two simultaneous streams must never rewind one another's world.
struct Writer {
    name: String,
    writers: Arc<Mutex<HashSet<String>>>,
}

impl AppState {
    fn writer(&self, name: &str) -> Result<Writer, AppError> {
        valid_world_name(name)?;
        if !self.writers.lock().unwrap().insert(name.to_owned()) {
            return Err(AppError::Conflict(format!(
                "world `{name}` is already running or saving"
            )));
        }
        Ok(Writer {
            name: name.to_owned(),
            writers: self.writers.clone(),
        })
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.writers.lock().unwrap().remove(&self.name);
    }
}

// ---------------------------------------------------------------------------
// World-file addressing
// ---------------------------------------------------------------------------

/// Validate a world name is a safe single path segment (no traversal, no
/// separators). Names map to `<world_root>/<name>.bin`.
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

fn world_bin_path(root: &FsPath, name: &str) -> PathBuf {
    root.join(format!("{name}.bin"))
}

/// A world loaded from disk together with its metric sidecar (if present).
struct Loaded {
    sim: Simulation,
    recorder: Option<Recorder>,
    report_every: u64,
}

fn load_bundle(root: &FsPath, name: &str) -> Result<Loaded, AppError> {
    valid_world_name(name)?;
    let path = world_bin_path(root, name);
    if !path.exists() {
        return Err(AppError::NotFound(format!("world '{name}' not found")));
    }
    let world = path.to_string_lossy();
    let metrics = views::sibling_metrics_path(&world);
    let (sim, recorder) = views::load_checkpoint(&world, Some(&metrics))
        .map_err(|e| AppError::BadRequest(format!("loading world '{name}': {e:#}")))?;
    let report_every = recorder
        .as_ref()
        .map_or(DEFAULT_REPORT_EVERY, |rec| rec.intervals.report_every());
    Ok(Loaded {
        sim,
        recorder,
        report_every,
    })
}

fn load_for_update(root: &FsPath, name: &str) -> Result<Loaded, AppError> {
    let mut loaded = load_bundle(root, name)?;
    if loaded.recorder.is_none() {
        loaded.recorder = Some(views::start_recording(&loaded.sim, loaded.report_every));
    }
    Ok(loaded)
}

fn save_bundle(
    root: &FsPath,
    name: &str,
    sim: &Simulation,
    recorder: Option<&Recorder>,
) -> Result<(), AppError> {
    let path = world_bin_path(root, name);
    let world = path.to_string_lossy();
    let metrics = views::sibling_metrics_path(&world);
    views::save_checkpoint(sim, &world, recorder.map(|rec| (rec, metrics.as_str())))
        .map_err(|e| AppError::Internal(format!("saving world '{name}': {e:#}")))
}

/// Build a JSON `Response` from bytes a `views` read wrote (already a
/// complete JSON document + trailing newline).
fn json_bytes_response(bytes: Vec<u8>) -> Response {
    ([(header::CONTENT_TYPE, "application/json")], bytes).into_response()
}

/// Run a `views` read against a loaded world, capturing its JSON output.
fn run_read(
    loaded: &Loaded,
    f: impl FnOnce(&ReadCtx, &mut Vec<u8>) -> anyhow::Result<()>,
) -> Result<Vec<u8>, AppError> {
    let ctx = ReadCtx {
        sim: &loaded.sim,
        recorder: loaded.recorder.as_ref(),
        report_every: loaded.report_every,
        format: views::output::Format::Json,
        scaled: loaded.sim.experiment_scaled(),
    };
    let mut buf = Vec::new();
    f(&ctx, &mut buf).map_err(|e| AppError::BadRequest(e.to_string()))?;
    Ok(buf)
}

/// Load a world on the blocking pool and run a read closure, returning a JSON
/// response. Reads are pure but touch the filesystem + CPU, so they run off the
/// async runtime.
async fn blocking_read(
    root: Arc<PathBuf>,
    name: String,
    f: impl FnOnce(&Loaded) -> Result<Vec<u8>, AppError> + Send + 'static,
) -> Result<Response, AppError> {
    let bytes = tokio::task::spawn_blocking(move || {
        let loaded = load_bundle(&root, &name)?;
        f(&loaded)
    })
    .await
    .map_err(|e| AppError::Internal(format!("read worker join error: {e}")))??;
    Ok(json_bytes_response(bytes))
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum AppError {
    NotFound(String),
    Conflict(String),
    BadRequest(String),
    Internal(String),
}

impl std::fmt::Display for AppError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AppError::NotFound(message)
            | AppError::Conflict(message)
            | AppError::BadRequest(message)
            | AppError::Internal(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for AppError {}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, code, message) = match self {
            AppError::Conflict(msg) => (StatusCode::CONFLICT, "conflict", msg),
            AppError::NotFound(msg) => (StatusCode::NOT_FOUND, "not_found", msg),
            AppError::BadRequest(msg) => (StatusCode::BAD_REQUEST, "bad_request", msg),
            AppError::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, "internal", msg),
        };
        let error = ApiError {
            code: code.to_owned(),
            message,
        };
        (status, Json(error)).into_response()
    }
}

impl From<SimError> for AppError {
    fn from(value: SimError) -> Self {
        AppError::BadRequest(value.to_string())
    }
}

// ---------------------------------------------------------------------------
// Request / response bodies
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

/// Result of a mutating world command: the world's name + its fresh render
/// snapshot, so the client can update the canvas immediately.
#[derive(Serialize)]
struct WorldResponse {
    name: String,
    snapshot: WorldSnapshotView,
}

#[derive(Deserialize)]
struct NewWorldRequest {
    name: Option<String>,
    seed: Option<u64>,
    config: Option<String>,
    /// Inline `key=value` config overrides (same vocabulary as `cli --set`).
    #[serde(default)]
    set: Vec<String>,
    /// `[world_width, num_organisms]` scale override (marks the world non-canonical).
    scale: Option<[u32; 2]>,
    threads: Option<u32>,
    report_every: Option<u64>,
    /// An explicit seed population, used only at world creation.
    #[serde(default)]
    founder_genomes: Vec<OrganismGenome>,
}

#[derive(Deserialize)]
struct StepRequest {
    count: u32,
}

#[derive(Deserialize)]
struct RunToRequest {
    turn: u64,
}

#[derive(Deserialize)]
struct TopQuery {
    n: Option<usize>,
}

#[derive(Deserialize)]
struct BrainQuery {
    view: Option<String>,
}

#[derive(Deserialize)]
struct FindQuery {
    expr: String,
    limit: Option<usize>,
    fields: Option<String>,
}

#[derive(Deserialize)]
struct GenomeQuery {
    gene: Option<String>,
    #[serde(default)]
    drift: bool,
}

#[derive(Deserialize)]
struct TimeseriesQuery {
    cols: Option<String>,
    last: Option<usize>,
}

#[derive(Deserialize)]
struct StreamQuery {
    /// Ticks per second to stream; 0 (default) means as fast as possible.
    tps: Option<u32>,
}

// ---------------------------------------------------------------------------
// CLI + startup
// ---------------------------------------------------------------------------

#[derive(Debug, Parser)]
#[command(name = "sim-server")]
#[command(about = "Thin file-server over world.bin files")]
struct Cli {
    /// Directory holding world files (`<name>.bin` + `<name>.metrics`).
    #[arg(long, default_value = "artifacts/worlds")]
    world_root: PathBuf,
    /// Bincode-encoded OrganismGenome for all founders of new worlds.
    #[arg(long)]
    seed_genome_snapshot: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            std::env::var("RUST_LOG")
                .unwrap_or_else(|_| "sim_server=info,axum=info,tower_http=info".to_owned()),
        )
        .init();

    let app = build_app(new_state(&cli)?);

    let addr = std::env::var("SIM_SERVER_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".to_owned());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("sim-server listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

fn new_state(cli: &Cli) -> Result<AppState, AppError> {
    std::fs::create_dir_all(&cli.world_root).map_err(|err| {
        AppError::Internal(format!(
            "failed to create world root {}: {err}",
            cli.world_root.display()
        ))
    })?;

    let founder_genome_pool = if let Some(snapshot_path) = &cli.seed_genome_snapshot {
        let bytes = std::fs::read(snapshot_path).map_err(|err| {
            AppError::Internal(format!(
                "failed to read seed genome snapshot {}: {err}",
                snapshot_path.display()
            ))
        })?;
        let genome = bincode::deserialize(&bytes).map_err(|err| {
            AppError::Internal(format!(
                "failed to decode seed genome snapshot {}: {err}",
                snapshot_path.display()
            ))
        })?;
        info!("seeding worlds from snapshot {}", snapshot_path.display());
        vec![genome]
    } else {
        Vec::new()
    };
    Ok(AppState {
        world_root: Arc::new(cli.world_root.clone()),
        founder_genome_pool: Arc::new(founder_genome_pool),
        writers: Arc::default(),
    })
}

fn build_app(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/worlds", get(list_worlds).post(create_world))
        .route("/worlds/{name}/snapshot", get(get_snapshot))
        .route("/worlds/{name}/organism/{id}", get(get_organism))
        .route("/worlds/{name}/step", post(step_world))
        .route("/worlds/{name}/run-to", post(run_to_world))
        .route("/worlds/{name}/stream", get(stream_world))
        .route("/worlds/{name}/state", get(read_state))
        .route("/worlds/{name}/turn", get(read_turn))
        .route("/worlds/{name}/scorecard", get(read_scorecard))
        .route("/worlds/{name}/pillars", get(read_scorecard))
        .route("/worlds/{name}/eco", get(read_eco))
        .route("/worlds/{name}/lineage", get(read_lineage))
        .route("/worlds/{name}/genome", get(read_genome))
        .route("/worlds/{name}/timeseries", get(read_timeseries))
        .route("/worlds/{name}/food", get(read_food))
        .route("/worlds/{name}/inspect/{id}", get(read_inspect))
        .route("/worlds/{name}/brain/{id}", get(read_brain))
        .route("/worlds/{name}/decide/{id}", get(read_decide))
        .route("/worlds/{name}/top/{field}", get(read_top))
        .route("/worlds/{name}/hist/{field}", get(read_hist))
        .route("/worlds/{name}/find", get(read_find))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

// ---------------------------------------------------------------------------
// World lifecycle + render views
// ---------------------------------------------------------------------------

async fn list_worlds(State(state): State<AppState>) -> Result<Json<Vec<String>>, AppError> {
    let root = state.world_root.clone();
    let names = tokio::task::spawn_blocking(move || -> Result<Vec<String>, AppError> {
        let mut names = Vec::new();
        match std::fs::read_dir(root.as_ref().as_path()) {
            Ok(read_dir) => {
                for entry in read_dir.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) == Some("bin") {
                        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                            names.push(stem.to_owned());
                        }
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(AppError::Internal(err.to_string())),
        }
        names.sort();
        Ok(names)
    })
    .await
    .map_err(|e| AppError::Internal(format!("list worker join error: {e}")))??;
    Ok(Json(names))
}

async fn create_world(
    State(state): State<AppState>,
    Json(req): Json<NewWorldRequest>,
) -> Result<Json<WorldResponse>, AppError> {
    let root = state.world_root.clone();
    let pool = state.founder_genome_pool.clone();
    let writer = req
        .name
        .as_deref()
        .map(|name| state.writer(name))
        .transpose()?;
    let response = tokio::task::spawn_blocking(move || {
        let _writer = writer;
        build_new_world(&root, &pool, req)
    })
    .await
    .map_err(|e| AppError::Internal(format!("create worker join error: {e}")))??;
    Ok(Json(response))
}

fn build_new_world(
    root: &FsPath,
    pool: &[OrganismGenome],
    req: NewWorldRequest,
) -> Result<WorldResponse, AppError> {
    let seed = req.seed.unwrap_or(0);
    let name = req
        .name
        .unwrap_or_else(|| format!("seed-{seed}-{}", Uuid::new_v4().simple()));
    valid_world_name(&name)?;
    if world_bin_path(root, &name).exists() {
        return Err(AppError::Conflict(format!("world `{name}` already exists")));
    }

    let config_path = req.config.unwrap_or_else(|| {
        sim_server::default_world_config_path()
            .to_string_lossy()
            .into_owned()
    });
    let sets: Vec<(String, String)> = req
        .set
        .iter()
        .map(|kv| {
            kv.split_once('=')
                .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
                .ok_or_else(|| AppError::BadRequest(format!("--set wants key=value, got `{kv}`")))
        })
        .collect::<Result<_, _>>()?;

    let mut config = views::world_config_with_overrides(&config_path, &sets)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    if let Some(threads) = req.threads {
        config.intent_parallel_threads = threads;
    }
    if let Some([width, pop]) = req.scale {
        config.world_width = width;
        config.num_organisms = pop;
    }
    let report_every = req.report_every.unwrap_or(DEFAULT_REPORT_EVERY);
    if !req.founder_genomes.is_empty() && !pool.is_empty() {
        return Err(AppError::BadRequest(
            "the server already has a fixed founder genome".into(),
        ));
    }
    if req.founder_genomes.len() > 32 {
        return Err(AppError::BadRequest(
            "expected at most 32 founder genomes".into(),
        ));
    }
    let founders = if pool.is_empty() {
        req.founder_genomes
    } else {
        pool.to_vec()
    };
    if report_every == 0 {
        return Err(AppError::BadRequest("report_every must be positive".into()));
    }
    let mut sim = Simulation::new_with_founder_genome_pool(config, seed, founders)?;
    sim.set_experiment_scaled(req.scale.is_some());
    let recorder = views::start_recording(&sim, report_every);
    save_bundle(root, &name, &sim, Some(&recorder))?;
    let snapshot = WorldSnapshotView::from(&sim);
    Ok(WorldResponse { name, snapshot })
}

async fn get_snapshot(
    Path(name): Path<String>,
    State(state): State<AppState>,
) -> Result<Json<WorldSnapshotView>, AppError> {
    let root = state.world_root.clone();
    let view = tokio::task::spawn_blocking(move || -> Result<WorldSnapshotView, AppError> {
        let sim = load_bundle(&root, &name)?.sim;
        Ok(WorldSnapshotView::from(&sim))
    })
    .await
    .map_err(|e| AppError::Internal(format!("snapshot worker join error: {e}")))??;
    Ok(Json(view))
}

fn organism_detail(sim: &Simulation, id: types::OrganismId) -> Option<OrganismDetail> {
    let organism = sim.focused_organism(id)?;
    Some(OrganismDetail {
        turn: sim.turn(),
        active_action_neuron_id: organism.last_action_taken.neuron_id(),
        reproduction_ready: sim.reproduction_ready(&organism),
        organism,
    })
}

async fn get_organism(
    Path((name, id)): Path<(String, u64)>,
    State(state): State<AppState>,
) -> Result<Json<OrganismDetail>, AppError> {
    let root = state.world_root.clone();
    let detail = tokio::task::spawn_blocking(move || -> Result<OrganismDetail, AppError> {
        let sim = load_bundle(&root, &name)?.sim;
        organism_detail(&sim, types::OrganismId(id))
            .ok_or_else(|| AppError::NotFound(format!("no live organism with id {id}")))
    })
    .await
    .map_err(|e| AppError::Internal(format!("organism worker join error: {e}")))??;
    Ok(Json(detail))
}

async fn step_world(
    Path(name): Path<String>,
    State(state): State<AppState>,
    Json(req): Json<StepRequest>,
) -> Result<Json<WorldResponse>, AppError> {
    let root = state.world_root.clone();
    let writer = state.writer(&name)?;
    let response = tokio::task::spawn_blocking(move || -> Result<WorldResponse, AppError> {
        let _writer = writer;
        let mut loaded = load_for_update(&root, &name)?;
        views::advance(
            &mut loaded.sim,
            loaded.recorder.as_mut(),
            req.count.max(1) as u64,
        );
        save_bundle(&root, &name, &loaded.sim, loaded.recorder.as_ref())?;
        Ok(WorldResponse {
            name,
            snapshot: WorldSnapshotView::from(&loaded.sim),
        })
    })
    .await
    .map_err(|e| AppError::Internal(format!("step worker join error: {e}")))??;
    Ok(Json(response))
}

async fn run_to_world(
    Path(name): Path<String>,
    State(state): State<AppState>,
    Json(req): Json<RunToRequest>,
) -> Result<Json<WorldResponse>, AppError> {
    let root = state.world_root.clone();
    let writer = state.writer(&name)?;
    let response = tokio::task::spawn_blocking(move || -> Result<WorldResponse, AppError> {
        let _writer = writer;
        let mut loaded = load_for_update(&root, &name)?;
        let current = loaded.sim.turn();
        if req.turn > current {
            views::advance(
                &mut loaded.sim,
                loaded.recorder.as_mut(),
                req.turn - current,
            );
            save_bundle(&root, &name, &loaded.sim, loaded.recorder.as_ref())?;
        }
        Ok(WorldResponse {
            name,
            snapshot: WorldSnapshotView::from(&loaded.sim),
        })
    })
    .await
    .map_err(|e| AppError::Internal(format!("run-to worker join error: {e}")))??;
    Ok(Json(response))
}

// ---------------------------------------------------------------------------
// CLI-parity reads (forwarded from views as raw JSON)
// ---------------------------------------------------------------------------

async fn read_state(
    Path(name): Path<String>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, |l| {
        run_read(l, |c, b| views::state(c, &[], b))
    })
    .await
}

async fn read_turn(
    Path(name): Path<String>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, |l| {
        run_read(l, |c, b| views::turn(c, &[], b))
    })
    .await
}

async fn read_scorecard(
    Path(name): Path<String>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, |l| {
        run_read(l, |c, b| views::scorecard(c, &[], b))
    })
    .await
}

async fn read_eco(
    Path(name): Path<String>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, |l| {
        run_read(l, |c, b| views::eco(c, &[], b))
    })
    .await
}

async fn read_lineage(
    Path(name): Path<String>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, |l| {
        run_read(l, |c, b| views::lineage(c, &[], b))
    })
    .await
}

async fn read_food(
    Path(name): Path<String>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, |l| {
        run_read(l, |c, b| views::food(c, &[], b))
    })
    .await
}

async fn read_genome(
    Path(name): Path<String>,
    Query(q): Query<GenomeQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, move |l| {
        let mut args: Vec<&str> = Vec::new();
        if let Some(gene) = q.gene.as_deref() {
            args.push("--gene");
            args.push(gene);
        }
        if q.drift {
            args.push("--drift");
        }
        run_read(l, |c, b| views::genome(c, &args, b))
    })
    .await
}

async fn read_timeseries(
    Path(name): Path<String>,
    Query(q): Query<TimeseriesQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, move |l| {
        let last = q.last.map(|n| n.to_string());
        let mut args: Vec<&str> = Vec::new();
        if let Some(cols) = q.cols.as_deref() {
            args.push("--cols");
            args.push(cols);
        }
        if let Some(last) = last.as_deref() {
            args.push("--last");
            args.push(last);
        }
        run_read(l, |c, b| views::timeseries(c, &args, b))
    })
    .await
}

async fn read_inspect(
    Path((name, id)): Path<(String, u64)>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, move |l| {
        let id = id.to_string();
        run_read(l, |c, b| views::inspect(c, &[&id], b))
    })
    .await
}

async fn read_decide(
    Path((name, id)): Path<(String, u64)>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, move |l| {
        let id = id.to_string();
        run_read(l, |c, b| views::decide(c, &[&id], b))
    })
    .await
}

async fn read_brain(
    Path((name, id)): Path<(String, u64)>,
    Query(q): Query<BrainQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, move |l| {
        let id = id.to_string();
        let view = q.view;
        let mut args: Vec<&str> = vec![&id];
        if let Some(view) = view.as_deref() {
            args.push("--view");
            args.push(view);
        }
        run_read(l, |c, b| views::brain(c, &args, b))
    })
    .await
}

async fn read_top(
    Path((name, field)): Path<(String, String)>,
    Query(q): Query<TopQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, move |l| {
        let n = q.n.map(|n| n.to_string());
        let mut args: Vec<&str> = vec![&field];
        if let Some(n) = n.as_deref() {
            args.push(n);
        }
        run_read(l, |c, b| views::top(c, &args, b))
    })
    .await
}

async fn read_hist(
    Path((name, field)): Path<(String, String)>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, move |l| {
        run_read(l, |c, b| views::hist(c, &[&field], b))
    })
    .await
}

async fn read_find(
    Path(name): Path<String>,
    Query(q): Query<FindQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    blocking_read(state.world_root.clone(), name, move |l| {
        let limit = q.limit.map(|n| n.to_string());
        let mut args: Vec<&str> = q.expr.split_whitespace().collect();
        if let Some(limit) = limit.as_deref() {
            args.push("--limit");
            args.push(limit);
        }
        if let Some(fields) = q.fields.as_deref() {
            args.push("--fields");
            args.push(fields);
        }
        run_read(l, |c, b| views::find(c, &args, b))
    })
    .await
}

// ---------------------------------------------------------------------------
// Live animation stream (the one resident, transient stateful surface)
// ---------------------------------------------------------------------------

async fn stream_world(
    ws: WebSocketUpgrade,
    Path(name): Path<String>,
    Query(q): Query<StreamQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    let writer = state.writer(&name)?;
    let root = state.world_root.clone();
    let loaded = tokio::task::spawn_blocking(move || load_for_update(&root, &name))
        .await
        .map_err(|e| AppError::Internal(format!("stream load worker join error: {e}")))??;
    Ok(ws.on_upgrade(move |socket| {
        stream_loop(socket, state.world_root, writer, loaded, q.tps.unwrap_or(0))
    }))
}

fn delay(tps: u32) -> Duration {
    if tps == 0 {
        Duration::ZERO
    } else {
        Duration::from_secs(1) / tps
    }
}

async fn stream_loop(
    socket: WebSocket,
    root: Arc<PathBuf>,
    writer: Writer,
    loaded: Loaded,
    tps: u32,
) {
    use tokio::time::Instant;
    let Loaded {
        mut sim,
        mut recorder,
        ..
    } = loaded;
    let (mut sender, mut receiver) = socket.split();
    let initial = StreamFrame::StateSnapshot(WorldSnapshotView::from(&sim));
    if send_frame(&mut sender, &initial).await.is_err() {
        return;
    }
    drop(initial);
    let mut step_delay = delay(tps);
    let mut next_tick = Instant::now() + step_delay;
    let mut next_detail = Instant::now();
    let mut focus = None;
    let mut paused = false;
    loop {
        tokio::select! {
            incoming = receiver.next() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => match serde_json::from_str(&text) {
                        Ok(StreamControl::Pause) => { paused = true; break; }
                        Ok(StreamControl::Speed { tps }) => {
                            step_delay = delay(tps);
                            next_tick = Instant::now() + step_delay;
                        }
                        Ok(StreamControl::Focus { id }) => {
                            focus = id;
                            next_detail = Instant::now();
                        }
                        Err(err) => warn!("invalid stream control: {err}"),
                    },
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    _ => {}
                }
            }
            _ = tokio::time::sleep_until(next_tick) => {
                next_tick = Instant::now() + step_delay;
                let delta = views::tick_recording(&mut sim, recorder.as_mut());
                let frame = StreamFrame::TickDelta(TickDeltaView::new(delta, &sim));
                if send_frame(&mut sender, &frame).await.is_err() {
                    break;
                }
            }
        }
        if let Some(id) = focus.filter(|_| Instant::now() >= next_detail) {
            if let Some(detail) = organism_detail(&sim, id) {
                if send_frame(&mut sender, &StreamFrame::OrganismDetail(detail))
                    .await
                    .is_err()
                {
                    break;
                }
                next_detail = Instant::now() + Duration::from_millis(65);
            } else {
                focus = None;
            }
        }
    }

    let turn = sim.turn();
    let result = tokio::task::spawn_blocking(move || {
        let result = save_bundle(&root, &writer.name, &sim, recorder.as_ref());
        drop(writer);
        result
    })
    .await
    .map_err(|err| AppError::Internal(err.to_string()))
    .and_then(|r| r);
    let frame = match result {
        Ok(()) => StreamFrame::Saved { turn },
        Err(err) => {
            error!("stream save failed: {err}");
            StreamFrame::Error(ApiError {
                code: "save_failed".to_owned(),
                message: err.to_string(),
            })
        }
    };
    if paused {
        let _ = send_frame(&mut sender, &frame).await;
        let _ = sender.close().await;
    }
}

async fn send_frame(
    sender: &mut futures::stream::SplitSink<WebSocket, Message>,
    frame: &StreamFrame,
) -> Result<(), ()> {
    match serde_json::to_string(frame) {
        Ok(text) => sender
            .send(Message::Text(text.into()))
            .await
            .map_err(|_| ()),
        Err(err) => {
            error!("failed to serialize stream frame: {err}");
            Err(())
        }
    }
}
