mod reads;
mod store;

use axum::extract::ws::{Message, WebSocket};
use axum::extract::{Path, Query, State, WebSocketUpgrade};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use sim_server::protocol::{
    ApiError, OrganismDetail, StreamControl, StreamFrame, TickDeltaView, WorldSnapshotView,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use store::{worker, WorldStore, Writer};
use tower_http::cors::CorsLayer;
use tracing::{error, info, warn};
use types::OrganismGenome;
use uuid::Uuid;
use views::{NewWorldParams, World, DEFAULT_REPORT_EVERY};
use world_sim::Simulation;

#[derive(Clone)]
struct AppState {
    worlds: Arc<WorldStore>,
    fixed_founder: Option<Arc<OrganismGenome>>,
}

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

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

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
    #[serde(default)]
    set: Vec<String>,
    scale: Option<[u32; 2]>,
    threads: Option<u32>,
    report_every: Option<u64>,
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
struct StreamQuery {
    tps: Option<u32>,
}

#[derive(Debug, Parser)]
#[command(name = "sim-server")]
#[command(about = "Thin file-server over world.bin files")]
struct Cli {
    #[arg(
        long,
        default_value = "artifacts/worlds",
        help = "Directory holding world files (`<name>.bin` + `<name>.metrics`)"
    )]
    world_root: PathBuf,
    #[arg(
        long,
        help = "Bincode-encoded OrganismGenome for all founders of new worlds"
    )]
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

    let app = build_app(new_state(cli)?);

    let addr = std::env::var("SIM_SERVER_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".to_owned());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("sim-server listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

fn new_state(cli: Cli) -> Result<AppState, AppError> {
    let worlds = Arc::new(WorldStore::new(cli.world_root)?);
    let fixed_founder = if let Some(snapshot_path) = &cli.seed_genome_snapshot {
        let genome = views::load_founder_genome(snapshot_path)
            .map_err(|err| AppError::Internal(err.to_string()))?;
        info!("seeding worlds from snapshot {}", snapshot_path.display());
        Some(Arc::new(genome))
    } else {
        None
    };
    Ok(AppState {
        worlds,
        fixed_founder,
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
        .merge(reads::routes())
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn list_worlds(State(state): State<AppState>) -> Result<Json<Vec<String>>, AppError> {
    state.worlds.list().await.map(Json)
}

async fn create_world(
    State(state): State<AppState>,
    Json(mut req): Json<NewWorldRequest>,
) -> Result<Json<WorldResponse>, AppError> {
    let seed = req.seed.unwrap_or(0);
    let name = req
        .name
        .take()
        .unwrap_or_else(|| format!("seed-{seed}-{}", Uuid::new_v4().simple()));
    let writer = state.worlds.writer(&name)?;
    worker("create", move || {
        let world = writer.create(|| build_new_world(state.fixed_founder.as_deref(), seed, req))?;
        Ok(Json(WorldResponse::new(name, &world)))
    })
    .await
}

fn build_new_world(
    fixed_founder: Option<&OrganismGenome>,
    seed: u64,
    req: NewWorldRequest,
) -> Result<World, AppError> {
    let config_path = req.config.unwrap_or_else(|| {
        config::default_world_config_path()
            .to_string_lossy()
            .into_owned()
    });
    let sets: Vec<(String, String)> = req
        .set
        .iter()
        .map(|kv| {
            config::parse_setting(kv)
                .ok_or_else(|| AppError::BadRequest(format!("--set wants key=value, got `{kv}`")))
        })
        .collect::<Result<_, _>>()?;

    let report_every = req.report_every.unwrap_or(DEFAULT_REPORT_EVERY);
    if !req.founder_genomes.is_empty() && fixed_founder.is_some() {
        return Err(AppError::BadRequest(
            "the server already has a fixed founder genome".into(),
        ));
    }
    if req.founder_genomes.len() > 32 {
        return Err(AppError::BadRequest(
            "expected at most 32 founder genomes".into(),
        ));
    }
    let founders = match fixed_founder {
        Some(genome) => vec![genome.clone()],
        None => req.founder_genomes,
    };
    World::create(NewWorldParams {
        config_path: &config_path,
        seed,
        report_every: Some(report_every),
        threads: req.threads,
        scale: req.scale.map(|[width, population]| (width, population)),
        sets: &sets,
        founder_genome_pool: founders,
    })
    .map_err(|err| AppError::BadRequest(err.to_string()))
}

impl WorldResponse {
    fn new(name: String, world: &World) -> Self {
        Self {
            name,
            snapshot: world.simulation().into(),
        }
    }
}

async fn get_snapshot(
    Path(name): Path<String>,
    State(state): State<AppState>,
) -> Result<Json<WorldSnapshotView>, AppError> {
    state
        .worlds
        .read(name, "snapshot", |world| {
            Ok(Json(world.simulation().into()))
        })
        .await
}

fn organism_detail(sim: &Simulation, id: types::OrganismId) -> Option<OrganismDetail> {
    let organism = sim.organism(id)?;
    Some(OrganismDetail {
        turn: sim.turn(),
        active_action_neuron_id: organism.last_action_taken.neuron_id(),
        reproduction_ready: sim.reproduction_ready(organism),
        organism: organism.clone(),
    })
}

async fn get_organism(
    Path((name, id)): Path<(String, u64)>,
    State(state): State<AppState>,
) -> Result<Json<OrganismDetail>, AppError> {
    state
        .worlds
        .read(name, "organism", move |world| {
            organism_detail(world.simulation(), types::OrganismId(id))
                .map(Json)
                .ok_or_else(|| AppError::NotFound(format!("no live organism with id {id}")))
        })
        .await
}

async fn advance(
    state: AppState,
    name: String,
    task: &'static str,
    ticks: impl FnOnce(u64) -> u64 + Send + 'static,
) -> Result<Json<WorldResponse>, AppError> {
    let writer = state.worlds.writer(&name)?;
    worker(task, move || {
        let mut world = writer.open()?;
        let count = ticks(world.simulation().turn());
        if count > 0 {
            world.advance(count);
            writer.save(&world)?;
        }
        Ok(Json(WorldResponse::new(name, &world)))
    })
    .await
}

async fn step_world(
    Path(name): Path<String>,
    State(state): State<AppState>,
    Json(req): Json<StepRequest>,
) -> Result<Json<WorldResponse>, AppError> {
    advance(state, name, "step", move |_| u64::from(req.count.max(1))).await
}

async fn run_to_world(
    Path(name): Path<String>,
    State(state): State<AppState>,
    Json(req): Json<RunToRequest>,
) -> Result<Json<WorldResponse>, AppError> {
    advance(state, name, "run-to", move |current| {
        req.turn.saturating_sub(current)
    })
    .await
}

async fn stream_world(
    ws: WebSocketUpgrade,
    Path(name): Path<String>,
    Query(q): Query<StreamQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    let writer = state.worlds.writer(&name)?;
    let (writer, world) = worker("stream load", move || {
        let world = writer.open()?;
        Ok((writer, world))
    })
    .await?;
    Ok(ws.on_upgrade(move |socket| stream_loop(socket, writer, world, q.tps.unwrap_or(0))))
}

fn delay(tps: u32) -> Duration {
    if tps == 0 {
        Duration::ZERO
    } else {
        Duration::from_secs(1) / tps
    }
}

async fn stream_loop(socket: WebSocket, writer: Writer, mut world: World, tps: u32) {
    use tokio::time::Instant;
    let (mut sender, mut receiver) = socket.split();
    let initial = StreamFrame::StateSnapshot(WorldSnapshotView::from(world.simulation()));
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
                let delta = world.tick();
                let frame = StreamFrame::TickDelta(TickDeltaView::new(delta, world.simulation()));
                if send_frame(&mut sender, &frame).await.is_err() {
                    break;
                }
            }
        }
        if let Some(id) = focus.filter(|_| Instant::now() >= next_detail) {
            if let Some(detail) = organism_detail(world.simulation(), id) {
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

    let turn = world.simulation().turn();
    let result = tokio::task::spawn_blocking(move || {
        let result = writer.save(&world);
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
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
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
