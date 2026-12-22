use crate::{load_bundle, AppError, AppState};
use axum::extract::{Path, Query, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, MethodRouter};
use axum::Router;
use serde::Deserialize;
use views::{output::Format, OpenMode, ReadCtx};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/worlds/{name}/state", plain(views::state))
        .route("/worlds/{name}/turn", plain(views::turn))
        .route("/worlds/{name}/scorecard", plain(views::scorecard))
        .route("/worlds/{name}/pillars", plain(views::scorecard))
        .route("/worlds/{name}/eco", plain(views::eco))
        .route("/worlds/{name}/lineage", plain(views::lineage))
        .route("/worlds/{name}/genome", get(read_genome))
        .route("/worlds/{name}/timeseries", get(read_timeseries))
        .route("/worlds/{name}/food", plain(views::food))
        .route("/worlds/{name}/inspect/{id}", get(read_inspect))
        .route("/worlds/{name}/brain/{id}", get(read_brain))
        .route("/worlds/{name}/decide/{id}", get(read_decide))
        .route("/worlds/{name}/top/{field}", get(read_top))
        .route("/worlds/{name}/hist/{field}", get(read_hist))
        .route("/worlds/{name}/find", get(read_find))
}

fn plain(render: fn(&ReadCtx, &mut Vec<u8>) -> anyhow::Result<()>) -> MethodRouter<AppState> {
    get(move |Path(name): Path<String>, State(state): State<AppState>| read(state, name, render))
}

async fn read(
    state: AppState,
    name: String,
    render: impl FnOnce(&ReadCtx, &mut Vec<u8>) -> anyhow::Result<()> + Send + 'static,
) -> Result<Response, AppError> {
    let bytes = tokio::task::spawn_blocking(move || {
        let world = load_bundle(&state.world_root, &name, OpenMode::Read)?;
        let mut bytes = Vec::new();
        render(&world.read(Format::Json), &mut bytes)
            .map_err(|e| AppError::BadRequest(e.to_string()))?;
        Ok::<_, AppError>(bytes)
    })
    .await
    .map_err(|e| AppError::Internal(format!("read worker join error: {e}")))??;
    Ok(([(header::CONTENT_TYPE, "application/json")], bytes).into_response())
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

async fn read_genome(
    Path(name): Path<String>,
    Query(q): Query<GenomeQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| {
        views::genome(ctx, q.gene.as_deref(), q.drift, out)
    })
    .await
}

async fn read_timeseries(
    Path(name): Path<String>,
    Query(q): Query<TimeseriesQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| {
        views::timeseries(ctx, q.cols.as_deref(), q.last, out)
    })
    .await
}

async fn read_inspect(
    Path((name, id)): Path<(String, u64)>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| views::inspect(ctx, id, out)).await
}

async fn read_decide(
    Path((name, id)): Path<(String, u64)>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| views::decide(ctx, id, out)).await
}

async fn read_brain(
    Path((name, id)): Path<(String, u64)>,
    Query(q): Query<BrainQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| {
        let view = q
            .view
            .as_deref()
            .map(views::BrainView::parse)
            .transpose()?
            .unwrap_or_default();
        views::brain(ctx, id, view, out)
    })
    .await
}

async fn read_top(
    Path((name, field)): Path<(String, String)>,
    Query(q): Query<TopQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| {
        views::top(ctx, views::Field::parse(&field)?, q.n, out)
    })
    .await
}

async fn read_hist(
    Path((name, field)): Path<(String, String)>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| {
        views::hist(ctx, views::Field::parse(&field)?, out)
    })
    .await
}

async fn read_find(
    Path(name): Path<String>,
    Query(q): Query<FindQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| {
        views::find(ctx, &[&q.expr], q.fields.as_deref(), q.limit, out)
    })
    .await
}
