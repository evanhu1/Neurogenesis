use crate::{AppError, AppState};
use axum::extract::{Path, Query, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, MethodRouter};
use axum::Router;
use serde::Deserialize;
use views::{output::Format, FindOptions, ReadCtx};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/worlds/{name}/scorecard", plain(views::scorecard))
        .route("/worlds/{name}/eco", plain(views::eco))
        .route("/worlds/{name}/generations", plain(views::generations))
        .route(
            "/worlds/{name}/genome",
            plain(|ctx, out| views::genome(ctx, None, out)),
        )
        .route(
            "/worlds/{name}/instincts",
            plain(|ctx, out| views::instincts(ctx, None, out)),
        )
        .route("/worlds/{name}/timeseries", get(read_timeseries))
        .route("/worlds/{name}/life/{id}", get(read_life))
        .route("/worlds/{name}/brain/{id}", get(read_brain))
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
    let bytes = state
        .worlds
        .read(name, "read", move |world| {
            let mut bytes = Vec::new();
            render(&world.read(Format::Json), &mut bytes)
                .map_err(|e| AppError::BadRequest(e.to_string()))?;
            Ok(bytes)
        })
        .await?;
    Ok(([(header::CONTENT_TYPE, "application/json")], bytes).into_response())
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
struct TimeseriesQuery {
    cols: Option<String>,
    last: Option<usize>,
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

async fn read_life(
    Path((name, id)): Path<(String, u64)>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| views::life(ctx, id, out)).await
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

async fn read_hist(
    Path((name, field)): Path<(String, String)>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| {
        views::hist(ctx, &field, None, out)
    })
    .await
}

async fn read_find(
    Path(name): Path<String>,
    Query(q): Query<FindQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    read(state, name, move |ctx, out| {
        let options = FindOptions {
            expression: Some(&q.expr),
            fields: q.fields.as_deref(),
            limit: q.limit,
            ..FindOptions::default()
        };
        views::find(ctx, options, out)
    })
    .await
}
