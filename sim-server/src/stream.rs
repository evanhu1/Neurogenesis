use crate::store::{worker, RunningWorld};
use crate::{AppError, AppState};
use axum::extract::ws::{Message, WebSocket};
use axum::extract::{Path, Query, State, WebSocketUpgrade};
use axum::response::Response;
use serde::{Deserialize, Serialize};
use serde_json::ser::{Formatter, Serializer};
use sim_server::protocol::{ApiError, OrganismDetail, StreamControl, StreamFrame, TickDeltaView};
use std::io::{self, Write};
use std::time::Duration;
use tokio::time::Instant;
use tracing::{error, warn};

const AHEAD: u32 = 8;
const GOODBYE: Duration = Duration::from_secs(60);

#[derive(Deserialize)]
pub(super) struct StreamQuery {
    tps: Option<u32>,
}

pub(super) async fn open(
    ws: WebSocketUpgrade,
    Path(name): Path<String>,
    Query(q): Query<StreamQuery>,
    State(state): State<AppState>,
) -> Result<Response, AppError> {
    let writer = state.worlds.writer(&name)?;
    let world = worker("stream load", move || writer.run()).await?;
    Ok(ws.on_upgrade(move |socket| stream_loop(socket, world, q.tps.unwrap_or(0))))
}

fn delay(tps: u32) -> Duration {
    if tps == 0 {
        Duration::ZERO
    } else {
        Duration::from_secs(1) / tps
    }
}

async fn stream_loop(mut socket: WebSocket, world: RunningWorld, tps: u32) {
    let snapshot = StreamFrame::StateSnapshot(world.lock().simulation().into());
    if send_frame(&mut socket, &snapshot).await.is_err() {
        return;
    }
    let stop = run(&mut socket, &world, tps).await;
    let turn = world.lock().simulation().turn();
    let result = worker("stream save", move || world.save()).await;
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
    if matches!(stop, Stop::Pause) {
        let _ = send_frame(&mut socket, &frame).await;
        let _ = socket.send(Message::Close(None)).await;
        let goodbye = async { while let Some(Ok(_)) = socket.recv().await {} };
        let _ = tokio::time::timeout(GOODBYE, goodbye).await;
    }
}

enum Stop {
    Pause,
    Disconnect,
}

async fn run(socket: &mut WebSocket, world: &RunningWorld, tps: u32) -> Stop {
    let mut step_delay = delay(tps);
    let mut next_tick = Instant::now() + step_delay;
    let mut next_detail = Instant::now();
    let mut focus = None;
    let mut unseen = 0_u32;
    loop {
        tokio::select! {
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => match serde_json::from_str(&text) {
                        Ok(StreamControl::Pause) => return Stop::Pause,
                        Ok(StreamControl::Speed { tps }) => {
                            step_delay = delay(tps);
                            next_tick = Instant::now() + step_delay;
                        }
                        Ok(StreamControl::Seen) => unseen = unseen.saturating_sub(1),
                        Ok(StreamControl::Focus { id }) => {
                            focus = id;
                            next_detail = Instant::now();
                        }
                        Err(err) => warn!("invalid stream control: {err}"),
                    },
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return Stop::Disconnect,
                    _ => {}
                }
            }
            _ = tokio::time::sleep_until(next_tick), if unseen < AHEAD => {
                next_tick = Instant::now() + step_delay;
                unseen += 1;
                let frame = {
                    let mut world = world.lock();
                    let delta = world.tick();
                    StreamFrame::TickDelta(TickDeltaView::new(delta, world.simulation()))
                };
                if send_frame(socket, &frame).await.is_err() {
                    return Stop::Disconnect;
                }
            }
        }
        if let Some(id) = focus.filter(|_| Instant::now() >= next_detail) {
            let detail = OrganismDetail::lookup(world.lock().simulation(), id);
            if let Some(detail) = detail {
                if send_frame(socket, &StreamFrame::OrganismDetail(detail))
                    .await
                    .is_err()
                {
                    return Stop::Disconnect;
                }
                next_detail = Instant::now() + Duration::from_millis(65);
            } else {
                focus = None;
            }
        }
    }
}

struct Rounded;

impl Formatter for Rounded {
    fn write_f32<W: ?Sized + Write>(&mut self, writer: &mut W, value: f32) -> io::Result<()> {
        write!(writer, "{}", (value * 1000.0).round() / 1000.0)
    }
}

fn pack(frame: &StreamFrame) -> serde_json::Result<String> {
    if !matches!(frame, StreamFrame::TickDelta(_)) {
        return serde_json::to_string(frame);
    }
    let mut text = Vec::new();
    frame.serialize(&mut Serializer::with_formatter(&mut text, Rounded))?;
    String::from_utf8(text).map_err(serde::ser::Error::custom)
}

async fn send_frame(socket: &mut WebSocket, frame: &StreamFrame) -> Result<(), ()> {
    match pack(frame) {
        Ok(text) => socket
            .send(Message::Text(text.into()))
            .await
            .map_err(|_| ()),
        Err(err) => {
            error!("failed to serialize stream frame: {err}");
            Err(())
        }
    }
}
