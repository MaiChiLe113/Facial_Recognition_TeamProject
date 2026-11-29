"""Live cameras over Wi-Fi (see app/services/live.py and docs/LAN_DEMO.md).

    WS   /ws/camera/{cam_id}        a phone / laptop sends JPEG frames (binary); each answer is the frame's summary
    GET  /api/live                  every camera from backend/pipeline.json: connected, fps, people, faces, host_urls
    GET  /api/live/{cam_id}/stream  MJPEG of the camera's annotated frames (for an <img>)
    POST /api/live/{cam_id}/remove  host removes the camera: its senders are closed (code 4001) and it shows idle
    GET  /api/live/features         the ATT features and whether each is on (services/live_features.py)
    POST /api/live/features         body {"enabled": [keys]} -> the same list; face recognition stays on
    POST /api/live/session/start    Start on Home: begin the session log -> {"id"}
    POST /api/live/session/stop     body {"id", "save", "events", "attendance"} -> the CSV files written to
                                    logs/ (services/live_log.py)
"""
import socket

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from ..services import live, live_features, live_log
from ..services.videos import video_config

router = APIRouter(tags=["live"])
FRONTEND_PORT = 5173


def _engine(app):
    engine = getattr(app.state, "engine", None)
    if engine is None:
        raise HTTPException(503, getattr(app.state, "engine_error", None) or "Pipeline engine not started")
    return engine


def _lan_ip():
    """This machine's address on the local network (no packet is sent: a UDP connect only picks the route)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))        # TEST-NET-1, never routed
            return s.getsockname()[0]
        except OSError:
            return None


@router.get("/api/live")
def live_status(request: Request):
    engine = _engine(request.app)
    labels = {c["cam_id"]: c for c in video_config()["cameras"]}
    out = []
    for cam_id, pipeline in engine.pipelines.items():
        meta = labels.get(cam_id, {})
        out.append({"label": meta.get("label", cam_id), "place": meta.get("place"), "role": pipeline.role,
                    **live.camera(cam_id).describe()})
    ip = _lan_ip()
    return {"cameras": out, "host_urls": [f"https://{ip}:{FRONTEND_PORT}/camera"] if ip else []}


@router.get("/api/live/{cam_id}/stream")
def live_stream(cam_id: str, request: Request):
    if cam_id not in _engine(request.app).pipelines:
        raise HTTPException(404, f"Unknown camera '{cam_id}'")
    return StreamingResponse(live.mjpeg(cam_id), media_type=f"multipart/x-mixed-replace; boundary={live.BOUNDARY}",
                             headers={"Cache-Control": "no-store"})


@router.post("/api/live/{cam_id}/remove")
def live_remove(cam_id: str, request: Request):
    if cam_id not in _engine(request.app).pipelines:
        raise HTTPException(404, f"Unknown camera '{cam_id}'")
    live.camera(cam_id).remove()
    return {"cam_id": cam_id, "removed": True}


@router.get("/api/live/features")
def features_status():
    return {"features": live_features.describe()}


@router.post("/api/live/features")
async def features_select(request: Request):
    try:
        keys = (await request.json())["enabled"]
        if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
            raise ValueError("enabled must be a list of feature keys")
        return {"features": live_features.select(keys)}
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception:  # noqa: BLE001 - no JSON body / no "enabled"
        raise HTTPException(400, 'Send JSON like {"enabled": ["anti_spoofing", "emotion"]}.')


@router.post("/api/live/session/start", status_code=201)
def session_start():
    return {"id": live_log.start()}


@router.post("/api/live/session/stop")
async def session_stop(request: Request):
    """Also used by navigator.sendBeacon when the tab is closed during a session."""
    try:
        body = await request.json()
        session_id, save = str(body["id"]), bool(body.get("save", True))
        events, attendance = body.get("events") or [], body.get("attendance") or []
        if not isinstance(events, list) or not isinstance(attendance, list):
            raise ValueError("events and attendance must be lists")
    except Exception:  # noqa: BLE001
        raise HTTPException(400, 'Send JSON like {"id": "...", "save": true, "events": [...], "attendance": [...]}.')
    if len(events) > live_log.MAX_ROWS or len(attendance) > live_log.MAX_ROWS:
        raise HTTPException(413, f"Too many rows (limit {live_log.MAX_ROWS}).")
    try:
        return await run_in_threadpool(live_log.stop, session_id, save, events, attendance)
    except (OSError, SQLAlchemyError) as e:   # e.g. the folder is read-only, or the database is locked
        raise HTTPException(500, f"Could not write the log: {type(e).__name__}: {e}")


REMOVED = 4001      # close code: the host removed this camera (the Camera page stops instead of reconnecting)


@router.websocket("/ws/camera/{cam_id}")
async def camera_socket(ws: WebSocket, cam_id: str):
    engine = getattr(ws.app.state, "engine", None)
    if engine is None or cam_id not in engine.pipelines:
        await ws.close(code=4404, reason=f"Unknown camera '{cam_id}'")
        return
    await ws.accept()
    cam = live.camera(cam_id)
    cam.senders += 1
    joined = cam.removed
    try:
        while cam.removed == joined:
            frame = await ws.receive_bytes()
            summary = await run_in_threadpool(live.process, engine, cam_id, frame)
            if cam.removed != joined:
                break
            await ws.send_json(summary)
        cam.clear()                         # a frame in flight when Remove was pressed must not light it up again
        await ws.close(code=REMOVED, reason="Removed by the host")
    except WebSocketDisconnect:
        pass
    finally:
        cam.senders -= 1
