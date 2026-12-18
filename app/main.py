"""PikaBot Cloud Hub v4.0 — Secure 24/7 HTTPS Relay for Any-WiFi Robot & Phone Room Mic."""
from __future__ import annotations

import asyncio
import hmac
import json
import os
import time
import urllib.parse
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from app.ai_tts import AUDIO_CACHE_DIR, VALID_EMOTIONS, cloud_brain
from app.motor import make_dance_sequence, make_macro_sequence, make_move_command, stop_hex

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
STORIES_PATH = APP_DIR / "stories_vi.json"

ACCESS_TOKEN = os.getenv("PIKA_ACCESS_TOKEN", "").strip()
COOKIE_NAME = "pika_token"
MAX_AUDIO_UPLOAD = 8 * 1024 * 1024

app = FastAPI(title="PikaBot Cloud Hub", version="4.0.0")


# ---------- Security & Auth Helpers ----------

def _token_ok(candidate: Optional[str]) -> bool:
    if not ACCESS_TOKEN:
        return True
    if not candidate:
        return False
    return hmac.compare_digest(candidate.strip(), ACCESS_TOKEN)


def _extract_req_token(request: Request) -> str:
    q = request.query_params.get("token", "").strip()
    if q:
        return q
    h = request.headers.get("x-pika-token", "").strip()
    if h:
        return h
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (request.cookies.get(COOKIE_NAME) or "").strip()


def _extract_ws_token(ws: WebSocket) -> str:
    q = ws.query_params.get("token", "").strip()
    if q:
        return q
    h = ws.headers.get("x-pika-token", "").strip()
    if h:
        return h
    return (ws.cookies.get(COOKIE_NAME) or "").strip()


def _is_https(request: Request) -> bool:
    return (
        request.headers.get("x-forwarded-proto", "").lower() == "https"
        or request.url.scheme == "https"
        or os.getenv("COOKIE_SECURE", "0") == "1"
    )


def _token_qs() -> str:
    return f"?token={urllib.parse.quote(ACCESS_TOKEN)}" if ACCESS_TOKEN else ""


_LOGIN_HTML = """<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>PikaBot Cloud • Đăng nhập gia đình</title>
<style>
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:linear-gradient(135deg,#0f172a,#1e1b4b);color:#f8fafc;padding:20px}
.card{width:100%;max-width:360px;background:rgba(30,41,59,.92);border:1px solid rgba(148,163,184,.22);border-radius:24px;padding:28px;box-shadow:0 20px 60px rgba(0,0,0,.4);text-align:center}
h1{margin:8px 0 6px;font-size:24px}p{color:#94a3b8;font-size:14px;margin:0 0 18px}
input{width:100%;box-sizing:border-box;padding:14px 16px;border-radius:14px;border:1px solid #475569;background:#0f172a;color:#fff;font-size:15px;margin-bottom:12px}
button{width:100%;padding:14px;border-radius:14px;border:none;background:linear-gradient(135deg,#38bdf8,#818cf8);color:#0f172a;font-weight:800;font-size:16px;cursor:pointer}
.err{color:#fb7185;font-size:13px;margin-bottom:10px}
</style></head><body><div class="card"><div style="font-size:52px">🤖</div><h1>PikaBot Cloud</h1>
<p>Nhập mã ghép nối gia đình (hoặc quét mã QR trên màn hình robot Pika).</p>
__ERR__
<form method="GET" action="/app/"><input name="token" placeholder="Mã ghép nối gia đình..." autocomplete="off" required>
<button type="submit">Mở PikaBot</button></form></div></body></html>"""


@app.middleware("http")
async def auth_and_headers_middleware(request: Request, call_next):
    path = request.url.path
    # Public Render health probe (never exposes sensitive info)
    if path == "/api/health":
        resp = await call_next(request)
        resp.headers["Permissions-Policy"] = "microphone=(self)"
        return resp

    q_tok = request.query_params.get("token", "").strip()
    if ACCESS_TOKEN and q_tok and _token_ok(q_tok) and path in ("/", "/app", "/app/"):
        resp = RedirectResponse(url="/app/", status_code=302)
        resp.set_cookie(
            COOKIE_NAME,
            ACCESS_TOKEN,
            max_age=365 * 24 * 3600,
            httponly=True,
            secure=_is_https(request),
            samesite="lax",
            path="/",
        )
        return resp

    tok = _extract_req_token(request)
    if not _token_ok(tok):
        if path.startswith("/api/"):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        err_html = '<div class="err">Mã ghép nối không đúng, vui lòng thử lại.</div>' if q_tok else ""
        return HTMLResponse(_LOGIN_HTML.replace("__ERR__", err_html), status_code=401)

    resp = await call_next(request)
    resp.headers["Permissions-Policy"] = "microphone=(self)"
    if path in ("/", "/app", "/app/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


# ---------- Runtime Hub State ----------

class CloudHub:
    def __init__(self) -> None:
        self.robot_ws: Optional[WebSocket] = None
        self.pwa_clients: Set[WebSocket] = set()
        self.robot_status: Dict[str, Any] = {
            "connected": False,
            "emotion": "IDLE",
            "battery": None,
            "last_seen": 0,
            "link": "cloud",
            "volume": 80,
            "playing": False,
            "is_music": False,
            "wifi": {},
            "mic_source": "robot_mic",
            "mic_device": "Mic Robot / Mic Điện thoại",
            "last_latency_ms": 0,
        }
        self.last_wakeup_ts: float = 0.0
        self.chat_feed: Deque[Dict[str, Any]] = deque(maxlen=30)
        self._lock = asyncio.Lock()
        self._story_task: Optional[asyncio.Task] = None
        self._story_playing_id: str = ""

    def add_chat(self, turn: Dict[str, Any]) -> Dict[str, Any]:
        turn.setdefault("ts", int(time.time() * 1000))
        self.chat_feed.appendleft(turn)
        return turn

    async def set_robot(self, ws: WebSocket) -> None:
        old = None
        async with self._lock:
            if self.robot_ws is not None and self.robot_ws is not ws:
                old = self.robot_ws
            self.robot_ws = ws
            self.robot_status["connected"] = True
            self.robot_status["link"] = "cloud"
            self.robot_status["last_seen"] = int(time.time() * 1000)
        if old is not None:
            try:
                await old.close(code=1000, reason="superseded")
            except Exception:
                pass
        await self.broadcast_pwa({"event": "status", "data": self.robot_status})

    async def clear_robot(self, ws: WebSocket) -> None:
        async with self._lock:
            if self.robot_ws is ws:
                self.robot_ws = None
                self.robot_status["connected"] = False
                self.robot_status["playing"] = False
        await self.broadcast_pwa({"event": "status", "data": self.robot_status})

    async def send_to_robot(self, payload: Dict[str, Any]) -> bool:
        payload.setdefault("ts", int(time.time() * 1000))
        ws = self.robot_ws
        if ws is None:
            return False
        try:
            await ws.send_json(payload)
            return True
        except Exception:
            await self.clear_robot(ws)
            return False

    async def broadcast_pwa(self, payload: Dict[str, Any]) -> None:
        dead: List[WebSocket] = []
        for client in list(self.pwa_clients):
            try:
                await client.send_json(payload)
            except Exception:
                dead.append(client)
        for d in dead:
            self.pwa_clients.discard(d)


hub = CloudHub()

STORIES: List[Dict[str, Any]] = []
if STORIES_PATH.exists():
    try:
        raw_st = json.loads(STORIES_PATH.read_text(encoding="utf-8"))
        STORIES = raw_st.get("stories", []) if isinstance(raw_st, dict) else (raw_st if isinstance(raw_st, list) else [])
    except Exception:
        STORIES = []
STORIES_BY_ID = {s["id"]: s for s in STORIES if isinstance(s, dict) and s.get("id")}


# ---------- Request Schemas ----------

class TextChatReq(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class PuppetReq(BaseModel):
    text: str = Field(..., min_length=1, max_length=350)
    emotion: str = "HAPPY"


class MoveReq(BaseModel):
    direction: str
    duration_ms: int = Field(700, ge=50, le=2000)
    speed: Optional[int] = Field(None, ge=30, le=75)


class DanceReq(BaseModel):
    duration: float = Field(4.5, ge=1.5, le=10.0)


class MacroReq(BaseModel):
    preset: str = "wiggle"


class EmotionReq(BaseModel):
    emotion: str = "HAPPY"
    led_mode: Optional[str] = None


class VolumeReq(BaseModel):
    level: int = Field(..., ge=0, le=100)


class ConfigReq(BaseModel):
    child_name: Optional[str] = None
    robot_name: Optional[str] = None
    ai_persona: Optional[str] = None
    custom_prompt: Optional[str] = None
    wake_word_enabled: Optional[bool] = None
    weather_city: Optional[str] = None


class MemoryReq(BaseModel):
    text: str = Field(..., min_length=2, max_length=160)


class StoryPlayReq(BaseModel):
    id: str = ""


# ---------- Health & Bootstrap ----------

@app.api_route("/api/health", methods=["GET", "HEAD"])
async def api_health() -> Dict[str, Any]:
    return {
        "ok": True,
        "mode": "cloud",
        "version": "4.0.0",
        "lan_ip": "cloud",
        "robot_connected": hub.robot_ws is not None,
        "has_gemini_key": bool(cloud_brain.gemini_api_key),
        "ts": int(time.time() * 1000),
    }


@app.get("/api/app/bootstrap")
async def api_bootstrap() -> Dict[str, Any]:
    return {
        "mode": "cloud",
        "robot_name": cloud_brain.robot_name,
        "child_name": cloud_brain.child_name,
        "persona": cloud_brain.ai_persona,
        "wake_word_enabled": cloud_brain.wake_word_enabled,
        "status": hub.robot_status,
        "chat": list(hub.chat_feed)[:20],
        "emotions": sorted(VALID_EMOTIONS),
        "memory": cloud_brain.family_facts,
        "stories": [{"id": s["id"], "title": s.get("title", ""), "category": s.get("category", ""), "emoji": s.get("emoji", "📖")} for s in STORIES],
    }


# ---------- Voice & Chat Endpoints ----------

async def _dispatch_ai_reply(res: Dict[str, Any], *, source: str, is_robot_mic: bool, t0: float) -> Dict[str, Any]:
    if res.get("silent_ignore"):
        if is_robot_mic:
            await hub.send_to_robot({"cmd": "voice_ignored"})
        return {"ok": True, "ignored": True, "mode": res.get("mode", "ignored"), "raw_p90": res.get("raw_p90", 0)}

    hub.last_wakeup_ts = time.time()
    if res.get("wake_only"):
        await hub.send_to_robot({
            "cmd": "ai_response",
            "emotion": "LISTENING",
            "expression": "listening_eager",
            "actions": [],
            "open_followup": is_robot_mic,
        })
        await hub.broadcast_pwa({"event": "wake", "data": {"transcript": res.get("transcript", "")}})
        return {"ok": True, "wake_only": True, "open_followup": True, "transcript": res.get("transcript", ""), "reply_text": ""}

    reply_text = res.get("reply_text", "") or "Hihi!"
    emo = res.get("emotion", "HAPPY")
    actions = res.get("actions") or []
    speech = await cloud_brain.synthesize_speech(reply_text, token_qs=_token_qs())
    total_ms = int((time.monotonic() - t0) * 1000)
    hub.robot_status["last_latency_ms"] = total_ms
    hub.robot_status["emotion"] = emo

    sent = await hub.send_to_robot({
        "cmd": "ai_response",
        "emotion": emo,
        "speech": speech,
        "actions": actions,
        "open_followup": bool(res.get("open_followup", False)) and is_robot_mic,
    })

    turn = hub.add_chat({
        "source": source,
        "heard": res.get("transcript") or "(giọng nói)",
        "reply": reply_text,
        "emotion": emo,
        "mode": res.get("mode", "cloud"),
        "latency_ms": total_ms,
        "sent_to_robot": sent,
    })
    await hub.broadcast_pwa({"event": "chat", "data": turn})
    await hub.broadcast_pwa({"event": "status", "data": hub.robot_status})
    return {
        "ok": True,
        "sent_to_robot": sent,
        "emotion": emo,
        "reply_text": reply_text,
        "transcript": res.get("transcript", ""),
        "latency_ms": total_ms,
        "speech": speech,
        "actions": actions,
    }


@app.post("/api/voice")
async def api_voice(
    audio: UploadFile = File(...),
    manual: int = 0,
    followup: int = 0,
    source: str = "robot_mic",
    require_wake: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    chunks = []
    total = 0
    while True:
        c = await audio.read(65536)
        if not c:
            break
        total += len(c)
        if total > MAX_AUDIO_UPLOAD:
            raise HTTPException(status_code=413, detail="Audio too large")
        chunks.append(c)
    wav_bytes = b"".join(chunks)
    if len(wav_bytes) < 100:
        if source == "robot_mic":
            await hub.send_to_robot({"cmd": "voice_ignored"})
        return {"ok": True, "ignored": True}

    is_robot = source == "robot_mic"
    if not is_robot:
        await hub.send_to_robot({"cmd": "remote_thinking"})

    in_conv = (time.time() - hub.last_wakeup_ts) <= 30.0
    if require_wake is not None:
        req_wake = bool(require_wake) and not bool(manual) and not bool(followup) and not in_conv
    else:
        req_wake = cloud_brain.wake_word_enabled and not bool(manual) and not bool(followup) and not in_conv

    res = await cloud_brain.process_voice(
        wav_bytes,
        manual=bool(manual),
        followup=bool(followup),
        require_wake=req_wake,
        is_robot_mic=is_robot,
    )
    return await _dispatch_ai_reply(res, source=source, is_robot_mic=is_robot, t0=t0)


@app.post("/api/chat")
async def api_chat(req: TextChatReq) -> Dict[str, Any]:
    t0 = time.monotonic()
    await hub.send_to_robot({"cmd": "remote_thinking"})
    res = await cloud_brain.process_text(req.text)
    return await _dispatch_ai_reply(res, source="app", is_robot_mic=False, t0=t0)


@app.post("/api/puppet/speak")
async def api_puppet(req: PuppetReq) -> Dict[str, Any]:
    emo = req.emotion.upper().strip()
    if emo not in VALID_EMOTIONS:
        emo = "HAPPY"
    speech = await cloud_brain.synthesize_speech(req.text, token_qs=_token_qs())
    sent = await hub.send_to_robot({"cmd": "speak", "emotion": emo, "speech": speech})
    hub.robot_status["emotion"] = emo
    await hub.broadcast_pwa({"event": "status", "data": hub.robot_status})
    return {"ok": True, "sent_to_robot": sent, "speech": speech}


@app.get("/api/audio/{filename}")
async def api_audio(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = (AUDIO_CACHE_DIR / filename).resolve()
    if AUDIO_CACHE_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(path, media_type="audio/wav")


# ---------- Robot Direct Controls ----------

@app.post("/api/robot/move")
async def api_move(req: MoveReq) -> Dict[str, Any]:
    try:
        cmd = make_move_command(req.direction, req.duration_ms, req.speed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    sent = await hub.send_to_robot({"cmd": "motor", **cmd})
    return {"ok": True, "sent_to_robot": sent}


@app.post("/api/robot/stop")
async def api_stop() -> Dict[str, Any]:
    if hub._story_task and not hub._story_task.done():
        hub._story_task.cancel()
    hub._story_playing_id = ""
    sent = await hub.send_to_robot({"cmd": "stop_all", "hex": stop_hex()})
    return {"ok": True, "sent_to_robot": sent}


@app.post("/api/robot/dance")
async def api_dance(req: DanceReq) -> Dict[str, Any]:
    steps = make_dance_sequence(req.duration)
    sent = await hub.send_to_robot({"cmd": "dance", "emotion": "SINGING", "steps": steps})
    return {"ok": True, "sent_to_robot": sent}


@app.post("/api/robot/macro")
async def api_macro(req: MacroReq) -> Dict[str, Any]:
    steps = make_macro_sequence(req.preset)
    sent = await hub.send_to_robot({"cmd": "dance", "emotion": "HAPPY", "steps": steps})
    return {"ok": True, "sent_to_robot": sent}


@app.post("/api/robot/emotion")
async def api_emotion(req: EmotionReq) -> Dict[str, Any]:
    emo = req.emotion.upper().strip()
    if emo not in VALID_EMOTIONS:
        raise HTTPException(status_code=400, detail="Invalid emotion")
    pkt: Dict[str, Any] = {"cmd": "emotion", "emotion": emo}
    if req.led_mode in ("0", "1", "2"):
        pkt["led_mode"] = req.led_mode
    sent = await hub.send_to_robot(pkt)
    hub.robot_status["emotion"] = emo
    await hub.broadcast_pwa({"event": "status", "data": hub.robot_status})
    return {"ok": True, "sent_to_robot": sent}


@app.post("/api/robot/led")
async def api_led(mode: str = Form("1")) -> Dict[str, Any]:
    if mode not in ("0", "1", "2"):
        raise HTTPException(status_code=400, detail="Invalid LED mode")
    sent = await hub.send_to_robot({"cmd": "led", "led_mode": mode})
    return {"ok": True, "sent_to_robot": sent}


@app.post("/api/robot/volume")
async def api_volume(req: VolumeReq) -> Dict[str, Any]:
    sent = await hub.send_to_robot({"cmd": "set_volume", "level": req.level})
    hub.robot_status["volume"] = req.level
    await hub.broadcast_pwa({"event": "status", "data": hub.robot_status})
    return {"ok": True, "sent_to_robot": sent}


@app.post("/api/robot/mic_listen")
async def api_robot_listen() -> Dict[str, Any]:
    sent = await hub.send_to_robot({"cmd": "start_listen"})
    return {"ok": True, "sent_to_robot": sent}


# ---------- Fairy Tales ----------

async def _run_story(story: Dict[str, Any]) -> None:
    try:
        hub._story_playing_id = story["id"]
        raw_paras = story.get("paras") or story.get("paragraphs") or []
        if not raw_paras:
            return
        intro = {"t": f"Bây giờ {cloud_brain.robot_name} kể cho bé {cloud_brain.child_name} nghe chuyện {story.get('title', '')} nhé!", "e": "storyteller"}
        seq = [intro] + [p if isinstance(p, dict) else {"t": str(p), "e": "storyteller"} for p in raw_paras]
        for idx, item in enumerate(seq):
            text = (item.get("t") or "").strip()
            if not text:
                continue
            speech = await cloud_brain.synthesize_speech(text, token_qs=_token_qs())
            emo = "HAPPY" if idx == 0 else "IDLE"
            pkt: Dict[str, Any] = {"cmd": "speak", "emotion": emo, "speech": speech}
            if item.get("e"):
                pkt["expression"] = item["e"]
            ok = await hub.send_to_robot(pkt)
            if not ok:
                break
            dur_s = max(1.2, (speech.get("duration_ms") or 2000) / 1000.0) + 0.65
            await asyncio.sleep(dur_s)
    except asyncio.CancelledError:
        pass
    finally:
        hub._story_playing_id = ""


@app.post("/api/stories/play")
async def api_story_play(req: StoryPlayReq) -> Dict[str, Any]:
    if hub._story_task and not hub._story_task.done():
        hub._story_task.cancel()
    st = STORIES_BY_ID.get(req.id) or (STORIES[0] if STORIES else None)
    if not st:
        raise HTTPException(status_code=404, detail="Không có truyện")
    hub._story_task = asyncio.create_task(_run_story(st))
    return {"ok": True, "title": st.get("title", ""), "sent_to_robot": hub.robot_ws is not None}


@app.post("/api/stories/stop")
async def api_story_stop() -> Dict[str, Any]:
    if hub._story_task and not hub._story_task.done():
        hub._story_task.cancel()
    hub._story_playing_id = ""
    await hub.send_to_robot({"cmd": "stop_all", "hex": stop_hex()})
    return {"ok": True}


# ---------- Config & Memory ----------

@app.get("/api/config")
async def api_get_config() -> Dict[str, Any]:
    return {
        "child_name": cloud_brain.child_name,
        "robot_name": cloud_brain.robot_name,
        "ai_persona": cloud_brain.ai_persona,
        "custom_prompt": cloud_brain.custom_prompt,
        "wake_word_enabled": cloud_brain.wake_word_enabled,
        "weather_city": cloud_brain.weather_city,
        "has_gemini_key": bool(cloud_brain.gemini_api_key),
    }


@app.post("/api/config")
async def api_set_config(req: ConfigReq) -> Dict[str, Any]:
    if req.child_name:
        cloud_brain.child_name = req.child_name.strip()[:40]
    if req.robot_name:
        cloud_brain.robot_name = req.robot_name.strip()[:40]
    if req.ai_persona in ("kid_3yo", "smart_family", "english_tutor", "bedtime_story"):
        cloud_brain.ai_persona = req.ai_persona
    if req.custom_prompt is not None:
        cloud_brain.custom_prompt = req.custom_prompt.strip()[:400]
    if req.wake_word_enabled is not None:
        cloud_brain.wake_word_enabled = req.wake_word_enabled
    if req.weather_city:
        cloud_brain.weather_city = req.weather_city.strip()[:60]
    return await api_get_config()


@app.post("/api/family_memory")
async def api_add_memory(req: MemoryReq) -> Dict[str, Any]:
    t = req.text.strip()
    if t and t not in cloud_brain.family_facts:
        cloud_brain.family_facts.append(t)
    return {"ok": True, "facts": cloud_brain.family_facts}


@app.delete("/api/family_memory/{idx}")
async def api_del_memory(idx: int) -> Dict[str, Any]:
    if 0 <= idx < len(cloud_brain.family_facts):
        cloud_brain.family_facts.pop(idx)
    return {"ok": True, "facts": cloud_brain.family_facts}


@app.post("/api/voice/reset_memory")
async def api_reset_chat() -> Dict[str, Any]:
    cloud_brain.reset_history()
    hub.chat_feed.clear()
    return {"ok": True}


# ---------- WebSockets ----------

@app.websocket("/ws/robot")
async def ws_robot(ws: WebSocket) -> None:
    if not _token_ok(_extract_ws_token(ws)):
        await ws.close(code=4401, reason="unauthorized")
        return
    await ws.accept()
    await hub.set_robot(ws)
    await ws.send_json({
        "cmd": "welcome",
        "mode": "cloud",
        "robot_name": cloud_brain.robot_name,
        "child_name": cloud_brain.child_name,
        "mic_source": "robot_mic",
        "mic_noise_filter": "medium",
        "mic_start_rms": 18,
        "mic_silence_ms": 700,
        "mic_hands_free": True,
        "wake_word_enabled": cloud_brain.wake_word_enabled,
        "ts": int(time.time() * 1000),
    })
    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type", "")
            hub.robot_status["last_seen"] = int(time.time() * 1000)
            if mtype == "ping":
                for fld in ("battery", "emotion", "volume", "mic_rms", "mic_floor", "mic_thresh"):
                    if fld in msg:
                        hub.robot_status[fld] = msg[fld]
                await ws.send_json({"cmd": "pong", "ts": int(time.time() * 1000)})
                await hub.broadcast_pwa({"event": "status", "data": hub.robot_status})
            elif mtype == "status":
                for fld in ("battery", "emotion", "current_song", "volume", "mic_rms"):
                    if fld in msg:
                        hub.robot_status[fld] = msg[fld]
                await hub.broadcast_pwa({"event": "status", "data": hub.robot_status})
            elif mtype == "playback":
                hub.robot_status["playing"] = bool(msg.get("playing", False))
                hub.robot_status["is_music"] = bool(msg.get("is_music", False))
                await hub.broadcast_pwa({"event": "playback", "data": {"playing": hub.robot_status["playing"], "is_music": hub.robot_status["is_music"]}})
            elif mtype == "wifi_status":
                hub.robot_status["wifi"] = {k: msg.get(k) for k in ("ssid", "rssi", "ip", "result") if k in msg}
                await hub.broadcast_pwa({"event": "status", "data": hub.robot_status})
            elif mtype == "sync_memory":
                facts = msg.get("facts")
                if isinstance(facts, list):
                    cloud_brain.family_facts = [str(x)[:160] for x in facts[:20] if x]
            elif mtype == "mic_trigger":
                await hub.broadcast_pwa({"event": "robot_mic_trigger", "data": {"mode": msg.get("mode", "tap")}})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        await hub.clear_robot(ws)


@app.websocket("/ws/pwa")
async def ws_pwa(ws: WebSocket) -> None:
    if not _token_ok(_extract_ws_token(ws)):
        await ws.close(code=4401, reason="unauthorized")
        return
    await ws.accept()
    hub.pwa_clients.add(ws)
    await ws.send_json({
        "event": "init",
        "status": hub.robot_status,
        "chat": list(hub.chat_feed),
    })
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "ping":
                await ws.send_json({"event": "pong"})
            elif msg.get("type") == "phone_listening":
                await hub.send_to_robot({
                    "cmd": "remote_listening",
                    "chime": bool(msg.get("chime", False)),
                    "caption": str(msg.get("caption") or "Pika đang nghe..."),
                })
            elif msg.get("type") == "phone_mic_level":
                await hub.send_to_robot({"cmd": "remote_mic_level", "level": float(msg.get("level", 0.0))})
            elif msg.get("type") == "phone_idle":
                await hub.send_to_robot({"cmd": "voice_ignored"})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        hub.pwa_clients.discard(ws)


# ---------- Static Mobile App ----------

@app.get("/")
@app.get("/app")
@app.get("/app/")
async def serve_app() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
