"""Cloud AI Brain (Gemini 3.1 Flash Lite + Dual Vietnamese STT) & Cute Vietnamese Neural TTS."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import random
import re
import subprocess
import time
import unicodedata
import urllib.parse
import wave
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import edge_tts
import httpx
import numpy as np

from app.motor import make_dance_sequence, make_move_command

VN_TZ = timezone(timedelta(hours=7))
AUDIO_CACHE_DIR = Path(os.getenv("AUDIO_CACHE_DIR", "/tmp/pika_audio_cache"))
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAX_CACHE_FILES = 60

VALID_EMOTIONS = {
    "IDLE", "SLEEPY", "LISTENING", "THINKING", "HAPPY", "SURPRISED", "SINGING", "GREETING",
    "LOVE", "LAUGHING", "EXCITED", "WINK", "SHY", "SAD", "ANGRY", "CONFUSED", "DIZZY", "COOL", "SLEEPING",
}

PERSONA_PROMPTS = {
    "kid_3yo": (
        "- Đóng vai người bạn robot thân thiết của bé {child_name} (3 tuổi), đồng thời trả lời thông minh khi Bố Mẹ hỏi.\n"
        "- Dùng câu ngắn gọn, ngọt ngào, hào hứng, thêm từ tượng thanh đáng yêu ('vù vù!', 'bing bing!', 'hihi!'), thường xuyên khen ngợi bé."
    ),
    "smart_family": (
        "- Đóng vai trợ lý AI gia đình siêu thông minh, lễ phép và thân thiện của cả nhà bé {child_name}.\n"
        "- Trả lời chính xác, súc tích mọi câu hỏi về khoa học, đời sống, tính toán, lịch sử, tiếng Anh... trong 2–3 câu rõ ý."
    ),
    "english_tutor": (
        "- Đóng vai cô/bạn robot dạy tiếng Anh vui nhộn cho bé {child_name}.\n"
        "- Khi trả lời, lồng ghép 1–2 từ tiếng Anh đơn giản kèm nghĩa tiếng Việt thật dễ nhớ và khuyến khích bé đọc theo!"
    ),
    "bedtime_story": (
        "- Đóng vai bạn robot kể chuyện cổ tích và ru ngủ dịu dàng cho bé {child_name}.\n"
        "- Giọng văn ấm áp, êm dịu, kể những mẩu chuyện tích cực 3–5 câu ngắn và chúc bé ngủ ngoan."
    ),
}

_STT_URL = (
    "https://www.google.com/speech-api/v2/recognize?client=chromium&lang=vi-VN"
    "&key=AIzaSyBOti4mM-6x9WDnZIjIeyEU21OpBXqWBgw&output=json"
)

GEMINI_TOOLS = [{
    "functionDeclarations": [
        {"name": "move_forward", "description": "Cho robot chạy tiến / đi lên phía trước.",
         "parameters": {"type": "OBJECT", "properties": {"seconds": {"type": "NUMBER"}}, "required": ["seconds"]}},
        {"name": "move_backward", "description": "Cho robot chạy lùi / đi xuống phía sau.",
         "parameters": {"type": "OBJECT", "properties": {"seconds": {"type": "NUMBER"}}, "required": ["seconds"]}},
        {"name": "turn_left", "description": "Cho robot rẽ trái.",
         "parameters": {"type": "OBJECT", "properties": {"seconds": {"type": "NUMBER"}}}},
        {"name": "turn_right", "description": "Cho robot rẽ phải.",
         "parameters": {"type": "OBJECT", "properties": {"seconds": {"type": "NUMBER"}}}},
        {"name": "spin_around", "description": "Cho robot xoay tròn một vòng vui nhộn.",
         "parameters": {"type": "OBJECT", "properties": {"direction": {"type": "STRING"}}}},
        {"name": "stop", "description": "Dừng ngay bánh xe và nhạc.",
         "parameters": {"type": "OBJECT", "properties": {}}},
        {"name": "dance_routine", "description": "Cho robot lắc lư nhảy múa vui nhộn kèm phát nhạc.",
         "parameters": {"type": "OBJECT", "properties": {"duration": {"type": "NUMBER"}, "song_name": {"type": "STRING"}}}},
        {"name": "play_kids_music", "description": "Phát bài nhạc thiếu nhi trên robot.",
         "parameters": {"type": "OBJECT", "properties": {"song_name": {"type": "STRING"}}}},
        {"name": "set_led", "description": "Đổi đèn LED ngực ('0'=thở, '1'=sáng, '2'=nháy).",
         "parameters": {"type": "OBJECT", "properties": {"mode": {"type": "STRING"}}, "required": ["mode"]}},
    ]
}]


def strip_accents(s: str) -> str:
    s = (s or "").replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").lower()


def preprocess_voice_wav(wav_bytes: bytes, is_robot_mic: bool = False) -> Tuple[bytes, float, float]:
    """Strip DC, bandpass voice, trim silence, smart normalize + tanh limiter."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate() or 16000
            nch = wf.getnchannels() or 1
            raw = wf.readframes(wf.getnframes())
        if len(raw) < 400:
            return wav_bytes, 0.0, 1.0
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if nch > 1:
            samples = samples.reshape(-1, nch).mean(axis=1)
        samples = samples - float(np.mean(samples))

        frame_len = max(160, int(sr * 0.04))
        n_frames = len(samples) // frame_len
        if is_robot_mic and n_frames >= 3:
            frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len).copy()
            frms = np.sqrt(np.mean(frames * frames, axis=1))
            med = float(np.median(frms))
            pop_thr = max(med * 6.5, 450.0)
            pop_idx = np.where(frms > pop_thr)[0]
            if 0 < len(pop_idx) <= 8:
                for idx in pop_idx:
                    for j in range(max(0, idx - 1), min(n_frames, idx + 2)):
                        if frms[j] > pop_thr * 0.45:
                            frames[j] *= 0.015
            samples = frames.reshape(-1)

        if len(samples) >= 512:
            spec = np.fft.rfft(samples)
            freqs = np.fft.rfftfreq(len(samples), 1.0 / sr)
            mask = np.ones_like(freqs, dtype=np.float32)
            lo_cut, hi_cut = (130.0, 4100.0) if is_robot_mic else (85.0, 7400.0)
            mask[freqs < lo_cut] = 0.0
            mask[freqs > hi_cut] = 0.0
            samples = np.fft.irfft(spec * mask, n=len(samples)).astype(np.float32)

        n_frames = len(samples) // frame_len
        if n_frames <= 1:
            clean_p90 = float(np.sqrt(np.mean(samples * samples)))
        else:
            frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
            frms = np.sqrt(np.mean(frames * frames, axis=1))
            clean_p90 = float(np.percentile(frms, 90))
            if n_frames > 22:
                floor_min = 6.5 if is_robot_mic else 30.0
                active_thr = max(float(np.percentile(frms, 10)) * 2.2, clean_p90 * 0.08, floor_min)
                active_idx = np.where(frms >= active_thr)[0]
                if len(active_idx) >= 2:
                    s_i = max(0, int(active_idx[0]) - 6)
                    e_i = min(n_frames, int(active_idx[-1]) + 9)
                    if e_i - s_i >= 12:
                        samples = frames[s_i:e_i].reshape(-1)

        p96 = float(np.percentile(np.abs(samples), 96)) if len(samples) > 0 else 0.0
        max_gain = 100.0 if is_robot_mic else 14.0
        gain = min(max_gain, max(1.0, 14000.0 / p96)) if p96 >= 4.0 else 1.0
        boosted = 28000.0 * np.tanh((samples * gain) / 28000.0)
        pcm16 = np.clip(boosted, -32767.0, 32767.0).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(sr)
            out_wf.writeframes(pcm16.tobytes())
        return buf.getvalue(), clean_p90, gain
    except Exception:
        return wav_bytes, 0.0, 1.0


def compute_lipsync_envelope(wav_path: Path, fps: int = 30) -> Tuple[List[float], int]:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nf = wf.getnframes()
            raw = wf.readframes(nf)
        if sw != 2 or sr <= 0 or nf == 0:
            return [0.0], 0
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if nch > 1:
            samples = samples.reshape(-1, nch).mean(axis=1)
        dur_ms = int((len(samples) / sr) * 1000)
        hop = max(1, int(sr / fps))
        env = []
        for i in range(0, len(samples), hop):
            chunk = samples[i : i + hop]
            if len(chunk) == 0:
                continue
            rms = float(np.sqrt(np.mean(chunk * chunk))) / 32768.0
            env.append(round(min(1.0, max(0.0, (rms * 5.2) ** 0.78)), 2))
        return env or [0.0], dur_ms
    except Exception:
        return [0.0], 0


def _convert_mp3_to_wav(src: Path, dst: Path) -> bool:
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(dst)],
            capture_output=True,
            timeout=12,
            check=False,
        )
        return res.returncode == 0 and dst.exists() and dst.stat().st_size > 44
    except Exception:
        return False


def _prune_audio_cache() -> None:
    files = sorted(
        (p for p in AUDIO_CACHE_DIR.glob("tts_*.*")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in files[MAX_CACHE_FILES:]:
        try:
            old.unlink()
        except OSError:
            pass


def _split_tts_chunks(text: str, max_len: int = 160) -> List[str]:
    clean = " ".join((text or "").split())
    if len(clean) <= max_len:
        return [clean] if clean else []
    parts = re.split(r"(?<=[.!?…])\s+", clean)
    out: List[str] = []
    cur = ""
    for p in parts:
        if len(cur) + len(p) + 1 <= max_len:
            cur = f"{cur} {p}".strip()
        else:
            if cur:
                out.append(cur)
            if len(p) <= max_len:
                cur = p
            else:
                words = p.split()
                cur = ""
                for w in words:
                    if len(cur) + len(w) + 1 <= max_len:
                        cur = f"{cur} {w}".strip()
                    else:
                        if cur:
                            out.append(cur)
                        cur = w
    if cur:
        out.append(cur)
    return out


class CloudBrain:
    def __init__(self) -> None:
        self.gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview").strip() or "gemini-3.1-flash-lite-preview"
        self.child_name: str = os.getenv("CHILD_NAME", "Khoai").strip() or "Khoai"
        self.robot_name: str = os.getenv("ROBOT_NAME", "Pika").strip() or "Pika"
        self.ai_persona: str = os.getenv("AI_PERSONA", "kid_3yo").strip() or "kid_3yo"
        self.custom_prompt: str = os.getenv("CUSTOM_PROMPT", "").strip()[:400]
        self.weather_city: str = os.getenv("WEATHER_CITY", "Hà Nội").strip() or "Hà Nội"
        self.wake_word_enabled: bool = os.getenv("WAKE_WORD_ENABLED", "true").lower() not in ("0", "false", "no")
        self.tts_voice: str = os.getenv("TTS_VOICE", "vi-VN-HoaiMyNeural").strip() or "vi-VN-HoaiMyNeural"
        self.tts_pitch: str = os.getenv("TTS_PITCH", "+14Hz").strip() or "+14Hz"
        self.tts_rate: str = os.getenv("TTS_RATE", "+4%").strip() or "+4%"

        self.family_facts: List[str] = []
        self._history: Deque[Dict[str, Any]] = deque(maxlen=12)
        self._client: Optional[httpx.AsyncClient] = None
        self._stt_client: Optional[httpx.AsyncClient] = None
        self._transcribe_cooldown_until = 0.0
        self._edge_cooldown_until = 0.0
        self._mem_tts_cache: Dict[str, Dict[str, Any]] = {}
        self.last_ai_error = ""

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(12.0, connect=4.0),
                limits=httpx.Limits(max_keepalive_connections=6, max_connections=12, keepalive_expiry=60.0),
            )
        return self._client

    def _stt_http(self) -> httpx.AsyncClient:
        if self._stt_client is None or self._stt_client.is_closed:
            self._stt_client = httpx.AsyncClient(
                timeout=httpx.Timeout(5.0, connect=2.0),
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=120.0),
            )
        return self._stt_client

    def reset_history(self) -> None:
        self._history.clear()

    def _system_prompt(self) -> str:
        persona = PERSONA_PROMPTS.get(self.ai_persona, PERSONA_PROMPTS["kid_3yo"]).format(
            robot_name=self.robot_name, child_name=self.child_name
        )
        now = datetime.now(VN_TZ)
        weekdays = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
        mem_block = ""
        if self.family_facts:
            mem_block = "\n\nĐIỀU ĐÃ BIẾT VỀ GIA ĐÌNH:\n" + "\n".join(f"- {f}" for f in self.family_facts[:15])
        custom_block = f"\nHƯỚNG DẪN RIÊNG: {self.custom_prompt}" if self.custom_prompt else ""
        return (
            f"Bạn là {self.robot_name} — chú robot AI thông minh, nhanh nhẹn, đáng yêu của bé {self.child_name}.\n"
            f"NHÂN CÁCH:\n{persona}{custom_block}\n\n"
            "QUY TẮC:\n"
            f"- Luôn trả lời bằng tiếng Việt tự nhiên, vui vẻ, tự xưng là \"{self.robot_name}\".\n"
            "- Trả lời được MỌI câu hỏi của bé và bố mẹ (khoa học, động vật, thiên nhiên, toán, tiếng Anh, lịch sử, kể chuyện, đời sống).\n"
            "- Rất ngắn gọn (1–3 câu, dưới 45 từ) để robot nói ngay lập tức (trừ khi bé xin kể chuyện).\n"
            "- KHÔNG dùng markdown, KHÔNG dùng ký tự đặc biệt hay emoji trong lời nói.\n"
            "- Luôn mở đầu bằng đúng 1 thẻ cảm xúc: [EMOTION:HAPPY], [EMOTION:THINKING], [EMOTION:SURPRISED], [EMOTION:SINGING], [EMOTION:GREETING], [EMOTION:LOVE], [EMOTION:LAUGHING], [EMOTION:EXCITED], [EMOTION:WINK], [EMOTION:SAD], [EMOTION:COOL], [EMOTION:SLEEPY].\n"
            "- Khi có lệnh di chuyển (tiến, lùi, trái, phải, xoay vòng, nhảy múa, mở nhạc, dừng, bật/tắt đèn): BẮT BUỘC gọi tool tương ứng.\n"
            "- Tuyệt đối an toàn cho trẻ nhỏ.\n"
            f"THỜI GIAN HIỆN TẠI (Việt Nam): {now.strftime('%H:%M')} ({weekdays[now.weekday()]}, ngày {now.day}/{now.month}/{now.year})."
            f"{mem_block}"
        )

    async def _stt_google(self, wav_bytes: bytes) -> Tuple[str, List[str]]:
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                rate = wf.getframerate() or 16000
                pcm = wf.readframes(wf.getnframes())
            resp = await self._stt_http().post(
                _STT_URL,
                content=pcm,
                headers={"Content-Type": f"audio/l16; rate={rate}"},
            )
            if resp.status_code != 200:
                return "", []
            best = ""
            alts: List[str] = []
            for line in resp.text.splitlines():
                line = line.strip()
                if not line:
                    continue
                for res in json.loads(line).get("result") or []:
                    for alt in res.get("alternative") or []:
                        t = (alt.get("transcript") or "").strip()
                        if t and not best:
                            best = t
                        elif t:
                            alts.append(t)
            return best, alts
        except Exception:
            return "", []

    async def _stt_gemini(self, wav_bytes: bytes) -> Optional[str]:
        if not self.gemini_api_key or time.monotonic() < self._transcribe_cooldown_until:
            return None
        hint = (
            "Chép lại chính xác lời nói tiếng Việt trong đoạn âm thanh (có dấu). "
            f"Ngữ cảnh: trẻ em và bố mẹ nói chuyện với robot tên '{self.robot_name}'. "
            "Chỉ trả về đúng lời nói, không giải thích. Nếu không có tiếng người nói thì trả về rỗng."
        )
        payload = {
            "contents": [{"parts": [
                {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav_bytes).decode("ascii")}},
                {"text": hint},
            ]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 120},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-transcribe-1:generateContent?key={self.gemini_api_key}"
        try:
            resp = await self._http().post(url, json=payload, timeout=4.0)
            if resp.status_code != 200:
                self._transcribe_cooldown_until = time.monotonic() + (300.0 if resp.status_code == 429 else 45.0)
                return None
            parts = resp.json()["candidates"][0]["content"].get("parts") or []
            return " ".join(p.get("text", "") for p in parts if not p.get("thought")).strip(" \"'“”")
        except Exception:
            return None

    async def transcribe_best(self, wav_bytes: bytes, require_wake: bool) -> Tuple[str, List[str]]:
        t_web = asyncio.create_task(self._stt_google(wav_bytes))
        dur_s = max(0.0, (len(wav_bytes) - 44) / 32000.0)
        t_gem = asyncio.create_task(self._stt_gemini(wav_bytes)) if (self.gemini_api_key and (not require_wake or dur_s <= 6.0)) else None
        pending = {t for t in (t_web, t_gem) if t is not None}
        web: Optional[Tuple[str, List[str]]] = None
        gem: Optional[str] = None
        deadline = time.monotonic() + 2.8
        try:
            while pending:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                done, pending = await asyncio.wait(pending, timeout=rem, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    try:
                        res = t.result()
                    except Exception:
                        res = None
                    if t is t_web:
                        web = res if res else ("", [])
                    else:
                        gem = res
                if gem:
                    if (not require_wake) or self.extract_wake(gem)[0]:
                        break
                if web and web[0]:
                    if (not require_wake) or self.extract_wake(web[0])[0]:
                        deadline = min(deadline, time.monotonic() + 0.35)
                if web is not None and (t_gem is None or gem is not None):
                    break
        finally:
            for t in pending:
                t.cancel()
        web_txt, web_alts = web if web else ("", [])
        if gem and ((not require_wake) or self.extract_wake(gem)[0] or not web_txt):
            return gem, web_alts
        return web_txt, web_alts

    def extract_wake(self, raw_text: str) -> Tuple[bool, str]:
        text = (raw_text or "").strip()
        if not text:
            return False, ""
        norm = strip_accents(text)
        rname = strip_accents(self.robot_name).strip()
        variants = ["pika", "pi ca", "pica", "pi ka", "mika", "mi ka", "bi ka", "bika", "bi ca", "tika", "ti ca", "mica", "kika", "pita"]
        if rname and rname not in variants:
            variants.insert(0, re.escape(rname))
        m = re.search(r"\b(?:" + "|".join(variants) + r")\b", norm)
        if not m:
            return False, text
        after = re.sub(r"^(?:oi|a|nhe|nha|nay|ne|e|hey|hi|alo)\b[\s,.:!?-]*", "", norm[m.end():].strip()).strip()
        if not after:
            return True, ""
        tail_words = len(after.split())
        orig_words = re.split(r"\s+", text)
        return True, " ".join(orig_words[-tail_words:]).strip(" ,.!?:;-")

    def _convert_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        args = args or {}
        if name == "move_forward":
            return make_move_command("forward", int(float(args.get("seconds", 0.85)) * 1000))
        if name == "move_backward":
            return make_move_command("backward", int(float(args.get("seconds", 0.85)) * 1000))
        if name == "turn_left":
            return make_move_command("left", int(float(args.get("seconds", 0.45)) * 1000))
        if name == "turn_right":
            return make_move_command("right", int(float(args.get("seconds", 0.45)) * 1000))
        if name == "spin_around":
            d = "spin_right" if str(args.get("direction", "")).lower().startswith("r") else "spin_left"
            return make_move_command(d, 1100)
        if name == "stop":
            return make_move_command("stop")
        if name == "dance_routine":
            dur = max(2.0, min(8.0, float(args.get("duration", 4.5))))
            return {"type": "dance_routine", "duration": dur, "song_name": str(args.get("song_name", "")).strip(), "steps": make_dance_sequence(dur)}
        if name == "play_kids_music":
            return {"type": "play_music", "filename": "Nhac_Vui_Thieu_Nhi_Pika.wav", "title": str(args.get("song_name") or "Nhạc thiếu nhi Pika"), "url": "", "dance": True}
        if name == "set_led":
            mode = str(args.get("mode", "2")).strip()
            return {"type": "set_led", "led_mode": mode if mode in ("0", "1", "2") else "2"}
        return {"type": "noop"}

    def _instant_intent(self, query: str, raw: str) -> Optional[Dict[str, Any]]:
        norm = " ".join(re.sub(r"[^a-z0-9 ]+", " ", strip_accents(query)).split())
        if not norm:
            return None
        r, c = self.robot_name, self.child_name
        now = datetime.now(VN_TZ)
        if any(k in norm for k in ("may gio", "bao nhieu gio", "gio roi", "may h")):
            period = "sáng" if 5 <= now.hour < 12 else ("trưa" if 12 <= now.hour < 14 else ("chiều" if 14 <= now.hour < 18 else "tối"))
            return {"emotion": "HAPPY", "reply_text": f"Bây giờ là {now.hour} giờ {now.minute:02d} phút {period} rồi đó bé {c} ơi!", "actions": [], "transcript": raw, "mode": "instant_clock"}
        if any(k in norm for k in ("thu may", "ngay may", "ngay bao nhieu", "hom nay la ngay")):
            wds = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
            return {"emotion": "HAPPY", "reply_text": f"Hôm nay là {wds[now.weekday()]}, ngày {now.day} tháng {now.month} năm {now.year} nha!", "actions": [], "transcript": raw, "mode": "instant_clock"}
        if any(q in norm for q in ("vi sao", "tai sao", "la gi", "bao nhieu", "the nao", "o dau", "ai la")):
            return None
        if any(k in norm for k in ("dung lai", "dung yen", "thoi dung", "tat nhac", "stop")) or norm in ("dung", "thoi"):
            return {"emotion": "IDLE", "reply_text": f"Dạ! {r} dừng ngay đây!", "actions": [make_move_command("stop")], "transcript": raw, "mode": "instant_cmd"}
        if any(k in norm for k in ("nhay mua", "lac lu", "nhay di", "mua di", "nhay nao")) or norm in ("nhay", "mua"):
            return {"emotion": "SINGING", "reply_text": f"Yeah! {r} nhảy múa lắc lư với bé {c} nè!", "actions": [self._convert_tool("dance_routine", {"duration": 4.5})], "transcript": raw, "mode": "instant_cmd"}
        if any(k in norm for k in ("xoay vong", "quay vong", "xoay tron", "quay mot vong")) or norm in ("xoay", "quay"):
            return {"emotion": "DIZZY", "reply_text": "Xoay vòng vòng... chóng mặt quá đi!", "actions": [make_move_command("spin_left", 1100)], "transcript": raw, "mode": "instant_cmd"}
        if any(k in norm for k in ("re trai", "quay trai", "sang trai", "ben trai")) or norm == "trai":
            return {"emotion": "HAPPY", "reply_text": f"{r} rẽ trái ngay đây!", "actions": [make_move_command("left", 450)], "transcript": raw, "mode": "instant_cmd"}
        if any(k in norm for k in ("re phai", "quay phai", "sang phai", "ben phai")) or norm == "phai":
            return {"emotion": "HAPPY", "reply_text": f"{r} rẽ phải ngay đây!", "actions": [make_move_command("right", 450)], "transcript": raw, "mode": "instant_cmd"}
        if any(k in norm for k in ("tien len", "di len", "chay len", "tien toi", "lai day", "tien di")) or norm in ("tien", "len"):
            return {"emotion": "HAPPY", "reply_text": f"Vù vù! {r} tiến lên ngay đây!", "actions": [make_move_command("forward", 850)], "transcript": raw, "mode": "instant_cmd"}
        if any(k in norm for k in ("lui lai", "di lui", "di xuong", "chay xuong", "lui di")) or norm in ("lui", "xuong"):
            return {"emotion": "HAPPY", "reply_text": f"Vù vù! {r} lùi xuống ngay đây!", "actions": [make_move_command("backward", 850)], "transcript": raw, "mode": "instant_cmd"}
        if any(k in norm for k in ("mo nhac", "bat nhac", "phat nhac", "nghe nhac")):
            return {"emotion": "SINGING", "reply_text": f"Ố la la! {r} mở nhạc ngay cho bé {c} nghe nhé!", "actions": [self._convert_tool("play_kids_music", {})], "transcript": raw, "mode": "instant_cmd"}
        if any(k in norm for k in ("bat den", "den nhay", "den sang")):
            return {"emotion": "HAPPY", "reply_text": "Bật đèn ngực đẹp lung linh rồi nè!", "actions": [{"type": "set_led", "led_mode": "2" if "nhay" in norm else "1"}], "transcript": raw, "mode": "instant_cmd"}
        return None

    @staticmethod
    def _parse_reply(raw: str) -> Tuple[str, str]:
        txt = (raw or "").strip()
        emo = "HAPPY"
        m = re.search(r"\[EMOTION\s*:\s*([A-Za-z_]+)\]", txt, flags=re.IGNORECASE)
        if m:
            cand = m.group(1).upper()
            if cand in VALID_EMOTIONS:
                emo = cand
            txt = (txt[:m.start()] + " " + txt[m.end():]).strip()
        txt = re.sub(r"\[EN\s*:\s*([^\]]+)\]", r"\1", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\[[A-Z_:\s]+\]", "", txt)
        txt = re.sub(r"[*_`#]+", "", txt).strip()
        return emo, (txt or "Hihi!")

    async def _call_gemini(self, *, text: Optional[str] = None, wav_bytes: Optional[bytes] = None) -> Optional[Dict[str, Any]]:
        if not self.gemini_api_key:
            self.last_ai_error = "Missing GEMINI_API_KEY"
            return None
        parts: List[Dict[str, Any]] = []
        if wav_bytes:
            parts.append({"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav_bytes).decode("ascii")}})
            parts.append({"text": f"Nghe kỹ đoạn âm thanh tiếng Việt gửi cho robot {self.robot_name}. Nếu chỉ có tiếng ồn không rõ lời thì trả về [NOISE]. Nếu có câu hỏi hoặc lệnh thì trả lời ngắn gọn kèm [EMOTION:...]."})
        elif text:
            parts.append({"text": text})
        else:
            return None

        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": self._system_prompt()}]},
            "contents": list(self._history) + [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.55, "maxOutputTokens": 200, "thinkingConfig": {"thinkingBudget": 0}},
            "tools": GEMINI_TOOLS,
        }
        models = []
        for m in (self.gemini_model, "gemini-3.1-flash-lite-preview", "gemini-flash-lite-latest"):
            if m and m not in models:
                models.append(m)

        client = self._http()
        last_err = ""
        data = None
        used = models[0]
        for m in models:
            p = payload if "latest" not in m else {**payload, "generationConfig": {"temperature": 0.55, "maxOutputTokens": 200}}
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={self.gemini_api_key}"
            try:
                resp = await client.post(url, json=p, timeout=8.0)
                if resp.status_code == 200:
                    data, used = resp.json(), m
                    break
                last_err = f"{m}: HTTP {resp.status_code}"
            except Exception as exc:
                last_err = f"{m}: {type(exc).__name__}"

        if not data:
            self.last_ai_error = last_err
            return None
        self.last_ai_error = ""
        cands = data.get("candidates") or []
        if not cands:
            return None
        cparts = (cands[0].get("content") or {}).get("parts") or []
        chunks: List[str] = []
        actions: List[Dict[str, Any]] = []
        for p in cparts:
            if p.get("thought"):
                continue
            if p.get("text"):
                chunks.append(p["text"])
            if p.get("functionCall"):
                fc = p["functionCall"]
                actions.append(self._convert_tool(fc.get("name", ""), fc.get("args") or {}))
        raw = " ".join(chunks).strip()
        if ("[NOISE]" in raw.upper() or "[IGNORE]" in raw.upper()) and not actions:
            return {"silent_ignore": True, "emotion": "IDLE", "reply_text": "", "actions": [], "mode": f"gemini:{used}:noise"}
        emo, clean = self._parse_reply(raw)
        if any(a.get("type") in ("dance_routine", "play_music") for a in actions):
            emo = "SINGING"
        self._history.append({"role": "user", "parts": [{"text": text or "(giọng nói)"}]})
        self._history.append({"role": "model", "parts": [{"text": f"[EMOTION:{emo}] {clean}"}]})
        return {"emotion": emo, "reply_text": clean, "actions": actions, "transcript": text or "", "mode": f"gemini:{used}"}

    async def process_text(self, text: str) -> Dict[str, Any]:
        clean = (text or "").strip()
        if not clean:
            return {"silent_ignore": True, "emotion": "IDLE", "reply_text": "", "actions": []}
        has_w, stripped = self.extract_wake(clean)
        q = stripped if (has_w and stripped) else clean
        inst = self._instant_intent(q, clean)
        if inst:
            return inst
        res = await self._call_gemini(text=q)
        if res:
            res["transcript"] = clean
            return res
        return {
            "emotion": "THINKING",
            "reply_text": f"Ồ câu hỏi hay quá! Mạng AI hơi chậm một xíu, bé {self.child_name} hỏi lại {self.robot_name} nha!",
            "actions": [],
            "transcript": clean,
            "mode": "fallback",
        }

    async def process_voice(self, wav_bytes: bytes, *, manual: bool = False, followup: bool = False, require_wake: bool = False, is_robot_mic: bool = False) -> Dict[str, Any]:
        enhanced, p90, gain = await asyncio.to_thread(preprocess_voice_wav, wav_bytes, is_robot_mic)
        min_p90 = (9.5 if is_robot_mic else 25.0) if (not manual and not followup) else (3.5 if is_robot_mic else 12.0)
        if p90 < min_p90:
            if manual:
                return {"emotion": "LISTENING", "reply_text": f"Ơi, {self.robot_name} chưa nghe rõ lắm, nói gần hơn một xíu nha!", "actions": [], "open_followup": True, "raw_p90": p90, "mode": "too_quiet"}
            return {"silent_ignore": True, "emotion": "IDLE", "reply_text": "", "actions": [], "raw_p90": p90, "mode": "noise_gated"}

        stt, alts = await self.transcribe_best(enhanced, require_wake)
        if stt:
            has_w, q = self.extract_wake(stt)
            if not has_w:
                for a in alts[:3]:
                    aw, aq = self.extract_wake(a)
                    if aw:
                        has_w, q, stt = True, aq, a
                        break
            if require_wake and not has_w:
                return {"silent_ignore": True, "emotion": "IDLE", "reply_text": "", "actions": [], "transcript": stt, "raw_p90": p90, "mode": "no_wake"}
            if has_w and len(q) < 2:
                return {"emotion": "GREETING", "reply_text": f"Dạ! {self.robot_name} nghe nè!", "actions": [], "transcript": stt, "wake_only": True, "open_followup": not followup, "raw_p90": p90, "mode": "instant_wake"}
            eff = q if (has_w and q) else stt
            inst = self._instant_intent(eff, stt)
            if inst:
                inst["raw_p90"] = p90
                return inst
            res = await self._call_gemini(text=eff)
            if res:
                res["transcript"] = stt
                res["raw_p90"] = p90
                return res

        # Multimodal Gemini audio fallback if STT missed
        if self.gemini_api_key and (manual or followup or not require_wake):
            res = await self._call_gemini(wav_bytes=enhanced)
            if res:
                res["raw_p90"] = p90
                return res

        if manual:
            return {"emotion": "LISTENING", "reply_text": f"Ơi, {self.robot_name} chưa nghe rõ lắm, nói lại giúp {self.robot_name} nha!", "actions": [], "open_followup": True, "raw_p90": p90, "mode": "retry"}
        return {"silent_ignore": True, "emotion": "IDLE", "reply_text": "", "actions": [], "raw_p90": p90, "mode": "stt_empty"}

    async def synthesize_speech(self, text: str, token_qs: str = "") -> Dict[str, Any]:
        clean = " ".join((text or "").strip().split()) or "Hihi!"
        key = hashlib.sha256(f"{self.tts_voice}|{self.tts_pitch}|{self.tts_rate}|{clean}".encode("utf-8")).hexdigest()[:16]
        wav_name = f"tts_{key}.wav"
        wav_path = AUDIO_CACHE_DIR / wav_name

        mem = self._mem_tts_cache.get(key)
        if mem and wav_path.exists():
            return {**mem, "audio_url": f"/api/audio/{wav_name}{token_qs}", "ts": int(time.time() * 1000)}

        if not wav_path.exists() or wav_path.stat().st_size <= 44:
            mp3_path = AUDIO_CACHE_DIR / f"tts_{key}.mp3"
            ok = False
            # 1. Microsoft Edge Neural Vietnamese TTS (HoaiMyNeural + cute pitch)
            if time.monotonic() >= self._edge_cooldown_until:
                try:
                    comm = edge_tts.Communicate(clean, voice=self.tts_voice, pitch=self.tts_pitch, rate=self.tts_rate)
                    await asyncio.wait_for(comm.save(str(mp3_path)), timeout=5.5)
                    if mp3_path.exists() and mp3_path.stat().st_size > 200:
                        ok = await asyncio.to_thread(_convert_mp3_to_wav, mp3_path, wav_path)
                except Exception:
                    self._edge_cooldown_until = time.monotonic() + 180.0
                finally:
                    mp3_path.unlink(missing_ok=True)

            # 2. Fallback: Google Translate Vietnamese TTS (chunked -> concat MP3 -> WAV)
            if not ok:
                try:
                    chunks = _split_tts_chunks(clean, 160)
                    raw_mp3 = bytearray()
                    for ch in chunks:
                        u = "https://translate.google.com/translate_tts?ie=UTF-8&tl=vi&client=tw-ob&q=" + urllib.parse.quote(ch)
                        r = await self._http().get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=5.0)
                        if r.status_code == 200 and len(r.content) > 200:
                            raw_mp3.extend(r.content)
                    if len(raw_mp3) > 200:
                        mp3_path.write_bytes(bytes(raw_mp3))
                        ok = await asyncio.to_thread(_convert_mp3_to_wav, mp3_path, wav_path)
                        mp3_path.unlink(missing_ok=True)
                except Exception:
                    mp3_path.unlink(missing_ok=True)

            # 3. Last resort chime WAV
            if not ok:
                sr = 16000
                t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
                pcm = (0.4 * np.sin(2 * np.pi * 660 * t) * 32767).astype(np.int16)
                with wave.open(str(wav_path), "wb") as wf:
                    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
                    wf.writeframes(pcm.tobytes())
            _prune_audio_cache()

        lipsync, dur_ms = await asyncio.to_thread(compute_lipsync_envelope, wav_path, 30)
        entry = {
            "audio_file": wav_name,
            "audio_url": f"/api/audio/{wav_name}{token_qs}",
            "duration_ms": dur_ms,
            "lipsync_fps": 30,
            "lipsync": lipsync,
            "text": clean,
            "ts": int(time.time() * 1000),
        }
        if len(self._mem_tts_cache) > 80:
            self._mem_tts_cache.clear()
        self._mem_tts_cache[key] = entry
        return entry


cloud_brain = CloudBrain()
