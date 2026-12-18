"""Verified Honeybot H1h UART Hex Motor Protocol (safe speed <= 75, max duration 2000ms)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

MAX_SAFE_SPEED = 75
DEFAULT_MOVE_SPEED = 70
DEFAULT_TURN_SPEED = 68
DEFAULT_DANCE_SPEED = 75
MAX_MOVE_DURATION_MS = 2000


def _encode_signed(speed: int) -> int:
    s = max(-100, min(100, int(speed)))
    return s if s >= 0 else (abs(s) | 0x80)


def build_motor_hex(left_speed: int, right_speed: int, duration_ms: Optional[int]) -> str:
    """Build 8-byte Honeybot frame: 24 05 F0 L R T CS EF (left wheel polarity inverted)."""
    l_clamped = max(-MAX_SAFE_SPEED, min(MAX_SAFE_SPEED, int(left_speed)))
    r_clamped = max(-MAX_SAFE_SPEED, min(MAX_SAFE_SPEED, int(right_speed)))
    l_byte = _encode_signed(-l_clamped)
    r_byte = _encode_signed(r_clamped)
    if duration_ms is None:
        t_byte = 0xFF
    else:
        ticks = max(1, min(40, int(duration_ms) // 50))
        t_byte = ticks
    cs = (0x3FF - (l_byte + r_byte + t_byte)) & 0xFF
    return f"2405F0{l_byte:02X}{r_byte:02X}{t_byte:02X}{cs:02X}EF"


def stop_hex() -> str:
    return "2405F00000FF00EF"


def make_move_command(direction: str, duration_ms: int = 700, speed: Optional[int] = None) -> Dict[str, Any]:
    d = (direction or "stop").strip().lower()
    if d == "stop":
        return {"type": "motor_stop", "direction": "stop", "duration_ms": 0, "hex": stop_hex()}
    dur = max(50, min(MAX_MOVE_DURATION_MS, int(duration_ms)))
    spd = max(30, min(MAX_SAFE_SPEED, int(speed if speed is not None else (DEFAULT_TURN_SPEED if d in ("left", "right", "spin_left", "spin_right") else DEFAULT_MOVE_SPEED))))
    if d == "forward":
        hx = build_motor_hex(spd, spd, dur)
    elif d == "backward":
        hx = build_motor_hex(-spd, -spd, dur)
    elif d in ("left", "spin_left"):
        hx = build_motor_hex(-spd, spd, dur)
    elif d in ("right", "spin_right"):
        hx = build_motor_hex(spd, -spd, dur)
    else:
        raise ValueError(f"Unknown direction: {direction}")
    return {"type": "motor_move", "direction": d, "duration_ms": dur, "speed": spd, "hex": hx}


def make_dance_sequence(duration_sec: float = 4.5) -> List[Dict[str, Any]]:
    dur = max(1.5, min(10.0, float(duration_sec)))
    beats = max(4, min(16, int(dur / 0.35)))
    steps: List[Dict[str, Any]] = []
    for i in range(beats):
        if i % 2 == 0:
            steps.append({"hex": build_motor_hex(-DEFAULT_DANCE_SPEED, DEFAULT_DANCE_SPEED, 250), "duration_ms": 250, "pause_ms": 80})
        else:
            steps.append({"hex": build_motor_hex(DEFAULT_DANCE_SPEED, -DEFAULT_DANCE_SPEED, 250), "duration_ms": 250, "pause_ms": 80})
    steps.append({"hex": stop_hex(), "duration_ms": 50, "pause_ms": 0})
    return steps


def make_macro_sequence(preset: str) -> List[Dict[str, Any]]:
    p = (preset or "wiggle").strip().lower()
    if p == "spin_show":
        return [
            {"hex": build_motor_hex(-70, 70, 900), "duration_ms": 900, "pause_ms": 120},
            {"hex": build_motor_hex(70, -70, 900), "duration_ms": 900, "pause_ms": 80},
            {"hex": stop_hex(), "duration_ms": 50, "pause_ms": 0},
        ]
    if p == "come_greet":
        return [
            {"hex": build_motor_hex(68, 68, 700), "duration_ms": 700, "pause_ms": 100},
            {"hex": build_motor_hex(-72, 72, 200), "duration_ms": 200, "pause_ms": 60},
            {"hex": build_motor_hex(72, -72, 200), "duration_ms": 200, "pause_ms": 60},
            {"hex": stop_hex(), "duration_ms": 50, "pause_ms": 0},
        ]
    return make_dance_sequence(3.2)
