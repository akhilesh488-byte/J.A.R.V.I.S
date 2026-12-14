"""
Security surveillance tool for Ollama / J.A.R.V.I.S.
Controls and inspects camera security mode via shared JSON state/logs
in config.DATA_DIR (never opens the webcam directly).
"""

from __future__ import annotations

import datetime
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _read_state() -> bool:
    path = config.SECURITY_STATE_FILE
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            return bool(json.load(f).get("active", False))
    except Exception:
        return False


def _write_state(active: bool) -> None:
    path = config.SECURITY_STATE_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "active": bool(active),
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def _read_logs() -> list:
    path = config.SECURITY_LOG_FILE
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def control_security_mode(action: str) -> str:
    """
    Control or inspect camera security surveillance mode.
    action: 'enable' | 'disable' | 'status' | 'logs'
    """
    act = (action or "").strip().lower()
    if act in ("enable", "on", "start", "activate"):
        _write_state(True)
        return "Security mode activated. Monitoring for unknown persons every 10 seconds."
    if act in ("disable", "off", "stop", "deactivate"):
        _write_state(False)
        return "Security mode deactivated."
    if act == "status":
        active = _read_state()
        logs = _read_logs()
        state_str = "ACTIVE" if active else "INACTIVE"
        return (
            f"Security mode is {state_str}. Authorized owner is {config.AUTHORIZED_OWNER}. "
            f"Total unknown-person alerts logged: {len(logs)}."
        )
    if act == "logs":
        logs = _read_logs()
        if not logs:
            return "No unknown-person alerts have been logged."
        recent = logs[-3:]
        summary = "; ".join(
            f"{item.get('timestamp', 'unknown time')} ({item.get('event', 'alert')})"
            for item in recent
        )
        return f"Latest security alerts ({len(logs)} total): {summary}."

    return "Invalid security action. Use 'enable', 'disable', 'status', or 'logs'."
