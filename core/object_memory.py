"""
Thread-safe object location memory backed by config.OBJECT_LOCATIONS_FILE.
Allows storing and recalling where physical items were placed via voice,
web commands, or indirect note mirroring.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from datetime import datetime
from typing import Dict, Optional, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

_FILE_LOCK = threading.Lock()

_FILLER_PREFIX_RE = re.compile(
    r"^(?:\s*(?:uh+|um+|erm+|ah+|like|please|hey\s+jarvis|ok(?:ay)?\s+jarvis|jarvis)[,\s:!?.-]*)+",
    re.IGNORECASE,
)
_LEADING_ARTICLE_RE = re.compile(r"^(?:my|the|an|a)\s+", re.IGNORECASE)

# Save patterns
_SAVE_PATTERNS = [
    re.compile(
        r"^remember\s+(?:that\s+)?my\s+(.+?)\s+(?:is|are)\s+(?:kept\s+|placed\s+|stored\s+|lying\s+)?(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^i\s+(?:kept|put|left|placed)\s+my\s+(.+?)\s+((?:in|on|under|near|at|inside|behind|next\s+to|beside|above|below|by)\b.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^i\s+(?:kept|put|left|placed)\s+my\s+(.+?)\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^my\s+(.+?)\s+(?:is|are)\s+(?:kept\s+|placed\s+|stored\s+|lying\s+)?((?:in|on|under|near|at|inside|behind|next\s+to|beside|above|below)\s+.+)$",
        re.IGNORECASE,
    ),
]

# Query patterns
_QUERY_PATTERNS = [
    re.compile(r"^where\s+(?:is|are)\s+my\s+(.+)$", re.IGNORECASE),
    re.compile(r"^where\s+did\s+i\s+(?:keep|put|leave|place)\s+my\s+(.+)$", re.IGNORECASE),
    re.compile(r"^(?:find|locate)\s+my\s+(.+)$", re.IGNORECASE),
]


def _clean_asr_command(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = _FILLER_PREFIX_RE.sub("", cleaned).strip()
    cleaned = cleaned.rstrip("?.!,;:")
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_object_name(obj: str) -> str:
    s = (obj or "").strip().lower()
    s = re.sub(r"[?.!,;:]+$", "", s).strip()
    while True:
        new_s = _LEADING_ARTICLE_RE.sub("", s).strip()
        if new_s == s:
            break
        s = new_s
    return re.sub(r"\s+", " ", s).strip()


def _read_store() -> Dict[str, dict]:
    path = config.OBJECT_LOCATIONS_FILE
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_store(data: Dict[str, dict]) -> None:
    path = config.OBJECT_LOCATIONS_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def _format_human_timestamp(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%b %d at %I:%M %p").replace(" 0", " ")
    except Exception:
        return iso_str


def save_object_location(obj: str, location: str) -> str:
    norm_obj = normalize_object_name(obj)
    clean_loc = re.sub(r"[.!,;:]+$", "", (location or "").strip()).strip()
    if not norm_obj or not clean_loc:
        return "I didn't catch both the item and its location."

    now_iso = datetime.now().isoformat(timespec="seconds")
    entry = {
        "object": norm_obj,
        "location": clean_loc,
        "updated_at": now_iso,
    }
    with _FILE_LOCK:
        store = _read_store()
        store[norm_obj] = entry
        _write_store(store)

    return f"Got it. I've noted that your {norm_obj} is {clean_loc}."


def find_object_location(query_obj: str) -> str:
    norm_query = normalize_object_name(query_obj)
    if not norm_query:
        return "I don't have a saved location for that item."

    with _FILE_LOCK:
        store = _read_store()

    if not store:
        return f"I don't have a saved location for your {norm_query}."

    matched_entry: Optional[dict] = store.get(norm_query)

    # Substring / token overlap matching if no exact match
    if matched_entry is None:
        q_tokens = set(norm_query.split())
        best_score: Tuple[int, int] = (0, 0)
        for key, entry in store.items():
            k_tokens = set(key.split())
            overlap = len(q_tokens & k_tokens)
            substr = 1 if (norm_query in key or key in norm_query) else 0
            score = (overlap, substr)
            if (overlap > 0 or substr > 0) and score > best_score:
                best_score = score
                matched_entry = entry

    if matched_entry is None:
        return f"I don't have a saved location for your {norm_query}."

    obj_name = matched_entry.get("object", norm_query)
    loc = matched_entry.get("location", "")
    when = _format_human_timestamp(matched_entry.get("updated_at", ""))
    if when:
        return f"Your {obj_name} is {loc}, noted on {when}."
    return f"Your {obj_name} is {loc}."


def list_all_objects() -> dict:
    with _FILE_LOCK:
        return _read_store()


def handle_object_memory_command(command: str) -> Optional[str]:
    """
    Matches natural ASR save/query phrases for object locations.
    Returns spoken reply string if handled, or None to fall through.
    """
    cleaned = _clean_asr_command(command)
    if not cleaned:
        return None

    for pat in _SAVE_PATTERNS:
        m = pat.match(cleaned)
        if m:
            obj_raw, loc_raw = m.group(1), m.group(2)
            return save_object_location(obj_raw, loc_raw)

    for pat in _QUERY_PATTERNS:
        m = pat.match(cleaned)
        if m:
            obj_raw = m.group(1)
            return find_object_location(obj_raw)

    return None


def maybe_extract_from_note(note: str) -> Optional[str]:
    """
    Checks if a note describes an object location. If so, saves it to
    data/object_locations.json (single source of truth) and returns the spoken
    confirmation string; otherwise returns None.
    """
    cleaned = _clean_asr_command(note)
    if not cleaned:
        return None

    for pat in _SAVE_PATTERNS:
        m = pat.match(cleaned)
        if m:
            return save_object_location(m.group(1), m.group(2))

    # Also catch bare "<obj> is/are <prep> <location>" inside notes
    bare = re.match(
        r"^(.+?)\s+(?:is|are)\s+(?:kept\s+|placed\s+|stored\s+|lying\s+)?((?:in|on|under|near|at|inside|behind|next\s+to|beside|above|below)\s+.+)$",
        cleaned,
        re.IGNORECASE,
    )
    if bare:
        return save_object_location(bare.group(1), bare.group(2))
    return None
