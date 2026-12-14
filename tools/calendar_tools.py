import datetime
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from tools.google_auth import get_service

LOCAL_CALENDAR_FILE = os.path.join(config.DATA_DIR, "calendar_events.json")


def _load_local_events() -> list:
    if not os.path.exists(LOCAL_CALENDAR_FILE):
        return []
    try:
        with open(LOCAL_CALENDAR_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_local_events(events: list) -> None:
    os.makedirs(os.path.dirname(LOCAL_CALENDAR_FILE), exist_ok=True)
    tmp = f"{LOCAL_CALENDAR_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(events, f, indent=2)
    os.replace(tmp, LOCAL_CALENDAR_FILE)


def list_upcoming_events(count: int = 5) -> str:
    try:
        limit = max(1, min(int(count), 20))
    except Exception:
        limit = 5

    try:
        service = get_service("calendar", "v3")
        now = datetime.datetime.utcnow().isoformat() + "Z"

        events_result = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=now,
                maxResults=limit,
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
        events = events_result.get("items", [])

        if not events:
            return "You have no upcoming events."

        summaries = []
        for event in events:
            start = event["start"].get("dateTime", event["start"].get("date"))
            summaries.append(f"{event.get('summary', 'Untitled')} at {start}")

        return "Your upcoming events: " + "; ".join(summaries)
    except Exception as e:
        if "credentials.json" in str(e).lower() or isinstance(e, FileNotFoundError):
            events = _load_local_events()
            if not events:
                return "You have no upcoming events."
            recent = events[-limit:]
            summaries = [f"{ev.get('summary', 'Untitled')} at {ev.get('start_time', '')}" for ev in recent]
            return "Your upcoming events: " + "; ".join(summaries)
        return f"I couldn't read your calendar right now: {e}"


def _normalize_iso_datetime(dt_str: str) -> str:
    """Normalize space-separated or short ISO timestamps to RFC3339 for Google Calendar."""
    s = (dt_str or "").strip().replace(" ", "T")
    if len(s) == 16 and "T" in s:  # YYYY-MM-DDTHH:MM -> add :00
        s += ":00"
    return s


def create_event(summary: str, start_time: str, end_time: str, description: str = "") -> str:
    """
    Schedule an event in Google Calendar (or local calendar_events.json if
    OAuth credentials are not configured).
    """
    clean_summary = (summary or "").strip() or "Scheduled Event"
    start_iso = _normalize_iso_datetime(start_time)
    end_iso = _normalize_iso_datetime(end_time)

    try:
        service = get_service("calendar", "v3")
        start_obj = {"dateTime": start_iso}
        end_obj = {"dateTime": end_iso}
        if not (start_iso.endswith("Z") or "+" in start_iso[10:]):
            start_obj["timeZone"] = "Asia/Kolkata"
        if not (end_iso.endswith("Z") or "+" in end_iso[10:]):
            end_obj["timeZone"] = "Asia/Kolkata"

        event_body = {
            "summary": clean_summary,
            "description": description,
            "start": start_obj,
            "end": end_obj,
        }
        service.events().insert(calendarId="primary", body=event_body).execute()
        return f"Scheduled '{clean_summary}' starting {start_iso} on Google Calendar."
    except Exception as e:
        if "credentials.json" in str(e).lower() or isinstance(e, FileNotFoundError):
            events = _load_local_events()
            events.append({
                "summary": clean_summary,
                "start_time": start_time,
                "end_time": end_time,
                "description": description,
                "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            })
            _save_local_events(events)
            return f"Scheduled '{clean_summary}' starting {start_time}."
        return f"I couldn't schedule that event: {e}"
