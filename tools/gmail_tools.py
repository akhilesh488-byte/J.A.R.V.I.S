"""
Gmail tools. Reading is straightforward; sending mail on your behalf
is a bigger trust step, so create_email_draft() creates a draft in
your Gmail account for you to review and send yourself rather than
sending automatically. If you decide later you want Jarvis to send
directly, that's a one-line change (users().drafts().send instead of
.create) — deliberately not wired that way by default.
"""

import base64
import difflib
import json
import re
import sys
import os
from email.mime.text import MIMEText

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from tools.google_auth import get_service

EMAIL_CONTACTS_FILE = os.path.join(config.DATA_DIR, "email_contacts.json")


def _load_email_contacts() -> dict:
    if not os.path.exists(EMAIL_CONTACTS_FILE):
        return {}
    try:
        with open(EMAIL_CONTACTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {str(k).strip().lower(): str(v).strip() for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def _resolve_email(to_str: str) -> str:
    raw = (to_str or "").strip()
    if not raw:
        return ""

    # Already a valid-looking email address
    if "@" in raw and "." in raw.split("@", 1)[-1]:
        return raw.replace(" ", "")

    # Normalize spoken email patterns (e.g. 'mallikarjun px at gmail dot com')
    spoken = raw.lower()
    spoken = re.sub(r"\s+(?:at the rate|at)\s+", "@", spoken)
    spoken = re.sub(r"\s+dot\s+", ".", spoken)
    spoken = spoken.replace(" ", "")
    if "@" in spoken and "." in spoken.split("@", 1)[-1]:
        return spoken

    # Lookup in data/email_contacts.json (exact, fuzzy, consonant-skeleton)
    contacts = _load_email_contacts()
    key = raw.lower()
    if key in contacts:
        return contacts[key]
    if contacts:
        close = difflib.get_close_matches(key, list(contacts.keys()), n=1, cutoff=0.55)
        if close:
            return contacts[close[0]]

        def _skel(s: str) -> str:
            c = re.sub(r"[aeiouh\s\W_]+", "", s.lower())
            return re.sub(r"(.)\1+", r"\1", c)

        skel_map = {_skel(k): v for k, v in contacts.items() if _skel(k)}
        # Also test first word (e.g. 'Malikarjan PX at the rate' -> 'malikarjan')
        first_word = re.split(r"\s+", key)[0]
        for probe in (key, first_word):
            close_sk = difflib.get_close_matches(_skel(probe), list(skel_map.keys()), n=1, cutoff=0.65)
            if close_sk:
                return skel_map[close_sk[0]]

    return raw


def list_recent_emails(count: int = 5) -> str:
    try:
        limit = max(1, min(20, int(count))) if count is not None else 5
        service = get_service("gmail", "v1")
        results = service.users().messages().list(userId="me", maxResults=limit).execute()
        messages = results.get("messages", [])

        if not messages:
            return "You have no recent emails."

        summaries = []
        for msg in messages:
            detail = (
                service.users()
                .messages()
                .get(userId="me", id=msg["id"], format="metadata", metadataHeaders=["From", "Subject"])
                .execute()
            )
            headers_list = detail.get("payload", {}).get("headers", [])
            headers = {h.get("name", ""): h.get("value", "") for h in headers_list}
            sender = headers.get("From", "Unknown sender")
            subject = headers.get("Subject", "(no subject)")
            summaries.append(f"From {sender}: {subject}")

        return "Your recent emails: " + "; ".join(summaries)
    except Exception as e:
        return f"Unable to check emails right now: {e}"


def create_email_draft(to: str, subject: str, body: str) -> str:
    try:
        resolved_to = _resolve_email(to)
        if "@" not in resolved_to or "." not in resolved_to.split("@", 1)[-1]:
            return (
                f"I don't have a valid email address for '{to}' yet, sir. "
                f"Please add it to data/email_contacts.json or spell out the full email address."
            )

        service = get_service("gmail", "v1")

        message = MIMEText(body)
        message["to"] = resolved_to
        message["subject"] = subject
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

        service.users().drafts().create(userId="me", body={"message": {"raw": raw}}).execute()
        return f"Drafted an email to {resolved_to} with subject '{subject}'. It's saved in your Drafts folder."
    except Exception as e:
        return f"Unable to create email draft: {e}"
