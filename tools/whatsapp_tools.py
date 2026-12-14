"""WhatsApp messaging tool via WhatsApp Desktop protocol / WhatsApp Web."""

import json
import os
import re
import sys
import time
import urllib.parse
import webbrowser
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

CONTACTS_FILE = os.path.join(config.DATA_DIR, "contacts.json")


def _load_contacts() -> dict:
    if not os.path.exists(CONTACTS_FILE):
        return {}
    try:
        with open(CONTACTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {str(k).strip().lower(): str(v).strip() for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def _resolve_phone(recipient: str) -> Optional[str]:
    raw = (recipient or "").strip()
    if not raw:
        return None

    contacts = _load_contacts()
    matched = contacts.get(raw.lower())
    candidate = matched if matched else raw

    digits = re.sub(r"\D", "", candidate)
    if len(digits) == 10:
        return f"91{digits}"
    if len(digits) >= 11:
        return digits
    return None


def send_whatsapp_message(message: str, contact: Optional[str] = None, recipient: Optional[str] = None, **kwargs) -> str:
    """Send a WhatsApp message via WhatsApp Desktop (whatsapp://) with WhatsApp Web fallback."""
    target = (contact or recipient or "").strip()
    if not target:
        return "Please specify a recipient for the WhatsApp message, sir."
    if not message or not str(message).strip():
        return "Please specify the message text to send, sir."

    phone = _resolve_phone(target)
    if not phone:
        return (
            f"I don't have a phone number saved for {target}. "
            f"Please add them to data/contacts.json or give me their phone number, sir."
        )

    encoded_msg = urllib.parse.quote(str(message).strip())
    desktop_uri = f"whatsapp://send?phone={phone}&text={encoded_msg}"

    try:
        if sys.platform == "win32":
            os.startfile(desktop_uri)
            time.sleep(2.5)
            try:
                import pyautogui
                pyautogui.press("enter")
            except Exception:
                pass
            return f"WhatsApp message sent to {target}."
    except Exception:
        pass

    web_url = f"https://web.whatsapp.com/send?phone={phone}&text={encoded_msg}"
    webbrowser.open(web_url)
    return f"Opened WhatsApp Web to send your message to {target}, sir."
