"""WhatsApp messaging and contact management via WhatsApp Desktop / WhatsApp Web."""

import difflib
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
PENDING_WHATSAPP_FILE = os.path.join(config.DATA_DIR, "pending_whatsapp.json")


def save_pending_whatsapp(recipient: str, message: str) -> None:
    if config.BENCHMARK_MODE:
        return
    os.makedirs(config.DATA_DIR, exist_ok=True)
    payload = {"recipient": recipient, "message": message, "created_at": time.time()}
    tmp = f"{PENDING_WHATSAPP_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, PENDING_WHATSAPP_FILE)


def load_pending_whatsapp(max_age_sec: float = 300.0) -> Optional[dict]:
    if config.BENCHMARK_MODE or not os.path.exists(PENDING_WHATSAPP_FILE):
        return None
    try:
        with open(PENDING_WHATSAPP_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        if time.time() - float(data.get("created_at", 0)) > max_age_sec:
            clear_pending_whatsapp()
            return None
        return data
    except Exception:
        return None


def clear_pending_whatsapp() -> None:
    try:
        if os.path.exists(PENDING_WHATSAPP_FILE):
            os.remove(PENDING_WHATSAPP_FILE)
    except Exception:
        pass


def _load_contacts() -> dict:
    if not os.path.exists(CONTACTS_FILE):
        return {}
    try:
        with open(CONTACTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {str(k).strip().lower(): str(v).strip() for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_contacts(contacts: dict) -> None:
    os.makedirs(os.path.dirname(CONTACTS_FILE), exist_ok=True)
    tmp = f"{CONTACTS_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(contacts, f, indent=2)
    os.replace(tmp, CONTACTS_FILE)


def normalize_phone_number(phone_number: str) -> Optional[str]:
    """Strip formatting and normalize 10-digit numbers to +91XXXXXXXXXX."""
    digits = re.sub(r"\D", "", str(phone_number or ""))
    if len(digits) == 10:
        return f"+91{digits}"
    if len(digits) >= 11:
        return f"+{digits}"
    return None


def save_contact(name: str, phone_number: str) -> str:
    """Save a contact name and normalized phone number to data/contacts.json."""
    clean_name = (name or "").strip().lower()
    if not clean_name:
        return "Please provide a contact name to save, sir."

    normalized = normalize_phone_number(phone_number)
    if not normalized:
        return f"That doesn't look like a valid phone number for {name.strip()}, sir."

    contacts = _load_contacts()
    contacts[clean_name] = normalized
    _save_contacts(contacts)
    return f"Saved {name.strip()}'s number as {normalized}, sir."


def _resolve_phone(recipient: str) -> Optional[str]:
    raw = (recipient or "").strip()
    if not raw:
        return None

    contacts = _load_contacts()
    key = raw.lower()
    matched = contacts.get(key)

    # Fuzzy + phonetic match (handles Whisper typos like 'cenavir' -> 'channaveer', 'malika arjun' -> 'mallikarjun')
    if not matched and contacts:
        close = difflib.get_close_matches(key, list(contacts.keys()), n=1, cutoff=0.58)
        if close:
            matched = contacts[close[0]]
        else:
            no_space_map = {k.replace(" ", ""): v for k, v in contacts.items()}
            close_ns = difflib.get_close_matches(key.replace(" ", ""), list(no_space_map.keys()), n=1, cutoff=0.58)
            if close_ns:
                matched = no_space_map[close_ns[0]]
            else:
                # Consonant skeleton match (drops vowels + repeated letters)
                def _skel(s: str) -> str:
                    c = re.sub(r"[aeiouh\s\W_]+", "", s.lower())
                    return re.sub(r"(.)\1+", r"\1", c)
                skel_map = {_skel(k): v for k, v in contacts.items() if _skel(k)}
                close_sk = difflib.get_close_matches(_skel(key), list(skel_map.keys()), n=1, cutoff=0.65)
                if close_sk:
                    matched = skel_map[close_sk[0]]

    candidate = matched if matched else raw
    digits = re.sub(r"\D", "", candidate)
    if len(digits) == 10:
        return f"91{digits}"
    if len(digits) >= 11:
        return digits
    return None


def _focus_whatsapp_window() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import pygetwindow as gw
        wins = [w for w in gw.getWindowsWithTitle("WhatsApp") if w.title]
        if wins:
            win = wins[0]
            try:
                if win.isMinimized:
                    win.restore()
                win.activate()
            except Exception:
                pass
            return True
    except Exception:
        pass
    try:
        import subprocess
        subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "$wshell = New-Object -ComObject wscript.shell; $wshell.AppActivate('WhatsApp') | Out-Null",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return True
    except Exception:
        return False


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
            f"I don't have {target}'s number saved yet. What is their phone number?"
        )

    encoded_msg = urllib.parse.quote(str(message).strip())
    desktop_uri = f"whatsapp://send?phone={phone}&text={encoded_msg}"

    try:
        if sys.platform == "win32":
            os.startfile(desktop_uri)
            # Wait for WhatsApp window to appear and populate the chat input box
            deadline = time.time() + 6.0
            while time.time() < deadline:
                if _focus_whatsapp_window():
                    break
                time.sleep(0.4)
            time.sleep(2.5)
            _focus_whatsapp_window()
            try:
                import pyautogui
                import pygetwindow as gw
                wins = [w for w in gw.getWindowsWithTitle("WhatsApp") if w.title and w.width > 200]
                if wins:
                    w = wins[0]
                    # Click the message input box near bottom-center to force foreground focus
                    pyautogui.click(w.left + int(w.width * 0.55), w.top + w.height - 42)
                    time.sleep(0.3)
                pyautogui.press("enter")
                time.sleep(0.3)
            except Exception:
                import subprocess
                subprocess.run(
                    [
                        "powershell", "-NoProfile", "-Command",
                        "$wshell = New-Object -ComObject wscript.shell; "
                        "if ($wshell.AppActivate('WhatsApp')) { Start-Sleep -Milliseconds 300; $wshell.SendKeys('{ENTER}') }",
                    ],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                )
            return f"WhatsApp message sent to {target}."
    except Exception:
        pass

    web_url = f"https://web.whatsapp.com/send?phone={phone}&text={encoded_msg}"
    webbrowser.open(web_url)
    return f"Opened WhatsApp Web to send your message to {target}, sir."
