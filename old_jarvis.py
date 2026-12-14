""" multilingual
╔══════════════════════════════════════════════════════════════════╗
║                      J.A.R.V.I.S  v3.1                          ║
║         Just A Rather Very Intelligent System                    ║
║         College Project — Voice + Face Recognition Assistant     ║
║         Powered by Sarvam AI (Brain + Voice)                     ║
╚══════════════════════════════════════════════════════════════════╝

INSTALL (run once):
    pip install opencv-python deepface SpeechRecognition
    pip install pyaudio pyautogui tf-keras tensorflow requests sarvamai
    pip install sounddevice scipy

    PyAudio trouble?
      Windows : pip install pipwin && pipwin install pyaudio
      Linux   : sudo apt install portaudio19-dev && pip install pyaudio
      Mac     : brew install portaudio && pip install pyaudio

SETUP:
    1. Get a FREE Sarvam AI key → https://dashboard.sarvam.ai/
    2. export SARVAM_API_KEY=your_key
    3. python jarvis.py

HOW TO ADD PEOPLE FOR FACE RECOGNITION:
    Create a  faces/  folder next to jarvis.py.
    Inside it, one sub-folder per person named after them:

        faces/
            Akhil/
                photo1.jpg
            Priya/
                priya.jpg

SARVAM VOICES:
    Female : anushka, manisha, vidya, arya, maya
    Male   : abhilash, karun, hitesh, shubh, arnav
"""

# ──────────────────────────────────────────────────────────────────
#  STANDARD LIBRARY
# ──────────────────────────────────────────────────────────────────
import cv2
import threading
import speech_recognition as sr
import pyautogui
import webbrowser
import subprocess
import os
import sys
import re
import time
import logging
import datetime
import platform
import urllib.parse
import base64
import tempfile
import queue
import json
from collections import deque
from typing import Optional

# ──────────────────────────────────────────────────────────────────
#  THIRD-PARTY  (graceful import guards)
# ──────────────────────────────────────────────────────────────────
try:
    import requests as _requests
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False
    print("[WARN] requests not installed — pip install requests")

try:
    import sounddevice as sd
    import numpy as np
    import scipy.io.wavfile as wavfile
    _SOUNDDEVICE_AVAILABLE = True
except ImportError:
    _SOUNDDEVICE_AVAILABLE = False
    print("[WARN] sounddevice/scipy not installed — using fallback audio player.")
    print("       Run: pip install sounddevice scipy")

try:
    from deepface import DeepFace
    _DEEPFACE_AVAILABLE = True
except ImportError:
    _DEEPFACE_AVAILABLE = False
    print("[WARN] deepface not installed — emotion detection disabled.")

# ──────────────────────────────────────────────────────────────────
#  CONFIGURATION  ← Edit only this block
# ──────────────────────────────────────────────────────────────────
SARVAM_API_KEY   = os.environ.get("SARVAM_API_KEY", "")

# AI Brain
SARVAM_LLM_MODEL = "sarvam-m"

# Voice / TTS
SARVAM_SPEAKER   = "aditya"       # Male: shubh, arnav, abhilash, karun, hitesh
                                  # Female: anushka, manisha, vidya, arya, maya
SARVAM_LANGUAGE  = "en-IN"       # Default; auto-overridden per utterance
SARVAM_TTS_MODEL = "bulbul:v3"
SARVAM_TTS_PACE  = 1

# General
WAKE_WORD        = "jarvis"
CAMERA_INDEX     = 0
FACE_FORGET_AFTER = 5            # seconds after ALL faces gone before greeted list resets
EMOTION_ENABLED  = True
LOG_TO_FILE      = False

# Self-hearing prevention: extra silence (seconds) after speaking before mic reopens
POST_SPEECH_MUTE_BUFFER = 0.6


# ══════════════════════════════════════════════════════════════════
#  LANGUAGE DETECTION  (Kannada / Hindi / English)
# ══════════════════════════════════════════════════════════════════

# Sarvam language codes
_LANG_EN = "en-IN"
_LANG_HI = "hi-IN"
_LANG_KN = "kn-IN"

# Kannada Unicode block: U+0C80–U+0CFF
_RE_KANNADA = re.compile(r"[\u0C80-\u0CFF]")
# Devanagari (Hindi): U+0900–U+097F
_RE_DEVANAGARI = re.compile(r"[\u0900-\u097F]")

# Common Kannada romanised trigger words (typed/spoken in Latin script)
_KANNADA_ROMAN = {
    "nimage", "naanu", "nanu", "yaaru", "yenu", "hೇge", "hegide", "hegidira",
    "nanna", "nimma", "avaru", "illi", "enu", "beku", "beda", "hೇLi", "heli",
    "chennagide", "sigutta", "gottilla", "thumba", "ondു", "ondu", "eradu",
    "mूru", "mooru", "naalige", "dinada", "samaya", "eshtu", "yaavaga",
}

# Common Hindi romanised trigger words
_HINDI_ROMAN = {
    "kya", "kaisa", "kaise", "kab", "kahan", "kyun", "kyunki", "aap", "tum",
    "mujhe", "mera", "tumhara", "apka", "haan", "nahi", "theek", "achha",
    "batao", "bolo", "suno", "dekho", "karo", "jarvis", "samay", "kitna",
    "kitne", "abhi", "kal", "aaj", "hua", "hai", "hain", "tha", "the",
    "chahiye", "chahiye", "kuch", "koi", "sab", "bahut", "thoda",
}


def detect_language(text: str) -> str:
    """
    Return Sarvam language code based on script or romanised keywords.
    Priority: Kannada script > Devanagari script > romanised keywords > English default.
    """
    if _RE_KANNADA.search(text):
        return _LANG_KN
    if _RE_DEVANAGARI.search(text):
        return _LANG_HI
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    kn_hits = len(words & _KANNADA_ROMAN)
    hi_hits = len(words & _HINDI_ROMAN)
    if kn_hits > hi_hits and kn_hits >= 1:
        return _LANG_KN
    if hi_hits > kn_hits and hi_hits >= 1:
        return _LANG_HI
    return _LANG_EN


# ══════════════════════════════════════════════════════════════════
#  SECTION 1 — TERMINAL COLOURS & LOGGING
# ══════════════════════════════════════════════════════════════════

class C:
    """ANSI colour codes."""
    _ON    = sys.stdout.isatty() or platform.system() == "Windows"
    RESET  = "\033[0m"   if _ON else ""
    BOLD   = "\033[1m"   if _ON else ""
    BLUE   = "\033[94m"  if _ON else ""
    GREEN  = "\033[92m"  if _ON else ""
    YELLOW = "\033[93m"  if _ON else ""
    RED    = "\033[91m"  if _ON else ""
    CYAN   = "\033[96m"  if _ON else ""
    PURPLE = "\033[95m"  if _ON else ""
    WHITE  = "\033[97m"  if _ON else ""
    GREY   = "\033[90m"  if _ON else ""


def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def print_jarvis(msg: str) -> None:
    print(f"{C.GREY}[{_ts()}]{C.RESET} {C.BLUE}{C.BOLD}[JARVIS]{C.RESET}  {C.WHITE}{msg}{C.RESET}")
    if LOG_TO_FILE:
        logging.info("[JARVIS] %s", msg)

def print_user(msg: str) -> None:
    print(f'{C.GREY}[{_ts()}]{C.RESET} {C.GREEN}{C.BOLD}[YOU]   {C.RESET}  {C.GREEN}"{msg}"{C.RESET}')
    if LOG_TO_FILE:
        logging.info("[YOU] %s", msg)

def print_status(msg: str) -> None:
    print(f"{C.GREY}[{_ts()}]{C.RESET} {C.YELLOW}{C.BOLD}[STATUS]{C.RESET}  {C.YELLOW}{msg}{C.RESET}")

def print_face(msg: str) -> None:
    print(f"{C.GREY}[{_ts()}]{C.RESET} {C.PURPLE}{C.BOLD}[FACE]  {C.RESET}  {C.PURPLE}{msg}{C.RESET}")

def print_error(msg: str) -> None:
    print(f"{C.GREY}[{_ts()}]{C.RESET} {C.RED}{C.BOLD}[ERROR] {C.RESET}  {C.RED}{msg}{C.RESET}")
    if LOG_TO_FILE:
        logging.error("[ERROR] %s", msg)

def print_header() -> None:
    ww = WAKE_WORD.upper()
    print(f"""
{C.CYAN}{C.BOLD}
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║          J . A . R . V . I . S    v3.1   is online              ║
║          Powered by  Sarvam AI  🇮🇳                              ║
║                                                                  ║
║   Wake word : {ww:<10}  │  Press  Q  on camera to quit      ║
╚══════════════════════════════════════════════════════════════════╝
{C.RESET}""")


def _setup_logging() -> None:
    if LOG_TO_FILE:
        logging.basicConfig(
            filename="jarvis.log",
            level=logging.INFO,
            format="%(asctime)s  %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


# ══════════════════════════════════════════════════════════════════
#  SECTION 2 — SPEAKER  (Sarvam Bulbul v3 TTS)
#
#  FIX: is_speaking flag + post-speech mute buffer prevent JARVIS
#       from hearing and reacting to its own voice.
# ══════════════════════════════════════════════════════════════════

class Speaker:
    """
    Thread-safe TTS using Sarvam AI's Bulbul v3 model.

    Each say() call detects the language of the text and passes the
    correct language code to the TTS API, enabling seamless switching
    between English (en-IN), Hindi (hi-IN), and Kannada (kn-IN).

    is_speaking flag prevents JARVIS from hearing its own voice.
    """

    _SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

    def __init__(self) -> None:
        # Queue items are (text, lang_code) tuples; None signals shutdown
        self._queue: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self.is_speaking: bool = False
        self._thread = threading.Thread(target=self._worker, daemon=True, name="TTS-worker")
        self._thread.start()
        self._api_ready = _REQUESTS_AVAILABLE and bool(SARVAM_API_KEY)
        if not self._api_ready:
            print_error("SARVAM_API_KEY not set! Run: export SARVAM_API_KEY=your_key")

    # ── internal helpers ──────────────────────────────────────────

    def _call_sarvam_tts(self, text: str, lang: str) -> Optional[bytes]:
        """Call Sarvam Bulbul v3 TTS API with given language; return WAV bytes or None."""
        if not self._api_ready:
            return None

        chunks  = self._split_text(text, max_chars=500)
        all_wav = b""

        for chunk in chunks:
            payload = {
                "inputs":               [chunk],
                "target_language_code": lang,
                "speaker":              SARVAM_SPEAKER,
                "model":                SARVAM_TTS_MODEL,
                "pace":                 SARVAM_TTS_PACE,
            }
            headers = {
                "api-subscription-key": SARVAM_API_KEY,
                "Content-Type":         "application/json",
            }
            try:
                resp = _requests.post(
                    self._SARVAM_TTS_URL, json=payload,
                    headers=headers, timeout=15,
                )
                resp.raise_for_status()
                audio_b64 = resp.json()["audios"][0]
                all_wav  += base64.b64decode(audio_b64)
            except Exception as exc:
                try:
                    err = exc.response.json() if hasattr(exc, "response") else str(exc)
                except Exception:
                    err = str(exc)
                print_error(f"Sarvam TTS error: {err}")
                return None

        return all_wav or None

    @staticmethod
    def _split_text(text: str, max_chars: int = 500) -> list:
        if len(text) <= max_chars:
            return [text]
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks, current = [], ""
        for s in sentences:
            if len(current) + len(s) + 1 <= max_chars:
                current = (current + " " + s).strip()
            else:
                if current:
                    chunks.append(current)
                current = s
        if current:
            chunks.append(current)
        return chunks or [text[:max_chars]]

    def _play_wav_bytes(self, wav_bytes: bytes) -> None:
        """Play WAV bytes; try sounddevice first, fall back to OS player."""
        if _SOUNDDEVICE_AVAILABLE:
            try:
                import io
                rate, data = wavfile.read(io.BytesIO(wav_bytes))
                if data.dtype != np.float32:
                    data = data.astype(np.float32) / np.iinfo(data.dtype).max
                # Pad with 0.4 s silence so hardware buffer fully drains
                silence_frames = int(rate * 0.4)
                silence = (
                    np.zeros(silence_frames, dtype=np.float32)
                    if data.ndim == 1
                    else np.zeros((silence_frames, data.shape[1]), dtype=np.float32)
                )
                sd.play(np.concatenate([data, silence]), samplerate=rate)
                sd.wait()
                return
            except Exception as exc:
                print_error(f"sounddevice playback failed: {exc} — trying fallback.")

        # OS fallback
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(wav_bytes)
                tmp = f.name
            if platform.system() == "Windows":
                os.startfile(tmp); time.sleep(3)
            elif platform.system() == "Darwin":
                subprocess.call(["afplay", tmp])
            else:
                subprocess.call(["aplay", tmp])
            os.unlink(tmp)
        except Exception as exc:
            print_error(f"Audio fallback failed: {exc}")

    def _worker(self) -> None:
        """Consume speech queue one item at a time."""
        while True:
            item = self._queue.get()
            if item is None:
                break
            text, lang = item
            try:
                wav_bytes = self._call_sarvam_tts(text, lang)
                if wav_bytes:
                    self.is_speaking = True
                    try:
                        self._play_wav_bytes(wav_bytes)
                    finally:
                        time.sleep(POST_SPEECH_MUTE_BUFFER)
                        self.is_speaking = False
                else:
                    print_error(f"[NO AUDIO] {text}")
            except Exception as exc:
                self.is_speaking = False
                print_error(f"Speaker worker error: {exc}")
            finally:
                self._queue.task_done()

    # ── public API ────────────────────────────────────────────────

    def say(self, text: str, *, lang: Optional[str] = None, block: bool = False) -> None:
        """
        Speak text. If lang is not given, auto-detects from the text itself.
        Pass lang=_LANG_EN / _LANG_HI / _LANG_KN to force a language.
        """
        resolved_lang = lang or detect_language(text)
        print_jarvis(f"[{resolved_lang}] {text}")
        self._queue.put((text, resolved_lang))
        if block:
            self._queue.join()

    def stop(self) -> None:
        self._queue.put(None)


# ══════════════════════════════════════════════════════════════════
#  SECTION 3 — SARVAM AI BRAIN
# ══════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = (
    "You are JARVIS, a witty and helpful AI assistant built for a college project. "
    "Keep answers short (2-3 sentences) unless the user explicitly asks for detail. "
    "Never mention that you are built on Sarvam or that you are a language model. "
    "Respond in plain spoken text with no markdown, asterisks, or bullet points. "
    "IMPORTANT: Always reply in the SAME language the user spoke in. "
    "If the user speaks in Hindi, reply in Hindi. "
    "If the user speaks in Kannada, reply in Kannada. "
    "If the user speaks in English, reply in English. "
    "Do not mix languages in a single reply unless the user does so first."
)


class SarvamBrain:
    """
    AI brain powered by Sarvam-M (OpenAI-compatible endpoint).
    Maintains conversation history (last 20 turns) with auto-retry.
    Returns both the reply text and the detected language code so the
    Speaker can use the correct TTS voice automatically.
    """

    _SARVAM_CHAT_URL = "https://api.sarvam.ai/v1/chat/completions"
    MAX_HISTORY      = 20

    def __init__(self) -> None:
        self._history: list[dict] = []
        self._ready = _REQUESTS_AVAILABLE and bool(SARVAM_API_KEY)
        if self._ready:
            print_status(f"Sarvam AI brain loaded ✓  (model: {SARVAM_LLM_MODEL})")
        else:
            print_error("SARVAM_API_KEY not set — AI answers disabled.")

    def ask(self, prompt: str, *, retries: int = 2) -> tuple:
        """
        Returns (reply_text, lang_code).
        lang_code is detected from the prompt so the caller can pass it to speaker.say().
        """
        lang = detect_language(prompt)

        if not self._ready:
            return "My AI brain isn't configured. Please add the Sarvam API key.", lang

        self._history.append({"role": "user", "content": prompt})
        self._trim_history()

        messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + self._history
        headers  = {
            "Authorization": f"Bearer {SARVAM_API_KEY}",
            "Content-Type":  "application/json",
        }
        payload  = {
            "model":      SARVAM_LLM_MODEL,
            "messages":   messages,
            "max_tokens": 300,
        }

        for attempt in range(retries + 1):
            try:
                print_status(f"Thinking… (lang: {lang})")
                resp  = _requests.post(self._SARVAM_CHAT_URL, json=payload,
                                       headers=headers, timeout=20)
                resp.raise_for_status()
                reply = resp.json()["choices"][0]["message"]["content"].strip()
                reply = re.sub(r"[*_`#]+", "", reply).strip()
                self._history.append({"role": "assistant", "content": reply})
                # Detect language of the actual reply (model may switch scripts)
                reply_lang = detect_language(reply)
                return reply, reply_lang
            except Exception as exc:
                print_error(f"Sarvam Brain attempt {attempt + 1} failed: {exc}")
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))

        self._history.pop()
        return "Sorry, I couldn't reach my AI brain right now. Please try again.", _LANG_EN

    def reset_history(self) -> None:
        self._history.clear()
        print_status("Conversation history cleared.")

    def _trim_history(self) -> None:
        if len(self._history) > self.MAX_HISTORY:
            self._history = self._history[-self.MAX_HISTORY:]


# ══════════════════════════════════════════════════════════════════
#  SECTION 4 — FACE RECOGNITION & GREETING
# ══════════════════════════════════════════════════════════════════

FACES_FOLDER   = "faces"
_UNKNOWN_LABEL = "Unknown"


class FaceModule:
    """
    Greeting logic:
      • Known person enters  → greet once
      • Same person stays    → silent
      • Person leaves        → reset after FACE_FORGET_AFTER seconds
      • Person returns       → greet once again
      • Unknown person       → completely silent
    """

    _RECOG_EVERY_N   = 25
    _EMOTION_EVERY_N = 30

    def __init__(self, speaker: "Speaker") -> None:
        self.speaker               = speaker
        self.running               = False
        self._face_count           = 0
        self._count_lock           = threading.Lock()
        self._frame_no             = 0
        self._known_db: dict       = {}
        self._recog_cache: list    = []
        self._recog_busy           = False
        self._emotions_cache: list = []
        self._last_n_counts: deque = deque(maxlen=8)

        # Greeting state
        self._greeted_identities: set = set()
        self._last_face_seen_at: float = 0.0

        self._load_known_faces()

        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            print_error(f"Camera {CAMERA_INDEX} could not be opened. Face module disabled.")
            return

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="FaceModule")
        self._thread.start()
        print_status("Face recognition module started ✓")

    # ── public ────────────────────────────────────────────────────

    @property
    def face_count(self) -> int:
        with self._count_lock:
            return self._face_count

    def stop(self) -> None:
        self.running = False

    # ── face database ─────────────────────────────────────────────

    def _load_known_faces(self) -> None:
        faces_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), FACES_FOLDER)
        print(f"DEBUG: Looking for faces in: {faces_root}")
        print(f"DEBUG: Exists: {os.path.isdir(faces_root)}")
        if not os.path.isdir(faces_root):
            print_error(f"'{FACES_FOLDER}/' folder NOT found. Create it and add sub-folders.")
            return
        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        loaded   = 0
        for name in sorted(os.listdir(faces_root)):
            person_dir = os.path.join(faces_root, name)
            if not os.path.isdir(person_dir):
                continue
            images = [
                os.path.join(person_dir, f)
                for f in os.listdir(person_dir)
                if os.path.splitext(f)[1].lower() in img_exts
            ]
            if not images:
                continue
            self._known_db[name] = images
            loaded += 1
            print_status(f"  Loaded '{name}'  ({len(images)} photo(s))")
        if loaded:
            print_status(f"Face database ready — {loaded} person(s) registered.")

    # ── detection ─────────────────────────────────────────────────

    def _detect_faces(self, gray) -> list:
        hits = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(55, 55), flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return list(hits) if len(hits) > 0 else []

    # ── recognition ───────────────────────────────────────────────

    def _identify_crop(self, crop) -> str:
        """
        Identify a face crop with STRICT thresholds to prevent false positives.
        Returns the person's name or _UNKNOWN_LABEL if no confident match.
        
        FIX #2: Changed from 0.40 threshold (77% similarity) to 0.25 (87% similarity)
        to prevent misidentifying other people as known persons.
        """
        best_name = _UNKNOWN_LABEL
        best_dist = float("inf")
        
        # STRICT thresholds to avoid misidentification
        DISTANCE_THRESHOLD = 0.25  # Changed from 0.40 (much stricter)
        
        # For each known person in database
        for person_name, img_paths in self._known_db.items():
            person_best_dist = float("inf")
            
            # Find the best match distance for this person
            for ref_path in img_paths:
                try:
                    result = DeepFace.verify(
                        img1_path=crop, img2_path=ref_path,
                        model_name="ArcFace",
                        enforce_detection=False, silent=True,
                        distance_metric="cosine",
                    )
                    dist = result.get("distance", 1.0)
                    
                    # Track best distance for THIS person across all their photos
                    if dist < person_best_dist:
                        person_best_dist = dist
                        
                except Exception:
                    continue
            
            # Only consider if this person is better AND below threshold
            if person_best_dist < DISTANCE_THRESHOLD and person_best_dist < best_dist:
                best_dist = person_best_dist
                best_name = person_name
        
        # Final check: require very high confidence
        if best_dist > DISTANCE_THRESHOLD:
            return _UNKNOWN_LABEL
        
        return best_name

    def _recognise_faces_worker(self, frame, faces: list) -> None:
        if not _DEEPFACE_AVAILABLE or not self._known_db:
            self._recog_cache = [_UNKNOWN_LABEL] * len(faces)
            self._recog_busy  = False
            return
        names = []
        for (x, y, w, h) in faces:
            names.append(self._identify_crop(frame[y: y + h, x: x + w]))
        self._recog_cache = names
        self._recog_busy  = False

    def _trigger_recognition(self, frame, faces: list) -> None:
        if self._recog_busy or not faces:
            return
        self._recog_busy = True
        threading.Thread(
            target=self._recognise_faces_worker,
            args=(frame.copy(), faces), daemon=True,
        ).start()

    # ── emotion ───────────────────────────────────────────────────

    def _emotion_worker(self, frame, faces: list) -> None:
        if not _DEEPFACE_AVAILABLE or not EMOTION_ENABLED:
            self._emotions_cache = ["neutral"] * len(faces)
            return
        emotions = []
        for (x, y, w, h) in faces:
            try:
                result = DeepFace.analyze(
                    frame[y: y + h, x: x + w],
                    actions=["emotion"], enforce_detection=False, silent=True,
                )
                emotions.append(result[0]["dominant_emotion"] if result else "neutral")
            except Exception:
                emotions.append("neutral")
        self._emotions_cache = emotions

    def _trigger_emotion(self, frame, faces: list) -> None:
        threading.Thread(
            target=self._emotion_worker,
            args=(frame.copy(), faces), daemon=True,
        ).start()

    # ── greeting ──────────────────────────────────────────────────

    @staticmethod
    def _time_greeting() -> str:
        h = datetime.datetime.now().hour
        if h < 12:  return "Good morning"
        if h < 17:  return "Good afternoon"
        return "Good evening"

    def _build_greeting(self, name: str) -> str:
        tg          = self._time_greeting()
        emotion_tag = ""
        if self._emotions_cache:
            happy = sum(1 for e in self._emotions_cache if e in ("happy", "surprise"))
            sad   = sum(1 for e in self._emotions_cache if e in ("sad", "fear", "disgust"))
            if happy > sad:   emotion_tag = " You seem to be in a great mood!"
            elif sad > happy: emotion_tag = " Hope your day gets better!"
        return (
            f"{tg} {name}! Welcome back.{emotion_tag} "
            f"Welcome to the Artificial Intelligence and Machine Learning department "
            f"of P.D.A. Engineering College."
        )

    # ── overlay ───────────────────────────────────────────────────

    def _draw_overlay(self, frame, faces: list, names: list) -> None:
        count = len(faces)
        for i, (x, y, w, h) in enumerate(faces):
            name   = names[i] if i < len(names) else "…"
            colour = (0, 255, 100) if name != _UNKNOWN_LABEL else (100, 100, 100)
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            (lw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            tag_y = y + h + 22
            cv2.rectangle(frame, (x, y + h + 2), (x + lw + 8, tag_y + 4), colour, -1)
            cv2.putText(frame, name, (x + 4, tag_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        bar = f"  Faces: {count}   |   Say '{WAKE_WORD.upper()}' to activate  "
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(frame, bar, (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 255), 2)
        col = (0, 200, 80) if count > 0 else (60, 60, 60)
        cv2.circle(frame, (frame.shape[1] - 26, 18), 15, col, -1)
        cv2.putText(frame, str(count), (frame.shape[1] - 33, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Press Q to quit", (8, frame.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1)

    def _smoothed_count(self, raw: int) -> int:
        self._last_n_counts.append(raw)
        return round(sum(self._last_n_counts) / len(self._last_n_counts))

    # ── main loop ─────────────────────────────────────────────────

    def _loop(self) -> None:
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print_error("Camera read failed — retrying.")
                time.sleep(1.0)
                continue

            self._frame_no += 1
            now   = time.time()
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._detect_faces(gray)
            count = self._smoothed_count(len(faces))

            with self._count_lock:
                self._face_count = count

            if count > 0:
                self._last_face_seen_at = now

                if self._frame_no % self._RECOG_EVERY_N == 0:
                    self._trigger_recognition(frame, faces)
                if self._frame_no % self._EMOTION_EVERY_N == 0:
                    self._trigger_emotion(frame, faces)

                names = list(self._recog_cache[:len(faces)])
                while len(names) < len(faces):
                    names.append(_UNKNOWN_LABEL)

                for identity in names:
                    if identity == _UNKNOWN_LABEL:
                        continue
                    if identity not in self._greeted_identities:
                        self._greeted_identities.add(identity)
                        msg = self._build_greeting(identity)
                        print_face(f"Greeting → '{identity}'")
                        threading.Thread(
                            target=self.speaker.say, args=(msg,), daemon=True
                        ).start()
            else:
                names = []
                if (self._last_face_seen_at > 0 and
                        now - self._last_face_seen_at >= FACE_FORGET_AFTER):
                    if self._greeted_identities:
                        print_face("All faces gone — greeted list reset.")
                        self._greeted_identities.clear()
                        self._recog_cache.clear()
                    self._last_face_seen_at = 0.0

            self._draw_overlay(frame, faces, names)
            cv2.imshow("JARVIS  v3.1  —  Face Recognition  (Q = quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.running = False
                break

        self.cap.release()
        cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════
#  SECTION 5 — APP LAUNCHER
# ══════════════════════════════════════════════════════════════════

class AppLauncher:
    _APPS: dict = {
        ("notepad", "note pad", "notes"):
            {"windows": "notepad.exe"},
        ("calculator", "calc"):
            {"windows": "calc.exe", "darwin": "open -a Calculator", "linux": "gnome-calculator"},
        ("paint", "ms paint"):
            {"windows": "mspaint.exe"},
        ("word", "microsoft word"):
            {"windows": "winword", "darwin": "open -a 'Microsoft Word'"},
        ("excel", "microsoft excel"):
            {"windows": "excel", "darwin": "open -a 'Microsoft Excel'"},
        ("powerpoint", "microsoft powerpoint", "ppt"):
            {"windows": "powerpnt", "darwin": "open -a 'Microsoft PowerPoint'"},
        ("chrome", "google chrome"):
            {"windows": "chrome", "darwin": "open -a 'Google Chrome'", "linux": "google-chrome"},
        ("firefox", "mozilla firefox"):
            {"windows": "firefox", "darwin": "open -a Firefox", "linux": "firefox"},
        ("edge", "microsoft edge"):
            {"windows": "msedge", "darwin": "open -a 'Microsoft Edge'"},
        ("spotify"):
            {"windows": "spotify", "darwin": "open -a Spotify", "linux": "spotify"},
        ("vscode", "vs code", "visual studio code", "code"):
            {"windows": "code", "darwin": "open -a 'Visual Studio Code'", "linux": "code"},
        ("terminal", "cmd", "command prompt", "powershell"):
            {"windows": "powershell", "darwin": "open -a Terminal", "linux": "x-terminal-emulator"},
        ("file manager", "explorer", "files", "finder"):
            {"windows": "explorer", "darwin": "open ~", "linux": "nautilus"},
        ("camera", "webcam"):
            {"windows": "start microsoft.windows.camera:"},
        ("task manager", "taskmgr"):
            {"windows": "taskmgr"},
        ("settings"):
            {"windows": "ms-settings:", "darwin": "open -a 'System Preferences'", "linux": "gnome-control-center"},
        ("discord"):
            {"windows": "discord", "darwin": "open -a Discord", "linux": "discord"},
        ("vlc", "vlc media player"):
            {"windows": "vlc", "darwin": "open -a VLC", "linux": "vlc"},
        ("steam"):
            {"windows": "steam", "darwin": "open -a Steam", "linux": "steam"},
        ("whatsapp"):
            {"windows": "WhatsApp", "darwin": "open -a WhatsApp"},
        ("telegram"):
            {"windows": "Telegram", "darwin": "open -a Telegram", "linux": "telegram-desktop"},
    }

    _LOOKUP: dict = {}
    for _aliases, _cmds in _APPS.items():
        for _alias in (_aliases if isinstance(_aliases, tuple) else (_aliases,)):
            _LOOKUP[_alias.lower()] = _cmds

    @classmethod
    def open(cls, app_name: str) -> tuple:
        os_key = platform.system().lower()
        key    = app_name.lower().strip()
        cmds   = cls._LOOKUP.get(key)
        if cmds is None:
            return False, f"I don't have '{app_name}' in my app list yet."
        cmd = cmds.get(os_key) or cmds.get("windows") or next(iter(cmds.values()))
        try:
            if os_key == "windows" and cmd.endswith((".exe", ":")):
                os.startfile(cmd)
            else:
                subprocess.Popen(cmd, shell=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print_status(f"Launched: {cmd}")
            return True, f"Opening {app_name}."
        except Exception as exc:
            return False, f"Couldn't open {app_name}: {exc}"


# ══════════════════════════════════════════════════════════════════
#  SECTION 6 — COMMAND PROCESSOR
# ══════════════════════════════════════════════════════════════════

class CommandProcessor:
    def __init__(self, speaker: Speaker, brain: SarvamBrain, face_mod=None) -> None:
        self.speaker     = speaker
        self.brain       = brain
        self.face_mod    = face_mod
        self._last_reply = ""
        self._last_lang  = _LANG_EN
        self._intents    = self._build_intents()

    def handle(self, text: str) -> bool:
        t  = text.strip()
        print_status(f"Processing: '{t}'")
        tl = t.lower()
        # Detect the input language once; all handlers can use it
        self._last_lang = detect_language(t)
        for pattern, handler in self._intents:
            m = pattern.search(tl)
            if m:
                result = handler(t, tl, m)
                return result if result is not None else True
        # Fallback to AI brain — returns (reply, lang)
        reply, lang = self.brain.ask(t)
        self._last_reply = reply
        self.speaker.say(reply, lang=lang)
        return True

    def _build_intents(self) -> list:
        return [
            (re.compile(r"\b(quit|exit|goodbye|bye|shutdown|power off|shut down)\b"),   self._handle_exit),
            (re.compile(r"\bwhat(?:'s| is)(?: the)? time\b|what time is it|time please"), self._handle_time),
            (re.compile(r"\b(what(?:'s| is)(?: the)? date|today(?:'s date)?|what day)\b"), self._handle_date),
            (re.compile(r"\bset (?:a )?timer(?: for)? (\d+) (second|minute|hour)s?\b"),   self._handle_timer),
            (re.compile(r"\b(who is the president|president of pda|pda president|who is principal|principal of pda|who is the principal)\b"), self._handle_pda_leadership),
            (re.compile(r"\byoutube\b"),                                                    self._handle_youtube),
            (re.compile(r"\bwikipedia\b|\bwiki\b"),                                        self._handle_wikipedia),
            (re.compile(r"\b(search(?: for| on google)?|google(?: for)?)\b"),              self._handle_google),
            (re.compile(r"\bopen\b.+(\.[a-z]{2,4})\b|https?://"),                         self._handle_open_website),
            (re.compile(r"^open (.+)$"),                                                   self._handle_open_app),
            (re.compile(r"\bscreenshot\b|\bscreen shot\b"),                                self._handle_screenshot),
            (re.compile(r"\bvolume (up|down|increase|decrease|louder|quieter)\b"),         self._handle_volume_change),
            (re.compile(r"\b(mute|unmute|silence)\b"),                                     self._handle_mute),
            (re.compile(r"\b(repeat|say that again|what did you say)\b"),                  self._handle_repeat),
            (re.compile(r"\b(clear|reset) (history|memory|conversation)\b"),               self._handle_clear_history),
            (re.compile(r"\b(who are you|what are you|your name|introduce yourself)\b"),   self._handle_identity),
            (re.compile(r"\b(tell.*joke|make me laugh|say something funny)\b"),            self._handle_joke),
            (re.compile(r"\bweather\b"),                                                    self._handle_weather),
            (re.compile(r"\b(latest news|what(?:'s| is) (in the )?news|headlines)\b"),    self._handle_news),
            (re.compile(r"\b(system info|about yourself|your specs|os info)\b"),           self._handle_system_info),
            (re.compile(r"\b(calculate|what is|how (much|many)|solve|convert)\b"),        self._handle_calculation),
            (re.compile(r"\b(greet|greeting mode|activate greeting|scan faces)\b"),        self._handle_activate_greeting),
            (re.compile(r"\bpda(?: engineering| college)?\b|poojya doddappa|pdace\b"),      self._handle_college_info),
            (re.compile(r"\baiml department\b|\bartificial intelligence.*machine learning\b|\baiml dept\b"), self._handle_aiml_info),
            (re.compile(r"\b(describe yourself|tell me about yourself|brief about yourself|about this project|what is this project|who (made|built|created) you)\b"), self._handle_project_info),
        ]

    def _handle_exit(self, t, tl, m):
        self.speaker.say("Goodbye! Shutting JARVIS down.", lang=_LANG_EN, block=True)
        return False

    def _handle_time(self, t, tl, m):
        now = datetime.datetime.now().strftime("%I:%M %p")
        # Ask brain to say the time in the user's language
        reply, lang = self.brain.ask(f"Tell me the current time. The time is {now}. Reply in the same language I am speaking.")
        self.speaker.say(reply, lang=lang)

    def _handle_date(self, t, tl, m):
        today = datetime.datetime.now().strftime("%A, %B %d, %Y")
        reply, lang = self.brain.ask(f"Tell me today's date. The date is {today}. Reply in the same language I am speaking.")
        self.speaker.say(reply, lang=lang)

    def _handle_timer(self, t, tl, m):
        amount = int(m.group(1))
        unit   = m.group(2)
        secs   = amount * {"second": 1, "minute": 60, "hour": 3600}[unit]
        lang   = self._last_lang
        self.speaker.say(f"Timer set for {amount} {unit}{'s' if amount > 1 else ''}. I'll let you know.", lang=lang)
        def _ring():
            time.sleep(secs)
            self.speaker.say(f"Time's up! Your {amount} {unit} timer has finished.", lang=lang)
        threading.Thread(target=_ring, daemon=True).start()

    def _handle_pda_leadership(self, t, tl, m):
        """
        FIX #1: Handle queries specifically about PDA president and principal.
        This handler is placed BEFORE generic college info to prevent returning
        the entire college description when user just asks for the president.
        """
        lang = self._last_lang
        info = (
            "The President of P.D.A. Engineering College is Dr. Shashil G. Namoshi. "
            "The Principal is Dr. S. R. Patil."
        )
        self._last_reply = info
        self.speaker.say(info, lang=lang)

    def _handle_youtube(self, t, tl, m):
        query = re.sub(r"\b(search(?: on| for)?|play(?: on)?|open|youtube|on youtube)\b", "", tl).strip(" ,.")
        lang  = self._last_lang
        if query:
            self.speaker.say(f"Searching YouTube for {query}.", lang=lang)
            url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(query)
        else:
            self.speaker.say("Opening YouTube.", lang=lang)
            url = "https://www.youtube.com"
        webbrowser.open(url)

    def _handle_wikipedia(self, t, tl, m):
        query = re.sub(r"\b(search|open|look up|wikipedia|wiki|on|for)\b", "", tl).strip()
        lang  = self._last_lang
        if query:
            self.speaker.say(f"Opening Wikipedia for {query}.", lang=lang)
            webbrowser.open("https://en.wikipedia.org/wiki/" + urllib.parse.quote_plus(query.replace(" ", "_")))
        else:
            webbrowser.open("https://en.wikipedia.org")

    def _handle_google(self, t, tl, m):
        query = re.sub(r"\b(search(?: for| on google)?|google(?: for)?)\b", "", tl).strip()
        lang  = self._last_lang
        if query:
            self.speaker.say(f"Searching Google for {query}.", lang=lang)
            url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(query)
        else:
            self.speaker.say("Opening Google.", lang=lang)
            url = "https://www.google.com"
        webbrowser.open(url)

    def _handle_open_website(self, t, tl, m):
        token = re.search(r"(https?://\S+|[\w.-]+\.[a-z]{2,4}(?:/\S*)?)", t, re.IGNORECASE)
        lang  = self._last_lang
        if token:
            raw = token.group(1)
            url = raw if raw.startswith("http") else "https://" + raw
            self.speaker.say(f"Opening {raw}.", lang=lang)
            webbrowser.open(url)
        else:
            self.speaker.say("I couldn't find a website address in that command.", lang=lang)

    def _handle_open_app(self, t, tl, m):
        app  = m.group(1).strip()
        lang = self._last_lang
        ok, msg = AppLauncher.open(app)
        self.speaker.say(msg, lang=lang)
        if not ok:
            reply, rlang = self.brain.ask(f"How can I open '{app}' on {platform.system()}? One line answer.")
            self.speaker.say(reply, lang=rlang)

    def _handle_screenshot(self, t, tl, m):
        fname = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        lang  = self._last_lang
        try:
            pyautogui.screenshot(fname)
            self.speaker.say(f"Screenshot saved as {fname}.", lang=lang)
        except Exception as exc:
            self.speaker.say("Screenshot failed.", lang=lang)
            print_error(str(exc))

    def _handle_volume_change(self, t, tl, m):
        direction = m.group(1)
        lang      = self._last_lang
        for _ in range(5):
            pyautogui.press("volumeup" if direction in ("up", "increase", "louder") else "volumedown")
        self.speaker.say(
            "Volume increased." if direction in ("up", "increase", "louder") else "Volume decreased.",
            lang=lang,
        )

    def _handle_mute(self, t, tl, m):
        pyautogui.press("volumemute")
        self.speaker.say("Toggled mute.", lang=self._last_lang)

    def _handle_repeat(self, t, tl, m):
        if self._last_reply:
            self.speaker.say(self._last_reply, lang=self._last_lang)
        else:
            self.speaker.say("I haven't said anything yet to repeat.", lang=_LANG_EN)

    def _handle_clear_history(self, t, tl, m):
        self.brain.reset_history()
        self.speaker.say("Conversation history cleared. Fresh start!", lang=_LANG_EN)

    def _handle_identity(self, t, tl, m):
        lang = self._last_lang
        self.speaker.say(
            "I am JARVIS, Just A Rather Very Intelligent System. "
            "I am your personal AI assistant, "
            "built for the AIML department of P.D.A. Engineering College. "
            "I can see faces, hear your commands, open apps, search the web, "
            "and answer almost anything you ask.",
            lang=lang,
        )

    def _handle_college_info(self, t, tl, m):
        lang = self._last_lang
        info = (
            "Poojya Doddappa Appa College of Engineering, Gulbarga, "
            "was founded in the year 1958, "
            "by the Hyderabad Karnataka Education Society. "
            "The college is affiliated to Visvesvaraya Technological University, "
            "and approved by AICTE. "
            "It is the first college to start the Ceramics and Cement Technology course in South India, "
            "and the Electronics and Communication department, in Karnataka. "
            "The current President of the institution is, Dr. Shashil G. Namoshi. "
            "And the current Principal is, Dr. S. R. Patil."
        )
        self._last_reply = info
        self.speaker.say(info, lang=lang)

    def _handle_aiml_info(self, t, tl, m):
        lang = self._last_lang
        info = (
            "The Artificial Intelligence and Machine Learning department, "
            "at P.D.A. Engineering College, "
            "is dedicated to preparing students with cutting-edge skills, "
            "in AI, machine learning, deep learning, data science, and intelligent systems. "
            "The department focuses on both strong theoretical foundations, "
            "and hands-on project experience. "
            "The Head of the AIML Department is, Dr. Basavaraj S. Mathapati, "
            "who brings over 20 years of academic and research experience, to the department. "
            "And this very project, JARVIS, is a proud creation of the students of the AIML department, "
            "showcasing the talent and innovation, that the department nurtures."
        )
        self._last_reply = info
        self.speaker.say(info, lang=lang)

    def _handle_project_info(self, t, tl, m):
        lang  = self._last_lang
        part1 = (
            "I am JARVIS, Just A Rather Very Intelligent System, version 3.1. "
            "I am a voice and face recognition AI assistant, "
            "built as a college project, "
            "by students of the 6th semester, AIML department, "
            "at Poojya Doddappa Appa College of Engineering, Gulbarga. "
            "I was created by, Akhilesh, Channaveer, and Mallikarjun."
        )
        part2 = (
            "I can recognise faces, greet people, respond to voice commands, "
            "open applications, search the web, and answer your questions."
        )
        self._last_reply = part1 + " " + part2
        self.speaker.say(part1, lang=lang)
        self.speaker.say(part2, lang=lang)

    def _handle_joke(self, t, tl, m):
        reply, lang = self.brain.ask("Tell me a short, funny joke. No markdown, just plain text.")
        self._last_reply = reply
        self.speaker.say(reply, lang=lang)

    def _handle_weather(self, t, tl, m):
        city        = re.sub(r"\b(weather|in|what(?:'s| is)|the|like|today|tomorrow|forecast)\b", "", tl).strip()
        city        = city or "my current city"
        reply, lang = self.brain.ask(f"What is the current weather forecast for {city}? 2-sentence plain answer.")
        self._last_reply = reply
        self.speaker.say(reply, lang=lang)

    def _handle_news(self, t, tl, m):
        self.speaker.say("Opening Google News for the latest headlines.", lang=_LANG_EN)
        webbrowser.open("https://news.google.com")

    def _handle_system_info(self, t, tl, m):
        lang = self._last_lang
        info = (
            f"I am JARVIS, running on {platform.system()} {platform.release()}, "
            f"{platform.machine()} architecture, Python {platform.python_version()}."
        )
        self._last_reply = info
        self.speaker.say(info, lang=lang)

    def _handle_calculation(self, t, tl, m):
        reply, lang      = self.brain.ask(t)
        self._last_reply = reply
        self.speaker.say(reply, lang=lang)

    def _handle_activate_greeting(self, t, tl, m):
        if self.face_mod:
            self.speaker.say("Greeting mode is already active. I will greet anyone I recognise.", lang=_LANG_EN)
        else:
            self.speaker.say("Face module is not running.", lang=_LANG_EN)


# ══════════════════════════════════════════════════════════════════
#  SECTION 7 — WAKE WORD LISTENER
#
#  FIX: checks speaker.is_speaking before sending audio to STT.
#       Any audio captured while JARVIS is speaking is silently
#       discarded, preventing self-hearing / command loops.
# ══════════════════════════════════════════════════════════════════

class WakeWordListener:
    _RECALIBRATE_EVERY = 60   # seconds between ambient noise recalibrations

    def __init__(self, speaker: Speaker, processor: CommandProcessor) -> None:
        self.speaker   = speaker
        self.processor = processor
        self.running   = True

        self._r = sr.Recognizer()
        self._r.pause_threshold          = 0.9
        self._r.non_speaking_duration    = 0.5
        self._r.dynamic_energy_threshold = True

        self._last_calibrated = 0.0

        self._thread = threading.Thread(target=self._loop, daemon=True, name="WakeWord")
        self._thread.start()

    def stop(self) -> None:
        self.running = False

    # ── helpers ───────────────────────────────────────────────────

    def _open_microphone(self) -> Optional[sr.AudioSource]:
        try:
            return sr.Microphone()
        except OSError as exc:
            print_error(f"Microphone unavailable: {exc}")
            return None

    def _recalibrate(self, source) -> None:
        print_status("Recalibrating for ambient noise…")
        self._r.adjust_for_ambient_noise(source, duration=1)
        self._last_calibrated = time.time()

    def _transcribe(self, audio) -> Optional[str]:
        try:
            return self._r.recognize_google(audio)
        except sr.UnknownValueError:
            return None
        except sr.RequestError as exc:
            print_error(f"STT service error: {exc}")
            return None

    def _listen_command(self, source) -> Optional[str]:
        """Listen for the actual command after the wake word is heard."""
        self.speaker.say("Yes?")
        self.speaker._queue.join()   # wait for "Yes?" to fully play
        time.sleep(0.2)
        try:
            audio   = self._r.listen(source, timeout=8, phrase_time_limit=15)
            command = self._transcribe(audio)
            if command:
                print_user(command)
            return command
        except sr.WaitTimeoutError:
            return None

    # ── main loop ─────────────────────────────────────────────────

    def _loop(self) -> None:
        print_status(f"Listening for wake word '{WAKE_WORD.upper()}'…")
        while self.running:
            mic = self._open_microphone()
            if mic is None:
                time.sleep(3)
                continue
            try:
                with mic as source:
                    self._recalibrate(source)
                    while self.running:
                        # Periodic ambient noise recalibration
                        if time.time() - self._last_calibrated > self._RECALIBRATE_EVERY:
                            self._recalibrate(source)
                        try:
                            audio = self._r.listen(source, timeout=3, phrase_time_limit=5)
                        except sr.WaitTimeoutError:
                            continue

                        # ── SELF-HEARING FIX ──────────────────────────────────
                        # If JARVIS is currently speaking (or in the post-speech
                        # mute buffer), throw away the captured audio entirely.
                        # This prevents JARVIS from hearing its own TTS output.
                        if self.speaker.is_speaking:
                            continue
                        # ─────────────────────────────────────────────────────

                        heard = self._transcribe(audio)
                        if heard is None:
                            continue

                        print_status(f"Heard: '{heard}'")

                        if WAKE_WORD in heard.lower():
                            print_status("✓ Wake word detected!")
                            command = self._listen_command(source)
                            if command:
                                keep_going = self.processor.handle(command)
                                if not keep_going:
                                    self.running = False
                                    return

            except sr.RequestError as exc:
                print_error(f"Microphone/STT error: {exc} — retrying in 3 s.")
                time.sleep(3)
            except Exception as exc:
                print_error(f"Unexpected listener error: {exc} — retrying in 2 s.")
                time.sleep(2)


# ══════════════════════════════════════════════════════════════════
#  SECTION 8 — MAIN
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    _setup_logging()
    print_header()

    print_status("Initialising Sarvam AI Speaker (Bulbul v3)…")
    speaker = Speaker()

    print_status("Initialising Sarvam AI Brain (Sarvam-M)…")
    brain = SarvamBrain()

    print_status("Initialising command processor…")
    processor = CommandProcessor(speaker, brain)

    print_status("Initialising face detection…")
    face_mod = FaceModule(speaker)
    processor.face_mod = face_mod

    print_status("Initialising wake word listener…")
    listener = WakeWordListener(speaker, processor)

    speaker.say(f"Your personal assistant is ready. Say {WAKE_WORD} to activate.")

    try:
        while listener.running and face_mod.running:
            time.sleep(0.4)
    except KeyboardInterrupt:
        print_status("Keyboard interrupt — shutting down gracefully.")

    print_status("Stopping all modules…")
    face_mod.stop()
    listener.stop()
    speaker.say("JARVIS shutting down. Goodbye.", block=True)
    speaker.stop()
    print_status("All systems stopped. Goodbye.")
    sys.exit(0)


if __name__ == "__main__":
    main()