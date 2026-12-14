"""
=============================================================================
  J.A.R.V.I.S — Local AI Web Server & Live Dashboard
  PDA College of Engineering, Kalaburagi

  python server.py   ->   http://localhost:5000
=============================================================================
"""

import atexit
import datetime
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
_VENV_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
if (
    sys.prefix == sys.base_prefix
    and os.path.isfile(_VENV_PY)
    and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(_VENV_PY))
):
    os.execv(_VENV_PY, [_VENV_PY] + sys.argv)

from flask import Flask, Response, jsonify, request, send_from_directory

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # noqa: E402
from core.object_memory import handle_object_memory_command, list_all_objects  # noqa: E402

app = Flask(__name__)

# ── PATHS ─────────────────────────────────────────────────────────
JARVIS_SCRIPT = os.path.join(ROOT, "main.py")
WEBSITE_HTML = os.path.join(ROOT, "jarvis_website.html")
GGUF_FILE = os.path.join(ROOT, "Llama-3.2-3B-Instruct.Q4_K_M.gguf")

# ── PROCESS STATE ─────────────────────────────────────────────────
_proc: subprocess.Popen | None = None
_proc_lock = threading.Lock()
_cmd_lock = threading.Lock()
_log_q: queue.Queue = queue.Queue(maxsize=2000)

# ══════════════════════════════════════════════════════════════════
#  LINE CLASSIFIER + NOISE FILTER (for jarvis_local.py / main.py)
# ══════════════════════════════════════════════════════════════════
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_BORDER = re.compile(r"^[=\-]{10,}$")
_DIALOGUE_LINE = re.compile(
    r"^\s*(YOU|USER|JARVIS(?:\s*\([^)]+\))?|SYSTEM)\s*:\s*(.+)$",
    re.IGNORECASE,
)

_NOISE_PATTERNS = [
    re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"),
    re.compile(r"^I \w+/"),
    re.compile(r"^W \w+/"),
    re.compile(r"^E \w+/"),
    re.compile(r"bfc_allocator|tensorflow|OP_REQUIRES|op_kernel", re.IGNORECASE),
    re.compile(r"^[A-Z]\d{4} \d{2}:\d{2}:\d{2}"),
    re.compile(r"^\s*$"),
]

_TAGS = [
    ("[YOU]", "user"),
    ("[STATUS]", "status"),
    ("[FACE]", "face"),
    ("[ERROR]", "error"),
]


def _classify(line: str) -> dict | None:
    clean = _ANSI.sub("", line).strip()
    if not clean or _BORDER.match(clean):
        return None

    for pat in _NOISE_PATTERNS:
        if pat.search(clean):
            return None

    # Dialogue lines from jarvis_local.py / main.py:
    #   YOU    : "..."
    #   JARVIS : "..."
    #   JARVIS (Ollama) : "..."
    #   SYSTEM : Activated via ...
    m = _DIALOGUE_LINE.match(clean)
    if m:
        speaker = m.group(1).upper()
        msg = m.group(2).strip().strip('"')
        if speaker in ("YOU", "USER"):
            return {"type": "user", "text": msg}
        if speaker.startswith("JARVIS"):
            return {"type": "jarvis", "text": msg}
        return {"type": "status", "text": msg}

    # Log status lines from jarvis_local.py: "[JARVIS] ..."
    if clean.startswith("[JARVIS]"):
        text = clean[len("[JARVIS]") :].strip()
        if not text:
            return None
        low = text.lower()
        if any(w in low for w in ("error", "failed", "exception", "traceback")):
            return {"type": "error", "text": text}
        return {"type": "status", "text": text}

    # Legacy tag support
    for tag, kind in _TAGS:
        if tag in clean:
            text = re.sub(r"^\[.*?\]\s*", "", clean).strip().strip('"')
            return {"type": kind, "text": text}

    if len(clean) > 400:
        return None

    return {"type": "system", "text": clean}


def _safe_put(ev_or_json: dict | str):
    msg = ev_or_json if isinstance(ev_or_json, str) else json.dumps(ev_or_json)
    try:
        _log_q.put_nowait(msg)
    except queue.Full:
        try:
            _log_q.get_nowait()
        except queue.Empty:
            pass
        try:
            _log_q.put_nowait(msg)
        except queue.Full:
            pass


# ══════════════════════════════════════════════════════════════════
#  STDOUT READER
# ══════════════════════════════════════════════════════════════════
def _read(proc: subprocess.Popen):
    first_output = True
    try:
        for raw in iter(proc.stdout.readline, ""):
            if not raw:
                break
            print(raw, end="", flush=True)
            if first_output:
                first_output = False
                _safe_put({"type": "__running__", "text": ""})
            ev = _classify(raw)
            if ev:
                _safe_put(ev)
    except Exception as e:
        _safe_put({"type": "error", "text": f"reader: {e}"})
    finally:
        _safe_put({"type": "system", "text": "— JARVIS voice process ended —"})
        _safe_put({"type": "__stopped__", "text": ""})


# ══════════════════════════════════════════════════════════════════
#  LIGHTWEIGHT TELEMETRY & OLLAMA HEALTH
# ══════════════════════════════════════════════════════════════════
def _check_ollama() -> tuple[bool, list[str]]:
    host = (
        os.environ.get("OLLAMA_BASE_URL")
        or os.environ.get("OLLAMA_HOST")
        or "http://localhost:11434"
    ).rstrip("/")
    try:
        req = urllib.request.Request(f"{host}/api/tags", headers={"User-Agent": "Jarvis"})
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                names = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return True, names
    except Exception:
        pass
    return False, []


def _find_ollama_bin() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    for p in (
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links\ollama.exe"),
        r"C:\Program Files\Ollama\ollama.exe",
    ):
        if os.path.isfile(p):
            return p
    return None


def _ensure_ollama_running_and_warm() -> None:
    """Start Ollama serve if offline and pre-load jarvis-3b into VRAM (keep_alive=-1)."""
    host = (
        os.environ.get("OLLAMA_BASE_URL")
        or os.environ.get("OLLAMA_HOST")
        or "http://localhost:11434"
    ).rstrip("/")
    model = os.environ.get("LOCAL_LLM_MODEL") or os.environ.get("OLLAMA_MODEL", "jarvis-3b")

    online, models = _check_ollama()
    has_model = any(m == model or m.startswith(f"{model}:") for m in models)
    if online and not has_model and os.path.isdir(r"D:\OllamaModels"):
        print(f"[STARTUP] Ollama online without {model}; restarting with OLLAMA_MODELS=D:\\OllamaModels...", flush=True)
        try:
            subprocess.run(
                ["taskkill", "/F", "/IM", "ollama.exe"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            subprocess.run(
                ["taskkill", "/F", "/IM", "ollama app.exe"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            time.sleep(0.8)
            online = False
        except Exception:
            pass

    if not online:
        ollama_bin = _find_ollama_bin()
        if ollama_bin:
            env = {**os.environ}
            if not env.get("OLLAMA_MODELS") and os.path.isdir(r"D:\OllamaModels"):
                env["OLLAMA_MODELS"] = r"D:\OllamaModels"
            print(f"[STARTUP] Starting Ollama server ({ollama_bin})...", flush=True)
            try:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.Popen(
                    [ollama_bin, "serve"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creation_flags,
                )
                for _ in range(25):
                    time.sleep(0.4)
                    online, _ = _check_ollama()
                    if online:
                        break
            except Exception as e:
                print(f"[STARTUP] Could not start Ollama: {e}", flush=True)

    if not online:
        print("[STARTUP] Ollama is offline; AI chat will fall back until Ollama starts.", flush=True)
        return

    print(f"[STARTUP] Pre-warming {model} in Ollama VRAM...", flush=True)
    try:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "stream": False,
            "keep_alive": -1,
            "options": {"num_predict": 1, "temperature": 0.0},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            if resp.status == 200:
                print(f"[STARTUP] Ollama {model} warm and ready.", flush=True)
                _safe_put({"type": "status", "text": f"Ollama {model} pre-warmed and ready."})
    except Exception as e:
        print(f"[STARTUP] Ollama warmup warning: {e}", flush=True)


def _prewarm_all() -> None:
    """Initialize Arduino eyes, Ollama jarvis-3b, and XTTS v2 in parallel at server boot."""
    print("[STARTUP] Initializing Arduino eyes, Ollama LLM, and XTTS v2 voice...", flush=True)
    _init_web_eye_ctrl()

    t_llm = threading.Thread(target=_ensure_ollama_running_and_warm, daemon=True, name="WarmOllama")
    t_tts = threading.Thread(
        target=lambda: _get_web_voice_synth(),
        daemon=True,
        name="WarmXTTS",
    )
    t_llm.start()
    t_tts.start()
    t_llm.join(timeout=65)
    t_tts.join(timeout=65)
    print("[STARTUP] All systems initialized and ready.", flush=True)


def _get_telemetry() -> dict:
    cpu_load = None
    mem_percent = None
    try:
        import psutil

        cpu_load = int(round(psutil.cpu_percent(interval=0.1)))
        mem_percent = int(round(psutil.virtual_memory().percent))
    except Exception:
        pass

    gpu_name = None
    gpu_temp = None
    gpu_util = None
    try:
        gpu_info = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=1.5,
        ).strip()
        parts = [p.strip() for p in gpu_info.splitlines()[0].split(",")]
        if len(parts) >= 3:
            gpu_name = parts[0]
            gpu_util = int(parts[1])
            gpu_temp = int(parts[2])
    except Exception:
        pass

    power_mode = "Balanced"
    if sys.platform == "win32":
        try:
            scheme_out = subprocess.check_output(
                ["powercfg", "/getactivescheme"], text=True, timeout=1.5
            )
            match = re.search(r"\((.*?)\)", scheme_out)
            if match:
                power_mode = match.group(1).strip()
        except Exception:
            pass

    ollama_online, ollama_models = _check_ollama()
    active_model = (
        os.environ.get("LOCAL_LLM_MODEL")
        or os.environ.get("OLLAMA_MODEL")
        or "jarvis-3b"
    )

    return {
        "cpu_load": cpu_load,
        "mem_percent": mem_percent,
        "gpu_name": gpu_name,
        "gpu_util": gpu_util,
        "gpu_temp": gpu_temp,
        "power_mode": power_mode,
        "ollama_online": ollama_online,
        "ollama_models": ollama_models,
        "model": active_model,
        "gguf_present": os.path.exists(GGUF_FILE),
    }


_voice_lock = threading.Lock()
_speak_lock = threading.Lock()
_web_voice_synth = None
_web_eye_lock = threading.Lock()
_web_eye_ctrl = None


def _init_web_eye_ctrl() -> None:
    """Connect Arduino eyes at server startup so first web command can send 'T'."""
    global _web_eye_ctrl
    try:
        from core.eye_controller import EyeSerialController

        with _web_eye_lock:
            if _web_eye_ctrl is None:
                _web_eye_ctrl = EyeSerialController()
                _web_eye_ctrl.connect_and_activate()
    except Exception:
        pass


def _trigger_web_eye_thinking() -> None:
    """Trigger Arduino eyes on web commands when voice subprocess isn't running."""
    global _web_eye_ctrl
    with _proc_lock:
        if _proc is not None and _proc.poll() is None:
            return
    try:
        from core.eye_controller import EyeSerialController

        with _web_eye_lock:
            if _web_eye_ctrl is None:
                _web_eye_ctrl = EyeSerialController()
                _web_eye_ctrl.connect_and_activate()
            elif _web_eye_ctrl.is_connected:
                _web_eye_ctrl.send_thinking()
            else:
                _web_eye_ctrl.connect_and_activate()
    except Exception:
        pass


def _trigger_web_eye_speaking() -> None:
    """Return Arduino eyes to center ('S') when web reply playback/output starts."""
    global _web_eye_ctrl
    with _proc_lock:
        if _proc is not None and _proc.poll() is None:
            return
    try:
        with _web_eye_lock:
            if _web_eye_ctrl is not None and _web_eye_ctrl.is_connected:
                _web_eye_ctrl.send_speaking()
    except Exception:
        pass


def _release_web_eye_ctrl() -> None:
    """Release COM port from server.py before starting voice loop subprocess."""
    global _web_eye_ctrl
    with _web_eye_lock:
        if _web_eye_ctrl is not None:
            try:
                _web_eye_ctrl.shutdown()
            except Exception:
                pass
            _web_eye_ctrl = None


def _get_web_voice_synth():
    """Lazily load VoiceSynthesizer (uses CPU XTTS v2 if voice subprocess holds CUDA)."""
    global _web_voice_synth
    with _voice_lock:
        if _web_voice_synth is None or getattr(_web_voice_synth, "tts", None) is None:
            os.environ.setdefault("COQUI_TOS_AGREED", "1")
            os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
            import jarvis_local

            with _proc_lock:
                subproc_running = _proc is not None and _proc.poll() is None

            if subproc_running:
                # Avoid CUDA contention with the voice loop subprocess: load XTTS on CPU
                orig_cuda = None
                try:
                    import torch
                    orig_cuda = torch.cuda.is_available
                    torch.cuda.is_available = lambda: False
                    jarvis_local.voice_synth = jarvis_local.VoiceSynthesizer()
                finally:
                    if orig_cuda is not None:
                        torch.cuda.is_available = orig_cuda
            elif getattr(jarvis_local.voice_synth, "tts", None) is None:
                jarvis_local.voice_synth = jarvis_local.VoiceSynthesizer()

            _web_voice_synth = jarvis_local.voice_synth
            _web_voice_synth.on_playback_start = _trigger_web_eye_speaking
        return _web_voice_synth


def _release_web_voice_vram() -> None:
    """Release cached CUDA XTTS model in server.py before starting voice subprocess."""
    global _web_voice_synth
    with _voice_lock:
        if _web_voice_synth is None:
            return
        try:
            if getattr(_web_voice_synth, "tts", None) is not None and getattr(_web_voice_synth, "device", "cpu") == "cuda":
                _web_voice_synth.tts = None
                _web_voice_synth.device = "cpu"
                _web_voice_synth.active_backend = "Released for voice subprocess"
                import gc
                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print("[WEB-TTS] Released CUDA XTTS v2 VRAM for voice loop subprocess.", flush=True)
        except Exception as e:
            print(f"[WEB-TTS] VRAM release warning: {e}", flush=True)
        _web_voice_synth = None


def _speak_sapi_fallback(text: str) -> None:
    try:
        if sys.platform == "win32":
            escaped = text.replace("'", "''").replace('"', '`"')
            ps_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = 1; "
                f"$s.Speak('{escaped}')"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
    except Exception:
        pass
    try:
        import pyttsx3

        eng = pyttsx3.init()
        eng.say(text)
        eng.runAndWait()
    except Exception:
        pass


def _speak_async(text: str) -> None:
    """Non-blocking queued speech for web replies using XTTS v2 (with 3-tier fallback)."""
    if not text:
        return

    def _run():
        with _speak_lock:
            try:
                vs = _get_web_voice_synth()
                print(f"[WEB-TTS] Speaking via {vs.active_backend}", flush=True)
                vs.speak(text)
            except Exception as e:
                print(f"[WEB-TTS] XTTS speak error ({e}); using SAPI5 fallback.", flush=True)
                _speak_sapi_fallback(text)

    threading.Thread(target=_run, daemon=True, name="WebTTSWorker").start()


# ══════════════════════════════════════════════════════════════════
#  WEB COMMAND EXECUTION (Deterministic Fast-Path + Local Ollama LLM)
# ══════════════════════════════════════════════════════════════════
def _read_security_state() -> bool:
    path = config.SECURITY_STATE_FILE
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            return bool(json.load(f).get("active", False))
    except Exception:
        return False


def _write_security_state(active: bool) -> dict:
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
    return state


def _read_security_logs() -> list:
    path = config.SECURITY_LOG_FILE
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _count_snapshots() -> int:
    snap_dir = config.SECURITY_SNAPSHOTS_DIR
    if not os.path.isdir(snap_dir):
        return 0
    return sum(
        1 for f in os.listdir(snap_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )


_web_ollama_lock = threading.Lock()
_web_ollama_client = None
_web_face_lock = threading.Lock()
_web_face_sec = None


def _get_web_face_sec():
    global _web_face_sec
    with _web_face_lock:
        if _web_face_sec is None:
            from core.face_security import FaceSecurityManager
            _web_face_sec = FaceSecurityManager(start_camera=False)
        return _web_face_sec


def _sync_web_security_camera(active: bool) -> None:
    """Start/stop the web Security Mode camera when the voice subprocess is offline."""
    with _proc_lock:
        subproc_running = _proc is not None and _proc.poll() is None
    try:
        mgr = _get_web_face_sec()
        if not active:
            mgr.stop()
        elif not subproc_running:
            mgr.start()
    except Exception as e:
        print(f"[SECURITY-CAM] Sync warning: {e}", flush=True)


def _release_web_face_camera() -> None:
    """Release webcam from server.py before starting main.py --mode local."""
    with _web_face_lock:
        if _web_face_sec is not None:
            try:
                _web_face_sec.stop()
            except Exception:
                pass


def _get_web_ollama_client():
    global _web_ollama_client
    with _web_ollama_lock:
        if _web_ollama_client is None:
            from models.ollama_manager_client import OllamaManagerClient
            _web_ollama_client = OllamaManagerClient()
        return _web_ollama_client


def _execute_web_command(command: str) -> dict:
    """
    Routes every command submitted from the web dashboard directly through
    a persistent OllamaManagerClient (preserving multi-turn context for
    confirmations like WhatsApp) with core.router.route_command fallback.
    """
    t0 = time.perf_counter()
    raw = (command or "").strip()

    if not raw:
        return {"reply": "Command unrecognized, sir. Standing by.", "tool_called": None, "provider": "local", "latency_ms": 0.0}

    # Handle pending WhatsApp confirmation across both Voice Loop and Web Console
    from tools import whatsapp_tools
    from models.ollama_manager_client import is_clear_yes
    pending = whatsapp_tools.load_pending_whatsapp()
    if pending:
        low = raw.lower().rstrip(".!?,;:")
        if is_clear_yes(raw):
            whatsapp_tools.clear_pending_whatsapp()
            reply = whatsapp_tools.send_whatsapp_message(
                message=pending.get("message", ""),
                recipient=pending.get("recipient", ""),
            )
            return {
                "reply": reply,
                "tool_called": "send_whatsapp_message",
                "provider": "local",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        if low in ("no", "cancel", "stop", "don't send", "do not send", "nevermind", "never mind"):
            whatsapp_tools.clear_pending_whatsapp()
            return {
                "reply": "WhatsApp message cancelled, sir.",
                "tool_called": None,
                "provider": "local",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

    client = _get_web_ollama_client()
    if client.is_available():
        from tools.tool_registry import build_dispatch_table
        res = client.ask(raw, dispatch_table=build_dispatch_table(speak_fn=None))
        return {
            "reply": res.get("reply") or "I couldn't process that request, sir.",
            "tool_called": res.get("tool_called"),
            "provider": "ollama",
            "model": client.model,
            "error": res.get("error"),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    from core.router import route_command

    result = route_command(raw, provider="auto", use_mock=False)
    return {
        "reply": result.get("reply") or "I couldn't process that request, sir.",
        "tool_called": result.get("tool_called"),
        "provider": result.get("provider", "ollama"),
        "model": result.get("model"),
        "error": result.get("error"),
        "latency_ms": result.get("total_ms", round((time.perf_counter() - t0) * 1000, 1)),
    }


# ══════════════════════════════════════════════════════════════════
#  SSE STREAM
# ══════════════════════════════════════════════════════════════════
def _event_stream():
    yield "data: " + json.dumps({
        "type": "system",
        "text": "Dashboard connected — type a command below or click ▶ Start Voice Loop.",
    }) + "\n\n"
    with _proc_lock:
        running = _proc is not None and _proc.poll() is None
    if running:
        yield "data: " + json.dumps({"type": "__running__", "text": ""}) + "\n\n"
    while True:
        try:
            msg = _log_q.get(timeout=18)
            yield f"data: {msg}\n\n"
        except queue.Empty:
            yield "data: " + json.dumps({"type": "ping", "text": ""}) + "\n\n"


# ══════════════════════════════════════════════════════════════════
#  REST ROUTES
# ══════════════════════════════════════════════════════════════════
@app.route("/stream")
def stream():
    return Response(
        _event_stream(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/start", methods=["POST"])
def start_jarvis():
    global _proc
    if os.environ.get("JARVIS_SKIP_WEB_AUTH", "0") != "1":
        mgr = _get_web_face_sec()
        if not mgr.is_face_unlocked():
            mgr.start()
            return jsonify({
                "ok": False,
                "face_locked": True,
                "msg": f"Face unlock required. Look at the camera to verify {config.AUTHORIZED_OWNER}…",
            })

    with _proc_lock:
        if _proc and _proc.poll() is None:
            return jsonify({"ok": False, "msg": "JARVIS voice loop is already running."})
        if not os.path.exists(JARVIS_SCRIPT):
            return jsonify({"ok": False, "msg": f"main.py not found: {JARVIS_SCRIPT}"})
        try:
            _release_web_voice_vram()
            _release_web_eye_ctrl()
            _release_web_face_camera()
            env = {
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "PYTHONIOENCODING": "utf-8",
            }
            _proc = subprocess.Popen(
                [sys.executable, "-u", JARVIS_SCRIPT, "--mode", "local"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
                encoding="utf-8",
                errors="replace",
                cwd=ROOT,
            )
            threading.Thread(target=_read, args=(_proc,), daemon=True).start()
            return jsonify({"ok": True, "msg": "JARVIS local voice loop started!"})
        except Exception as e:
            return jsonify({"ok": False, "msg": str(e)})


@app.route("/stop", methods=["POST"])
def stop_jarvis():
    global _proc
    with _proc_lock:
        if _proc is None or _proc.poll() is not None:
            return jsonify({"ok": False, "msg": "JARVIS voice loop is not running."})
        try:
            _proc.terminate()
            try:
                _proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                _proc.kill()
                _proc.wait(timeout=3)
            return jsonify({"ok": True, "msg": "JARVIS voice loop stopped."})
        except Exception as e:
            return jsonify({"ok": False, "msg": f"Stop failed: {e}"})


@app.route("/status")
def status():
    with _proc_lock:
        running = _proc is not None and _proc.poll() is None
    ollama_online, _ = _check_ollama()
    return jsonify({
        "running": running,
        "ollama_online": ollama_online,
        "model": os.environ.get("LOCAL_LLM_MODEL") or os.environ.get("OLLAMA_MODEL", "jarvis-3b"),
    })


@app.route("/telemetry")
def telemetry():
    return jsonify(_get_telemetry())


@app.route("/command", methods=["POST"])
def command():
    data = request.get_json(silent=True) or {}
    text = (data.get("command") or "").strip()
    speak_reply = bool(data.get("speak", False))
    if not text:
        return jsonify({"ok": False, "msg": "Please enter a command."}), 400

    if os.environ.get("JARVIS_SKIP_WEB_AUTH", "0") != "1":
        mgr = _get_web_face_sec()
        if not mgr.is_face_unlocked():
            mgr.start()
            return jsonify({
                "ok": False,
                "face_locked": True,
                "msg": f"Face unlock required. Look at the camera to verify {config.AUTHORIZED_OWNER}…",
            })

    _safe_put({"type": "user", "text": text})
    _trigger_web_eye_thinking()
    try:
        with _cmd_lock:
            res = _execute_web_command(text)
        reply = res.get("reply", "")
        tool_called = res.get("tool_called")
        latency_ms = res.get("latency_ms", 0.0)
        if tool_called:
            _safe_put({"type": "status", "text": f"Tool: {tool_called} ({latency_ms} ms)"})
            if tool_called == "control_security_mode":
                _sync_web_security_camera(_read_security_state())
        if res.get("error"):
            _safe_put({"type": "error", "text": str(res["error"])})
        _safe_put({"type": "jarvis", "text": reply})
        if speak_reply and reply:
            _speak_async(reply)
        else:
            _trigger_web_eye_speaking()
        return jsonify({"ok": True, **res})
    except Exception as e:
        err = f"Command execution failed: {e}"
        _safe_put({"type": "error", "text": err})
        return jsonify({"ok": False, "msg": err}), 500


@app.route("/api/face/status")
def api_face_status():
    mgr = _get_web_face_sec()
    return jsonify({
        "unlocked": mgr.is_face_unlocked(),
        "current_user": mgr.get_current_user(),
        "camera_active": bool(mgr.running),
        "authorized_owner": config.AUTHORIZED_OWNER,
    })


@app.route("/api/face/unlock-start", methods=["POST"])
def api_face_unlock_start():
    mgr = _get_web_face_sec()
    started = mgr.start()
    return jsonify({
        "ok": started or mgr.is_face_unlocked(),
        "unlocked": mgr.is_face_unlocked(),
        "camera_active": bool(mgr.running),
    })


@app.route("/api/face/lock", methods=["POST"])
def api_face_lock():
    mgr = _get_web_face_sec()
    mgr.reset_unlock()
    mgr.start()
    return jsonify({"ok": True, "unlocked": False, "camera_active": bool(mgr.running)})


@app.route("/api/face/camera-stop", methods=["POST"])
def api_face_camera_stop():
    mgr = _get_web_face_sec()
    if not _read_security_state():
        mgr.stop()
    return jsonify({"ok": True, "camera_active": bool(mgr.running)})


@app.route("/api/face/feed")
def api_face_feed():
    mgr = _get_web_face_sec()
    if not mgr.running:
        mgr.start()

    def _gen():
        while mgr.running:
            jpg = mgr.get_latest_jpeg()
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            time.sleep(0.06)

    return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/security/status")
def api_security_status():
    return jsonify({
        "active": _read_security_state(),
        "authorized_owner": config.AUTHORIZED_OWNER,
        "total_snapshots": _count_snapshots(),
    })


@app.route("/api/security/toggle", methods=["POST"])
def api_security_toggle():
    data = request.get_json(silent=True) or {}
    if "active" in data:
        new_active = bool(data["active"])
    else:
        new_active = not _read_security_state()
    _write_security_state(new_active)
    _sync_web_security_camera(new_active)
    return jsonify({
        "active": new_active,
        "authorized_owner": config.AUTHORIZED_OWNER,
        "total_snapshots": _count_snapshots(),
    })


@app.route("/api/security/logs")
def api_security_logs():
    return jsonify(_read_security_logs())


@app.route("/api/security/snapshots/<path:filename>")
def api_security_snapshot(filename: str):
    os.makedirs(config.SECURITY_SNAPSHOTS_DIR, exist_ok=True)
    return send_from_directory(config.SECURITY_SNAPSHOTS_DIR, filename)


@app.route("/api/objects")
def api_objects():
    return jsonify(list_all_objects())


@app.route("/api/voice-sample")
def api_voice_sample():
    primary = os.path.join(ROOT, "jarvis_sample.wav")
    if os.path.isfile(primary):
        return send_from_directory(ROOT, "jarvis_sample.wav", mimetype="audio/wav")

    for sub in ("jarvis_voice_cache", "jarvis_voice_samples"):
        folder = os.path.join(ROOT, sub)
        if os.path.isdir(folder):
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith(".wav"):
                    return send_from_directory(folder, fname, mimetype="audio/wav")

    return jsonify({"ok": False, "msg": "No voice sample .wav found."}), 404


@app.route("/pda_logo")
def pda_logo():
    for fname, mime in (("pda_logo.jpg", "image/jpeg"), ("pda_logo.png", "image/png")):
        fpath = os.path.join(ROOT, fname)
        if os.path.isfile(fpath):
            return send_from_directory(ROOT, fname, mimetype=mime)
    return jsonify({"ok": False, "msg": "pda_logo not found."}), 404


@app.route("/")
def index():
    if os.environ.get("JARVIS_SKIP_WEB_AUTH", "0") != "1":
        with _proc_lock:
            subproc_running = _proc is not None and _proc.poll() is None
        if not subproc_running:
            _get_web_face_sec().reset_unlock()
    if os.path.exists(WEBSITE_HTML):
        with open(WEBSITE_HTML, "r", encoding="utf-8") as f:
            return Response(f.read(), mimetype="text/html; charset=utf-8")
    return Response("<h1>jarvis_website.html not found</h1>", status=404, mimetype="text/html")


if __name__ == "__main__":
    print("\n" + "=" * 64)
    print("  J.A.R.V.I.S  —  Local AI Website + Live Dashboard")
    print("  PDA College of Engineering, Kalaburagi")
    print("=" * 64)
    print(f"\n  Assistant  ->  {JARVIS_SCRIPT} (--mode local)")
    print(f"  Frontend   ->  {WEBSITE_HTML}")
    print(f"  GGUF       ->  {'Found' if os.path.exists(GGUF_FILE) else 'Missing'} ({os.path.basename(GGUF_FILE)})")
    print("  Website    ->  http://localhost:5000")
    print("=" * 64 + "\n")

    atexit.register(_release_web_eye_ctrl)
    atexit.register(_release_web_face_camera)
    _write_security_state(False)
    _prewarm_all()

    def _open():
        time.sleep(0.8)
        webbrowser.open("http://localhost:5000")

    threading.Thread(target=_open, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
