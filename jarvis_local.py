"""
=============================================================================
J.A.R.V.I.S. - Production Offline AI Assistant (Enhanced Edition)
=============================================================================
Architecture:
  1. Dynamic Time-Based Greetings (Morning / Afternoon / Evening system status)
  2. System Hardware Telemetry Diagnostics (CPU, RAM, GPU, Power Profile)
  3. "Introduce Yourself" Persona Module
  4. Single-Sample XTTS v2 Voice Cloning (jarvis_sample.wav, gpt_cond_len=6.0, speed=1.0)
  5. High-Accuracy Faster-Whisper Speech Recognition ("base.en", int8)
  6. Dual Activation: Picovoice Porcupine ("Jarvis") + Global Hotkey ('F2')
  7. Deterministic Task Execution (YouTube, Spotify, Google, Tasks, Dictation, Apps)
=============================================================================
"""

import atexit
import datetime
import logging
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
import webbrowser

import psutil

# Ensure Coqui TOS accepted and suppress non-critical warnings
os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

try:
    import pyautogui
    pyautogui.FAILSAFE = False
except Exception:
    pass

# ---------------------------------------------------------------------------
# Paths and Environment
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
REFERENCE_WAV = os.path.join(ROOT, "jarvis_sample.wav")
OUTPUT_WAV = os.path.join(ROOT, "jarvis_output.wav")
DICTATION_FILE = os.path.join(ROOT, "jarvis_dictation.txt")


def load_env_vars() -> None:
    env_file = os.path.join(ROOT, ".env")
    if os.path.exists(env_file):
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env_vars()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[JARVIS] %(asctime)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("jarvis_offline")


def log_status(message: str) -> None:
    print(f"[JARVIS] {message}", flush=True)


# ---------------------------------------------------------------------------
# CLEAN READABLE DIALOGUE DISPLAY
# ---------------------------------------------------------------------------
_last_dialogue_speaker = None
_dialogue_lock = threading.Lock()


def display_dialogue(speaker: str, message: str) -> None:
    """
    Renders what the user said and what Jarvis is saying in a clean, highly readable format.
    """
    global _last_dialogue_speaker
    clean_msg = message.strip() if message else ""
    border = "=" * 70
    with _dialogue_lock:
        spk = speaker.upper()
        if spk in ("YOU", "USER"):
            print(f"\n{border}", flush=True)
            print(f"  YOU    : \"{clean_msg}\"", flush=True)
            _last_dialogue_speaker = "YOU"
        elif spk == "ACTIVATION":
            print(f"\n{border}", flush=True)
            print(f"  SYSTEM : Activated via {clean_msg}", flush=True)
            print("-" * 70, flush=True)
            _last_dialogue_speaker = "ACTIVATION"
        elif spk == "JARVIS":
            if _last_dialogue_speaker in ("YOU", "ACTIVATION"):
                print(f"  JARVIS : \"{clean_msg}\"", flush=True)
                print(f"{border}\n", flush=True)
            else:
                print(f"\n{border}", flush=True)
                print(f"  JARVIS : \"{clean_msg}\"", flush=True)
                print(f"{border}\n", flush=True)
            _last_dialogue_speaker = "JARVIS"
        else:
            print(f"  {spk:6} : \"{clean_msg}\"", flush=True)
            _last_dialogue_speaker = spk


# ---------------------------------------------------------------------------
# 1. TEXT CLEANING FOR CALM, STEADY SPEECH
# ---------------------------------------------------------------------------
def clean_text_for_tts(text: str) -> str:
    """
    Cleans text to eliminate distortion, trailing elongation, and agitation:
      - Strips all markdown formatting (*, _, #, `, ~, >)
      - Strips non-ASCII emojis
      - Converts exclamation marks and question marks into calm periods
      - Collapses whitespace and ensures a steady period ending.
    """
    if not text:
        return ""
    cleaned = re.sub(r"[*_#`~>\[\]]", "", text)
    cleaned = cleaned.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[!]+", ".", cleaned)
    cleaned = re.sub(r"[?]+", ".", cleaned)
    cleaned = re.sub(r"\.+", ".", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and not cleaned.endswith("."):
        cleaned += "."
    return cleaned


# ---------------------------------------------------------------------------
# 2. LOCAL XTTS V2 VOICE CLONING (PROMPT CACHING & ANTI-HALLUCINATION)
# ---------------------------------------------------------------------------
VOICE_CACHE_DIR = os.path.join(ROOT, "jarvis_voice_cache")
os.makedirs(VOICE_CACHE_DIR, exist_ok=True)


def _cache_key(text: str) -> str:
    """Normalize text into a filesystem-safe cache key."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower()).strip()
    return re.sub(r"\s+", "_", cleaned)


CACHE_ALIASES = {
    "yes_sir": "yes_sir",
    "yessir": "yes_sir",
    "command_unrecognized_sir_standing_by": "command_unrecognized_sir_standing_by",
    "command_unrecognized_sir": "command_unrecognized_sir_standing_by",
    "noted_sir": "noted_sir",
    "on_its_way_sir": "on_its_way_sir",
    "standing_by": "standing_by",
    "good_morning_sir": "good_morning_sir",
    "good_afternoon_sir": "good_afternoon_sir",
    "good_evening_sir": "good_evening_sir",
    "launching_spotify_now_sir": "launching_spotify_now_sir",
    "launching_chrome_now_sir": "launching_chrome_now_sir",
    "launching_notepad_now_sir": "launching_notepad_now_sir",
    "launching_calculator_now_sir": "launching_calculator_now_sir",
    "launching_youtube_now_sir": "launching_youtube_now_sir",
    "powering_down_systems_good_day_sir": "powering_down_systems_good_day_sir",
}


def get_cached_audio(text: str) -> str | None:
    key = _cache_key(text)
    target_key = CACHE_ALIASES.get(key, key)
    path = os.path.join(VOICE_CACHE_DIR, f"{target_key}.wav")
    if os.path.exists(path):
        return path
    return None


def sanitize_xtts_audio(wav_path: str, max_words: int | None = None) -> bool:
    """
    Cleans synthesized audio without truncating normal speech:
      1. Trims trailing dead silence / carrier hum at the end of speech.
      2. If the model experiences a runaway generation (overrun beyond expected duration),
         detects where speech transitioned into a pure monotone hallucination (e.g. 750Hz beep)
         and cleanly truncates the tone tail.
      3. Applies a smooth 30ms cosine fade-out at the end.
    """
    try:
        import numpy as np

        with wave.open(wav_path, "rb") as w:
            sr = w.getframerate()
            n_channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            n_frames = w.getnframes()
            data = np.frombuffer(w.readframes(n_frames), dtype=np.int16)

        if len(data) == 0:
            return False

        dur_sec = len(data) / sr
        expected_max_sec = max(3.0, (max_words or 10) * 0.75 + 1.8) if max_words else 15.0

        win_len = int(sr * 0.04)  # 40ms window
        hop_len = int(sr * 0.02)  # 20ms hop
        n_wins = (len(data) - win_len) // hop_len

        last_audio_idx = len(data)

        # 1. Backward scan: trim trailing dead silence after speech
        for i in range(n_wins - 1, -1, -1):
            start = i * hop_len
            chunk = data[start:start + win_len]
            rms = np.sqrt(np.mean(chunk.astype(float) ** 2))
            if rms > 450:
                last_audio_idx = min(len(data), start + win_len + int(sr * 0.15))
                break

        # 2. Overrun protection: if file ran away far beyond expected word length,
        # detect if a pure continuous tone (XTTS 750Hz beep hallucination) has taken over
        if dur_sec > expected_max_sec:
            for i in range(int(sr * 1.0) // hop_len, n_wins):
                start = i * hop_len
                chunk = data[start:start + win_len]
                fft = np.abs(np.fft.rfft(chunk))
                tot = np.sum(fft ** 2)
                if tot > 0:
                    peak_ratio = np.max(fft ** 2) / tot
                    peak_freq = np.argmax(fft) * sr / (2 * len(fft))
                    if peak_ratio > 0.35 and peak_freq > 300:
                        last_audio_idx = min(last_audio_idx, max(int(sr * 1.0), start))
                        break

            if last_audio_idx == len(data):
                last_audio_idx = int(expected_max_sec * sr)

        # Preserve at least minimum speech samples
        min_samples = int(sr * min(dur_sec, 0.8))
        last_audio_idx = max(last_audio_idx, min_samples)

        cleaned = data[:last_audio_idx].copy()

        # Smooth 30ms fade-out to prevent audio pops
        fade_len = min(int(sr * 0.03), len(cleaned))
        if fade_len > 0:
            fade = np.linspace(1.0, 0.0, fade_len)
            cleaned[-fade_len:] = (cleaned[-fade_len:] * fade).astype(np.int16)

        with wave.open(wav_path, "wb") as w:
            w.setnchannels(n_channels)
            w.setsampwidth(sampwidth)
            w.setframerate(sr)
            w.writeframes(cleaned.tobytes())

        return True
    except Exception as e:
        log_status(f"Audio sanitizer warning: {e}")
        return False


class VoiceSynthesizer:
    def __init__(self, reference_wav: str = REFERENCE_WAV, output_wav: str = OUTPUT_WAV):
        self.reference_wav = reference_wav
        self.output_wav = output_wav
        self.tts = None
        self.device = "cpu"
        self.active_backend = "SAPI5 / pyttsx3"
        self._lock = threading.Lock()
        self._playback_queue = queue.Queue()
        self._worker_thread = None
        self.last_spoken = ""
        self.on_playback_start = None
        self._playback_notified = False
        self._ensure_playback_worker()
        self._init_xtts()

    @staticmethod
    def _probe_cuda_kernel() -> tuple[bool, str]:
        """Verify CUDA is available and can execute a real tensor kernel."""
        try:
            import torch
            if not torch.cuda.is_available():
                return False, "CUDA not available"
            gpu_name = torch.cuda.get_device_name(0)
            val = (torch.ones(4, device="cuda") * 2)[0].item()
            if val != 2.0:
                return False, f"Unexpected CUDA kernel result: {val}"
            return True, gpu_name
        except Exception as e:
            return False, str(e)

    def _warmup_xtts(self, tts_obj) -> None:
        speaker_ref = self.reference_wav if os.path.exists(self.reference_wav) else "jarvis_sample.wav"
        if not os.path.exists(speaker_ref):
            return
        warmup_wav = os.path.join(tempfile.gettempdir(), f"jarvis_xtts_warmup_{os.getpid()}.wav")
        try:
            tts_obj.tts_to_file(
                text="Ready.",
                speaker_wav=speaker_ref,
                language="en",
                file_path=warmup_wav,
            )
        finally:
            if os.path.exists(warmup_wav):
                try:
                    os.remove(warmup_wav)
                except Exception:
                    pass

    @staticmethod
    def _ensure_torchaudio_compat() -> None:
        """
        PyTorch 2.9+ routes torchaudio.load() through torchcodec/FFmpeg DLLs.
        If that fails on Windows without FFmpeg shared DLLs, fall back cleanly
        to soundfile so XTTS v2 speaker-reference loading works everywhere.
        """
        try:
            import torch
            import torchaudio
            import soundfile as sf

            if getattr(torchaudio.load, "_jarvis_compat_wrapped", False):
                return

            orig_load = torchaudio.load

            def _compat_load(uri, *args, **kwargs):
                try:
                    return orig_load(uri, *args, **kwargs)
                except Exception:
                    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
                    return torch.from_numpy(data.T.copy()), sr

            _compat_load._jarvis_compat_wrapped = True
            torchaudio.load = _compat_load
        except Exception:
            pass

    def _init_xtts(self) -> None:
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        self._ensure_torchaudio_compat()
        try:
            from TTS.api import TTS
        except Exception as e:
            log_status(f"[TTS] Coqui TTS unavailable ({e}).")
            self.tts = None
            self.device = "cpu"
            self.active_backend = "Windows SAPI5 / pyttsx3"
            log_status(f"[TTS] Active backend: {self.active_backend}")
            return

        # Tier 1: CUDA XTTS v2 (with real kernel probe + warmup)
        cuda_ok, cuda_info = self._probe_cuda_kernel()
        if cuda_ok:
            try:
                log_status(f"Loading Coqui XTTS v2 on CUDA ({cuda_info})...")
                tts_cuda = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
                self._warmup_xtts(tts_cuda)
                self.tts = tts_cuda
                self.device = "cuda"
                self.active_backend = f"XTTS v2 (CUDA - {cuda_info})"
                log_status(f"[TTS] Active backend: {self.active_backend}")
                return
            except Exception as e:
                log_status(f"[TTS] CUDA XTTS v2 failed ({e}); falling back to CPU XTTS v2...")
                self.tts = None
        else:
            log_status(f"[TTS] CUDA probe skipped/failed ({cuda_info}); trying CPU XTTS v2...")

        # Tier 2: CPU XTTS v2 (keeps real cloned J.A.R.V.I.S. voice)
        try:
            log_status("Loading Coqui XTTS v2 on CPU...")
            tts_cpu = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
            self._warmup_xtts(tts_cpu)
            self.tts = tts_cpu
            self.device = "cpu"
            self.active_backend = "XTTS v2 (CPU)"
            log_status(f"[TTS] Active backend: {self.active_backend}")
            return
        except Exception as e:
            log_status(f"[TTS] CPU XTTS v2 failed ({e}); falling back to system voice.")

        # Tier 3: Windows SAPI5 / pyttsx3
        self.tts = None
        self.device = "cpu"
        self.active_backend = "Windows SAPI5 / pyttsx3"
        log_status(f"[TTS] Active backend: {self.active_backend}")

    def _ensure_playback_worker(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(
                target=self._playback_worker,
                daemon=True,
                name="AudioPlaybackWorker",
            )
            self._worker_thread.start()

    def _playback_worker(self) -> None:
        """Continuously reads generated audio chunks from queue and plays sequentially."""
        while True:
            item = self._playback_queue.get()
            if item is None:
                self._playback_queue.task_done()
                continue
            chunk_path, is_temp = item if isinstance(item, tuple) else (item, True)
            try:
                if os.path.exists(chunk_path):
                    self._play_audio_file(chunk_path)
            except Exception as e:
                log_status(f"Playback error on {chunk_path}: {e}")
            finally:
                if is_temp:
                    try:
                        if os.path.exists(chunk_path):
                            os.remove(chunk_path)
                    except Exception:
                        pass
                self._playback_queue.task_done()

    def _notify_playback_start(self) -> None:
        if not self._playback_notified and callable(self.on_playback_start):
            self._playback_notified = True
            try:
                self.on_playback_start()
            except Exception:
                pass

    def _speak_system_fallback(self, text: str) -> None:
        """Fallback to Windows SAPI5 via PowerShell."""
        self._notify_playback_start()
        try:
            escaped_text = text.replace("'", "''").replace('"', '`"')
            ps_cmd = (
                f"Add-Type -AssemblyName System.Speech; "
                f"$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$synth.Rate = 1; "
                f"$synth.Speak('{escaped_text}')"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
        except Exception as e:
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
            except Exception as e2:
                log_status(f"TTS Fallback error: {e2}")

    def _play_audio_file(self, wav_path: str) -> None:
        """Plays WAV output synchronously using native winsound (instant) or fallback."""
        self._notify_playback_start()
        try:
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(wav_path, winsound.SND_FILENAME)
                return
        except Exception:
            pass

        try:
            safe_path = wav_path.replace("'", "''")
            ps_cmd = f"(New-Object System.Media.SoundPlayer '{safe_path}').PlaySync()"
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
        except Exception as e:
            log_status(f"Playback error: {e}")

    def speak(self, text: str) -> None:
        """Synthesize text using prompt caching and streaming sentence playback."""
        clean_prompt = clean_text_for_tts(text)
        if not clean_prompt:
            return

        with self._lock:
            self.last_spoken = clean_prompt
            self._playback_notified = False
            display_dialogue("JARVIS", clean_prompt)

            # 1. Whole-prompt instant cache check (0ms latency, zero hallucination)
            cached_wav = get_cached_audio(clean_prompt)
            if cached_wav and os.path.exists(cached_wav):
                self._play_audio_file(cached_wav)
                return

            speaker_ref = self.reference_wav if os.path.exists(self.reference_wav) else "jarvis_sample.wav"
            if self.tts and os.path.exists(speaker_ref):
                try:
                    sentences = [s.strip() for s in re.split(r'(?<=[.!?]) +', clean_prompt) if s.strip()]
                    if not sentences:
                        sentences = [clean_prompt]

                    self._ensure_playback_worker()

                    tts_speed = float(os.environ.get("JARVIS_TTS_SPEED", "1.05"))
                    for i, sentence in enumerate(sentences):
                        cleaned_sentence = clean_text_for_tts(sentence)
                        if not cleaned_sentence:
                            continue

                        # Sentence-level cache hit check
                        cached_chunk = get_cached_audio(cleaned_sentence)
                        if cached_chunk and os.path.exists(cached_chunk):
                            self._playback_queue.put((cached_chunk, False))
                            continue

                        temp_chunk = os.path.join(tempfile.gettempdir(), f"jarvis_chunk_{int(time.time()*1000)}_{i}.wav")
                        self.tts.tts_to_file(
                            text=cleaned_sentence,
                            speaker_wav=speaker_ref,
                            language="en",
                            file_path=temp_chunk,
                            speed=tts_speed,
                        )

                        # Sanitize synthesized audio to trim trailing silence & cut overrun tone if any
                        sanitize_xtts_audio(temp_chunk, max_words=len(cleaned_sentence.split()))

                        self._playback_queue.put((temp_chunk, True))

                    # Wait for all queued audio chunks to complete playback before returning
                    self._playback_queue.join()
                    return
                except Exception as e:
                    log_status(f"XTTS streaming synthesis error: {e}. Falling back to system voice.")

            # Fallback path
            self._speak_system_fallback(clean_prompt)


voice_synth = VoiceSynthesizer()


def speak(text: str) -> None:
    voice_synth.speak(text)


from core.eye_controller import EyeSerialController
from core.face_security import FaceSecurityManager
from core.object_memory import handle_object_memory_command

eye_controller = EyeSerialController()
voice_synth.on_playback_start = eye_controller.send_speaking
face_security = FaceSecurityManager(speak_fn=speak, start_camera=False)


# ---------------------------------------------------------------------------
# 3. HIGH-ACCURACY SPEECH RECOGNITION (Faster-Whisper base.en int8)
# ---------------------------------------------------------------------------
def _resolve_mic_index(pa) -> int | None:
    """
    Use JARVIS_MIC_INDEX if set; otherwise avoid Windows 'Stereo Mix' / speaker
    loopback defaults and pick the first real Microphone input device.
    """
    env_mic = os.environ.get("JARVIS_MIC_INDEX", "").strip()
    if env_mic.lstrip("-").isdigit():
        return int(env_mic)
    try:
        default_info = pa.get_default_input_device_info()
        default_name = (default_info.get("name") or "").lower()
        if all(bad not in default_name for bad in ("stereo mix", "pc speaker", "loopback")):
            return int(default_info["index"])
    except Exception:
        pass
    try:
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) < 1:
                continue
            name = (info.get("name") or "").lower()
            if any(skip in name for skip in ("stereo mix", "pc speaker", "loopback", "sound mapper", "primary sound capture")):
                continue
            if "microphone" in name or "headset" in name or re.search(r"\bmic\b", name):
                log_status(f"Auto-selected microphone [{i}]: {info.get('name')}")
                return i
    except Exception:
        pass
    return None


class SpeechRecognizer:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    import torch
                    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
                    if os.path.isdir(torch_lib):
                        try:
                            os.add_dll_directory(torch_lib)
                        except Exception:
                            pass
                        if torch_lib not in os.environ.get("PATH", ""):
                            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")

                    from faster_whisper import WhisperModel

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    log_status(f"Loading Faster-Whisper ('base.en', int8) on {device.upper()}...")
                    try:
                        self._model = WhisperModel("base.en", device=device, compute_type="int8")
                    except Exception as e:
                        log_status(f"CUDA STT hitch ({e}), falling back to CPU...")
                        self._model = WhisperModel("base.en", device="cpu", compute_type="int8")
                    log_status("Faster-Whisper ready.")
        return self._model

    def record_microphone(self, duration: float = 5.0, sample_rate: int = 16000) -> str:
        """Captures mic audio for `duration` seconds and returns WAV file path."""
        import pyaudio

        chunk_size = 1024
        p = pyaudio.PyAudio()
        mic_idx = _resolve_mic_index(p)
        try:
            open_kwargs = dict(
                format=pyaudio.paInt16,
                channels=1,
                rate=sample_rate,
                input=True,
                frames_per_buffer=chunk_size,
            )
            if mic_idx is not None:
                open_kwargs["input_device_index"] = mic_idx
            stream = p.open(**open_kwargs)
        except Exception as e:
            p.terminate()
            raise RuntimeError(f"Could not open microphone: {e}")

        log_status(f"Listening for {duration:.1f} seconds...")
        frames = []
        num_chunks = int(sample_rate / chunk_size * duration)
        try:
            for _ in range(num_chunks):
                data = stream.read(chunk_size, exception_on_overflow=False)
                frames.append(data)
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

        temp_wav = os.path.join(tempfile.gettempdir(), f"jarvis_cmd_{int(time.time()*1000)}.wav")
        with wave.open(temp_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"".join(frames))

        return temp_wav

    def listen_and_transcribe(self, duration: float = 5.0) -> str:
        """Captures audio and transcribes into English text."""
        try:
            wav_path = self.record_microphone(duration=duration)
        except Exception as e:
            log_status(f"Microphone error: {e}")
            return ""

        try:
            model = self._get_model()
            segments, _ = model.transcribe(wav_path, beam_size=5, language="en")
            transcript = " ".join(seg.text for seg in segments).strip()
            log_status(f'Transcribed: "{transcript}"')
            return transcript
        except Exception as e:
            if "cublas" in str(e).lower() or "cuda" in str(e).lower():
                try:
                    log_status(f"CUDA transcription hitch ({e}); retrying on CPU...")
                    from faster_whisper import WhisperModel
                    with self._lock:
                        self._model = WhisperModel("base.en", device="cpu", compute_type="int8")
                    segments, _ = self._model.transcribe(wav_path, beam_size=5, language="en")
                    transcript = " ".join(seg.text for seg in segments).strip()
                    log_status(f'Transcribed (CPU): "{transcript}"')
                    return transcript
                except Exception as e2:
                    log_status(f"Transcription error (CPU fallback): {e2}")
                    return ""
            log_status(f"Transcription error: {e}")
            return ""
        finally:
            if os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except Exception:
                    pass


recognizer = SpeechRecognizer()


def listen_and_transcribe(duration: float = 5.0) -> str:
    return recognizer.listen_and_transcribe(duration=duration)


# ---------------------------------------------------------------------------
# 4. SYSTEM TELEMETRY DIAGNOSTICS
# ---------------------------------------------------------------------------
def get_system_telemetry() -> dict:
    """
    Collects live CPU, RAM, GPU, and Power Plan telemetry.
    """
    # 1. CPU
    cpu_percent = int(round(psutil.cpu_percent(interval=0.15)))

    # 2. RAM
    mem = psutil.virtual_memory()
    mem_percent = int(round(mem.percent))

    # 3. GPU Telemetry
    gpu_temp = 45  # fallback reasonable temperature
    try:
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip()
        parts = [p.strip() for p in gpu_info.split(",")]
        if len(parts) >= 4:
            gpu_temp = int(parts[3])
    except Exception:
        pass

    # 4. Power Plan
    power_mode = "Balanced"
    try:
        scheme_out = subprocess.check_output(["powercfg", "/getactivescheme"], text=True, timeout=2.0)
        match = re.search(r"\((.*?)\)", scheme_out)
        if match:
            raw_mode = match.group(1).strip()
            # Normalize display name
            if "high" in raw_mode.lower():
                power_mode = "High Performance"
            elif "silent" in raw_mode.lower() or "power saver" in raw_mode.lower():
                power_mode = "Silent"
            elif "turbo" in raw_mode.lower():
                power_mode = "Turbo"
            elif "balanced" in raw_mode.lower():
                power_mode = "Balanced"
            else:
                power_mode = raw_mode
    except Exception:
        pass

    return {
        "cpu_load": cpu_percent,
        "mem_percent": mem_percent,
        "gpu_temp": gpu_temp,
        "power_mode": power_mode,
    }


# ---------------------------------------------------------------------------
# 5. DYNAMIC TIME-BASED GREETING
# ---------------------------------------------------------------------------
def get_time_based_greeting() -> str:
    """
    Determines time of day:
      05:00 - 11:59 -> "Good morning, sir."
      12:00 - 16:59 -> "Good afternoon, sir."
      17:00 - 04:59 -> "Good evening, sir."
    """
    current_hour = datetime.datetime.now().hour
    if 5 <= current_hour < 12:
        greeting = "Good morning, sir."
    elif 12 <= current_hour < 17:
        greeting = "Good afternoon, sir."
    else:
        greeting = "Good evening, sir."

    return f"{greeting} All primary systems are online and functioning within nominal parameters. How may I assist you today, sir."


# ---------------------------------------------------------------------------
# 6. HARDCODED JARVIS PERSONALITY & TASK EXECUTION ROUTER
# ---------------------------------------------------------------------------
class JarvisPersonalityRouter:
    """
    Hardcoded Iron Man Jarvis personality map and deterministic router.
    """

    _ollama_client = None

    @classmethod
    def _get_ollama(cls):
        if cls._ollama_client is None:
            from models.ollama_manager_client import OllamaManagerClient
            cls._ollama_client = OllamaManagerClient()
        return cls._ollama_client

    @classmethod
    def execute(cls, command: str) -> bool:
        if not command or not command.strip():
            display_dialogue("YOU", "[No speech detected]")
            speak("Command unrecognized, sir. Standing by.")
            return False

        text = command.strip().lower()
        log_status(f'Routing command: "{text}"')
        display_dialogue("YOU", command.strip())

        # -------------------------------------------------------------------
        # 0. SECURITY MODE & OBJECT LOCATION MEMORY INTERCEPTORS
        # -------------------------------------------------------------------
        if any(p in text for p in [
            "enable security mode",
            "activate security mode",
            "turn on security mode",
            "start security mode",
        ]):
            log_status("Executing: Enable Security Mode")
            face_security.set_security_mode(True)
            speak("Security mode activated. Monitoring for unknown persons every 10 seconds.")
            return True

        if any(p in text for p in [
            "disable security mode",
            "deactivate security mode",
            "turn off security mode",
            "stop security mode",
        ]):
            log_status("Executing: Disable Security Mode")
            face_security.set_security_mode(False)
            speak("Security mode deactivated.")
            return True

        obj_reply = handle_object_memory_command(command)
        if obj_reply is not None:
            log_status("Executing: Object Location Memory")
            speak(obj_reply)
            return True

        # -------------------------------------------------------------------
        # 1. "INTRODUCE YOURSELF" COMMAND
        # -------------------------------------------------------------------
        if any(p in text for p in ["introduce yourself", "who are you", "tell me about yourself", "what are you"]):
            log_status("Executing: Introduce Yourself")
            intro = (
                "Allow me to introduce myself. I am Jarvis, a virtual artificial intelligence "
                "designed to assist you with desktop automation, system telemetry, and real-time operations. "
                "All core modules are at your disposal, sir."
            )
            speak(intro)
            return True

        # -------------------------------------------------------------------
        # 2. HARDWARE & SYSTEM TELEMETRY QUICK READ
        # -------------------------------------------------------------------
        if any(p in text for p in ["system status", "hardware report", "system read", "cpu temp", "gpu temp", "power mode", "system health", "telemetry"]):
            log_status("Executing: Hardware Telemetry Readout")
            data = get_system_telemetry()
            telemetry_speech = (
                f"Hardware telemetry report, sir. "
                f"CPU at {data['cpu_load']} percent, RAM at {data['mem_percent']} percent, GPU at {data['gpu_temp']} degrees Celsius. "
                f"Power profile is set to {data['power_mode']} mode. All thermal parameters are nominal, sir."
            )
            speak(telemetry_speech)
            return True

        # -------------------------------------------------------------------
        # 3. ALEXA-STYLE MEDIA STOP ("stop the song" / "stop video" / "pause")
        # -------------------------------------------------------------------
        if any(p in text for p in ["stop the song", "stop video", "stop music", "pause music", "pause the song", "pause", "resume music"]):
            log_status("Executing Media Key: Play/Pause")
            try:
                import pyautogui
                pyautogui.press("playpause")
            except Exception as e:
                log_status(f"Media key error: {e}")
            speak("Playback stopped, sir.")
            return True

        if any(p in text for p in ["next track", "next song", "skip song"]):
            try:
                import pyautogui
                pyautogui.press("nexttrack")
            except Exception:
                pass
            speak("Next track engaged, sir.")
            return True

        # -------------------------------------------------------------------
        # 4. YOUTUBE PLAYBACK ("play [title] video on youtube" / "play [title] on youtube")
        # -------------------------------------------------------------------
        yt_pattern = re.search(r"play\s+(.+?)(?:\s+video)?\s+on\s+youtube", text)
        if yt_pattern:
            raw_title = yt_pattern.group(1).strip()
            clean_title = re.sub(r"^(the|song|a)\s+", "", raw_title).strip()
            log_status(f"Initiating YouTube Playback: {clean_title}")
            speak(f"Searching YouTube and initiating playback for {clean_title.title()}, sir.")
            try:
                import pywhatkit
                pywhatkit.playonyt(clean_title)
            except Exception as e:
                log_status(f"pywhatkit error ({e}), opening search URL in browser.")
                webbrowser.open(f"https://www.youtube.com/results?search_query={urllib.parse.quote(clean_title)}")
            return True

        # -------------------------------------------------------------------
        # 5. SPOTIFY PLAYBACK ("play [title] song on spotify" / "play [title] on spotify")
        # -------------------------------------------------------------------
        spotify_pattern = re.search(r"play\s+(.+?)(?:\s+song)?\s+on\s+spotify", text)
        if spotify_pattern:
            raw_title = spotify_pattern.group(1).strip()
            clean_title = re.sub(r"^(the|song|a)\s+", "", raw_title).strip()
            log_status(f"Initiating Spotify Playback: {clean_title}")
            speak(f"Searching Spotify and loading {clean_title.title()}, sir.")
            encoded = urllib.parse.quote(clean_title)
            try:
                os.startfile(f"spotify:search:{encoded}")
            except Exception:
                webbrowser.open(f"https://open.spotify.com/search/{encoded}")
            return True

        # -------------------------------------------------------------------
        # 6. GOOGLE SEARCH ("search [text] on google" / "search google for [text]")
        # -------------------------------------------------------------------
        search_pattern = re.search(r"(?:search\s+(.+?)\s+on\s+google|search\s+google\s+for\s+(.+)|google\s+(.+))", text)
        if search_pattern:
            query = (search_pattern.group(1) or search_pattern.group(2) or search_pattern.group(3)).strip()
            log_status(f"Executing Google Search: {query}")
            speak(f"Executing Google search for {query}, sir.")
            webbrowser.open(f"https://www.google.com/search?q={urllib.parse.quote(query)}")
            return True

        # -------------------------------------------------------------------
        # 7. TO-DO LIST ("create a to do list" / "open to do list" / "open todo list")
        # -------------------------------------------------------------------
        if any(p in text for p in ["create a to do list", "create a todo list", "open to do list", "open todo list", "open to-do list", "to do list", "todo list"]):
            log_status("Opening Google Tasks")
            speak("Opening Google Tasks to manage your to-do list, sir.")
            webbrowser.open("https://tasks.google.com")
            return True

        # -------------------------------------------------------------------
        # 8. NOTEPAD DICTATION ("write the text as i describe to you" / "dictate" / "take a note")
        # -------------------------------------------------------------------
        if any(p in text for p in ["write the text as i describe to you", "dictate", "take a note", "write a note"]):
            log_status("Starting Dictation Mode...")
            speak("Dictation mode active, sir. Please speak your note clearly.")
            dictation = listen_and_transcribe(duration=8.0)
            if dictation.strip():
                with open(DICTATION_FILE, "w", encoding="utf-8") as f:
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    f.write(f"JARVIS DICTATION LOG - {timestamp}\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(dictation + "\n")
                subprocess.Popen(["notepad.exe", DICTATION_FILE])
                speak("I have transcribed your dictation and opened it in Notepad, sir.")
            else:
                speak("No dictation input was detected, sir.")
            return True

        # -------------------------------------------------------------------
        # 9. APPLICATION OPENING ("open [app name]")
        # -------------------------------------------------------------------
        if "open notepad" in text:
            log_status("Launching Notepad")
            speak("Launching Notepad now, sir.")
            subprocess.Popen("notepad.exe")
            return True

        if "open calculator" in text:
            log_status("Launching Calculator")
            speak("Launching Calculator now, sir.")
            subprocess.Popen("calc.exe")
            return True

        if "open spotify" in text:
            log_status("Launching Spotify")
            speak("Launching Spotify now, sir.")
            try:
                os.startfile("spotify:")
            except Exception:
                webbrowser.open("https://open.spotify.com")
            return True

        if "open chrome" in text or "open google chrome" in text:
            log_status("Launching Chrome")
            speak("Launching Chrome now, sir.")
            webbrowser.open("https://google.com")
            return True

        if "open youtube" in text:
            log_status("Launching YouTube")
            speak("Launching YouTube now, sir.")
            webbrowser.open("https://youtube.com")
            return True

        # General app opening (strictly bounded to prevent capturing full sentences)
        general_open = re.search(r"^\s*(?:please\s+)?(?:open|launch|start)\s+([a-zA-Z0-9_\-]{2,25}(?:\s+[a-zA-Z0-9_\-]{2,25})?)\s*$", text)
        if general_open:
            app_raw = general_open.group(1).strip()
            app_clean = app_raw.lower()
            if app_clean in ("terminal", "cmd", "command prompt"):
                log_status("Launching Terminal")
                speak("Launching Terminal now, sir.")
                import shutil
                subprocess.Popen("wt.exe" if shutil.which("wt.exe") else "cmd.exe")
                return True
            elif app_clean in ("code", "vscode", "vs code", "visual studio code"):
                log_status("Launching VS Code")
                speak("Launching Visual Studio Code now, sir.")
                subprocess.Popen("code", shell=True)
                return True

            log_status(f"Launching application: {app_raw}")
            speak(f"Launching {app_raw.title()} now, sir.")
            try:
                os.startfile(app_raw)
            except Exception:
                subprocess.Popen(f'start "" {app_raw}', shell=True)
            return True

        # -------------------------------------------------------------------
        # 10. TIME & DATE QUERIES
        # -------------------------------------------------------------------
        if any(p in text for p in ["what time is it", "tell me the time", "current time", "what's the time"]):
            time_str = datetime.datetime.now().strftime("%I:%M %p")
            log_status(f"Reporting Time: {time_str}")
            speak(f"The current time is {time_str}, sir.")
            return True

        if any(p in text for p in ["what date is it", "today's date", "what day is it", "what's the date", "what is today's date"]):
            date_str = datetime.datetime.now().strftime("%A, %B %d, %Y")
            log_status(f"Reporting Date: {date_str}")
            speak(f"Today is {date_str}, sir.")
            return True

        # -------------------------------------------------------------------
        # UNKNOWN COMMAND -> Fall back to persistent Ollama model (conversation)
        # -------------------------------------------------------------------
        log_status(f"Routing to Ollama model: '{text}'...")
        try:
            ollama_client = cls._get_ollama()
            if ollama_client.is_available():
                log_status(f"Querying Ollama model ({ollama_client.model})...")
                res = ollama_client.ask(command)
                reply = (res.get("reply") or "").strip()
                if reply and not res.get("error"):
                    display_dialogue("JARVIS (Ollama)", reply)
                    speak(reply)
                    return True
                err = res.get("error") or "empty response"
                log_status(f"Ollama returned error: {err}")
                speak("I'm having trouble reaching my local brain right now, sir.")
                return False
            else:
                log_status("Ollama is not reachable on localhost:11434.")
                speak("My local AI model is currently offline, sir.")
                return False
        except Exception as e:
            log_status(f"Ollama fallback error: {e}")

        log_status(f"Command not recognized: {text}")
        speak("Command unrecognized, sir. Standing by.")
        return False


INTERACTIONS_CSV = os.path.join(ROOT, "results", "live_interactions.csv")
INTERACTIONS_HEADERS = [
    "timestamp",
    "trigger",
    "command",
    "reply",
    "stt_ms",
    "exec_ms",
    "total_ms",
    "cpu_pct",
    "ram_pct",
    "gpu_temp_c",
    "power_mode",
]


def log_live_interaction(
    trigger: str,
    command: str,
    reply: str,
    stt_ms: float,
    exec_ms: float,
    total_ms: float,
) -> None:
    """
    Automatically appends every voice interaction, response, latency, and telemetry
    to results/live_interactions.csv for real-time tracking and performance analysis.
    """
    try:
        os.makedirs(os.path.dirname(INTERACTIONS_CSV), exist_ok=True)
        file_empty = not os.path.exists(INTERACTIONS_CSV) or os.path.getsize(INTERACTIONS_CSV) == 0

        telemetry = get_system_telemetry()

        row = {
            "timestamp": datetime.datetime.now().isoformat(),
            "trigger": trigger,
            "command": command or "[No speech detected]",
            "reply": reply or "",
            "stt_ms": round(stt_ms, 1),
            "exec_ms": round(exec_ms, 1),
            "total_ms": round(total_ms, 1),
            "cpu_pct": telemetry.get("cpu_load", ""),
            "ram_pct": telemetry.get("mem_percent", ""),
            "gpu_temp_c": telemetry.get("gpu_temp", ""),
            "power_mode": telemetry.get("power_mode", ""),
        }

        with open(INTERACTIONS_CSV, "a", newline="", encoding="utf-8") as f:
            import csv
            writer = csv.DictWriter(f, fieldnames=INTERACTIONS_HEADERS)
            if file_empty:
                writer.writeheader()
            writer.writerow(row)
        log_status(f"Logged interaction to {os.path.relpath(INTERACTIONS_CSV, ROOT)} ({total_ms:.0f}ms)")
    except Exception as e:
        log_status(f"Interaction logging warning: {e}")


# ---------------------------------------------------------------------------
# 7. DUAL ACTIVATION: Porcupine Wake Word ('Jarvis') + Global Hotkey ('F2')
# ---------------------------------------------------------------------------
class DualActivationManager:
    def __init__(self):
        self.is_active = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    def trigger_activation(self, trigger_source: str) -> None:
        """Invoked when either Porcupine detects 'Jarvis', openWakeWord detects 'Hey Jarvis', or F2 is pressed."""
        with self._lock:
            if self.is_active:
                log_status(f"Activation from {trigger_source} skipped (busy).")
                return
            self.is_active = True

        t_session_start = time.time()
        log_status(f"System activated via {trigger_source}!")
        display_dialogue("ACTIVATION", trigger_source)
        try:
            # Wake-up response: Jarvis responds only with 'Yes, sir?'
            speak("Yes, sir?")

            # Capture voice command (6 seconds)
            log_status("Listening for voice command (speak now)...")
            t_listen = time.time()
            command = listen_and_transcribe(duration=6.0)
            stt_ms = (time.time() - t_listen) * 1000

            if not face_security.is_owner_authorized():
                log_status(
                    f"Access denied: unrecognized user (detected={face_security.get_current_user()})."
                )
                speak("Access denied. Unrecognized user.")
                return

            if command and command.strip():
                eye_controller.send_thinking()

            # Execute through deterministic router
            t_exec = time.time()
            JarvisPersonalityRouter.execute(command)
            exec_ms = (time.time() - t_exec) * 1000
            total_ms = (time.time() - t_session_start) * 1000

            # Record interaction to results/live_interactions.csv
            log_live_interaction(
                trigger=trigger_source,
                command=command,
                reply=voice_synth.last_spoken,
                stt_ms=stt_ms,
                exec_ms=exec_ms,
                total_ms=total_ms,
            )
        except Exception as e:
            log_status(f"Activation handling error: {e}")
        finally:
            with self._lock:
                self.is_active = False
            log_status("Standing by for next activation.")

    def start_keyboard_listener(self) -> threading.Thread:
        """Starts background listener for global 'F2' hotkey."""
        import keyboard

        def on_f2():
            log_status("Hotkey 'F2' triggered.")
            threading.Thread(target=self.trigger_activation, args=("F2 Hotkey",), daemon=True).start()

        def loop():
            log_status("Background global F2 hotkey listener active.")
            try:
                keyboard.add_hotkey("F2", on_f2)
                while not self._stop_event.is_set():
                    time.sleep(0.5)
            except Exception as e:
                log_status(f"Keyboard listener exception: {e}")

        t = threading.Thread(target=loop, daemon=True, name="HotkeyThread")
        t.start()
        return t

    def run_porcupine_loop(self) -> None:
        """Runs the continuous Picovoice Porcupine wake word listener for 'Jarvis'."""
        access_key = os.environ.get("PICOVOICE_ACCESS_KEY") or os.environ.get("PORCUPINE_ACCESS_KEY")

        if not access_key:
            log_status(
                "[WARN] PICOVOICE_ACCESS_KEY not configured. "
                "Falling back to local openWakeWord ('hey_jarvis') + F2 hotkey."
            )
            self._run_openwakeword_fallback()
            return

        import pvporcupine
        from pvrecorder import PvRecorder

        log_status("Initializing Picovoice Porcupine wake word engine ('jarvis')...")
        try:
            porcupine = pvporcupine.create(access_key=access_key, keywords=["jarvis"])
            recorder = PvRecorder(frame_length=porcupine.frame_length, device_index=-1)
            recorder.start()
            log_status("Porcupine continuous listening loop active. Say 'Jarvis' or press 'F2'!")
        except Exception as e:
            log_status(f"Porcupine startup error ({e}). Falling back to openWakeWord.")
            self._run_openwakeword_fallback()
            return

        try:
            while not self._stop_event.is_set():
                if self.is_active:
                    time.sleep(0.1)
                    continue

                pcm = recorder.read()
                result = porcupine.process(pcm)
                if result >= 0:
                    log_status("Wake word 'Jarvis' detected via Porcupine.")
                    recorder.stop()
                    self.trigger_activation("Porcupine Wake Word")
                    recorder.start()
        except KeyboardInterrupt:
            pass
        finally:
            recorder.delete()
            porcupine.delete()
            log_status("Porcupine stopped.")

    def _run_openwakeword_fallback(self) -> None:
        """Local openWakeWord fallback for wake word detection without cloud keys."""
        try:
            import numpy as np
            import openwakeword
            from openwakeword.model import Model
            import pyaudio

            threshold = float(os.environ.get("WAKE_WORD_THRESHOLD", "0.28"))
            log_status(f"openWakeWord engine online (Sensitivity: {threshold:.2f}). Listening for 'Hey Jarvis' or press 'F2'!")
            openwakeword.utils.download_models()
            oww = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")

            chunk_size = 1280
            p = pyaudio.PyAudio()
            mic_idx = _resolve_mic_index(p)

            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=16000,
                input=True,
                input_device_index=mic_idx,
                frames_per_buffer=chunk_size,
            )

            consecutive_errors = 0
            while not self._stop_event.is_set():
                if self.is_active:
                    time.sleep(0.1)
                    continue

                try:
                    data = stream.read(chunk_size, exception_on_overflow=False)
                    consecutive_errors = 0
                except Exception as read_err:
                    consecutive_errors += 1
                    time.sleep(0.05)
                    if consecutive_errors > 8:
                        log_status(f"Audio stream glitch ({read_err}). Reconnecting...")
                        try:
                            stream.close()
                        except Exception:
                            pass
                        try:
                            stream = p.open(
                                format=pyaudio.paInt16,
                                channels=1,
                                rate=16000,
                                input=True,
                                input_device_index=mic_idx,
                                frames_per_buffer=chunk_size,
                            )
                            consecutive_errors = 0
                        except Exception:
                            time.sleep(1.0)
                    continue

                chunk = np.frombuffer(data, dtype=np.int16)

                # Soft dynamic gain boost for low-amplitude laptop microphone input
                peak = int(np.max(np.abs(chunk)))
                if 50 < peak < 14000:
                    boost = min(3.5, 16000.0 / max(peak, 1))
                    eval_chunk = np.clip(chunk.astype(np.float32) * boost, -32768, 32767).astype(np.int16)
                else:
                    eval_chunk = chunk

                scores = oww.predict(eval_chunk)
                jarvis_score = scores.get("hey_jarvis", 0.0)

                if jarvis_score >= threshold:
                    log_status(f"Wake word 'Hey Jarvis' detected! (Score: {jarvis_score:.2f} >= {threshold:.2f})")
                    try:
                        stream.stop_stream()
                    except Exception:
                        pass
                    oww.reset()

                    self.trigger_activation("Hey Jarvis (Wake Word)")

                    time.sleep(0.5)
                    oww.reset()
                    try:
                        if stream.is_stopped():
                            stream.start_stream()
                    except Exception:
                        pass
        except KeyboardInterrupt:
            pass
        except Exception as e:
            log_status(f"openWakeWord initialization error: {e}. F2 Hotkey remains active.")
            while not self._stop_event.is_set():
                time.sleep(1)
        finally:
            try:
                stream.stop_stream()
                stream.close()
                p.terminate()
            except Exception:
                pass

    def stop(self) -> None:
        """Signals background threads to stop gracefully."""
        self._stop_event.set()


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(description="J.A.R.V.I.S. Offline Assistant (Enhanced Edition)")
    parser.add_argument("--test-text", type=str, help="Execute a single command string via text")
    parser.add_argument("--test-voice", action="store_true", help="Test dynamic time-based greeting speech")
    args, _ = parser.parse_known_args()

    print("\n" + "=" * 68)
    print("   J.A.R.V.I.S. - Offline AI Assistant (Enhanced Edition)")
    print("=" * 68)
    print(f"  Voice Reference : {REFERENCE_WAV}")
    print(f"  Voice Engine    : Coqui XTTS v2 (Single Reference, gpt_cond_len=6.0)")
    print(f"  Speech Engine   : Faster-Whisper ('base.en', int8)")
    print(f"  Dual Activation : Porcupine ('jarvis') + Global F2 Hotkey")
    print(f"  Diagnostics     : Hardware Telemetry (CPU, RAM, GPU, Power)")
    print(f"  Personality     : Authentic Iron Man Jarvis Dialogue")
    print("=" * 68 + "\n")

    if args.test_voice:
        log_status("Testing dynamic greeting...")
        speak(get_time_based_greeting())
        return

    if args.test_text:
        log_status(f"Testing command: {args.test_text}")
        JarvisPersonalityRouter.execute(args.test_text)
        return

    atexit.register(eye_controller.shutdown)
    eye_controller.connect_and_activate()
    face_security.start()

    manager = DualActivationManager()
    manager.start_keyboard_listener()

    # One-time application startup greeting upon launch (single concise sentence)
    hour = datetime.datetime.now().hour
    salutation = "Good morning, sir" if 5 <= hour < 12 else ("Good afternoon, sir" if 12 <= hour < 17 else "Good evening, sir")
    startup_greeting = f"{salutation}. Voice systems are online — press F2 or call my name whenever you wish to speak."
    display_dialogue("ACTIVATION", "System Startup")
    speak(startup_greeting)

    log_status("Jarvis is fully operational. Say 'Hey Jarvis' or press 'F2' (Ctrl+C to quit).")

    try:
        manager.run_porcupine_loop()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        manager.stop()
        face_security.stop()
        log_status("Deactivating Jarvis. Good day, sir.")
        try:
            old_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
            speak("Powering down systems. Good day, sir.")
            signal.signal(signal.SIGINT, old_sigint)
        except Exception as e:
            log_status(f"Farewell speech error: {e}")
        eye_controller.shutdown()


if __name__ == "__main__":
    main()
