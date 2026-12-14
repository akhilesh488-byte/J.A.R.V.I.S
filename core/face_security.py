"""
Face Authentication Gate + 10-Second Unknown-Person Security Mode.

Ported from old_jarvis.py FaceModule (ArcFace cosine verification + Haar Cascade
detection), dropping emotion analysis to conserve CPU/GPU and adding:
  - Owner grace-window access control (`is_owner_authorized()`)
  - Shared JSON state sync (`data/security_state.json`) for voice & Flask UI
  - 10-second throttled unknown-person snapshot capture & log (`data/security_log.json`)
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
import threading
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    cv2 = None  # type: ignore
    _CV2_AVAILABLE = False

try:
    from deepface import DeepFace
    _DEEPFACE_AVAILABLE = True
except ImportError:
    DeepFace = None  # type: ignore
    _DEEPFACE_AVAILABLE = False

_UNKNOWN_LABEL = "Unknown"
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceSecurityManager:
    """
    Manages background webcam face recognition, owner authorization, and
    10-second unknown-person security snapshots.
    """

    _RECOG_EVERY_N = 25

    def __init__(
        self,
        speak_fn: Optional[Callable[[str], None]] = None,
        start_camera: bool = True,
    ) -> None:
        self.speak_fn = speak_fn
        self.running = False
        self._lock = threading.Lock()
        self._file_lock = threading.Lock()

        self._known_db: Dict[str, List[str]] = {}
        self._owner_has_photos: bool = False
        self._recog_cache: List[str] = []
        self._recog_busy: bool = False
        self._frame_no: int = 0
        self._last_n_counts: deque = deque(maxlen=8)

        self.last_owner_seen_ts: float = 0.0
        self._last_snapshot_ts: float = 0.0
        self._current_user: str = "None"
        self._security_mode_active: bool = self._read_security_state_file()

        self.cap = None
        self.face_cascade = None
        self._thread: Optional[threading.Thread] = None

        self._load_known_faces()

        if start_camera:
            self.start()

    # ── lifecycle ─────────────────────────────────────────────────

    def start(self) -> bool:
        if self.running:
            return True
        if not _CV2_AVAILABLE:
            logger.warning("OpenCV (cv2) not installed; FaceSecurityManager camera disabled.")
            return False

        try:
            self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
            if not self.cap or not self.cap.isOpened():
                logger.warning(
                    "Camera %s could not be opened; FaceSecurityManager falling back to unlocked.",
                    config.CAMERA_INDEX,
                )
                self.cap = None
                return False

            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.running = True
            self._thread = threading.Thread(
                target=self._loop, daemon=True, name="FaceSecurityManager"
            )
            self._thread.start()
            logger.info("FaceSecurityManager camera loop started (index=%s).", config.CAMERA_INDEX)
            return True
        except Exception as e:
            logger.warning("FaceSecurityManager startup failed (%s); camera disabled.", e)
            self.running = False
            self.cap = None
            return False

    def stop(self) -> None:
        self.running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    # ── face database ─────────────────────────────────────────────

    def _load_known_faces(self) -> None:
        faces_root = config.FACES_DIR
        self._known_db.clear()
        self._owner_has_photos = False

        if not os.path.isdir(faces_root):
            logger.warning("Faces directory not found at %s; face auth will remain unlocked.", faces_root)
            return

        owner_lower = (config.AUTHORIZED_OWNER or "").strip().lower()
        for name in sorted(os.listdir(faces_root)):
            person_dir = os.path.join(faces_root, name)
            if not os.path.isdir(person_dir):
                continue
            images = [
                os.path.join(person_dir, f)
                for f in os.listdir(person_dir)
                if os.path.splitext(f)[1].lower() in _IMG_EXTS
            ]
            if not images:
                continue
            self._known_db[name] = images
            if name.strip().lower() == owner_lower:
                self._owner_has_photos = True

        if not self._owner_has_photos:
            logger.warning(
                "No photos found for AUTHORIZED_OWNER='%s' in %s; owner auth will stay unlocked for safety.",
                config.AUTHORIZED_OWNER,
                faces_root,
            )

    # ── shared JSON state & logs ──────────────────────────────────

    def _read_security_state_file(self) -> bool:
        path = config.SECURITY_STATE_FILE
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return bool(data.get("active", False))
        except Exception:
            return False

    def is_security_mode_active(self) -> bool:
        with self._file_lock:
            if os.path.exists(config.SECURITY_STATE_FILE):
                self._security_mode_active = self._read_security_state_file()
            return self._security_mode_active

    def set_security_mode(self, active: bool) -> None:
        state = {
            "active": bool(active),
            "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        with self._file_lock:
            self._security_mode_active = bool(active)
            os.makedirs(os.path.dirname(config.SECURITY_STATE_FILE), exist_ok=True)
            tmp = f"{config.SECURITY_STATE_FILE}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
            os.replace(tmp, config.SECURITY_STATE_FILE)

    def _append_security_log(self, entry: dict) -> None:
        path = config.SECURITY_LOG_FILE
        with self._file_lock:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            logs: list = []
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                        if isinstance(loaded, list):
                            logs = loaded
                except Exception:
                    logs = []
            logs.append(entry)
            tmp = f"{path}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(logs, f, indent=2)
            os.replace(tmp, path)

    # ── authorization & user state ────────────────────────────────

    def is_owner_authorized(self) -> bool:
        if not config.FACE_AUTH_ENABLED:
            return True
        if not _DEEPFACE_AVAILABLE or not self.running:
            return True
        if not self._owner_has_photos:
            return True
        with self._lock:
            last_seen = self.last_owner_seen_ts
        if last_seen <= 0:
            return False
        return (time.time() - last_seen) <= config.FACE_AUTH_GRACE_SECONDS

    def get_current_user(self) -> str:
        with self._lock:
            return self._current_user

    # ── detection & recognition ───────────────────────────────────

    def _detect_faces(self, gray) -> List[Tuple[int, int, int, int]]:
        if self.face_cascade is None:
            return []
        hits = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(55, 55),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [tuple(map(int, box)) for box in hits] if len(hits) > 0 else []

    def _identify_crop(self, crop) -> str:
        best_name = _UNKNOWN_LABEL
        best_dist = float("inf")
        threshold = config.FACE_DISTANCE_THRESHOLD

        for person_name, img_paths in self._known_db.items():
            person_best_dist = float("inf")
            for ref_path in img_paths:
                try:
                    result = DeepFace.verify(
                        img1_path=crop,
                        img2_path=ref_path,
                        model_name="ArcFace",
                        enforce_detection=False,
                        silent=True,
                        distance_metric="cosine",
                    )
                    dist = result.get("distance", 1.0)
                    if dist < person_best_dist:
                        person_best_dist = dist
                except Exception:
                    continue

            if person_best_dist < threshold and person_best_dist < best_dist:
                best_dist = person_best_dist
                best_name = person_name

        return _UNKNOWN_LABEL if best_dist > threshold else best_name

    def _recognise_faces_worker(self, frame, faces: List[Tuple[int, int, int, int]]) -> None:
        try:
            if not _DEEPFACE_AVAILABLE or not self._known_db:
                names = [_UNKNOWN_LABEL] * len(faces)
            else:
                names = [self._identify_crop(frame[y: y + h, x: x + w]) for (x, y, w, h) in faces]

            owner_lower = (config.AUTHORIZED_OWNER or "").strip().lower()
            now = time.time()
            with self._lock:
                self._recog_cache = names
                if any(n.strip().lower() == owner_lower for n in names if n != _UNKNOWN_LABEL):
                    self.last_owner_seen_ts = now
                    self._current_user = config.AUTHORIZED_OWNER
                else:
                    known = [n for n in names if n != _UNKNOWN_LABEL]
                    self._current_user = known[0] if known else (_UNKNOWN_LABEL if names else "None")

            self.handle_unknown_snapshot(frame, faces, names)
        finally:
            with self._lock:
                self._recog_busy = False

    def _trigger_recognition(self, frame, faces: List[Tuple[int, int, int, int]]) -> None:
        with self._lock:
            if self._recog_busy or not faces:
                return
            self._recog_busy = True
        threading.Thread(
            target=self._recognise_faces_worker,
            args=(frame.copy(), list(faces)),
            daemon=True,
        ).start()

    # ── 10-second unknown-person snapshot loop ────────────────────

    def handle_unknown_snapshot(
        self,
        frame,
        faces: List[Tuple[int, int, int, int]],
        names: List[str],
    ) -> Optional[str]:
        """
        If security mode is active and any detected face is Unknown, saves a
        timestamped snapshot at most once every SECURITY_SNAPSHOT_INTERVAL_SEC.
        Returns the saved image path if a snapshot was taken, else None.
        """
        if not self.is_security_mode_active():
            return None
        if not faces or _UNKNOWN_LABEL not in names:
            return None

        now = time.time()
        with self._lock:
            if (now - self._last_snapshot_ts) < config.SECURITY_SNAPSHOT_INTERVAL_SEC:
                return None
            self._last_snapshot_ts = now

        dt_now = datetime.datetime.now()
        fname = f"unknown_{dt_now.strftime('%Y%m%d_%H%M%S')}.jpg"
        os.makedirs(config.SECURITY_SNAPSHOTS_DIR, exist_ok=True)
        abs_path = os.path.join(config.SECURITY_SNAPSHOTS_DIR, fname)
        rel_path = f"data/security_snapshots/{fname}"

        annotated = frame.copy() if hasattr(frame, "copy") else frame
        ts_overlay = dt_now.strftime("%Y-%m-%d %H:%M:%S")
        if _CV2_AVAILABLE and annotated is not None:
            for i, (x, y, w, h) in enumerate(faces):
                label = names[i] if i < len(names) else _UNKNOWN_LABEL
                if label == _UNKNOWN_LABEL:
                    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(
                        annotated,
                        f"UNKNOWN | {ts_overlay}",
                        (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2,
                    )
            cv2.imwrite(abs_path, annotated)

        self._append_security_log({
            "timestamp": ts_overlay,
            "event": "unknown_person_detected",
            "image_path": rel_path,
        })
        logger.warning("Security snapshot saved: %s", rel_path)
        return rel_path

    # ── camera background loop ────────────────────────────────────

    def _loop(self) -> None:
        while self.running and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.5)
                continue

            self._frame_no += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._detect_faces(gray)
            self._last_n_counts.append(len(faces))

            if len(faces) > 0:
                if self._frame_no % self._RECOG_EVERY_N == 0:
                    self._trigger_recognition(frame, faces)
            else:
                with self._lock:
                    self._recog_cache.clear()
                    if self.last_owner_seen_ts == 0 or (
                        time.time() - self.last_owner_seen_ts > config.FACE_AUTH_GRACE_SECONDS
                    ):
                        self._current_user = "None"

            time.sleep(0.02)
