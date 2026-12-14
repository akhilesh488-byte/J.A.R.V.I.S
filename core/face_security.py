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
    from facenet_pytorch import InceptionResnetV1, MTCNN
    import torch
    from PIL import Image
    _FACENET_AVAILABLE = True
except ImportError:
    InceptionResnetV1 = None  # type: ignore
    MTCNN = None  # type: ignore
    torch = None  # type: ignore
    Image = None  # type: ignore
    _FACENET_AVAILABLE = False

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
        auto_stop_when_security_off: bool = False,
    ) -> None:
        self.speak_fn = speak_fn
        self.running = False
        self.auto_stop_when_security_off = auto_stop_when_security_off
        self._lock = threading.Lock()
        self._file_lock = threading.Lock()

        self._known_db: Dict[str, List[str]] = {}
        self._facenet_db: Dict[str, List[object]] = {}
        self._facenet_device = None
        self._mtcnn = None
        self._resnet = None
        self._owner_has_photos: bool = False
        self._recog_cache: List[str] = []
        self._recog_busy: bool = False
        self._frame_no: int = 0
        self._last_n_counts: deque = deque(maxlen=8)

        self.last_owner_seen_ts: float = 0.0
        self._last_snapshot_ts: float = 0.0
        self._current_user: str = "None"
        self._unlocked_ever: bool = False
        self._unlock_hits: int = 0
        self._cam_start_ts: float = 0.0
        self._latest_jpeg: Optional[bytes] = None
        self._security_mode_active: bool = self._read_security_state_file()

        self.cap = None
        self.face_cascade = None
        self._thread: Optional[threading.Thread] = None

        self._load_known_faces()
        self._init_facenet()

        if start_camera:
            self.start()

    def _init_facenet(self) -> None:
        if not _FACENET_AVAILABLE or not self._known_db:
            return
        try:
            self._facenet_device = "cuda" if torch.cuda.is_available() else "cpu"
            self._mtcnn = MTCNN(image_size=160, margin=20, keep_all=False, device=self._facenet_device)
            self._resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self._facenet_device)

            for person_name, img_paths in self._known_db.items():
                embs = []
                for p in img_paths:
                    try:
                        img = Image.open(p).convert("RGB")
                        emb = self._embed_pil(img)
                        if emb is not None:
                            embs.append(emb)
                    except Exception:
                        continue
                if embs:
                    self._facenet_db[person_name] = embs
            logger.info(
                "FaceNet initialized (%s): loaded embeddings for %s",
                self._facenet_device,
                list(self._facenet_db.keys()),
            )
        except Exception as e:
            logger.warning("FaceNet init failed (%s); falling back.", e)
            self._resnet = None

    def _embed_pil(self, pil_img) -> Optional[object]:
        if self._resnet is None:
            return None
        try:
            aligned = self._mtcnn(pil_img) if self._mtcnn is not None else None
            if aligned is None:
                import torchvision.transforms.functional as TF
                resized = pil_img.resize((160, 160))
                tensor = TF.to_tensor(resized)
                aligned = (tensor - 0.5) / 0.5
            batch = aligned.unsqueeze(0).to(self._facenet_device)
            with torch.no_grad():
                emb = self._resnet(batch)[0]
                emb = torch.nn.functional.normalize(emb, p=2, dim=0)
            return emb.cpu()
        except Exception:
            return None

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
            with self._lock:
                self._cam_start_ts = time.time()
                self._unlock_hits = 0
                self._recog_cache.clear()
                self._latest_jpeg = None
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
        if self._thread is not None and threading.current_thread() is not self._thread:
            try:
                self._thread.join(timeout=1.0)
            except Exception:
                pass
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
        if (self._resnet is None and not _DEEPFACE_AVAILABLE) or not self.running:
            return True
        if not self._owner_has_photos:
            return True
        with self._lock:
            last_seen = self.last_owner_seen_ts
        if last_seen <= 0:
            return False
        return (time.time() - last_seen) <= config.FACE_AUTH_GRACE_SECONDS

    def is_face_unlocked(self) -> bool:
        """Session-level Face Unlock: True once owner has been recognized."""
        if not config.FACE_AUTH_ENABLED or not self._owner_has_photos:
            return True
        if self._resnet is None and not _DEEPFACE_AVAILABLE:
            return True
        with self._lock:
            return self._unlocked_ever

    def reset_unlock(self) -> None:
        with self._lock:
            self._unlocked_ever = False
            self._unlock_hits = 0
            self.last_owner_seen_ts = 0.0
            self._current_user = "None"
            self._recog_cache.clear()
            self._latest_jpeg = None

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def verify_owner_on_startup(self, timeout_sec: float = 10.0) -> Tuple[bool, str]:
        """
        Open the webcam once before LLM initialization to verify the authorized owner.
        Returns (authorized, status_message).
        """
        if not config.FACE_AUTH_ENABLED or not self._owner_has_photos:
            return True, "Face auth bypassed (disabled or no owner photos)."
        if not _CV2_AVAILABLE:
            return False, "OpenCV not available for startup face verification."

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened():
            return False, f"Camera {config.CAMERA_INDEX} could not be opened for owner verification."

        owner_lower = (config.AUTHORIZED_OWNER or "").strip().lower()
        deadline = time.time() + timeout_sec
        saw_unknown = False
        try:
            while time.time() < deadline:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.05)
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hits = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(55, 55))
                if len(hits) == 0:
                    time.sleep(0.05)
                    continue
                for (x, y, w, h) in hits:
                    crop = frame[int(y): int(y) + int(h), int(x): int(x) + int(w)]
                    name = self._identify_crop(crop)
                    if name.strip().lower() == owner_lower:
                        with self._lock:
                            self.last_owner_seen_ts = time.time()
                            self._current_user = config.AUTHORIZED_OWNER
                        return True, f"Owner verified: {config.AUTHORIZED_OWNER}"
                    saw_unknown = True
                time.sleep(0.1)
        finally:
            cap.release()

        if saw_unknown:
            return False, "Access denied: Unrecognized user detected."
        return False, "Access denied: No authorized face detected within timeout."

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

        if self._resnet is not None and self._facenet_db and _CV2_AVAILABLE:
            try:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                probe_emb = self._embed_pil(Image.fromarray(rgb))
                if probe_emb is not None:
                    for person_name, ref_embs in self._facenet_db.items():
                        for ref_emb in ref_embs:
                            dist = float(1.0 - torch.dot(probe_emb, ref_emb).item())
                            if dist < threshold and dist < best_dist:
                                best_dist = dist
                                best_name = person_name
                    return _UNKNOWN_LABEL if best_dist > threshold else best_name
            except Exception:
                pass

        if not _DEEPFACE_AVAILABLE:
            return _UNKNOWN_LABEL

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
            recognizer_ready = (self._resnet is not None and bool(self._facenet_db)) or (
                _DEEPFACE_AVAILABLE and bool(self._known_db)
            )
            if not recognizer_ready:
                names = [_UNKNOWN_LABEL] * len(faces)
            else:
                fh, fw = frame.shape[:2]
                names = []
                for (x, y, w, h) in faces:
                    pw, ph = int(0.25 * w), int(0.25 * h)
                    x0, y0 = max(0, x - pw), max(0, y - ph)
                    x1, y1 = min(fw, x + w + pw), min(fh, y + h + ph)
                    names.append(self._identify_crop(frame[y0:y1, x0:x1]))

            owner_lower = (config.AUTHORIZED_OWNER or "").strip().lower()
            now = time.time()
            with self._lock:
                self._recog_cache = names
                if any(n.strip().lower() == owner_lower for n in names if n != _UNKNOWN_LABEL):
                    self.last_owner_seen_ts = now
                    self._unlock_hits += 1
                    self._current_user = config.AUTHORIZED_OWNER
                    if self._unlock_hits >= 2 and (now - self._cam_start_ts) >= 1.5:
                        self._unlocked_ever = True
                else:
                    self._unlock_hits = 0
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
        try:
            while self.running and self.cap is not None:
                if self.auto_stop_when_security_off and self._frame_no % 15 == 0:
                    if not self.is_security_mode_active():
                        logger.info("Security mode disabled; stopping camera loop.")
                        self.running = False
                        break

                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.2)
                    continue

                self._frame_no += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self._detect_faces(gray)
                self._last_n_counts.append(len(faces))

                if len(faces) > 0:
                    recog_interval = 10 if not self.is_face_unlocked() else self._RECOG_EVERY_N
                    if not self._recog_cache or (self._frame_no % recog_interval == 0):
                        if (not self.auto_stop_when_security_off) or self.is_security_mode_active() or not self.is_face_unlocked():
                            self._trigger_recognition(frame, faces)
                else:
                    with self._lock:
                        self._recog_cache.clear()
                        if self.last_owner_seen_ts == 0 or (
                            time.time() - self.last_owner_seen_ts > config.FACE_AUTH_GRACE_SECONDS
                        ):
                            self._current_user = "None"

                # Encode annotated frame for live Web Face Unlock / Security stream
                try:
                    disp = frame.copy()
                    with self._lock:
                        cached_names = list(self._recog_cache)
                        unlocked_now = self._unlocked_ever
                    for i, (x, y, w, h) in enumerate(faces):
                        lbl = cached_names[i] if i < len(cached_names) else "Scanning..."
                        if lbl.strip().lower() == (config.AUTHORIZED_OWNER or "").strip().lower():
                            color = (34, 197, 94)
                            text_lbl = f"{lbl} (AUTHORIZED)"
                        elif lbl == _UNKNOWN_LABEL:
                            color = (0, 0, 255)
                            text_lbl = "UNKNOWN"
                        else:
                            color = (0, 191, 255)
                            text_lbl = lbl
                        cv2.rectangle(disp, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(disp, text_lbl, (x, max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    status_txt = f"UNLOCKED: {config.AUTHORIZED_OWNER}" if unlocked_now else "LOCKED: Look at camera"
                    status_col = (34, 197, 94) if unlocked_now else (0, 165, 255)
                    cv2.putText(disp, status_txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_col, 2)
                    ok_enc, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok_enc:
                        with self._lock:
                            self._latest_jpeg = buf.tobytes()
                except Exception:
                    pass

                time.sleep(0.03)
        finally:
            self.running = False
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
