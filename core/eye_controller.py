"""
Non-blocking Arduino UNO serial controller for the J.A.R.V.I.S. animatronic eyes.

Protocol (115200 baud, newline-terminated):
  - b'A\\n' : Activation / Boot Scan (open lids 40->90, scan 90->70[1s]->110[1s]->90)
  - b'T\\n' : Thinking lock (pan left 90->70 and hold until 'S' arrives)
  - b'S\\n' : Speaking / Ready (smoothly return 70->90 and hold steady)
  - b'R\\n' : Ready / Idle (steady at 90, 90)
  - b'C\\n' : Closed / Sleep (close lids 90->40, center eyes 90)

Fails gracefully if pyserial is missing or the Arduino USB cable is unplugged.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class EyeSerialController:
    def __init__(
        self,
        port: Optional[str] = None,
        baud: Optional[int] = None,
        reset_wait_sec: float = 2.0,
        close_wait_sec: float = 1.2,
    ) -> None:
        self.port = port or os.environ.get("ARDUINO_PORT", "COM4")
        self.baud = baud or int(os.environ.get("ARDUINO_BAUD", "115200"))
        self.reset_wait_sec = reset_wait_sec
        self.close_wait_sec = close_wait_sec

        self._lock = threading.Lock()
        self._ser = None
        self._connected = False
        self._shutting_down = False
        self._connect_thread: Optional[threading.Thread] = None

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected and self._ser is not None

    def connect_and_activate(self) -> None:
        """
        Opens the Arduino serial port in a background daemon thread so
        model/voice startup never blocks, waits ~2s for Arduino auto-reset,
        and sends b'A\\n'.
        """
        with self._lock:
            if self._shutting_down or self._connected:
                return
            if self._connect_thread is not None and self._connect_thread.is_alive():
                return

        def _worker() -> None:
            try:
                import serial
            except ImportError:
                logger.info("[EYES] pyserial not installed; animatronic eyes disabled.")
                return

            ser = None
            try:
                ser = serial.Serial(self.port, self.baud, timeout=0.5, write_timeout=0.5)
                time.sleep(self.reset_wait_sec)
                with self._lock:
                    if self._shutting_down:
                        ser.close()
                        return
                    self._ser = ser
                    self._connected = True
                self._write_bytes(b"A\n")
                logger.info("[EYES] Connected on %s @ %d baud (sent 'A').", self.port, self.baud)
            except Exception as e:
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass
                logger.info("[EYES] Arduino not detected on %s (%s); continuing without eyes.", self.port, e)

        self._connect_thread = threading.Thread(
            target=_worker, daemon=True, name="ArduinoEyeConnect"
        )
        self._connect_thread.start()

    def _write_bytes(self, payload: bytes) -> bool:
        with self._lock:
            if not self._connected or self._ser is None:
                return False
            try:
                self._ser.write(payload)
                self._ser.flush()
                return True
            except Exception as e:
                logger.warning("[EYES] Serial write failed (%s); disconnecting.", e)
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
                self._connected = False
                return False

    def send_activation(self) -> None:
        threading.Thread(
            target=self._write_bytes, args=(b"A\n",), daemon=True, name="ArduinoEyeAct"
        ).start()

    def send_thinking(self) -> None:
        threading.Thread(
            target=self._write_bytes, args=(b"T\n",), daemon=True, name="ArduinoEyeThink"
        ).start()

    def send_speaking(self) -> None:
        threading.Thread(
            target=self._write_bytes, args=(b"S\n",), daemon=True, name="ArduinoEyeSpeak"
        ).start()

    def send_ready(self) -> None:
        threading.Thread(
            target=self._write_bytes, args=(b"R\n",), daemon=True, name="ArduinoEyeReady"
        ).start()

    def shutdown(self) -> None:
        """
        Idempotent shutdown: sends b'C\\n', waits ~1.2s so eyelids close
        smoothly to lidClose (40), and closes the serial port cleanly.
        """
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            ser = self._ser
            was_connected = self._connected and ser is not None

        if not was_connected:
            return

        try:
            ser.write(b"C\n")
            ser.flush()
            time.sleep(self.close_wait_sec)
        except Exception as e:
            logger.warning("[EYES] Shutdown write error (%s).", e)
        finally:
            with self._lock:
                if self._ser is not None:
                    try:
                        self._ser.close()
                    except Exception:
                        pass
                    self._ser = None
                self._connected = False
