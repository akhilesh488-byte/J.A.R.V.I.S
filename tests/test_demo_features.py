import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config
from core import object_memory
from core.face_security import FaceSecurityManager
from tools import memory_tools


class TestDemoFeatures(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = self._tmpdir.name

        self.orig_obj_file = config.OBJECT_LOCATIONS_FILE
        self.orig_notes_file = config.NOTES_FILE
        self.orig_sec_log = config.SECURITY_LOG_FILE
        self.orig_sec_state = config.SECURITY_STATE_FILE
        self.orig_snap_dir = config.SECURITY_SNAPSHOTS_DIR
        self.orig_faces_dir = config.FACES_DIR

        config.OBJECT_LOCATIONS_FILE = os.path.join(self.tmp, "object_locations.json")
        config.NOTES_FILE = os.path.join(self.tmp, "notes.md")
        config.SECURITY_LOG_FILE = os.path.join(self.tmp, "security_log.json")
        config.SECURITY_STATE_FILE = os.path.join(self.tmp, "security_state.json")
        config.SECURITY_SNAPSHOTS_DIR = os.path.join(self.tmp, "security_snapshots")
        config.FACES_DIR = os.path.join(self.tmp, "faces")

    def tearDown(self):
        config.OBJECT_LOCATIONS_FILE = self.orig_obj_file
        config.NOTES_FILE = self.orig_notes_file
        config.SECURITY_LOG_FILE = self.orig_sec_log
        config.SECURITY_STATE_FILE = self.orig_sec_state
        config.SECURITY_SNAPSHOTS_DIR = self.orig_snap_dir
        config.FACES_DIR = self.orig_faces_dir
        self._tmpdir.cleanup()

    def test_object_memory_asr_save_and_recall(self):
        r1 = object_memory.handle_object_memory_command(
            "uh jarvis remember that my keys are on the study table"
        )
        self.assertIsNotNone(r1)
        self.assertIn("keys", r1.lower())
        self.assertIn("on the study table", r1.lower())

        q1 = object_memory.handle_object_memory_command("where is my keys")
        self.assertIsNotNone(q1)
        self.assertIn("on the study table", q1.lower())

        r2 = object_memory.handle_object_memory_command(
            "i kept my wallet inside the blue bag"
        )
        self.assertIsNotNone(r2)
        self.assertIn("wallet", r2.lower())
        self.assertIn("inside the blue bag", r2.lower())

        q2 = object_memory.handle_object_memory_command("where did i leave my wallet")
        self.assertIsNotNone(q2)
        self.assertIn("inside the blue bag", q2.lower())

        # Non-matching command should fall through
        self.assertIsNone(object_memory.handle_object_memory_command("what time is it"))

    def test_remember_note_single_source_of_truth(self):
        res = memory_tools.remember_note("my charger is under the desk")
        self.assertIn("charger", res.lower())
        self.assertIn("under the desk", res.lower())

        # Single source of truth: object location goes ONLY to object_locations.json, not notes.md
        self.assertTrue(os.path.exists(config.OBJECT_LOCATIONS_FILE))
        self.assertFalse(os.path.exists(config.NOTES_FILE))
        with open(config.OBJECT_LOCATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("charger", data)
        self.assertEqual(data["charger"]["location"], "under the desk")

        # Non-location notes go ONLY to notes.md
        note_res = memory_tools.remember_note("buy AA batteries tomorrow")
        self.assertEqual(note_res, "Noted.")
        self.assertTrue(os.path.exists(config.NOTES_FILE))

    def test_face_security_10s_snapshot_throttling(self):
        mgr = FaceSecurityManager(start_camera=False)
        mgr.set_security_mode(True)
        self.assertTrue(mgr.is_security_mode_active())

        fake_frame = object()
        fake_faces = [(10, 10, 80, 80)]
        fake_names = ["Unknown"]

        current_t = [100.0]
        with patch("core.face_security._CV2_AVAILABLE", False), \
             patch("core.face_security.time.time", side_effect=lambda: current_t[0]):
            snap1 = mgr.handle_unknown_snapshot(fake_frame, fake_faces, fake_names)
            current_t[0] = 100.5
            snap2 = mgr.handle_unknown_snapshot(fake_frame, fake_faces, fake_names)
            current_t[0] = 111.0
            snap3 = mgr.handle_unknown_snapshot(fake_frame, fake_faces, fake_names)

        self.assertIsNotNone(snap1)
        self.assertIsNone(snap2)
        self.assertIsNotNone(snap3)

        with open(config.SECURITY_LOG_FILE, "r", encoding="utf-8") as f:
            logs = json.load(f)
        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[0]["event"], "unknown_person_detected")
        self.assertEqual(logs[1]["event"], "unknown_person_detected")

    def test_server_security_and_object_endpoints(self):
        import server

        client = server.app.test_client()

        resp = client.get("/api/security/status")
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(resp.get_json()["active"])

        resp = client.post("/api/security/toggle", json={"active": True})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.get_json()["active"])

        memory_tools.save_object_location("laptop", "on the desk")
        with patch("core.router.route_command", return_value={
            "reply": "Got it. I've noted that your laptop is on the desk.",
            "tool_called": "save_object_location",
            "provider": "ollama",
            "model": "jarvis-3b",
            "total_ms": 12.0,
        }) as mock_route:
            resp = client.post("/command", json={"command": "remember my laptop is on the desk"})
            self.assertEqual(resp.status_code, 200)
            body = resp.get_json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["tool_called"], "save_object_location")
            mock_route.assert_called_once()

        resp = client.get("/api/objects")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("laptop", resp.get_json())

        resp = client.get("/api/security/logs")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json(), [])

    def test_whatsapp_save_contact_and_fuzzy_lookup(self):
        from tools import whatsapp_tools

        orig_contacts = whatsapp_tools.CONTACTS_FILE
        whatsapp_tools.CONTACTS_FILE = os.path.join(self.tmp, "contacts.json")
        try:
            msg = whatsapp_tools.save_contact("Mom", "98765-43210")
            self.assertIn("+919876543210", msg)
            self.assertTrue(os.path.exists(whatsapp_tools.CONTACTS_FILE))

            # Exact + fuzzy ASR typo lookup
            self.assertEqual(whatsapp_tools._resolve_phone("mom"), "919876543210")
            self.assertEqual(whatsapp_tools._resolve_phone("momm"), "919876543210")

            # Unknown contact returns natural prompt for Ollama to ask user
            missing_reply = whatsapp_tools.send_whatsapp_message("Hello", contact="Rahul")
            self.assertIn("I don't have Rahul's number saved yet", missing_reply)
        finally:
            whatsapp_tools.CONTACTS_FILE = orig_contacts

    def test_live_notepad_dictation_and_hey_jarvis_escape(self):
        from tools import system_tools
        import jarvis_local

        routed = []
        typed = []
        system_tools.set_notepad_dictation_active(True)
        try:
            with patch.object(system_tools, "type_into_notepad", side_effect=lambda t: typed.append(t) or True):
                # Normal speech bypasses Ollama and types into Notepad
                out1 = jarvis_local.process_stt_utterance("Hello world this is a test", route_fn=routed.append)
                self.assertEqual(out1, "dictated")
                self.assertEqual(typed, ["Hello world this is a test"])
                self.assertEqual(routed, [])
                self.assertTrue(system_tools.is_notepad_dictation_active())

                # Wake word (even with leading punctuation) exits dictation & routes to Ollama
                out2 = jarvis_local.process_stt_utterance(", Hey Jarvis, close the notepad", route_fn=routed.append)
                self.assertEqual(out2, "escaped")
                self.assertFalse(system_tools.is_notepad_dictation_active())
                self.assertEqual(routed, [", Hey Jarvis, close the notepad"])
                self.assertEqual(len(typed), 1)  # escape phrase was NOT typed
        finally:
            system_tools.set_notepad_dictation_active(False)


if __name__ == "__main__":
    unittest.main()
