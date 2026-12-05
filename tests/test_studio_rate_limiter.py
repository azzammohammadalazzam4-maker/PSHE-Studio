import json
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer
from threading import Thread
from unittest.mock import patch

from pshe_studio import (
    STATE,
    StudioHandler,
    StudioState,
    json_reply,
    suppress_repeated_output,
    extract_assistant_answer,
)


class StudioRateLimiterTests(unittest.TestCase):
    def test_repeated_output_is_collapsed(self):
        self.assertEqual(
            suppress_repeated_output("Hello Hello Hello"),
            "Hello",
        )
        self.assertEqual(
            suppress_repeated_output("Hello there Hello there Hello there"),
            "Hello there",
        )

    def test_assistant_answer_removes_prompt_echo(self):
        self.assertEqual(
            extract_assistant_answer(
                "user: Hello assistant: Hi, I am",
                "user: Hello\nassistant:",
            ),
            "Hi, I am",
        )

    def test_requests_are_blocked_for_twenty_seconds_after_completion(self):
        state = StudioState()
        with patch("pshe_studio.time.monotonic", return_value=100.0):
            acquired, _, _ = state.try_begin_chat()
            self.assertTrue(acquired)
            state.finish_chat()
            acquired, remaining, reason = state.try_begin_chat()
        self.assertFalse(acquired)
        self.assertEqual(remaining, 20)
        self.assertEqual(reason, "cooldown")

        with patch("pshe_studio.time.monotonic", return_value=120.0):
            acquired, remaining, reason = state.try_begin_chat()
        self.assertTrue(acquired)
        self.assertEqual(remaining, 0)
        self.assertIsNone(reason)

    def test_concurrent_request_is_rejected_while_inference_runs(self):
        state = StudioState()
        with patch("pshe_studio.time.monotonic", return_value=100.0):
            self.assertTrue(state.try_begin_chat()[0])
            acquired, remaining, reason = state.try_begin_chat()
        self.assertFalse(acquired)
        self.assertEqual(remaining, 1)
        self.assertEqual(reason, "inference_in_progress")

    def test_chat_api_returns_429_and_remaining_seconds_during_cooldown(self):
        server = HTTPServer(("127.0.0.1", 0), StudioHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        original_method = StudioHandler._chat_model

        def fake_chat(handler, _data, _max_new_tokens):
            return json_reply(handler, 200, {"answer": "ok"})

        StudioHandler._chat_model = fake_chat
        thread.start()
        try:
            with (
                patch.object(STATE, "model_path", "test-model"),
                patch.object(STATE, "inference_supported", True),
                patch.object(STATE, "cooldown_until", 0.0),
                patch.object(STATE, "chat_in_progress", False),
                patch.object(STATE.guardian, "check_memory"),
            ):
                url = f"http://127.0.0.1:{server.server_port}/api/chat"
                payload = json.dumps({
                    "messages": [{"role": "user", "content": "test"}]
                }).encode("utf-8")
                def make_request():
                    return urllib.request.Request(
                        url, data=payload, headers={"Content-Type": "application/json"}
                    )

                with urllib.request.urlopen(make_request(), timeout=5) as response:
                    self.assertEqual(response.status, 200)
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    urllib.request.urlopen(make_request(), timeout=5)
                self.assertEqual(raised.exception.code, 429)
                body = json.loads(raised.exception.read().decode("utf-8"))
                self.assertEqual(body["remaining_seconds"], 20)
                self.assertEqual(raised.exception.headers["Retry-After"], "20")
        finally:
            StudioHandler._chat_model = original_method
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
