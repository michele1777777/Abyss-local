"""POST /models/unload and /models/load (llama-server's router API): a client that lends the GPU to another program
(game-anything's `studio gpu`) ends the engine and starts it again.  While unloaded, GET /models lists the model as
"unloaded", requests get a 503 and do not start the engine, and a second unload or load changes nothing."""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, ModelUnloaded, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class ProcessEngine(MockEngine):
    """A mock with the real engine's lifecycle: alive(), unload() ends it, restart() starts it again."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.running, self.calls = True, []

    def alive(self):
        return self.running

    def exit_code(self):
        return 0

    def unload(self):
        self.calls.append("unload")
        self.running = False

    def restart(self):
        self.calls.append("restart")
        self.running = True


class ModelControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = ProcessEngine(tok, "The answer.", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.unloaded, self.engine.running, self.engine.calls = False, True, []

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode() or "null")
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read().decode() or "null")

    def status(self):
        code, listing = self.call("/models")
        self.assertEqual(code, 200)
        return [(m["id"], m["status"]["value"]) for m in listing["data"]]

    CHAT = {"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "q"}]}

    def test_unload_then_load(self):
        model = self.svc.model
        self.assertEqual(self.status(), [(model, "loaded")])
        code, body = self.call("/models/unload", {"model": model})
        self.assertEqual((code, body["success"], body["changed"], body["status"]), (200, True, True, "unloaded"))
        self.assertEqual(self.status(), [(model, "unloaded")])
        self.assertFalse(self.call("/health")[1]["model_loaded"])
        # a request neither runs nor starts the engine again
        code, body = self.call("/v1/chat/completions", self.CHAT)
        self.assertEqual(code, 503, body)
        self.assertIn("unloaded", body["error"]["message"])
        self.assertFalse(self.engine.running)
        # a second unload changes nothing
        self.assertEqual(self.call("/models/unload", {"model": model})[1]["changed"], False)
        code, body = self.call("/models/load", {"model": model})
        self.assertEqual((code, body["changed"], body["status"]), (200, True, "loaded"))
        self.assertEqual(self.status(), [(model, "loaded")])
        self.assertEqual(self.engine.calls, ["unload", "restart"])
        code, body = self.call("/v1/chat/completions", self.CHAT)
        self.assertEqual(code, 200, body)
        # loading a model that runs changes nothing
        self.assertEqual(self.call("/models/load", {"model": model})[1]["changed"], False)
        self.assertEqual(self.engine.calls, ["unload", "restart"])

    def test_request_queued_during_unload_does_not_restart(self):
        # a request that passed the 503 check and waited in the queue while the model was unloaded
        self.svc.unloaded, self.engine.running = True, False
        with self.assertRaises(ModelUnloaded):
            list(self.svc._run_turn([1, 2, 3], False, None, 10, {}, threading.Event()))
        self.assertEqual(self.engine.calls, [])

    def test_other_model_and_bad_body(self):
        self.assertEqual(self.call("/models/unload", {"model": "other"})[0], 404)
        self.assertEqual(self.call("/models/unload", ["x"])[0], 400)
        self.assertEqual(self.engine.calls, [])

    def test_context_change_refused_while_unloaded(self):
        self.svc.unloaded = True
        with self.assertRaises(ValueError):
            self.svc.set_context(8192)


if __name__ == "__main__":
    unittest.main()
