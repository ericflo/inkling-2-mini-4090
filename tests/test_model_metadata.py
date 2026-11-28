"""Run after ./setup.sh with .venv/bin/python -m unittest discover -s tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/xolotl"))
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve


class ModelMetadataTest(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok", max_context=8192)
        template = ChatTemplate(ROOT / "vendor/xolotl/serve/chat_template.jinja")
        self.svc = Service(self.engine, self.tok, template, model_name="inkling-2-mini")
        self.svc.set_family("inkling2_loop")
        self.addCleanup(self.svc.set_family, None)
        server = serve(self.svc, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/v1"

    def test_advertised_efforts_reach_the_prompt(self):
        with urllib.request.urlopen(self.url + "/models") as response:
            card = json.load(response)["data"][0]
        with urllib.request.urlopen(self.url + "/models/inkling-2-mini") as response:
            self.assertEqual(card, json.load(response))
        self.assertEqual(card["architecture"]["input_modalities"], ["text"])
        expected = {"none": "0", "minimal": "0.1", "low": "0.2", "medium": "0.7",
                    "high": "0.9", "xhigh": "0.99", "max": "0.99"}
        self.assertEqual(card["supported_reasoning_efforts"], list(expected))
        for level, value in expected.items():
            with self.subTest(level=level):
                body = {"model": card["id"], "messages": [{"role": "user", "content": "Hello"}],
                        "reasoning_effort": level, "max_tokens": 2}
                request = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"})
                with urllib.request.urlopen(request) as response:
                    self.assertEqual(response.status, 200)
                prompt = self.tok.decode(self.engine.last_prompt)
                self.assertIn(f"Thinking effort level: {value}<|end_message|>", prompt)

    def test_refresh_existing_stock_pi_model(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "models.json"
            prior = {"id": "inkling-2-mini", "name": "My model", "input": ["text", "image"],
                     "maxTokens": 12, "contextWindow": 42, "reasoning": False,
                     "thinkingLevelMap": {"high": None}, "compat": {"supportsStrictMode": False}}
            dest.write_text(json.dumps({"providers": {"other": {"models": []},
                                                     "inkling-4090": {"models": [prior]}}}))
            env = dict(os.environ, PI_CODING_AGENT_DIR=directory, INKLING_URL=self.url)
            before = dest.read_bytes()
            exported = subprocess.check_output([sys.executable, ROOT / "pi_config.py", "--print"], env=env)
            self.assertEqual(list(json.loads(exported)["providers"]), ["inkling-4090"])
            self.assertEqual(before, dest.read_bytes())
            for ctx, vision in ((8192, None), (32768, object()), (8192, None)):
                self.svc.vision = vision
                self.engine.max_context = ctx
                subprocess.run([sys.executable, ROOT / "pi_config.py"], env=env, check=True)
                providers = json.loads(dest.read_text())["providers"]
                self.assertEqual(providers["other"], {"models": []})
                model, = providers["inkling-4090"]["models"]
                self.assertEqual((model["contextWindow"], model["maxTokens"]), (ctx, ctx - 8))
                self.assertTrue(model["reasoning"])
                self.assertEqual(model["input"], ["text", "image"] if vision else ["text"])
                self.assertEqual(model["thinkingLevelMap"]["off"], "none")
                self.assertEqual(model["thinkingLevelMap"]["max"], "max")
                self.assertEqual(model["name"], "My model")
                self.assertFalse(model["compat"]["supportsStrictMode"])
