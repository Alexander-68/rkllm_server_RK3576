#!/usr/bin/env python3

import json
import os
import random
import socket
import string
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERVER = os.path.join(ROOT, "rkllm_server")


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def parent_models():
    parent = os.path.abspath(os.path.join(ROOT, ".."))
    return sorted(name for name in os.listdir(parent) if name.endswith(".rkllm"))


def read_log(log_file):
    log_file.flush()
    with open(log_file.name, "rb") as fh:
        return fh.read().decode("utf-8", errors="replace")


def wait_for_ready(proc, log_file, base_url, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("server exited during startup:\n%s" % read_log(log_file))

        try:
            result = request("GET", base_url + "/v1/models", timeout=2)
            if result.status == 200:
                return
        except Exception:
            pass
        time.sleep(1)

    raise RuntimeError("server did not become ready:\n%s" % read_log(log_file))


def stop_server(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)


class HttpResult:
    def __init__(self, status, headers, body):
        self.status = status
        self.headers = headers
        self.body = body

    @property
    def text(self):
        return self.body.decode("utf-8", errors="replace")


def request(method, url, body=None, headers=None, timeout=90):
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else body.encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return HttpResult(resp.status, dict(resp.headers), resp.read())
    except urllib.error.HTTPError as err:
        return HttpResult(err.code, dict(err.headers), err.read())


class RKLLMServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.check_call(["make"], cwd=ROOT)

        if not parent_models():
            raise unittest.SkipTest("No ../*.rkllm model files found")

        cls.port = free_port()
        cls.base_url = "http://127.0.0.1:%d" % cls.port
        cls.log_file = tempfile.NamedTemporaryFile(
            mode="w+b", prefix="rkllm_server_test_", suffix=".log", delete=False
        )
        cls.proc = subprocess.Popen(
            [
                SERVER,
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
                "--max-new-tokens",
                "1",
            ],
            cwd=ROOT,
            stdout=cls.log_file,
            stderr=subprocess.STDOUT,
        )
        wait_for_ready(cls.proc, cls.log_file, cls.base_url)

    @classmethod
    def tearDownClass(cls):
        stop_server(getattr(cls, "proc", None))

        log_file = getattr(cls, "log_file", None)
        if log_file:
            log_file.close()
            try:
                os.unlink(log_file.name)
            except OSError:
                pass

    @classmethod
    def read_log(cls):
        return read_log(cls.log_file)

    def post_json(self, payload):
        return request(
            "POST",
            self.base_url + "/v1/chat/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )

    def assert_error_response(self, result):
        self.assertEqual(result.status, 400, result.text)
        parsed = json.loads(result.text)
        self.assertIn("error", parsed)
        self.assertIn("message", parsed["error"])

    def assert_stream_done(self, result):
        self.assertEqual(result.status, 200, result.text)
        content_type = result.headers.get("Content-Type", "")
        self.assertIn("text/event-stream", content_type)
        lines = [line for line in result.text.splitlines() if line.startswith("data: ")]
        self.assertTrue(lines, result.text)
        self.assertEqual(lines[-1], "data: [DONE]", result.text)

        json_chunks = [line[len("data: "):] for line in lines[:-1]]
        self.assertTrue(json_chunks, result.text)
        for chunk in json_chunks:
            parsed = json.loads(chunk)
            self.assertIn("choices", parsed)
            self.assertIn("delta", parsed["choices"][0])

    def test_models_endpoint(self):
        result = request("GET", self.base_url + "/v1/models")
        self.assertEqual(result.status, 200, result.text)
        parsed = json.loads(result.text)
        self.assertEqual(parsed["object"], "list")
        self.assertEqual([item["id"] for item in parsed["data"]], parent_models())
        for item in parsed["data"]:
            self.assertEqual(item["object"], "model")

    def test_cors_preflight_and_response_headers(self):
        preflight = request(
            "OPTIONS",
            self.base_url + "/v1/chat/completions",
            headers={
                "Origin": "file://",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        self.assertEqual(preflight.status, 204, preflight.text)
        self.assertEqual(preflight.headers.get("Access-Control-Allow-Origin"), "*")
        self.assertNotIn(",", preflight.headers.get("Access-Control-Allow-Origin", ""))
        self.assertIn("POST", preflight.headers.get("Access-Control-Allow-Methods", ""))

        result = request("GET", self.base_url + "/v1/models", headers={"Origin": "file://"})
        self.assertEqual(result.status, 200, result.text)
        self.assertEqual(result.headers.get("Access-Control-Allow-Origin"), "*")
        self.assertNotIn(",", result.headers.get("Access-Control-Allow-Origin", ""))

    def test_current_model_endpoint(self):
        result = request("GET", self.base_url + "/v1/current_model")
        self.assertEqual(result.status, 200, result.text)
        parsed = json.loads(result.text)
        self.assertEqual(parsed["object"], "model")
        self.assertIn(parsed["id"], parent_models())
        self.assertTrue(parsed["path"].endswith(parsed["id"]))
        self.assertIn("model_dir", parsed)
        self.assertTrue(parsed["loaded"])

    def test_switch_current_model_same_model(self):
        current = request("GET", self.base_url + "/v1/current_model")
        self.assertEqual(current.status, 200, current.text)
        current_model = json.loads(current.text)["id"]

        switched = request(
            "POST",
            self.base_url + "/v1/current_model",
            json.dumps({"model": current_model}),
            {"Content-Type": "application/json"},
            timeout=120,
        )
        self.assertEqual(switched.status, 200, switched.text)
        parsed = json.loads(switched.text)
        self.assertEqual(parsed["id"], current_model)
        self.assertEqual(switched.headers.get("Access-Control-Allow-Origin"), "*")

    def test_switch_current_model_rejects_bad_requests(self):
        bad_payloads = [
            {},
            {"model": None},
            {"model": 123},
            {"model": ""},
            {"model": "missing-model.rkllm"},
            {"model": "not-a-model.txt"},
        ]

        for payload in bad_payloads:
            with self.subTest(payload=payload):
                result = request(
                    "POST",
                    self.base_url + "/v1/current_model",
                    json.dumps(payload),
                    {"Content-Type": "application/json"},
                )
                self.assert_error_response(result)

    def test_chat_streams_string_content(self):
        result = self.post_json(
            {"messages": [{"role": "user", "content": "Say hi."}], "stream": True}
        )
        self.assert_stream_done(result)

    def test_chat_streams_text_part_content(self):
        result = self.post_json(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Say hi."}],
                    }
                ],
                "stream": True,
            }
        )
        self.assert_stream_done(result)

    def test_malformed_json_bodies(self):
        bodies = [
            b"",
            b"{",
            b'{"messages":',
            b'{"messages":[{"role":"user","content":"x"}]',
            b"\x00\x01\x02",
        ]

        for body in bodies:
            with self.subTest(body=body):
                result = request(
                    "POST",
                    self.base_url + "/v1/chat/completions",
                    body,
                    {"Content-Type": "application/json"},
                )
                self.assert_error_response(result)

    def test_malformed_message_and_content_shapes(self):
        payloads = [
            {},
            {"messages": None},
            {"messages": "hello"},
            {"messages": []},
            {"messages": [None]},
            {"messages": [{"role": "user"}]},
            {"messages": [{"role": "user", "content": ""}]},
            {"messages": [{"role": "user", "content": []}]},
            {"messages": [{"role": "user", "content": {"type": "text", "text": "x"}}]},
            {"messages": [{"role": "user", "content": 123}]},
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
        ]

        for payload in payloads:
            with self.subTest(payload=payload):
                self.assert_error_response(self.post_json(payload))

    def test_fuzz_invalid_json(self):
        random.seed(1234)
        alphabet = string.ascii_letters + string.digits + "{}[],:\"'\\\x00\x01"
        for idx in range(40):
            raw = "".join(random.choice(alphabet) for _ in range(random.randint(1, 80)))
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and "messages" in parsed:
                    raw = raw + "{"
            except Exception:
                pass

            with self.subTest(idx=idx):
                result = request(
                    "POST",
                    self.base_url + "/v1/chat/completions",
                    raw.encode("utf-8", errors="ignore"),
                    {"Content-Type": "application/json"},
                )
                self.assert_error_response(result)

    def test_fuzz_parseable_bad_requests(self):
        random.seed(5678)
        bad_values = [None, True, False, 0, 1.5, "", [], {}, {"content": "x"}]

        for idx in range(40):
            payload = {
                random.choice(["messages", "prompt", "data", ""]): random.choice(bad_values),
                "noise": [
                    random.choice(bad_values)
                    for _ in range(random.randint(0, 4))
                ],
            }
            if idx % 5 == 0:
                payload["messages"] = [
                    {
                        "role": random.choice(bad_values),
                        "content": random.choice([None, 42, {}, [], [{"type": "image_url"}]]),
                    }
                ]

            with self.subTest(idx=idx, payload=payload):
                self.assert_error_response(self.post_json(payload))

    def test_server_still_responds_after_bad_requests(self):
        result = request("GET", self.base_url + "/v1/models")
        self.assertEqual(result.status, 200, result.text)


class ZExplicitModelDirectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.check_call(["make"], cwd=ROOT)

        models = parent_models()
        if not models:
            raise unittest.SkipTest("No ../*.rkllm model files found")

        cls.temp_dir = tempfile.TemporaryDirectory(prefix="rkllm_model_dir_")
        cls.model_name = "active-model.rkllm"
        cls.extra_name = "listed-only.rkllm"
        source_model = os.path.abspath(os.path.join(ROOT, "..", models[0]))
        os.symlink(source_model, os.path.join(cls.temp_dir.name, cls.model_name))
        with open(os.path.join(cls.temp_dir.name, cls.extra_name), "wb") as fh:
            fh.write(b"not a real model; only tests directory scanning\n")

        cls.port = free_port()
        cls.base_url = "http://127.0.0.1:%d" % cls.port
        cls.log_file = tempfile.NamedTemporaryFile(
            mode="w+b", prefix="rkllm_server_model_dir_", suffix=".log", delete=False
        )
        cls.proc = subprocess.Popen(
            [
                SERVER,
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
                "--model",
                os.path.join(cls.temp_dir.name, cls.model_name),
                "--max-new-tokens",
                "1",
            ],
            cwd=ROOT,
            stdout=cls.log_file,
            stderr=subprocess.STDOUT,
        )
        wait_for_ready(cls.proc, cls.log_file, cls.base_url)

    @classmethod
    def tearDownClass(cls):
        stop_server(getattr(cls, "proc", None))

        log_file = getattr(cls, "log_file", None)
        if log_file:
            log_file.close()
            try:
                os.unlink(log_file.name)
            except OSError:
                pass

        temp_dir = getattr(cls, "temp_dir", None)
        if temp_dir:
            temp_dir.cleanup()

    def test_models_endpoint_uses_explicit_model_directory(self):
        result = request("GET", self.base_url + "/v1/models")
        self.assertEqual(result.status, 200, result.text)
        parsed = json.loads(result.text)
        self.assertEqual(parsed["object"], "list")
        self.assertEqual(
            [item["id"] for item in parsed["data"]],
            sorted([self.model_name, self.extra_name]),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
