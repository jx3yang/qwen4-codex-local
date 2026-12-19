"""Check the Qwen launcher without allocating a model or opening a port."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class LauncherTest(unittest.TestCase):
    def launch(self, *args, **settings):
        env = dict(os.environ, LLAMA_SERVER="/bin/echo", TELEMETRY="0", CTX="65536", PARALLEL="1", QWEN_SOLO="0")
        env.pop("LLAMA_RESPONSES_NAMESPACES", None)
        env.update(settings)
        command = [str(Path(__file__).resolve().with_name("server.sh")), *args]
        return subprocess.check_output(command, env=env, text=True).split()

    def test_default(self):
        args = self.launch()
        self.assertEqual(args[args.index("-np") + 1], "1")
        self.assertNotIn("-ctk", args)

    def test_large_context(self):
        args = self.launch("-np", "4", CTX="131072")
        self.assertEqual(args.count("-np"), 1)
        self.assertEqual(args[args.index("-np") + 1], "4")
        for flag in ("-ctk", "-ctv"):
            self.assertEqual(args[args.index(flag) + 1], "q8_0")

    def test_explicit(self):
        args = self.launch("-c", "131072", "--parallel", "2", "-ctk", "f16", "-ctv", "f16", PARALLEL="4")
        self.assertEqual(args.count("-c"), 1)
        self.assertEqual(args[args.index("-np") + 1], "2")
        self.assertNotIn("q8_0", args)
        self.assertEqual(args.count("f16"), 2)

    def test_solo(self):
        args = self.launch(QWEN_SOLO="1")
        self.assertEqual(args[args.index("-c") + 1], "65536")
        self.assertEqual(args.count("q8_0"), 2)
        self.assertNotIn("q8_0", self.launch("-ctk", "f16", QWEN_SOLO="1"))

    def test_namespaces(self):
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory) / "server"
            stub.write_text('#!/bin/sh\necho "$LLAMA_RESPONSES_NAMESPACES"\n')
            stub.chmod(0o700)
            self.assertEqual(self.launch(LLAMA_SERVER=str(stub)),
                             ["multi_agent_v1,collaboration,mcp__exa"])
            solo = dict(LLAMA_SERVER=str(stub), QWEN_SOLO="1")
            self.assertEqual(self.launch(**solo), ["mcp__exa"])
            self.assertEqual(self.launch(**solo, LLAMA_RESPONSES_NAMESPACES=""), [])

    def test_private_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = root / "capture-routes.sh"
            launcher.write_bytes(Path(__file__).with_name("capture-routes.sh").read_bytes())
            stub = root / "server.sh"
            stub.write_text('#!/bin/sh\necho "$LLAMA_MOE_ROUTE_FILE"\necho "$@"\n')
            stub.chmod(0o700)
            command = ["bash", str(launcher), "-np", "1"]
            env = dict(os.environ, LLAMA_MOE_CACHE_TRACE="")
            paths = []
            for _ in range(2):
                run = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
                path, args = run.stdout.splitlines()
                paths.append(path)
                self.assertEqual(args, "-np 1")
                self.assertIn("moe-cache-replay.py", run.stderr)
                self.assertFalse(Path(path).exists())
                self.assertEqual(Path(path).parent.stat().st_mode & 0o777, 0o700)
            self.assertNotEqual(*paths)
            env["LLAMA_MOE_CACHE_TRACE"] = "conflict"
            self.assertNotEqual(subprocess.run(command, env=env, capture_output=True).returncode, 0)
