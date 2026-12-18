"""Check the Qwen launcher without allocating a model or opening a port."""
import os
from pathlib import Path
import subprocess
import unittest


class LauncherTest(unittest.TestCase):
    def launch(self, *args, **settings):
        env = dict(os.environ, LLAMA_SERVER="/bin/echo", TELEMETRY="0", CTX="65536", PARALLEL="1")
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
