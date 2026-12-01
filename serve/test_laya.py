"""Managed Laya owns the GPU loan until the worker has exited, including on failure."""
import os
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from serve import laya


@unittest.skipUnless(sys.platform.startswith("linux"), "the single-use Laya worker runs on Linux")
class ManagedLaya(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.worker = Path(tmp.name) / "worker"
        self.engine = Mock()
        self.req = {"events": [{"role": "user", "text": "test"}], "target_tokens": 12}
        self.phases = []

    def script(self, code):
        self.worker.write_text("#!/usr/bin/env python3\n" + code)
        self.worker.chmod(0o700)

    def compact(self, cancelled=lambda: False):
        return laya.compact(self.engine, str(self.worker), self.req, os.environ, self.phases.append, cancelled)

    def test_roundtrip(self):
        self.script('import json, sys\nr=json.load(sys.stdin)\nassert r["events"][0]["role"] == "user"\n'
                    'print(\'{"phase":"prune"}\')\nprint(\'{"items":[]}\')\n')
        self.assertEqual(self.compact(), {"items": []})
        self.assertEqual(self.phases, ["release", "start", "prune", "stop", "restore"])
        self.assertEqual([c.args[0] for c in self.engine.command.call_args_list], ["VLEND", "VRECLAIM"])

    def test_worker_failure_restores_pool(self):
        self.script("raise SystemExit(1)")
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            self.compact()
        self.engine.command.assert_called_with("VRECLAIM", "VRECLAIMED")

    def test_cancel_reaps_worker_and_restores_pool(self):
        self.script("import os, pathlib, time\npathlib.Path(__file__ + '.pid').write_text(str(os.getpid()))\ntime.sleep(30)")
        pidfile = self.worker.with_suffix(".pid")
        with self.assertRaises(ConnectionAbortedError):
            self.compact(pidfile.is_file)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pidfile.read_text()), 0)
        self.engine.command.assert_called_with("VRECLAIM", "VRECLAIMED")

    def test_reclaim_even_if_client_disappears_during_restore(self):
        self.script("raise SystemExit(1)")
        def disconnected(phase):
            if phase == "restore":
                raise BrokenPipeError()
        with self.assertRaises(BrokenPipeError):
            laya.compact(self.engine, str(self.worker), self.req, os.environ, disconnected, lambda: False)
        self.engine.command.assert_called_with("VRECLAIM", "VRECLAIMED")

    def test_failed_restore_invalidates_engine(self):
        self.script("raise SystemExit(1)")
        self.engine.command.side_effect = [None, ValueError("device error")]
        with self.assertRaises(ValueError):
            self.compact()
        self.engine._end.assert_called_once()

    def test_input(self):
        laya.validate(self.req)
        for req in ({}, {"events": [], "target_tokens": True}, {"events": [1], "budget_tokens": 1}):
            with self.assertRaises(ValueError):
                laya.validate(req)
