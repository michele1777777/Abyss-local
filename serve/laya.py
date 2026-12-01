"""One dsh compaction on GPU memory lent by the Strata expert pool."""
import json
import os
import select
import subprocess
import tempfile
import time

MAX_OUTPUT = 16 << 20


def validate(req):
    events = req.get("events")
    if not isinstance(events, list) or not all(isinstance(e, dict) and isinstance(e.get("role"), str) for e in events):
        raise ValueError("events must be a list of conversation events with roles")
    budgets = [req[k] for k in ("budget_tokens", "target_tokens") if req.get(k) is not None]
    if not budgets or any(type(n) is not int or n < 0 for n in budgets):
        raise ValueError("budget_tokens or target_tokens must be a nonnegative integer")


def _worker(command, req, env, phase, cancelled, timeout):
    with tempfile.TemporaryFile() as inp:
        inp.write(json.dumps(req, ensure_ascii=False).encode())
        inp.seek(0)
        end = time.monotonic() + timeout
        with subprocess.Popen([command, "--progress"], stdin=inp, stdout=subprocess.PIPE, env=env) as proc:
            try:
                data = bytearray()
                loading = True
                while True:
                    if cancelled():
                        raise ConnectionAbortedError("Laya compaction cancelled")
                    if time.monotonic() >= end:
                        raise TimeoutError("Laya worker timed out")
                    if not select.select([proc.stdout], [], [], 0.25)[0]:
                        continue
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    data.extend(chunk)
                    if len(data) > MAX_OUTPUT:
                        raise RuntimeError("Laya output exceeds 16 MiB")
                    if loading and b"\n" in data:
                        first, _, tail = data.partition(b"\n")
                        if json.loads(first) != {"phase": "prune"}:
                            raise ValueError("invalid Laya worker progress")
                        loading = False
                        data = tail
                        phase("prune")
                if proc.wait(timeout=max(0.1, end - time.monotonic())):
                    raise RuntimeError("Laya worker failed; see server log")
                result = json.loads(data)
                if loading or not isinstance(result, dict) or not isinstance(result.get("items"), list):
                    raise ValueError("invalid Laya worker result")
                return result
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def compact(engine, worker, req, env, phase, cancelled):
    """Called under the exclusive engine gate. Reap the worker before giving the pool its memory back."""
    phase("release")
    try:
        engine.command("VLEND", "VLENT")
        if cancelled():
            raise ConnectionAbortedError("Laya compaction cancelled")
        phase("start")
        result = _worker(worker, req, env, phase, cancelled, timeout=100)
        phase("stop")
        return result
    finally:
        try:
            phase("restore")
        finally:
            # Even a timed-out lend may already have reached the engine. Reclaim is idempotent.
            for attempt in range(20):
                try:
                    engine.command("VRECLAIM", "VRECLAIMED")
                    break
                except ValueError as exc:
                    if str(exc) != "the pool's tail is not free yet" or attempt == 19:
                        engine._end("could not restore the expert pool after Laya; restart on next request")
                        raise
                    time.sleep(0.25)
