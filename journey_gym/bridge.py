"""Local JSON-lines transport to a persistent, shared Node simulation process."""

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Bridge:
    def __init__(self, vocabulary):
        node = shutil.which("node")
        if not node:
            raise RuntimeError("Journey requires Node.js 24 on PATH")
        self.process = subprocess.Popen(
            [node, str(Path(__file__).with_name("worker.mjs"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
        )
        try:
            self.batch([], vocabulary=vocabulary)
        except BaseException:
            self.close()
            raise

    def batch(self, commands, **options):
        request = json.dumps(dict(commands=commands, **options), allow_nan=False)
        self.process.stdin.write(request + "\n")
        self.process.stdin.flush()
        reply = self.process.stdout.readline()
        if not reply:
            raise RuntimeError("Journey worker exited. Check Node.js version and stderr.")
        response = json.loads(reply)
        if "error" in response:
            raise ValueError(response["error"])
        self.last_profile = response.get("profile")
        return response["results"]

    def close(self):
        if self.process.stdin.closed:
            return
        self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


class ShardedBridge:
    """Pin each slot to a persistent process and return replies in input order."""

    def __init__(self, vocabulary, workers):
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.bridges = []
        try:
            for _ in range(workers):
                self.bridges.append(Bridge(vocabulary))
        except BaseException:
            self.close()
            raise

    def batch(self, commands):
        groups = {}
        for index, command in enumerate(commands):
            worker = command.get("slot", 0) % len(self.bridges)
            groups.setdefault(worker, []).append((index, command))
        if len(groups) == 1:
            return self.bridges[next(iter(groups))].batch(commands)
        jobs = [
            (group, self.pool.submit(self.bridges[worker].batch, [cmd for _, cmd in group]))
            for worker, group in groups.items()
        ]
        results = [None] * len(commands)
        for group, job in jobs:
            for (index, _), reply in zip(group, job.result(), strict=True):
                results[index] = reply
        return results

    def close(self):
        self.pool.shutdown()
        for bridge in self.bridges:
            bridge.close()


def make_bridge(vocabulary, count, workers):
    if not 1 <= workers <= count:
        raise ValueError("workers must be between 1 and environment count")
    return Bridge(vocabulary) if workers == 1 else ShardedBridge(vocabulary, workers)
