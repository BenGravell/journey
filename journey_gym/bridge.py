"""Local JSON-lines transport to a persistent, shared Node simulation process."""

import json
import shutil
import subprocess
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
