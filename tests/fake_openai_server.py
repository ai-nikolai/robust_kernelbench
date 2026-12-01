"""Minimal OpenAI-compatible server for pipeline dry runs (KernelBench shape).

Returns a syntactically valid but non-functional ``ModelNew`` so generation,
prompting, CSV bookkeeping and the 5-round chaining can be exercised without a
real model.  Not part of the benchmark; used only to validate plumbing.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CODE = """```python
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, *args, **kwargs):
        raise NotImplementedError("dry-run stub")
```
"""

CONTENT = "Here is a kernel:\n\n" + CODE


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, body, status=200):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/health"):
            return self._json({"status": "ok"})
        if self.path.rstrip("/").endswith("/v1/models"):
            return self._json({"object": "list", "data": [{"id": "dryrun", "object": "model"}]})
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path.endswith("/chat/completions"):
            n = payload.get("n") or 1
            return self._json(
                {
                    "id": "dryrun",
                    "object": "chat.completion",
                    "model": payload.get("model", "dryrun"),
                    "choices": [
                        {
                            "index": i,
                            "message": {"role": "assistant", "content": CONTENT},
                            "finish_reason": "stop",
                        }
                        for i in range(n)
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
            )
        return self._json({"error": "not found"}, 404)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30123)
    args = parser.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
