#!/usr/bin/env python
"""Tiny OpenAI-compatible server backed by transformers (no vLLM/SGLang).

For quick end-to-end checks on a single GPU with a small model, e.g.::

    python tests/simple_hf_openai_server.py --model Qwen/Qwen3-0.6B --port 30127

It is intentionally slow (one generation at a time) and is only meant to prove
that the client -> server -> tokenizer/model path works and to run plumbing
rounds before a real serving stack is available.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = None
TOKENIZER = None
LOCK = threading.Lock()
SERVED_NAME = "local"


def _generate(messages, max_tokens, temperature, n):
    with LOCK:
        text = TOKENIZER.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = TOKENIZER([text], return_tensors="pt").to(MODEL.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        choices = []
        for index in range(n):
            with torch.no_grad():
                output = MODEL.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-5),
                    top_p=0.95,
                    pad_token_id=TOKENIZER.eos_token_id,
                )
            new_tokens = output[0, prompt_tokens:]
            content = TOKENIZER.decode(new_tokens, skip_special_tokens=True)
            choices.append(
                {
                    "index": index,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            )
        completion_tokens = sum(
            len(TOKENIZER.encode(choice["message"]["content"])) for choice in choices
        )
    return choices, prompt_tokens, completion_tokens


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
            return self._json(
                {"object": "list", "data": [{"id": SERVED_NAME, "object": "model"}]}
            )
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not self.path.endswith("/chat/completions"):
            return self._json({"error": "not found"}, 404)
        try:
            choices, prompt_tokens, completion_tokens = _generate(
                payload.get("messages", []),
                int(payload.get("max_tokens") or 256),
                float(payload.get("temperature") or 0.0),
                int(payload.get("n") or 1),
            )
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": {"message": str(exc)}}, 500)
        return self._json(
            {
                "id": "local",
                "object": "chat.completion",
                "model": payload.get("model", SERVED_NAME),
                "choices": choices,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )


def main():
    global MODEL, TOKENIZER, SERVED_NAME
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--served-name", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30127)
    args = parser.parse_args()

    SERVED_NAME = args.served_name or args.model
    print(f"[server] loading {args.model}", flush=True)
    TOKENIZER = AutoTokenizer.from_pretrained(args.model)
    MODEL = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="cuda:0"
    )
    MODEL.eval()
    print(f"[server] ready on {args.host}:{args.port} as {SERVED_NAME}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
