#!/usr/bin/env python3
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen3-4B-Instruct-2507")
MODEL_ID = os.environ.get("QWEN_MODEL_ID", "qwen3-4b-instruct-2507")
PORT = int(os.environ.get("LOCAL_LLM_PORT", "8000"))
MAX_NEW_TOKENS = int(os.environ.get("QWEN_MAX_NEW_TOKENS", "512"))

print(f"loading {MODEL_PATH}", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
)
model.eval()
lock = threading.Lock()
print(f"ready model={MODEL_ID} port={PORT}", flush=True)


def make_completion(messages):
    chat = [{"role": str(m.get("role", "user")), "content": m.get("content") or ""} for m in messages]
    try:
        inputs = tokenizer.apply_chat_template(
            chat,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        )
    except TypeError:
        inputs = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    with lock, torch.no_grad():
        output = model.generate(
            inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = output[0, inputs.shape[-1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, payload, code=200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self._send({"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]})
        else:
            self._send({"error": {"message": "not found"}}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send({"error": {"message": "not found"}}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n))
            text = make_completion(body.get("messages", []))
            now = int(time.time())
            self._send({
                "id": f"chatcmpl-local-{now}",
                "object": "chat.completion",
                "created": now,
                "model": MODEL_ID,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })
        except Exception as exc:
            self._send({"error": {"message": repr(exc)}}, 500)

    def log_message(self, fmt, *args):
        print(fmt % args, flush=True)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
