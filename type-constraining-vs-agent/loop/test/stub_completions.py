#!/usr/bin/env python3
"""Stub OpenAI-compatible /v1/completions server for testing run B without an API key.
Prompts without the repair wording get BAD_BODY (a type error); prompts with it get GOOD_BODY.
Bodies continue the prefilled signature line. Usage: stub_completions.py PORT BAD_BODY_FILE GOOD_BODY_FILE"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, BAD, GOOD = int(sys.argv[1]), open(sys.argv[2]).read(), open(sys.argv[3]).read()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        repair = "Compiling this code produced an error" in body["prompt"]
        text = GOOD if repair else BAD
        print(json.dumps({"repair_turn": repair, "model": body.get("model"), "seed": body.get("seed"),
                          "stop": body.get("stop"), "auth": self.headers.get("Authorization"),
                          **{k: body.get(k) for k in ("temperature", "top_p", "top_k", "repetition_penalty")}}),
              file=sys.stderr, flush=True)
        out = {"id": "stub", "object": "text_completion", "model": body["model"], 
               "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": len(body["prompt"]) // 4, "completion_tokens": len(text) // 4}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
