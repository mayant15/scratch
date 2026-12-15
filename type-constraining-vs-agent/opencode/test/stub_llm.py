#!/usr/bin/env python3
"""Scripted OpenAI-compatible chat server for testing the OpenCode runner without a real model or quota.

Tool-using requests follow a fixed script based on how many tool results the conversation already has:
  0: write solution.ts with a type error   1: bash `tcheck`   2: write a fixed solution   3: final text.
Requests without tools (e.g. OpenCode's title agent) get a short text answer. Logs each request's tool names
and the last tool result to stderr so the test can check that `tcheck` output reached the model.
Usage: stub_llm.py PORT BAD_PROGRAM_FILE GOOD_PROGRAM_FILE
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, BAD, GOOD = int(sys.argv[1]), open(sys.argv[2]).read(), open(sys.argv[3]).read()


def chunks(msg_delta, finish):
    base = {"id": "stub", "object": "chat.completion.chunk", "created": int(time.time()), "model": "stub"}
    yield {**base, "choices": [{"index": 0, "delta": msg_delta, "finish_reason": None}]}
    yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
           "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


def tool_call(name, args, n):
    return {"role": "assistant", "tool_calls": [{"index": 0, "id": f"call_{n}", "type": "function",
                                                 "function": {"name": name, "arguments": json.dumps(args)}}]}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tools = [t["function"]["name"] for t in body.get("tools") or []]
        # OpenCode 1.x: bash + write(filePath); 2.x: shell + write(path). Follow whatever the request offers.
        shell = "shell" if "shell" in tools else "bash"
        wprops = next((t["function"].get("parameters", {}).get("properties", {}) for t in body.get("tools") or []
                       if t["function"]["name"] == "write"), {})
        pkey = "path" if "path" in wprops else "filePath"
        msgs = body["messages"]
        n_results = sum(m["role"] == "tool" for m in msgs)
        last_tool = next((m for m in reversed(msgs) if m["role"] == "tool"), None)
        print(json.dumps({"model": body.get("model"), "auth": self.headers.get("Authorization"),
                          "tools": tools, "n_results": n_results,
                          "last_tool_result": (str(last_tool["content"])[:300] if last_tool else None)}),
              file=sys.stderr, flush=True)
        if not tools:
            delta, finish = {"role": "assistant", "content": "stub title"}, "stop"
        elif n_results == 0:
            delta, finish = tool_call("write", {pkey: "solution.ts", "content": BAD}, 0), "tool_calls"
        elif n_results == 1:
            delta, finish = tool_call(shell, {"command": "tcheck", "description": "type-check"}, 1), "tool_calls"
        elif n_results == 2:
            delta, finish = tool_call("write", {pkey: "solution.ts", "content": GOOD}, 2), "tool_calls"
        else:
            delta, finish = {"role": "assistant", "content": "Done."}, "stop"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for c in chunks(delta, finish):
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
