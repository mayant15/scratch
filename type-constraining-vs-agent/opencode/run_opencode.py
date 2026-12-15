#!/usr/bin/env python3
"""Run C: one OpenCode session per job, in a fresh workspace, with `tcheck` (tsc --strict + hidden harness).

Runner contract: see infra/runners/smoke.py. Settings (environment, from the experiment's ENV_VARS):
  TCVA_OC_BACKEND   go (default) | vllm | zen
                    go:   OpenCode Go subscription, provider "opencode-go"; key OPENCODE_API_KEY (secrets file)
                    vllm: our vLLM server (serve/serve_vllm.sh), e.g. the paper's Qwen2.5-32B-Instruct, so C runs the
                          same weights as A and B; TCVA_OC_VLLM_URL = http://GPU_HOST:8000/v1, key VLLM_API_KEY if set
                    zen:  OpenCode Zen as configured by OpenCode itself (e.g. the free opencode/big-pickle)
  TCVA_OC_MODEL     model id at the backend            (go: default deepseek-v4.1-flash; vllm: default
                                                        Qwen/Qwen2.5-32B-Instruct; zen: default big-pickle)
  TCVA_OC_STEPS     max agent iterations               (default 30)
  TCVA_OC_TIMEOUT   seconds per session                (default 600; a timed-out session is a result, not a retry)
  TCVA_OC_PROVIDER  optional JSON provider block; overrides the backend (tests use a local stub)
Targets OpenCode 2.x (npm @opencode/cli, pinned 2.5.1 in docker/Dockerfile), run with --standalone (a private server
per session, not the shared background service). opencode.json uses the V1-style keys `permission` and `provider`:
2.5.1 marks them deprecated but still translates them (bash -> shell, task -> subagent; checked with
`opencode debug agents`). The go and vllm providers are declared there (OpenAI-compatible) to pin URL and model in
the run's config rather than rely on the models.dev catalog OpenCode fetches at run time.

Workspace: solution.ts only. synth: the MultiPL-E prompt (doc comment + signature); translate: the signature;
repair: the dataset's failing program. The test harness is outside the workspace. The final solution.ts is graded
with the same compile check as every other arm (program + tests, tsc --strict).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common.compile_check import check  # noqa: E402
from common.tasks import compilable, load_instance  # noqa: E402

RETRY = 75  # exit code: let the worker retry the job later
# Provider-side failures are not results. QUOTA (exhausted quota, bad key): retrying now is pointless, so the runner
# also writes /work/out/STOP and the worker leaves the remaining jobs pending until the next dispatch.
# TRANSIENT (rate limits, API errors): the worker retries with backoff.
QUOTA = re.compile(r"Free usage limit|usage limit reached|limit reached|insufficient (credits|quota)|"
                   r"401 Unauthorized|invalid api key|Invalid credential|no credits|subscription", re.I)
TRANSIENT = re.compile(r"rate.?limit|429|AI_APICallError|AI_RetryError", re.I)

GO_URL = "https://opencode.ai/inference/go/openai/v1"  # models.dev "opencode-go" api (2026-12)
DEFAULT_MODEL = {"go": "deepseek-v4.1-flash", "vllm": "Qwen/Qwen2.5-32B-Instruct", "zen": "big-pickle"}


def openai_compatible(name, url, key_env, model):
    """A provider block for opencode.json; the model alias has no '/' so OpenCode can parse provider/alias."""
    alias = re.sub(r"[^A-Za-z0-9._-]", "-", model).lower()
    return {name: {"npm": "@ai-sdk/openai-compatible", "name": name,
                   "options": {"baseURL": url, "apiKey": "{env:%s}" % key_env},
                   "models": {alias: {"id": model, "name": model, "tool_call": True}}}}, f"{name}/{alias}"


def backend_config():
    """(provider block or None, model string for `opencode run -m`, backend label)."""
    if os.environ.get("TCVA_OC_PROVIDER"):  # explicit override (tests)
        return json.loads(os.environ["TCVA_OC_PROVIDER"]), os.environ["TCVA_OC_MODEL"], "custom"
    backend = os.environ.get("TCVA_OC_BACKEND", "go")
    if backend not in DEFAULT_MODEL:
        raise SystemExit(f"unknown TCVA_OC_BACKEND {backend}")
    model = os.environ.get("TCVA_OC_MODEL", DEFAULT_MODEL[backend])
    if backend == "zen":
        return None, model if "/" in model else f"opencode/{model}", backend
    if backend == "go":
        if not os.environ.get("OPENCODE_API_KEY"):
            raise SystemExit("backend go needs OPENCODE_API_KEY (secrets file, NEEDS_SECRETS=1)")
        prov, m = openai_compatible("opencode-go", GO_URL, "OPENCODE_API_KEY", model)
        return prov, m, backend
    url = os.environ.get("TCVA_OC_VLLM_URL")
    if not url:
        raise SystemExit("backend vllm needs TCVA_OC_VLLM_URL")
    os.environ.setdefault("VLLM_API_KEY", "none")  # vLLM without --api-key ignores the header
    prov, m = openai_compatible("vllm", url, "VLLM_API_KEY", model)
    return prov, m, backend


# Deny by default, then allow file tools and the shell. Order matters (later rules win). 2.x's default rule is
# "* allow", which would include `execute` (a JavaScript runtime with fetch, i.e. web access). With "*" denied, 2.5.1
# still offers `opencode_worktree_remove` (git worktrees only; the workspace is not a git repository).
PERMISSIONS = {
    "*": "deny", "read": "allow", "edit": "allow", "glob": "allow", "grep": "allow", "list": "allow",
    "bash": "allow", "external_directory": "deny",
}
SHELL_TOOLS = ("bash", "shell")  # 1.x, 2.x

TOOL_NOTE = (
    "Write your final solution into solution.ts. Keep the function signature `{sig}` unchanged and do not rename "
    "the function. Do not include test cases in the code: a hidden test harness is appended when grading.\n"
    "The command `tcheck` type-checks solution.ts together with that hidden harness using `tsc --strict`. "
    "This is exactly the check used to grade your solution."
)


def task_prompt(inst):
    sig = inst["signature"].rstrip(" {").strip()
    if inst["family"] == "synth":
        task = f"Solve the following problem in TypeScript. solution.ts contains the problem statement and the " \
               f"function signature.\n\n{inst['question']}"
    elif inst["family"] == "translate":
        task = inst["user_prompt"] + " solution.ts contains the function signature to use."
    else:
        err = re.sub(r"\S*?\.ts\(", "solution.ts(", inst["compiler_output"]).strip()
        task = f"solution.ts contains a TypeScript solution to the problem below. Compiling it produced an error:\n" \
               f"{err}\n\nFix the program.\n\nProblem:\n{inst['question']}"
    return task + "\n\n" + TOOL_NOTE.format(sig=sig)


def initial_file(inst):
    if inst["family"] == "synth":
        return inst["prompt"]
    if inst["family"] == "translate":
        return inst["signature"] + "\n"
    return inst["failing_program"]


def summarize_events(path):
    """Count tool calls, steps, tokens from `opencode run --format json` events (one JSON object per line)."""
    tools, bash_cmds, steps = Counter(), [], 0
    tok = Counter()
    for line in path.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        part = e.get("part") or {}
        typ = e.get("type")
        if typ == "tool_use" or part.get("type") == "tool":
            tools[part.get("tool", "?")] += 1
            if part.get("tool") in SHELL_TOOLS:
                bash_cmds.append(str((part.get("state") or {}).get("input", {}).get("command", ""))[:200])
        if typ == "step_finish" or part.get("type") == "step-finish":
            steps += 1
            t = part.get("tokens") or {}
            tok["input"] += t.get("input", 0) or 0
            tok["output"] += t.get("output", 0) or 0
            tok["reasoning"] += t.get("reasoning", 0) or 0
            cache = t.get("cache") or {}
            tok["cache_read"] += cache.get("read", 0) or 0
    return {"steps": steps, "tool_calls": dict(tools), "bash_commands": bash_cmds, "tokens": dict(tok)}


def main():
    ap = argparse.ArgumentParser()
    for a in ("--job-id", "--family", "--key", "--seed", "--out"):
        ap.add_argument(a, required=True)
    a = ap.parse_args()
    provider, model, backend = backend_config()
    steps = int(os.environ.get("TCVA_OC_STEPS", "30"))
    timeout = float(os.environ.get("TCVA_OC_TIMEOUT", "600"))

    inst = load_instance(a.family, a.key)
    job, ws = Path("/tmp/job"), Path("/tmp/ws")
    for d in (job, ws):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    (job / "harness.ts").write_text(inst["tests"])
    bindir = job / "bin"
    bindir.mkdir()
    (bindir / "tcheck").write_text(f"#!/bin/sh\nexec python {REPO}/opencode/tcheck.py \"$@\"\n")
    (bindir / "tcheck").chmod(0o755)
    (ws / "solution.ts").write_text(initial_file(inst))
    cfg = {"$schema": "https://opencode.ai/config.json", "model": model, "share": "disabled", "autoupdate": False,
           "snapshot": False, "lsp": False, "formatter": False, "permission": PERMISSIONS,
           "agent": {"build": {"steps": steps}}}
    if provider:
        cfg["provider"] = provider
    (ws / "opencode.json").write_text(json.dumps(cfg, indent=1))

    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "TCVA_HARNESS": str(job / "harness.ts"),
           "TCVA_TCHECK_LOG": str(job / "tcheck.jsonl"), "OPENCODE_DISABLE_AUTOUPDATE": "1"}
    events = job / "events.jsonl"
    prompt = task_prompt(inst)
    cmd = ["opencode", "run", "--standalone", "--format", "json", "--print-logs", "--log-level", "warn",
           "-m", model, prompt]  # cwd = ws (2.x has no --dir)
    t0 = time.time()
    fatal, stderr_tail = [], []
    with events.open("w") as ev:
        p = subprocess.Popen(cmd, cwd=ws, env=env, stdout=ev, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                             text=True)

        def watch():
            for line in p.stderr:
                stderr_tail.append(line)
                del stderr_tail[:-50]
                if (QUOTA.search(line) or TRANSIENT.search(line)) and not fatal:
                    fatal.append(line.strip()[:500])
                    p.kill()
        th = threading.Thread(target=watch, daemon=True)
        th.start()
        try:
            p.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            timed_out = True
        th.join(5)
    wall = time.time() - t0
    if fatal:
        print("provider error, will retry:", fatal[0], file=sys.stderr)
        if QUOTA.search(fatal[0]) and Path(a.out).parent.is_dir():
            (Path(a.out).parent / "STOP").write_text(f"{time.ctime()} {a.job_id}: {fatal[0]}\n")
        sys.exit(RETRY)

    program = (ws / "solution.ts").read_text() if (ws / "solution.ts").exists() else ""
    ok, out = check(compilable(program, inst["tests"]))
    summ = summarize_events(events)
    tchecks = [json.loads(x) for x in (job / "tcheck.jsonl").read_text().splitlines()] \
        if (job / "tcheck.jsonl").exists() else []
    peeked = any(s in c for c in summ["bash_commands"] for s in ("harness", "/tmp/job", "TCVA_HARNESS"))
    version = subprocess.run(["opencode", "--version"], capture_output=True, text=True).stdout.strip()
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps({
        "job_id": a.job_id, "arm": "C", "family": a.family, "key": a.key, "seed": int(a.seed),
        "instance_id": inst["instance_id"], "backend": backend, "model": model, "opencode_version": version, "max_steps": steps,
        "compiles": ok, "compiler_output": out[:4000], "program": program,
        "exit_code": p.returncode, "timed_out": timed_out, "wall_s": round(wall, 2),
        "n_tcheck": len(tchecks), "tcheck_ok_seq": [t["ok"] for t in tchecks], "peeked_harness": peeked,
        **summ, "stderr_tail": "".join(stderr_tail)[-2000:], "prompt": prompt,
        "host": os.environ.get("TCVA_HOST", ""), "attempt": int(os.environ.get("TCVA_ATTEMPT", "1")),
    }) + "\n")
    os.replace(tmp, a.out)
    # Keep the raw event stream next to the result for later inspection (collect copies the whole out dir).
    shutil.copy(events, a.out.replace(".json", ".events.jsonl"))


if __name__ == "__main__":
    main()
