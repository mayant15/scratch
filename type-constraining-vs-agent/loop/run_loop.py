#!/usr/bin/env python3
"""Run B: sample, check with tsc, retry with (program, error) up to R times. One draw per job.

Prompts are the artifact's (common/tasks.py), templated locally with the model's chat template and prefilled with
"```typescript\\n" + the signature line, as in inference_multiple.py:259-263. Generation uses the *completions*
endpoint of a vLLM server (serve/serve_vllm.sh) with the paper's weights, sampling as the artifact does
(typesafe_llm/sampling.py: softmax(logits / T), no top-p/top-k/penalties): temperature 1, top_p 1, top_k -1,
repetition_penalty 1, max 1000 tokens, stop "```".

Round 0 is the artifact's own prompt (for repair: with the dataset's failing program and error). Round r >= 1 is the
artifact's repair prompt (inference_multiple_repair.py:202-228) built on B's latest attempt and its tsc error; only
the latest (program, error) is passed, not the whole history. B stops at the first compiling program; the draw's
result is that program, else the last attempt. A (constrained decoding) never sees any history.

Runner contract: see infra/runners/smoke.py. Settings (environment, from the experiment's ENV_VARS / secrets):
  TCVA_B_BASE_URL   the vLLM server, e.g. http://GPU_HOST:8000/v1 (required)
  TCVA_B_MODEL      model id at that endpoint (default Qwen/Qwen2.5-32B-Instruct)
  TCVA_B_TOKENIZER  HF id whose chat template is used (default Qwen/Qwen2.5-32B-Instruct); also decides the
                    artifact's Qwen-only system line ("Do not include test cases in the code.")
  TCVA_B_R          retries after the first attempt (default 2)
  VLLM_API_KEY      from the secrets file, if the server was started with one
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common.compile_check import check  # noqa: E402
from common.tasks import TARGET, artifact, compilable, load_instance  # noqa: E402

RETRY = 75
MAX_TOKENS, STOP = 1000, ["```"]
# Plain temperature-1 sampling from the full distribution, as the artifact; explicit, because vLLM would otherwise
# apply the model's generation_config.json (Qwen2.5: top_p 0.8, top_k 20, repetition_penalty 1.05).
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}
REPAIR_WORDING = "Compiling this code produced an error:\n{err}\n\nWrite the program again, and make sure to fix the error this time."


class Retryable(Exception):
    pass


class Fatal(Exception):  # bad key, no credits: stop the whole VM (circuit breaker)
    pass


@lru_cache(None)
def tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def numbered(program):
    return "\n".join(f"{i + 1:03d}: {s}" for i, s in enumerate(program.split("\n")))


def messages_for(inst, model_name, prev=None):
    """Chat messages for one round. prev = (program, error) to repair, or None for the artifact's first prompt."""
    fam = inst["family"]
    system = inst["system_prompt"]
    if fam != "repair" and "Qwen" in model_name:
        # Qwen-only line (inference_multiple.py:171-175; the repair script has none). The released code yields
        # "block.\n\nDo not include ...code." but every shipped Qwen generation has "block.\nDo not include ...code.\n",
        # so the shipped results came from a slightly different version. We match the shipped prompts byte for byte
        # (checked on all 1,631 shipped Qwen HumanEval draws), because B is validated against them.
        system = system.rstrip("\n") + "\nDo not include test cases in the code.\n"
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": inst["user_prompt"]}]
    if prev is None and fam == "repair":
        prev = (inst["failing_program"], inst["compiler_output"])
    if prev is not None:
        msgs += [{"role": "assistant", "content": f"```\n{numbered(prev[0])}\n```"},
                 {"role": "user", "content": REPAIR_WORDING.format(err=prev[1])}]
    return msgs


def render(msgs, tok_name, signature):
    tok = tokenizer(tok_name)
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:  # no system role (e.g. Gemma): merge it into the first user turn, as the artifact does
        msgs = [dict(m) for m in msgs]
        msgs[1]["content"] = msgs[0]["content"] + "\n\n" + msgs[1]["content"]
        msgs = msgs[1:]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + f"```{TARGET.lower()}\n" + signature


def model_id():
    return os.environ.get("TCVA_B_MODEL", "Qwen/Qwen2.5-32B-Instruct")


def complete(prompt, seed):
    base = os.environ["TCVA_B_BASE_URL"].rstrip("/")
    body = {"model": model_id(), "prompt": prompt, "max_tokens": MAX_TOKENS, "stop": STOP, "seed": seed,
            **SAMPLING}
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("VLLM_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + "/completions", data=json.dumps(body).encode(), headers=headers)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:500]
        if e.code in (401, 402, 403):
            raise Fatal(f"HTTP {e.code}: {msg}")
        raise Retryable(f"HTTP {e.code}: {msg}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise Retryable(str(e))
    if "error" in d:  # some servers return an error object with HTTP 200
        code = (d["error"] or {}).get("code")
        if code in (401, 402, 403):
            raise Fatal(json.dumps(d["error"])[:500])
        raise Retryable(json.dumps(d["error"])[:500])
    ch = d["choices"][0]
    usage = d.get("usage") or {}
    return {"text": ch.get("text") or "", "finish_reason": ch.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "served_model": d.get("model"), "latency_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    for a in ("--job-id", "--family", "--key", "--seed", "--out"):
        ap.add_argument(a, required=True)
    a = ap.parse_args()
    R = int(os.environ.get("TCVA_B_R", "2"))
    tok_name = os.environ.get("TCVA_B_TOKENIZER", "Qwen/Qwen2.5-32B-Instruct")
    art = artifact()
    inst = load_instance(a.family, a.key)
    rounds, prev, t0 = [], None, time.time()
    try:
        for r in range(R + 1):
            prompt = render(messages_for(inst, tok_name, prev), tok_name, inst["signature"])
            seed = int(a.seed) * 100 + r
            c = complete(prompt, seed)
            text = f"```{TARGET.lower()}\n" + inst["signature"] + c["text"]
            program = art["cutoff"](art["extract_code"](text, TARGET, 0))
            ok, out = check(compilable(program, inst["tests"]))
            rounds.append({"round": r, "seed": seed, **c, "compiles": ok, "compiler_output": out[:4000],
                           "program": program, "prompt_chars": len(prompt)})
            if ok:
                break
            prev = (program, out)
    except Fatal as e:
        print("provider refused, stopping this VM:", e, file=sys.stderr)
        (Path(a.out).parent / "STOP").write_text(f"{time.ctime()} {a.job_id}: {e}\n")
        sys.exit(RETRY)
    except Retryable as e:
        print("transient provider error, will retry:", e, file=sys.stderr)
        sys.exit(RETRY)
    last = rounds[-1]
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps({
        "job_id": a.job_id, "arm": "B", "family": a.family, "key": a.key, "seed": int(a.seed),
        "instance_id": inst["instance_id"], "model": model_id(), "tokenizer": tok_name,
        "base_url": os.environ["TCVA_B_BASE_URL"], "sampling": SAMPLING, "R": R,
        "compiles": last["compiles"], "compiler_output": last["compiler_output"], "program": last["program"],
        "calls": len(rounds), "n_tsc": len(rounds), "rounds": rounds,
        "tokens": {"input": sum(x["prompt_tokens"] or 0 for x in rounds),
                   "output": sum(x["completion_tokens"] or 0 for x in rounds)},
        "wall_s": round(time.time() - t0, 2), "host": os.environ.get("TCVA_HOST", ""),
        "attempt": int(os.environ.get("TCVA_ATTEMPT", "1")),
    }) + "\n")
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
