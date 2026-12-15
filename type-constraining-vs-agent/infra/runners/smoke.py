#!/usr/bin/env python3
"""Smoke-test runner: re-check one shipped program with the image's tsc and compare with the shipped verdict.

synth/translate: the shipped Qwen2.5-32B unconstrained program of (problem, seed) must get the shipped verdict.
repair: the dataset's failing program must be rejected.

It also documents the runner contract that the B and C runners follow:
  RUNNER --job-id ID --family F --key K --seed S --out PATH
  - write exactly one JSON object to PATH, atomically (tmp file + rename);
  - exit 0 once the job is complete, whatever the outcome (a program that does not compile is a result);
  - exit non-zero only if the job should be retried (API error, rate limit, crash); the worker retries with backoff.
  Environment from the worker: TCVA_EXP, TCVA_ATTEMPT (1-based), plus secrets if the experiment needs them.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.compile_check import check  # noqa: E402

ART = Path(os.environ.get("ARTIFACT_DIR", "/opt/artifact")) / "experiments/main"
SHIPPED = ART / "results_paper/humaneval_Qwen_Qwen2.5-32B-Instruct_s={seed}_t=1_{family}_nc.jsonl"
REPAIR = ART / "repair_datasets/humaneval_repair_dataset.jsonl"


def write_atomic(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--job-id", "--family", "--key", "--seed", "--out"):
        ap.add_argument(a, required=True)
    a = ap.parse_args()

    # Retry-path test: with TCVA_SMOKE_FLAKY=1, every 5th job fails its first attempt.
    if os.environ.get("TCVA_SMOKE_FLAKY") == "1" and os.environ.get("TCVA_ATTEMPT") == "1" \
            and sum(map(ord, a.job_id)) % 5 == 0:
        print("simulated transient failure", file=sys.stderr)
        sys.exit(75)

    if a.family == "repair":
        row = [json.loads(line) for line in REPAIR.open()][int(a.key)]
        expected = False
    else:
        rows = (json.loads(line) for line in open(str(SHIPPED).format(seed=a.seed, family=a.family)))
        row = next(r for r in rows if r["instance_id"] == a.key)
        expected = row["compiler_output"] == ""
    t0 = time.time()
    ok, out = check(row["compilable"])
    write_atomic(a.out, {
        "job_id": a.job_id, "family": a.family, "key": a.key, "seed": int(a.seed), "instance_id": row["instance_id"],
        "compiles": ok, "expected": expected, "agree": ok == expected, "tsc_output": out[:2000],
        "seconds": round(time.time() - t0, 3), "host": os.environ.get("TCVA_HOST", ""),
    })


if __name__ == "__main__":
    main()
