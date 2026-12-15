#!/usr/bin/env python3
"""compile@k and cost for a collected run (B or C): state/EXP/results.jsonl -> markdown.

compile@k (k = 1..4) per family uses the unbiased estimator from step 0 (analysis/compile_at_k.py), with the K seeds
of a problem as its draws; k is only reported when every problem has at least k draws. Cost per draw: median and
p95 of wall-clock, steps, tool calls, tcheck calls, tokens; histogram of tcheck calls; timeouts.
Usage: python3 analysis/runs_report.py state/EXP/results.jsonl [--out FILE]
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile_at_k import compile_at_k  # noqa: E402


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float("nan")


def metric_rows(rows):
    """Per-draw numbers, whatever the arm wrote (C: steps/tokens/n_tcheck; B: calls/tokens)."""
    def tok(r, k):
        return (r.get("tokens") or {}).get(k)
    getters = {
        "wall-clock (s)": lambda r: r.get("wall_s"),
        "LLM steps / calls": lambda r: r.get("steps", r.get("calls")),
        "tool calls": lambda r: sum((r.get("tool_calls") or {}).values()) if "tool_calls" in r else None,
        "tcheck / tsc calls": lambda r: r.get("n_tcheck", r.get("n_tsc")),
        "input tokens": lambda r: tok(r, "input"),
        "output tokens": lambda r: tok(r, "output"),
    }
    out = []
    for name, g in getters.items():
        xs = [g(r) for r in rows]
        xs = [x for x in xs if x is not None]
        if xs:
            out.append((name, statistics.median(xs), pct(xs, 0.95), max(xs)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.results)]
    lines = [f"# Run report: `{a.results}`", "", f"{len(rows)} draws. "
             f"Arm(s): {sorted({r.get('arm', '?') for r in rows})}. Model(s): {sorted({r.get('model', '?') for r in rows})}.",
             "", "## compile@k", "", "| Family | Problems | Draws/problem | @1 | @2 | @3 | @4 |", "|---|---|---|---|---|---|---|"]
    fams = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        fams[r["family"]][r["key"]].append(bool(r["compiles"]))
    for fam in ("synth", "translate", "repair"):
        probs = fams.get(fam)
        if not probs:
            continue
        nmin = min(len(v) for v in probs.values())
        cells = []
        for k in range(1, 5):
            if k > nmin:
                cells.append("–")
            else:
                cells.append(f"{100 * sum(compile_at_k(len(v), sum(v), k) for v in probs.values()) / len(probs):.1f}")
        lines.append(f"| {fam} | {len(probs)} | {nmin}-{max(len(v) for v in probs.values())} | " + " | ".join(cells) + " |")

    lines += ["", "## Cost per draw", "", "| Family | Metric | Median | p95 | Max |", "|---|---|---|---|---|"]
    for fam in ("synth", "translate", "repair"):
        fr = [r for r in rows if r["family"] == fam]
        for name, med, p95, mx in metric_rows(fr):
            lines.append(f"| {fam} | {name} | {med:g} | {p95:g} | {mx:g} |")

    lines += ["", "## tcheck / tsc calls per draw (histogram)", "", "| Family | " + " | ".join(map(str, range(0, 11))) + " | >10 |",
              "|---|" + "---|" * 12]
    for fam in ("synth", "translate", "repair"):
        fr = [r.get("n_tcheck", r.get("n_tsc")) for r in rows if r["family"] == fam]
        fr = [x for x in fr if x is not None]
        if fr:
            h = collections.Counter(min(x, 11) for x in fr)
            lines.append(f"| {fam} | " + " | ".join(str(h.get(i, 0)) for i in range(12)) + " |")

    lines += ["", "## Flags", ""]
    for fam in ("synth", "translate", "repair"):
        fr = [r for r in rows if r["family"] == fam]
        if fr:
            lines.append(f"- {fam}: timed out {sum(bool(r.get('timed_out')) for r in fr)}, "
                         f"looked at the hidden harness {sum(bool(r.get('peeked_harness')) for r in fr)}, "
                         f"non-zero agent exit {sum(r.get('exit_code') not in (0, None) for r in fr)}, "
                         f"compiled without ever passing tcheck {sum(r['compiles'] and True not in (r.get('tcheck_ok_seq') or [True]) for r in fr)}")
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
