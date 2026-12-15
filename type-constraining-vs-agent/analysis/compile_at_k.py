#!/usr/bin/env python3
"""Step 0: compile@k and failure analysis from the paper's shipped results (HumanEval only).

Reads experiments/main/results_paper/*.jsonl from the artifact (eth-sri/type-constrained-code-generation,
commit 3486122b3e980006d0f848cde1ea3d424e19dd42) and writes a Markdown report.

Arms in the shipped data:
  nc  unconstrained sampling
  c   type-constrained sampling (Algorithm 1)
A program "compiles" iff the artifact recorded an empty `compiler_output`.

Usage:
  python3 analysis/compile_at_k.py report  [--results DIR] [--out FILE]
  python3 analysis/compile_at_k.py parity  [--results DIR] [--tsc CMD] [--types-node yes|no] [--sample N]
"""
import argparse
import ast
import collections
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_RESULTS = "/home/user/eth-sri/type-constrained-code-generation/experiments/main/results_paper"
HERE = Path(__file__).resolve().parent
FILE_RE = re.compile(r"^humaneval_(?P<model>.+)_s=(?P<seed>\d+)_t=1_(?P<task>synth|translate|repair-all)_(?P<arm>c|nc)\.jsonl$")
TASKS = ["synth", "translate", "repair-all"]
MODELS = [  # display order of Table 2
    ("google_gemma-2-2b-it", "Gemma 2 2B"),
    ("google_gemma-2-9b-it", "Gemma 2 9B"),
    ("google_gemma-2-27b-it", "Gemma 2 27B"),
    ("deepseek-ai_deepseek-coder-33b-instruct", "DS Coder 33B"),
    ("codellama_CodeLlama-34b-Instruct-hf", "CodeLlama 34B"),
    ("Qwen_Qwen2.5-32B-Instruct", "Qwen2.5 32B"),
]
# Paper Table 2, HumanEval rows: (Vanilla, Types) per task, transcribed from the PLDI 2025 PDF.
TABLE2 = {
    "google_gemma-2-2b-it": {"synth": (103, 44), "translate": (177, 80), "repair-all": (194, 103)},
    "google_gemma-2-9b-it": {"synth": (45, 13), "translate": (75, 16), "repair-all": (113, 52)},
    "google_gemma-2-27b-it": {"synth": (15, 2), "translate": (20, 3), "repair-all": (45, 22)},
    "deepseek-ai_deepseek-coder-33b-instruct": {"synth": (26, 5), "translate": (18, 7), "repair-all": (36, 15)},
    "codellama_CodeLlama-34b-Instruct-hf": {"synth": (86, 28), "translate": (158, 59), "repair-all": (153, 48)},
    "Qwen_Qwen2.5-32B-Instruct": {"synth": (17, 2), "translate": (24, 5), "repair-all": (36, 13)},
}
TSC_FLAGS = ["--lib", "es2024", "--target", "es2024", "--strict"]  # as in the artifact's util.tsx_compiles


def load(results_dir):
    """Return {(model, task, arm): {seed: {instance_id: row}}}."""
    data = collections.defaultdict(dict)
    for name in sorted(os.listdir(results_dir)):
        m = FILE_RE.match(name)
        if not m:
            continue
        rows = {}
        with open(os.path.join(results_dir, name)) as f:
            for line in f:
                r = json.loads(line)
                rows[r["instance_id"]] = r
        data[(m["model"], m["task"], m["arm"])][int(m["seed"])] = rows
    return data


def compiles(row):
    return row["compiler_output"] == ""


def compile_at_k(n, c, k):
    """Unbiased estimator (Chen et al., 2021) with 'compiles' in place of 'passes'."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def per_instance_counts(seeds):
    """{instance_id: (n, c)} over the seeds available for that instance."""
    counts = collections.defaultdict(lambda: [0, 0])
    for rows in seeds.values():
        for iid, r in rows.items():
            counts[iid][0] += 1
            counts[iid][1] += compiles(r)
    return counts


def mean_compile_at_k(seeds, k):
    counts = per_instance_counts(seeds)
    if not counts or any(n < k for n, _ in counts.values()):
        return None  # not enough draws: do not report
    return sum(compile_at_k(n, c, k) for n, c in counts.values()) / len(counts)


def is_true(v):
    return v in (True, "True")


def outcome(row):
    """Outcome class of a constrained run."""
    crashed = row["crashed"]
    if crashed not in (None, "None", ""):
        return "crash"
    if crashed == "":
        return "timeout (crashed == '')"
    if not is_true(row["eos"]):
        return "max_tokens"
    if compiles(row):
        return "terminated, compiles"
    if row["compiler_output"].startswith("SyntaxError"):
        return "terminated, syntax error (fence-stop suspect)"
    return "terminated, tsc type error"


def generated_text(row):
    code = row["code"]
    return code[code.rfind("```typescript"):]


def n_resamples(row):
    res = row["resamples"]
    if isinstance(res, str):
        res = ast.literal_eval(res) if res.strip() else []
    return len(res)


def nonterm_kind(row):
    """For non-terminated runs: 'stuck' = little text but most steps resampled (decoder spins without adding
    characters), else 'runaway' (long output)."""
    return "stuck" if len(generated_text(row)) < 400 and n_resamples(row) > 500 else "runaway"


def brace_balance(program):
    """Crude: '{' minus '}' outside nothing (ignores strings/regex). Positive => unclosed block."""
    return program.count("{") - program.count("}")


TS_CODE = re.compile(r"error (TS\d+)")


def report(args):
    data = load(args.results)
    # Models in Table 2 order, then any other model found (e.g. a re-run of A with another model).
    known = dict(MODELS)
    models = [(m, l) for m, l in MODELS if any(k[0] == m for k in data)] + \
             [(m, m) for m in sorted({k[0] for k in data}) if m not in known]
    out = []
    w = out.append
    w("# Step 0: compile@k and failure analysis from shipped results (HumanEval)\n")
    w(f"Source: `{args.results}` (artifact commit 3486122b3e98). A program compiles iff its shipped `compiler_output` is empty.\n")

    # 1. Table 2 reproduction
    w("## 1. Reproduction of Table 2 (HumanEval)\n")
    w("Vanilla = number of unconstrained samples with compiler errors (summed over seeds). Types (emulated, as in §5.1) = samples where "
      "the unconstrained sample fails *and* the constrained resample fails. Raw c = constrained samples that fail, without the emulation.\n")
    w("| Model | Task | Samples | Vanilla (paper) | Vanilla (ours) | Types (paper) | Types emulated (ours) | Raw c errors |")
    w("|---|---|---|---|---|---|---|---|")
    mismatches = 0
    for model, label in models:
        for task in TASKS:
            nc, c = data.get((model, task, "nc"), {}), data.get((model, task, "c"), {})
            samples = van = emu = raw = 0
            for seed, rows in nc.items():
                for iid, r in rows.items():
                    samples += 1
                    if not compiles(r):
                        van += 1
                        cr = c.get(seed, {}).get(iid)
                        if cr is None or not compiles(cr):
                            emu += 1
            raw = sum(not compiles(r) for rows in c.values() for r in rows.values())
            pv, pt = TABLE2.get(model, {}).get(task, ("–", "–"))
            flag = "" if (van, emu) == (pv, pt) or model not in TABLE2 else " ⚠"
            mismatches += flag != ""
            w(f"| {label} | {task} | {samples} | {pv} | {van}{flag} | {pt} | {emu}{flag} | {raw} |")
    w(f"\nRows not matching the paper: {mismatches}.\n")

    # 2. compile@k
    w("## 2. compile@k (mean over problems; unbiased estimator, n = draws available per problem)\n")
    w("Reported only where every problem has at least k draws (synth/translate: 4 seeds; repair: 1 run per instance).\n")
    w("| Model | Task | Arm | @1 | @2 | @3 | @4 |")
    w("|---|---|---|---|---|---|---|")
    for model, label in models:
        for task in TASKS:
            for arm in ("nc", "c"):
                seeds = data.get((model, task, arm), {})
                vals = [mean_compile_at_k(seeds, k) for k in (1, 2, 3, 4)]
                cells = ["–" if v is None else f"{100 * v:.1f}" for v in vals]
                w(f"| {label} | {task} | {'unconstrained' if arm == 'nc' else 'constrained'} | " + " | ".join(cells) + " |")
    w("")

    # 3. Outcome classes of constrained runs
    w("## 3. Outcome classes of constrained runs (all models, all seeds)\n")
    classes = ["terminated, compiles", "terminated, tsc type error", "terminated, syntax error (fence-stop suspect)",
               "max_tokens", "timeout (crashed == '')", "crash"]
    w("| Task | Runs | " + " | ".join(classes) + " | non-terminated that compile |")
    w("|---|---|" + "---|" * (len(classes) + 1))
    fence_evidence = collections.Counter()
    for task in TASKS:
        cnt = collections.Counter()
        nonterm_ok = 0
        total = 0
        for model, _ in models:
            for rows in data.get((model, task, "c"), {}).values():
                for r in rows.values():
                    total += 1
                    o = outcome(r)
                    cnt[o] += 1
                    if o in ("max_tokens", "timeout (crashed == '')", "crash") and compiles(r):
                        nonterm_ok += 1
                    if o.startswith("terminated, syntax"):
                        gen = r["code"][r["code"].rfind("```typescript"):]
                        fence_evidence["total"] += 1
                        fence_evidence["unclosed braces in compiled program"] += brace_balance(r["compilable"].split("declare var require")[0]) > 0
                        fence_evidence["generation ends in ``` (fence)"] += gen.rstrip().endswith("```")
        if not total:
            continue
        cells = [f"{cnt[k]} ({100 * cnt[k] / total:.1f}%)" for k in classes]
        w(f"| {task} | {total} | " + " | ".join(cells) + f" | {nonterm_ok} |")
    w("\nNon-terminated runs split by kind (stuck = < 400 generated chars but > 500 resampled steps; runaway = the rest):\n")
    w("| Task | Model | max_tokens stuck | max_tokens runaway | timeout stuck | timeout runaway |")
    w("|---|---|---|---|---|---|")
    for task in TASKS:
        for model, label in models:
            k = collections.Counter()
            for rows in data.get((model, task, "c"), {}).values():
                for r in rows.values():
                    o = outcome(r)
                    if o in ("max_tokens", "timeout (crashed == '')"):
                        k[(o.split(" ")[0], nonterm_kind(r))] += 1
            w(f"| {task} | {label} | {k[('max_tokens', 'stuck')]} | {k[('max_tokens', 'runaway')]} | {k[('timeout', 'stuck')]} | {k[('timeout', 'runaway')]} |")
    w("\nSyntax-error cases among terminated constrained runs (evidence for the \"```\" substring stop, `sampling.py:57`): "
      + ", ".join(f"{k}: {v}" for k, v in fence_evidence.items()) + ". Brace counting ignores strings/regex, so it is a heuristic.\n")

    # 4. tsc error codes
    w("## 4. `tsc` error codes (number of failing programs containing each code; top 12)\n")
    for label, pred in [("Constrained, terminated, type error", lambda r: outcome(r) == "terminated, tsc type error"),
                        ("Unconstrained, all failures", None)]:
        codes = collections.Counter()
        for (model, task, arm), seeds in data.items():
            want_arm = "c" if pred else "nc"
            if arm != want_arm:
                continue
            for rows in seeds.values():
                for r in rows.values():
                    if compiles(r):
                        continue
                    if pred and not pred(r):
                        continue
                    found = set(TS_CODE.findall(r["compiler_output"])) or {"(syntax pre-check)" if r["compiler_output"].startswith("SyntaxError") else "(other)"}
                    for code in found:
                        codes[code] += 1
        w(f"**{label}**: " + ", ".join(f"{c} {n}" for c, n in codes.most_common(12)) + "\n")

    text = "\n".join(out)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    print(text)


def run_tsc(tsc_cmd, program, cwd):
    with tempfile.NamedTemporaryFile("w", suffix=".ts", dir=cwd, delete=False) as f:
        f.write(program)
        path = f.name
    try:
        res = subprocess.run(tsc_cmd + TSC_FLAGS + [path, "--outFile", "/dev/null"], capture_output=True, text=True, timeout=120, cwd=cwd)
        return res.returncode == 0, res.stdout
    finally:
        os.unlink(path)


def parity(args):
    """Check that plain tsc (no Rust syntax pre-check) gives the shipped verdicts."""
    data = load(args.results)
    syntax, ok, tyerr = [], [], []
    for seeds in data.values():
        for rows in seeds.values():
            for r in rows.values():
                if compiles(r):
                    ok.append(r)
                elif r["compiler_output"].startswith("SyntaxError"):
                    syntax.append(r)
                else:
                    tyerr.append(r)
    rnd = random.Random(0)
    groups = {
        "shipped SyntaxError (Rust pre-check) -> tsc must reject": (syntax, False),
        f"shipped compiles (random {args.sample}) -> tsc must accept": (rnd.sample(ok, min(args.sample, len(ok))), True),
        f"shipped tsc error (random {args.sample}) -> tsc must reject": (rnd.sample(tyerr, min(args.sample, len(tyerr))), False),
    }
    # Work dir decides whether node_modules/@types/node is visible to tsc's automatic type inclusion.
    workdir = tempfile.mkdtemp(prefix="tsc-parity-")
    if args.types_node == "yes":
        os.symlink(HERE.parent / "node_modules", os.path.join(workdir, "node_modules"))
    tsc_cmd = args.tsc.split()
    version = subprocess.run(tsc_cmd + ["--version"], capture_output=True, text=True).stdout.strip()
    print(f"tsc: {version}; @types/node visible: {args.types_node}; workdir {workdir}")
    for name, (rows, expect) in groups.items():
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
            verdicts = list(ex.map(lambda r: run_tsc(tsc_cmd, r["compilable"], workdir)[0], rows))
        agree = sum(v == expect for v in verdicts)
        print(f"{name}: {agree}/{len(rows)} agree")
        for r, v in zip(rows, verdicts):
            if v != expect and args.show:
                print("  disagree:", r["model_name"], r["instance_id"][:60], r["compiler_output"][:120].replace("\n", " "))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--results", default=DEFAULT_RESULTS)
    r.add_argument("--out", default=str(HERE / "results" / "step0_report.md"))
    q = sub.add_parser("parity")
    q.add_argument("--results", default=DEFAULT_RESULTS)
    q.add_argument("--tsc", default=str(HERE.parent / "node_modules" / ".bin" / "tsc"))
    q.add_argument("--types-node", choices=["yes", "no"], default="no")
    q.add_argument("--sample", type=int, default=200)
    q.add_argument("--show", action="store_true")
    args = p.parse_args()
    {"report": report, "parity": parity}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
