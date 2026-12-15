"""One benchmark instance, as every arm (B, C) sees it. Prompt pieces come from the artifact, unmodified.

The artifact's prompt helpers live in experiments/main/inference_multiple.py, which imports torch at module level;
we take just the helper functions out of that file with `ast` (no torch needed) and import util.py normally.
"""
import ast
import importlib.util
import json
import os
import re
from functools import lru_cache
from pathlib import Path

ART = Path(os.environ.get("ARTIFACT_DIR", "/opt/artifact"))
MAIN = ART / "experiments/main"
DATA = Path(os.environ.get("DATA_DIR", "/opt/data")) / "humaneval-ts.jsonl"
TRANSLATION = ART / "experiments/translation/humaneval-x/dataset.json"
REPAIR = MAIN / "repair_datasets/humaneval_repair_dataset.jsonl"
TARGET = "TypeScript"
SOURCE = "Python"  # translation source language in the paper's runs (run_experiments_syn_tran.py)
HELPERS = ("SYNTHESIS_SYSTEM_PROMPT", "TRANSLATION_SYSTEM_PROMPT", "TRANSLATION_PROMPT", "format_prompt_to_question")


@lru_cache(None)
def artifact():
    """Namespace with the artifact's prompt helpers plus util.extract_code / util.cutoff."""
    src = (MAIN / "inference_multiple.py").read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert {n.name for n in keep} == set(HELPERS), "artifact helpers moved"
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(MAIN / "inference_multiple.py"), "exec"), ns)
    spec = importlib.util.spec_from_file_location("artifact_util", MAIN / "util.py")
    util = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(util)
    ns["extract_code"], ns["cutoff"] = util.extract_code, util.cutoff
    return ns


@lru_cache(None)
def _humaneval():
    return {r["name"]: r for r in map(json.loads, DATA.open())}


@lru_cache(None)
def _repair_rows():
    return [json.loads(line) for line in REPAIR.open()]


@lru_cache(None)
def _translation():
    return json.loads(TRANSLATION.read_text())["python"]


def load_instance(family: str, key: str) -> dict:
    """family: synth | translate | repair. key: instance name (synth, translate) or repair row index."""
    a = artifact()
    if family == "repair":
        row = _repair_rows()[int(key)]
        inst = _humaneval()[row["instance_id"]]
    else:
        row, inst = None, _humaneval()[key]
    question, signature = a["format_prompt_to_question"](inst["prompt"])
    out = {
        "family": family, "key": key, "instance_id": inst["name"], "prompt": inst["prompt"],
        "question": question, "signature": signature, "tests": inst["tests"],
        "system_prompt": (a["TRANSLATION_SYSTEM_PROMPT"](SOURCE, TARGET) if family == "translate"
                          else a["SYNTHESIS_SYSTEM_PROMPT"](TARGET)),
    }
    if family == "translate":
        num = re.findall(r"HumanEval_(\d+)_*", inst["name"])[0]
        out["source_program"] = _translation()[num]["prompt"]
        out["user_prompt"] = a["TRANSLATION_PROMPT"](SOURCE, out["source_program"], TARGET)
    else:
        out["user_prompt"] = question
    if family == "repair":
        # The failing program and its error are dataset inputs (inference_multiple_repair.py:202-221).
        out["failing_program"] = a["cutoff"](a["extract_code"](row["code"], TARGET, 0))
        out["compiler_output"] = row["compiler_output"]
    return out


def compilable(program: str, tests: str) -> str:
    """program + tests exactly as the artifact joins them (inference_multiple.py:286-289)."""
    if tests.strip().startswith("}") and program.strip().endswith("}"):
        tests = tests[tests.find("}") + 1:]
    return program + "\n\n" + tests
