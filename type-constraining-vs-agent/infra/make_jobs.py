#!/usr/bin/env python3
"""Print the job list of an experiment as TSV: job_id, family, key, seed.

key = MultiPL-E instance_id for synth and translate (translate uses the same 159 HumanEval-TS problems),
and the row index in the repair dataset for repair (its repair_id embeds a file path).
Runs inside the image (reads $DATA_DIR and $ARTIFACT_DIR); stdlib only.
"""
import argparse
import json
import os
from pathlib import Path

DATA = Path(os.environ.get("DATA_DIR", "/opt/data")) / "humaneval-ts.jsonl"
REPAIR = Path(os.environ.get("ARTIFACT_DIR", "/opt/artifact")) / "experiments/main/repair_datasets/humaneval_repair_dataset.jsonl"
FAMILIES = ("synth", "translate", "repair")


def seeds(spec):
    """'0-3' -> [0,1,2,3]; '0,2' -> [0,2]."""
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def keys(family, limit):
    if family == "repair":
        rows = [json.loads(line) for line in REPAIR.open()]
        ks = [(f"{i:03d}", r["instance_id"]) for i, r in enumerate(rows)]
    else:
        ks = [(r["name"], r["name"]) for r in map(json.loads, DATA.open())]
    if limit:  # first `limit` problems (repair: all rows of the first `limit` problems)
        keep = sorted({inst for _, inst in ks}, key=[inst for _, inst in ks].index)[:limit]
        ks = [k for k in ks if k[1] in keep]
    return ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", required=True, help="comma-separated subset of synth,translate,repair")
    ap.add_argument("--seeds", required=True, help="e.g. 0-3")
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems (pilots)")
    a = ap.parse_args()
    for fam in a.families.split(","):
        if fam not in FAMILIES:
            raise SystemExit(f"unknown family {fam}")
        for key, inst in keys(fam, a.limit):
            for s in seeds(a.seeds):
                jid = f"{fam}__{key}__s{s}" if fam != "repair" else f"{fam}__{key}_{inst}__s{s}"
                print(f"{jid}\t{fam}\t{key}\t{s}")


if __name__ == "__main__":
    main()
