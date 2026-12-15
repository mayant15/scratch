#!/usr/bin/env python3
"""`tcheck`: the agent's type checker. Type-checks ./solution.ts together with the hidden test harness, exactly as
the solution is graded (common/compile_check.py). The harness lives outside the workspace ($TCVA_HARNESS).
Every call is logged to $TCVA_TCHECK_LOG (also outside the workspace)."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.compile_check import check  # noqa: E402
from common.tasks import compilable  # noqa: E402


def main():
    sol = Path("solution.ts")
    if not sol.exists():
        print("tcheck: no solution.ts in the current directory", file=sys.stderr)
        return 2
    ok, out = check(compilable(sol.read_text(), Path(os.environ["TCVA_HARNESS"]).read_text()))
    out = out.replace("input.ts", "solution.ts")
    with open(os.environ["TCVA_TCHECK_LOG"], "a") as f:
        f.write(json.dumps({"t": time.time(), "ok": ok, "n_errors": out.count("error TS")}) + "\n")
    print("tcheck: no type errors" if ok else out.rstrip())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
