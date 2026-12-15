"""The compile check shared by every arm: program (+ the problem's tests, appended by the caller) under
`tsc --lib es2024 --target es2024 --strict FILE --outFile /dev/null`, pinned tsc, no Rust syntax pre-check, no @types/node.
Compiles iff tsc exits 0 (step 0 parity check: same verdicts as the artifact's check).
--outFile (as in the artifact, which writes to /dev/stderr) not --noEmit: with --outFile, files using
import/export get an extra error, so --noEmit could change verdicts."""
import os
import shutil
import subprocess
import tempfile

TSC_FLAGS = ["--lib", "es2024", "--target", "es2024", "--strict"]


def tsc_cmd():
    return [os.environ.get("TSC") or shutil.which("tsc") or "tsc"]


def check(program: str, timeout: float = 120) -> tuple[bool, str]:
    """Return (compiles, tsc output). Output paths are normalised to 'input.ts'."""
    with tempfile.TemporaryDirectory(prefix="tsc-") as d:
        path = os.path.join(d, "input.ts")
        with open(path, "w") as f:
            f.write(program)
        res = subprocess.run(tsc_cmd() + TSC_FLAGS + [path, "--outFile", "/dev/null"], capture_output=True, text=True,
                             timeout=timeout, cwd=d)
        return res.returncode == 0, res.stdout.replace(path, "input.ts")
