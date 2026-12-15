# Runbook for agents: running the experiments

You are running the experiments in `PLAN.md` on the VMs `svivum-1..10`. Read this whole file before acting.
Background is in `PLAN.md` (design) and `NOTES.md` (findings and the progress checklist). Script details are in
`infra/README.md`, and image contents in `DEPENDENCIES.md`.

## Rules

1. **Run from a controller** with key-based ssh to every VM: the user's workstation or one of the VMs. Work from
   `type-constraining-vs-agent/` in a checkout of branch `claude/wonderful-cannon-u4hqiw`.
2. **Secrets.** Never print, copy, commit or pass on the command line an API key or the secrets file. Keys live only in
   `~/.config/tcva/secrets.env` (mode 600) on each VM, and the human puts them there. `00_probe.sh` shows key *names*
   only. If a step needs a key that is missing, stop and ask the human.
3. **Ask the human before:**
   - spending money (paid models, subscriptions, credits);
   - changing a model, `SEEDS`, `TCVA_OC_STEPS` or `TCVA_OC_TIMEOUT`, or any prompt (these change the experiment);
   - raising `PARALLEL` above the value in the experiment file;
   - deleting anything under `~/tcva/runs` on a VM or under `state/`.
4. **Do not edit code while an experiment runs.** `20_dispatch.sh` syncs the working tree to every VM, so commit
   your changes first; `state/EXP/dispatch.log` records the commit of each dispatch. Re-dispatching resumes the run:
   finished jobs are skipped.
5. **Stop and report** when:
   - a gate below fails;
   - `90_status.sh` shows `STOPPED (circuit breaker)`, meaning the API quota is exhausted or a key is bad;
   - more than 5% of jobs end up in `failed`;
   - any VM fails the probe.
   Report what you ran, the output, and what you think is wrong. Do not work around the problem by changing the
   experiment.
6. **After each experiment:**
   - run `30_collect.sh` and the report;
   - commit the report and `results.jsonl` under `analysis/results/EXP/` (not `state/`, not `*.events.jsonl`);
   - tick the `NOTES.md` checklist item with the date and a pointer;
   - push to the branch above.

## Order of work and gates

| # | Step | Commands | Gate (must hold before going on) | Time estimate |
|---|---|---|---|---|
| 1 | Probe | `infra/00_probe.sh` | 10 hosts: Docker usable, host tools present, `openrouter.ai` and `opencode.ai` reachable (any HTTP status, not `FAIL`) | < 1 min |
| 2 | Setup | `infra/10_setup.sh` (on Docker Hub 429: `TCVA_REGISTRY=mirror.gcr.io/library/ infra/10_setup.sh`) | `ok: Version 5.7.2` on all 10 hosts | build 5–10 min the first time; image copy 0.7 GB per VM, 2–15 min in total depending on the controller's bandwidth |
| 3 | Smoke test (no API) | `infra/20_dispatch.sh infra/experiments/smoke.env`, then `90_status.sh smoke` until idle, then `30_collect.sh smoke` | 2,440 results, `grep -c '"agree": false' state/smoke/results.jsonl` = 0 | ~2–5 min (measured: ~3.5 s per job per slot; 80 slots) |
| 4 | C pipeline test (stub LLM, no API) | same with `infra/experiments/c_stub.env` | all jobs done, 0 failed; `"compiles"` false is expected | ~2 min |
| 5 | **C pilot** (decision: free tier first; if it trips the circuit breaker, stop and ask the human which fallback to use: no fallback is pre-approved) | same with `infra/experiments/c_pilot.env` (108 sessions: 3 problems per family × 4 seeds) | no `STOPPED`; ≥ 95% of jobs done; run `analysis/runs_report.py` and look at wall-clock, steps, `peeked_harness`, timeouts | ~5–25 min (assumes 30–120 s per session, 10 concurrent). **Unknown until run**: the free tier's quota |
| 6 | Re-estimate C | from the pilot report: `T_full ≈ 2,440 × median wall-clock / (10 × PARALLEL)`; check that the free quota survived 108 sessions | report the estimate to the human and **ask before step 7** if it exceeds 6 h or the quota looks tight | — |
| 7 | **C full** | `infra/experiments/c.env` (2,440 sessions) | as step 5 | ~1–4 h at `PARALLEL=2` (20 concurrent), if the quota holds |
| 8 | B | **not implemented yet** (`loop/run_loop.py`, PLAN.md step 3). When it exists, it ships `infra/experiments/b_pilot.env` and `b.env` with the same runner contract. Needs `OPENROUTER_API_KEY` in the secrets file. Validation gate first (PLAN.md). | — | estimate: 2,440 draws × ~1.1–1.3 calls × 5–15 s / 40 concurrent ≈ 10–20 min; rate limits likely bind, so plan for up to ~1 h |
| — | A | postponed (needs a GPU; PLAN.md, NOTES.md "Run A postponed") | — | from the shipped timings for all 3 families × K = 4 (one GPU like the paper's): Qwen2.5-32B 17 GPU-h, DeepSeek-Coder-33B 25, CodeLlama-34B 28, Gemma 2 2B/9B/27B 46/31/34 GPU-h, constrained. Unconstrained takes 4–18 GPU-h per model |

**Total wall-clock:** steps 1–6 take ~45–75 min. C full adds ~1–4 h. B, once it exists, adds under ~1 h.
The estimates for C and B rest on assumed per-call latencies. Replace them with the pilot's measured median
wall-clock (step 6).

## Watching a run

```bash
infra/90_status.sh c_pilot
```

```bash
infra/30_collect.sh c_pilot && python3 analysis/runs_report.py state/c_pilot/results.jsonl --out analysis/results/c_pilot/report.md
```

Per-job logs on the VMs are in `~/tcva/runs/EXP/logs/JOB.ATTEMPT.log`. After collecting they are also in
`state/EXP/hosts/HOST/logs/`. OpenCode's raw event stream for each job is in `state/EXP/hosts/HOST/out/JOB.events.jsonl`.

## If something breaks

| Symptom | Action |
|---|---|
| `STOPPED (circuit breaker)` in status | The API refused for quota or authentication (message shown). Stop and ask the human. After they fix it, re-run `20_dispatch.sh` with the same file: it clears `STOP` and resumes. |
| Many retries, few done | Rate limiting. `99_stop.sh EXP`, tell the human, and suggest a lower `PARALLEL` or a higher `BACKOFF`. Do not change them without asking. |
| A VM is unreachable | Remove it from `infra/hosts.txt`, commit, and re-dispatch. Its jobs are re-queued elsewhere; see `infra/README.md`. |
| `a worker ... is still running` | Wait for `90_status.sh` to show idle, or `99_stop.sh EXP` first. |
| Job logs show Python tracebacks | A code bug: stop the run and report it with the log. Do not patch it mid-run. |

## What C is (for interpreting results)

C is context, not a head-to-head comparison:
- one OpenCode session per (problem, seed) with OpenCode's default free model (`opencode/big-pickle`, recorded per result);
- a fresh workspace holding only `solution.ts`, and the `tcheck` command (`tsc --strict` on `solution.ts` + the hidden test harness);
- no web access and no subagents, at most 30 agent steps and 600 s per session;
- grading uses the same compile check as every arm (`common/compile_check.py`).

compile@k uses the 4 seeds as draws. Compiling is not the same as being correct: tests are never run.
