# Plan: setup + execution scripts for the three runs

Status: **plan only, nothing written yet.** Items marked **[ASK]** need your answer before scripting.
Scripts cannot be tested against your VMs from this container (no GPU, no access to `svivum-*`).
What I can test here: manifest generation, shell linting, the artifact's parser tests, and the
`tsc` compile/test harness for the loop arm.

## Three runs

| | What | Role | Needs GPU | Needs logits |
|---|---|---|---|---|
| A | Re-run the paper's artifact (constrained vs. unconstrained; synth, translate, repair) | Validate against the paper's numbers | yes | yes (HF transformers) |
| B | Simple loop: generate, run `tsc`, feed errors back, regenerate, up to K rounds | Main comparison for our question | yes (serving) | no |
| C | OpenCode with `tsc` access, same models | Context only, not head-to-head | yes (serving) | no |

## Facts about the artifact that drive the design

- Repo pinned at `3486122b3e980006d0f848cde1ea3d424e19dd42`. It ships the paper's raw results:
  `experiments/main/results_paper/` (144 `.jsonl` files, 140 MB). **This lets us compute vanilla compile@k
  (Task 2 in `NOTES.md`) with no GPU at all, so it can be done first.**
- The job matrix is 144 jobs. Synth + translate: 6 models x 2 tasks x 2 (constrained/not) x (HumanEval 4
  seeds + MBPP 1 seed) = 120. Repair: 6 models x 2 subsets x 2 = 24. This matches the 144 files.
- Its scheduler (`run_experiments_syn_tran.py`) is **single-node**: it calls `nvidia-smi` locally and uses
  `CUDA_VISIBLE_DEVICES`. We cannot use it across 10 VMs. We instead generate the same job list and call
  `inference_multiple.py` directly with the CLI arguments that the scheduler prints (see the README).
- One job = one (model, subset, seed, task, constrained) writing one `.jsonl`. The README says runs resume from
  the last completed instance. **Verify this in `inference_multiple.py`** before relying on it.
- GPU memory per job (scheduler's own formula, 2 bytes/param x 1.15 overhead): Gemma 2B ~5 GB, 9B ~21 GB,
  27B ~62 GB, Qwen2.5-32B ~74 GB, DeepSeek-Coder-33B ~76 GB, CodeLlama-34B ~78 GB. The model is moved
  with `.to(device)` (`sampling.py:185`), so each job needs **a single GPU**. The 27B-34B models therefore
  need an 80 GB-class card.
- README estimate: ~4 h per Gemma-2B MBPP job on one GPU. Larger models will take longer. I have no
  measurement for them.
- Setup (`setup_env.sh`): conda Python 3.11, torch (CUDA 12.4), `flash-attn==2.7.3` (source build),
  HF login, Node 20.16.0 + global `typescript` (**unpinned**), Rust-built `ts_parser`. `pyproject.toml` pulls
  `transformers` from a **git revision** (`4286586`), so the VMs need GitHub access or we vendor a wheel.
- `sampling.py` does not appear to use flash-attn explicitly. **Verify with grep**, and skip it if
  unused, because it is the most fragile install step.

## Proposed layout (under `type-constraining-vs-agent/`)

```
infra/
  hosts.txt            svivum-1 ... svivum-10
  config.env           pinned versions, paths, model list, tsc version
  lib.sh               ssh/rsync helpers (parallel via xargs -P), logging
  00_probe.sh          per-VM inventory -> infra/inventory/<host>.txt
  10_setup.sh          idempotent per-VM setup (run via lib.sh on all hosts)
  11_fetch_models.sh   download weights once, distribute to the other VMs
  20_dispatch.sh       shard a manifest over hosts, start workers in tmux/nohup
  worker.sh            per-VM job runner (claims jobs, logs, writes done markers)
  30_collect.sh        rsync results + logs back
  90_status.sh         per-host progress, GPU use, failed jobs
manifests/
  make_manifest.py     emits jobs.jsonl: id, est_cost, min_vram_gb, cmd, outputs
artifact/              wrapper to build A's manifest from the artifact's own matrix
loop/                  run_loop.py (B), prompts reused from the artifact's repair prompt
opencode/              harness + config for C
analysis/              compile@k from results_paper; metrics for A/B/C
```

## Infra design

1. **Probe first (`00_probe.sh`).** Per VM: OS, GPU model/count/VRAM, driver + CUDA, free disk, RAM,
   conda/node/cargo presence, outbound access to Hugging Face, PyPI, npm, crates.io, GitHub, and whether a
   shared filesystem exists. Everything below depends on this. **[ASK]**
2. **Idempotent setup (`10_setup.sh`).** Safe to re-run. Pins: repo commit, Python 3.11, torch build,
   `transformers` revision, Node 20.16.0, an exact `typescript` version recorded in `config.env`.
   Builds `ts_parser`. Ends with a self-check (import test, `tsc --version`, parser smoke test, `pytest test`).
3. **Models (`11_fetch_models.sh`).** ~280 GB of bf16 weights across the six models. Download once
   (needs HF token and acceptance of the Gemma 2 EULA, a human step), then distribute by shared FS or rsync.
4. **Dispatch.** The manifest assigns each job a `min_vram_gb`. Hosts are matched by VRAM. Two modes:
   - shared filesystem: pull-based queue, workers claim jobs with atomic `mkdir` locks;
   - no shared FS: static shards, greedily balanced by estimated cost, with a `rebalance` command.
   Workers run under `tmux`/`nohup`, write per-job logs, skip jobs with a done marker, and retry failures
   a bounded number of times. The artifact's own scheduler re-queues crashed jobs the same way.
5. **Reproducibility metadata.** Each job records git commit, `pip freeze`, `tsc`/node versions, GPU
   model, driver, seed, command line. Results are never overwritten.
6. **Collection and status.** `30_collect.sh` rsyncs back. `90_status.sh` compares `.jsonl` line counts
   with the expected instance counts (HumanEval 159, MBPP 384) and shows GPU utilization.

## Run A: artifact re-run

- Build the manifest from the artifact's matrix (models x subsets x seeds x tasks x constrained) plus
  repair. Repair needs the repair datasets (`experiments/main/repair_datasets`, or regenerate with
  `create_*_repair_dataset.sh`).
- Staged, to avoid burning days on a broken setup:
  - **G1 smoke:** Gemma 2B, 3 problems, constrained and unconstrained, one VM.
  - **G2:** artifact `pytest test` passes.
  - **G3 validation:** reproduce one paper cell (Gemma 2B, MBPP, synth, ~4 h) and compare with
    `results_paper/` and Table 2. Sampling at temperature 1 with GPU nondeterminism means matching
    **statistically, not exactly**. Define the tolerance up front.
  - **G4 scale:** the remaining matrix, smallest models first.
- Subset option: if only some VMs have 80 GB GPUs, run Gemma 2B/9B everywhere, and the large models only on
  the big-GPU hosts.

## Run B: simple loop

- Same task prompts, tests and instance sets as A. Reuse the artifact's repair prompt wording
  ("This output produced an error: ... Write the program again, and make sure to fix the error this time.",
  `inference_multiple.py`) so only the mechanism differs.
- Per problem: generate, write to a temp project, run `tsc`, stop if clean, otherwise feed the errors back.
  Up to K rounds (K in {1, 2, 4, 8}, record every round so budgets can be cut off after the fact).
- Hidden tests are not shown to the model. Tests run only for the final pass@1 and for reporting.
- Log per problem and round: tokens generated, LLM calls, `tsc` runs, wall-clock, compiler errors,
  whether the program compiled, whether tests passed.
- Serving: vLLM would be much faster than the HF loop (batching), and no logits access is needed. Different
  sampler, so check that single-round unconstrained compile-error counts agree with A's unconstrained
  (`_nc`) results within noise. **[ASK]**
- Same `tsc` version as the one used to score A, and note that the constrained arm's checker is stricter
  than `tsc`.
- Optional arms: resample-without-feedback (best-of-n) as the cheap baseline, and constrained decoding inside
  the loop (hybrid).

## Run C: OpenCode (context only)

- Serve the model behind an OpenAI-compatible endpoint (vLLM) and point OpenCode at it through its provider
  config, run non-interactively per task. **I have not checked OpenCode's current CLI flags or config
  schema; verify against its docs before scripting.**
- Each task gets a fresh workspace: stub file with the function header, `tsconfig.json`, `tsc` available.
  Tests hidden. No web access.
- Scoring uses our own harness on the final file, never the agent's own claim of success.
- Capture the session transcript, token counts, and the number of `tsc` invocations. Cap steps and tokens.
- Likely candidates: Qwen2.5-32B-Instruct only, because the other paper models may not support tool calling
  reliably. A newer tool-calling model could be added, labeled as not comparable to A and B.

## Order of work

1. Compile@k from `results_paper` (CPU only, immediate result).
2. `00_probe.sh`, then answer the questions below.
3. Common infra (`lib.sh`, `10_setup.sh`, `11_fetch_models.sh`, dispatch, status, collect).
4. Run A, gates G1 to G4.
5. Loop harness (B), tested locally with a stub LLM and real `tsc`, then on the VMs.
6. OpenCode harness (C).
7. Analysis scripts.

## Questions **[ASK]**

1. GPUs on `svivum-*`: how many per VM, which model, how much VRAM? Are the 27B-34B models feasible?
2. Is there a shared filesystem across the VMs? How do you reach them (ssh user, jump host, key)?
3. OS, conda/node/rust presence, sudo rights, outbound internet and proxy rules?
4. Hugging Face token and Gemma EULA accepted?
5. Scope of A: full 144 jobs, or a subset (which models/subsets/seeds)? Time and cost limit?
6. Loop (B): K, hidden tests, vLLM vs. the artifact's HF sampler, extra arms?
7. OpenCode (C): which model(s)?
