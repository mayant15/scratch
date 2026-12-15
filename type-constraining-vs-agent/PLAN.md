# Plan: constrained decoding vs. `tsc` retry loop (compile@K), HumanEval only

Status: approved design, Dec 2026. Supersedes the earlier GPU-based plan (see git history).
Progress is tracked in the checklist at the top of `NOTES.md`.

## Status updates

- 2026-12-15: OpenRouter does not serve Qwen2.5-32B-Instruct; B is endpoint-agnostic and its model is pending a
  decision (NOTES.md, "Implementing B and A: findings"). A is implemented (`a/`) but needs a GPU machine to run.
  How to run everything: RUNBOOK.md.
- 2026-12-15 (user): OpenRouter dropped. B runs Qwen2.5-32B-Instruct bf16 on our own vLLM server
  (`serve/serve_vllm.sh`, GPU machine, not concurrently with A). C defaults to OpenCode Go (`deepseek-v4.1-flash`),
  with the vLLM server as an option (same weights as A and B). A cannot use a server: it needs logits in-process.
  Sections below that mention OpenRouter or a free model are superseded by this entry.

## Context

We want to know whether per-token type-constrained decoding (Mündler et al., *Type-Constrained Code Generation with Language
Models*, PLDI 2025, Algorithm 1) beats letting the model retry against `tsc`. The previous `PLAN.md` assumed GPU VMs. The user's
answers change the design:

- `svivum-1..10`: **no GPUs**, 8 cores / 32 GB RAM each.
- **Run A (re-running the artifact) is postponed.** Constrained decoding needs full next-token logits. Commercial APIs don't
  return them, hosted open-weight APIs are inconsistent on `top_logprobs`/`logit_bias`, and CPU inference is too slow. A's numbers
  come from the **shipped constrained results** in the artifact (`results_paper/*_c.jsonl`).
- **Benchmark: HumanEval-TS only** (MultiPL-E `humaneval-ts`, 159 problems). No MBPP.
- **Run C** (OpenCode; Go by default, or our vLLM server; context only) runs **first**; **Run B** (`tsc` retry loop) uses **our vLLM server** with
  **Qwen2.5-32B-Instruct** (a paper model, so shipped results exist for it).
- **Metric: compile@K only** (tests are not run).

## Design decisions (agreed)

- **A** = one Algorithm 1 sample per draw, no history. **B** = up to R+1 completions with `tsc` feedback; returns the first
  compiling program, else the last attempt. Both sit inside the same outer compile@K loop of K independent draws.
- One shared `build_prompt(inst, program=None, error=None)`: A never passes `program`/`error`; B does from round 1. For the repair
  family, the instance's failing program and `compiler_output` are dataset inputs, not run-time history.
- Prompt = the artifact's format: system prompt (+ Qwen-only "Do not include test cases in the code."), user turn from the problem's
  `//` comments, chat template applied locally, then prefill ```` ```typescript\n ```` + signature line
  (`format_prompt_to_question`, `inference_multiple.py:81-90, 259-263`). Repair turns use `inference_multiple_repair.py`'s wording
  ("Compiling this code produced an error:\n…\n\nWrite the program again, and make sure to fix the error this time.", previous
  attempt line-numbered after `cutoff`).
- **Compile check**: program + the problem's `tests` appended (`inference_multiple.py:287-290`, so tests are type-checked but never run),
  `tsc --lib es2024 --target es2024 --strict`, pinned `typescript` version. Compiles iff `tsc` reports no errors.
  **No Rust syntax pre-check** for B/C (the artifact uses it to classify syntax vs. type errors; `tsc` reports syntax errors itself).
  One-off parity check: `tsc` alone must also reject every shipped program the artifact marked "SyntaxError: Abort compilation".
- **compile@K and budget**: compile@K is deployable (`tsc` is available at inference time), not an oracle. Arms: unconstrained
  resampling (shipped `_nc`), constrained resampling (shipped `_c`), B(R) feedback loop (new). The shipped data has n = 4 samples per
  HumanEval problem (seeds 0-3, temperature 1). compile@k for k ≤ 4 uses 1 − C(n−c,k)/C(n,k) (c = samples that compile; Chen et al. 2021's
  unbiased estimator with "compiles" in place of "passes"). Report B's cost per draw as **median and 95th percentile** of LLM calls,
  input tokens, output tokens and wall-clock; for calls (values 1..R+1) also the full histogram.
  **UPDATE (user): no strict like-for-like budget matching. R = 2, K = 4 for every arm and every family (synth, translate, repair)**
  (seeds 0-3). B makes up to 12 calls per problem vs. A's 4; report compile@k (k = 1..4) per arm and B's cost distribution, without a
  same-calls comparison. Per-round logs give B(R = 0, 1, 2); B(R=0) doubles as the validation gate.
  Data limitation (not a design choice): the shipped repair results exist only for seed 0 (all 24 `repair-all` files are `s=0`), so for the
  constrained and unconstrained arms repair compile@k is only available at k = 1 until A is re-run. **Do not compute compile@k for k > 1
  where the shipped arms lack the draws; do compute compile@1..4 for B and C on every family.**
  Upper bound on OpenRouter calls ≈ 159×4×3 (synth) + 159×4×3 (translate) + 292×4×3 (repair) ≈ 7,300; early stopping lowers it.
- A is not 100% even when it terminates (shipped `_c`: 2.2% synth / 2.5% translate / 9.4% repair of terminated runs fail `tsc`; ~83% of
  non-terminated synth runs fail). Classify A outcomes: accepted+compiles / accepted+`tsc` error (checks outside the paper's type model,
  e.g. TS2454, TS7005, TS2367, TS2352, TS2769) / stopped by "```" substring inside a literal (`sampling.py:57,339-341`) / max_tokens /
  timeout (`crashed == ''`) / crash. Compile success ≠ correctness; state this when reporting.

## Steps

### 0. Analysis from shipped data (no API, run first)
- `analysis/compile_at_k.py`: per model × task (synth, translate, repair) on HumanEval: compile@k (k = 1..4) for `_nc` and `_c`, A's outcome
  classes, `tsc` error-code histogram. First reproduce Table 2 HumanEval counts (e.g. Qwen2.5-32B synth: vanilla 17, types 2). Run the
  Rust-pre-check parity check here.

### 1. Infra for CPU VMs
- `infra/hosts.txt`, `lib.sh` (parallel ssh/rsync), `00_probe.sh` (CPU/RAM/disk, network to OpenRouter and OpenCode, node/npm),
  `10_setup.sh` (idempotent: Python 3.11, Node 20.16.0, pinned `typescript`, OpenCode CLI, artifact repo at commit `3486122b3e98…` for
  `util.py`/prompts), `20_dispatch.sh` + `worker.sh` (static shards by problem, done markers, bounded retries, per-job logs), `30_collect.sh`,
  `90_status.sh`. No torch/CUDA/Rust. VMs parallelise `tsc` and OpenCode sessions; API rate limits bound throughput.

### 2. Run C first: OpenCode (context only)
- Pick a free model from the live OpenCode Zen list (`/zen/v1/models`); record id and date. Per-problem workspace: stub file with the
  signature, the problem's tests in a separate file for type-checking only, `tsconfig.json` matching the `tsc` flags above; web tools denied;
  step and wall-clock caps. `opencode run --model … --format json --dir …` (verify flags with `opencode run --help`, docs differ between V1/V2).
- Score the final file with our compile check; log events, tokens, `tsc` invocations. **K = 4 independent OpenCode sessions per problem**
  (fresh workspace each), so compile@1..4 can be computed for C. Pilot on 3 problems, then synth (159), translate and repair, as far as the
  free tier allows; report which families completed.

### 3. Run B: `loop/run_loop.py` on our vLLM server (was: OpenRouter)
- Imports from the artifact (unmodified): `format_prompt_to_question`, system prompts, `extract_code`, `cutoff`.
- Generation: OpenRouter text-completions endpoint with the locally templated prompt (Qwen tokenizer only), `temperature 1`, `max_tokens 1000`,
  `stop ["```"]`, `seed` (recorded; may be ignored). Program = prefill + completion. Verify OpenRouter serves Qwen2.5-32B-Instruct on the
  completions endpoint and pin the upstream provider/quantization if routing allows; record whichever provider served each call.
  Fallback to chat completions only if needed, documented.
- R = 2 (configurable), K = 4 draws for every family including repair; log every round (tokens in/out, calls, `tsc` output, compiled, wall-clock) so smaller budgets can be read off.
- Families: synth (159 × seeds 0-3), translate (`experiments/translation/humaneval-x/dataset.json`), repair
  (`repair_datasets/humaneval_repair_dataset.jsonl`, 292 rows). Output jsonl keeps the artifact's fields.
- **Validation gate**: round-0 compile errors within sampling noise of shipped Qwen2.5-32B `_nc` HumanEval synth (17/636). Then a 10-problem
  pilot for cost and rate limits.

### 4. Record in the repo (done 2026-12-15; keep the NOTES.md checklist updated)
- `PLAN.md`: this plan.
- `NOTES.md`, **progress checklist** (kept up to date as the plan is executed; tick items with the date and a pointer to results/commits):
  - [ ] PLAN.md and NOTES.md updated (this step)
  - [ ] 0. `analysis/compile_at_k.py` on shipped data; Table 2 HumanEval counts reproduced; Rust-pre-check parity check
  - [ ] 1. Infra scripts written; `shellcheck` clean; probe + setup on one VM; then all ten
  - [ ] 2. C: free model chosen and recorded; 3-problem pilot; synth; translate; repair
  - [ ] 3. B: OpenRouter model/endpoint/provider verified; stub-LLM local test; validation gate; 10-problem pilot; synth; translate; repair
  - [ ] Results: compile@k tables (A where available, B, C), B cost distributions, A outcome classes
- `NOTES.md`, content:
  - **Run A postponed**: needs logits. Options later: rented 80 GB GPU, CPU-only small model (slow; no KV cache for Gemma 2 in this code),
    or a provider with verified `top_logprobs`/`logit_bias`.
  - **Failure mechanisms of A** found in shipped data: `tsc --strict` checks outside the type model; "```" substring stop inside literals
    (51 synth cases); non-termination via type cycles (`T => T` suffixes) when the current type differs from the required type (Fig. 9:
    `string` inside `r.push(…)` with `r: number[]`), plus forced low-probability tokens (`resamples` log) and repetition.
  - **Synthesis of the paper's trade-offs** (from our discussion):
    - Strengths: sound per-prefix guarantee for its type model; more than halves compile errors across 2B-34B models; no extra LLM calls;
      cheap per token in the common case (99.4% of steps need one check); helps small models most, where self-repair is weak (Gemma 2B
      fixes 33.5% of HumanEval failures unaided); composes with repair loops.
    - Weaknesses: needs full logits (no closed APIs); covers a TypeScript subset and its type model ≠ `tsc --strict`; guarantee only on
      termination, and constraining can cause non-termination; local renormalization can distort the sequence distribution (cf. Park et al.,
      *Grammar-Aligned Decoding*, NeurIPS 2024; not checked); modest pass@1 gains (+3.5% synth, relative); prototype overhead (+39-52% median
      wall-clock, Python parser, full-prefix decode per candidate, Gemma without KV cache); harness quirks (semicolon injection, "```"
      substring stop, suspected EOS-after-rejection bug); per-language engineering cost.
    - Evaluation gaps: no agent/`tsc`-loop baseline; models up to 34B only; compile errors already rare for strong models.
    - Trade-off model: constraining pays off when per-token check cost × (1 + r) < (1/p − 1) × per-token LLM cost (p = unconstrained success rate);
      richer type systems (refinement types with SMT) raise the check cost and the benefit together; checking at coarser granularity
      (statement boundaries) is the middle ground.

## Critical files
- Reuse (artifact, unmodified): `experiments/main/inference_multiple.py`, `experiments/main/inference_multiple_repair.py`,
  `experiments/main/util.py`, `experiments/main/results_paper/`, `experiments/main/repair_datasets/humaneval_repair_dataset.jsonl`,
  `experiments/translation/humaneval-x/dataset.json`.
- Create/update under `type-constraining-vs-agent/`: `PLAN.md`, `NOTES.md` (now); later `analysis/compile_at_k.py`, `infra/*`, `opencode/*`,
  `loop/run_loop.py`.

## Verification
- `compile_at_k.py` reproduces Table 2's HumanEval counts from shipped files before reporting anything new; parity check passes.
- Loop harness tested locally with a stub LLM and real `tsc`: a known-bad program is fed back with the exact repair wording and converges; a
  shipped `compilable` gets the same `tsc` verdict as its shipped `compiler_output`.
- `shellcheck` on infra; probe + setup on one VM, then all ten; same `tsc --version` everywhere.
- C pilot checks the workspace (tests not runnable by the agent) and log capture; B validation gate, then pilot.

## Open items
- ~~OpenRouter: Qwen2.5-32B-Instruct availability~~ resolved: not served; self-hosted vLLM instead.
- A GPU machine for the vLLM server and A; the Go model for C.
- OpenCode Go rate limits and data terms.
