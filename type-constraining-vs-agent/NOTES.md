# Type-constrained decoding vs. type-checker agent

Research question: is per-token type-constrained decoding better than letting an agent
iterate against the type checker (rejection sampling at the end)?

Reference paper: Niels Mündler, Jingxuan He, Hao Wang, Koushik Sen, Dawn Song, Martin Vechev.
*Type-Constrained Code Generation with Language Models.* Proc. ACM Program. Lang. 9 (PLDI), Article 171, 2025.
https://doi.org/10.1145/3729274 (arXiv 2504.09246)

Reference implementation: https://github.com/eth-sri/type-constrained-code-generation
Pinned at commit `3486122b3e980006d0f848cde1ea3d424e19dd42` (shallow clone, default branch, Dec 2026).

Paper gaps relevant to us (from §5): no agentic/type-checker-loop baseline; only Gemma 2 2B/9B/27B,
DeepSeek Coder 33B, CodeLlama 34B, Qwen2.5 32B; Repair task = one round of compiler feedback;
type-constraining runs a *subset* of TypeScript, other features are "emulated" (§5.1).

---

## Progress checklist

Tick items with the date and a pointer to results or commits. Design: `PLAN.md`.

- [x] PLAN.md and NOTES.md updated with the CPU/API design (2026-12-15)
- [x] 0. `analysis/compile_at_k.py` on shipped data; Table 2 HumanEval counts reproduced (18/18 rows); Rust-pre-check
  parity check passed (2026-12-15; `analysis/results/step0_report.md`, findings in "Step 0 results" below)
- [x] Environment: Docker image with all CPU-side dependencies, built and smoke-tested (2026-12-15; `DEPENDENCIES.md`,
  `docker/`)
- [x] 1a. Infra scripts written (`infra/`, see `infra/README.md`); `shellcheck` clean; tested end to end over ssh against
  two fake hosts, with retries, stop/resume, dead-host re-sharding and dedup; smoke runner: 344/344 shipped verdicts
  reproduced (2026-12-15)
- [ ] 1b. On the real VMs: `00_probe.sh`, `10_setup.sh`, smoke experiment (2,440 jobs, all `agree`) — needs the user
- [x] 2a. C runner written (`opencode/run_opencode.py`, `tcheck`, `common/tasks.py`, `analysis/runs_report.py`); tested
  with a stub LLM end to end (64 jobs) and the quota circuit breaker against the real free tier (2026-12-15)
- [ ] 2b. C on the VMs: `c_stub`, `c_pilot` (108 sessions), re-estimate, `c` (2,440 sessions) — see `RUNBOOK.md`
- [x] 3a. B implemented (`loop/run_loop.py`): prompts byte-identical to all 1,631 shipped Qwen2.5-32B and 1,564 shipped
  Gemma 2 27B HumanEval draws; stub test end to end incl. retries; `runs_report.py` has the R' table and the
  validation gate (2026-12-15)
- [x] 3b. B model decision (user, 2026-12-15): Qwen2.5-32B-Instruct bf16 on our vLLM server (`serve/serve_vllm.sh`),
  not OpenRouter. C defaults to OpenCode Go, with vLLM as an option.
- [ ] 3c. B on the VMs: vLLM server up, pilot + validation gate, full run
- [x] A implemented (`a/`): GPU image + runner around the unmodified artifact; tested on CPU with Qwen2.5-0.5B-Instruct
  (all 3 families, constrained + unconstrained, problem 0) (2026-12-15)
- [ ] A run: needs a GPU machine (~80 GB GPU memory for 32-34B, 17-46 GPU-h per model constrained)
- [ ] Results: compile@k tables (A where available, B, C), cost distributions, A outcome classes

---

## Task 1: Check the implementation of Algorithm 1

**Status:** code review done (by reading); nothing executed yet (no torch/GPU in this container).
Findings marked *unverified* need a stub-model test (see "Next steps").

Scope: `typesafe_llm/sampling.py::sample_constrained` against Algorithm 1 (paper §2.1), plus how
`experiments/main/inference_multiple.py` calls it. Parser/trie soundness is out of scope here.

### Algorithm 1 (paper)

```
while true:
    v := LLM(x ∘ s)
    while true:                       # sample-and-check loop
        t ~ v
        if CE_L(s ∘ t): break         # s∘t is a valid prefix
        elif t = EOS and s ∈ L: break
        else: v[t] := 0; renormalize
    if t = EOS: break
    s := s ∘ t
return s
```

### Verdict

The core loop is a faithful implementation *as run in the experiments*. There are a few
deviations and at least one probable bug.

### What matches

| Algorithm 1 | Implementation | Notes |
|---|---|---|
| `t ~ v`, check, zero out, renormalize | `sampling.py:229-259` | `torch.multinomial(probs, num_samples=try_top_k)` samples **without replacement**, which equals sequential "sample, reject, renormalize". Distributionally identical to the paper's loop. |
| Greedy variant | `sampling.py:226` | `torch.topk` order, first valid token wins = argmax of the masked distribution. |
| `CE_L(s∘t)` | `sampling.py:247-256` | Decodes the candidate to text (`true_next_token_mapping`, a decode diff against the prefix) and calls `incremental_parse(states, text)`. Non-empty state set = valid prefix. |
| EOS only if `s ∈ L` | `sampling.py:222,242-246` | `eos_ok = any(s.accept for s in states)`. |
| Check once per token, one LLM call per token | `sampling.py:210-213` | One forward pass per step. Rejections cost parser calls only. |
| Experiments run the literal loop | `inference_multiple.py:114` | `try_top_k = 1e13`, so `min(try_top_k, vocab)` covers the whole vocabulary. The trie path (`sampling.py:260-293`) is effectively dead code in the paper's runs. |

### Deviations from Algorithm 1 (behaviour differs; not necessarily bugs)

1. **Trie fallback (`:260-293`)**: only reached if `try_top_k` is small. It masks the whole vocab via
   the Poesia et al. trie, then samples from the masked logits. This is equivalent in distribution
   to exhausting the loop. But it contradicts the paper's claim (§5.3) that masking the full
   vocabulary times out. It only does so when top-k exhausts. The README's default (`try_top_k=3`)
   exercises this path, while the experiments do not.
2. **Constraint window (`update_prefix_prompt`, `:46-66`)**: constraining applies only between
   `constrain_from` (the code fence `` ```typescript\n``) and `constrain_until` (`` ``` ``). The model is
   unconstrained outside the window. Termination in the experiments is mostly "the closing fence was
   generated" (`stop_on_end_constraint`, `:339-351`), **not** EOS. So the EOS branch of Algorithm 1
   matters little in the headline numbers (see bug 1).
3. **Semicolon injection (`process_semicolon`, `:97-111`, `:352-371`)**: after ≥5 consecutive
   newlines the harness appends `;` itself. That token is *not* drawn from the LM. It also
   resets the KV cache. This is an intervention beyond rejection sampling and is not in the paper's
   Algorithm 1. It could be a confound when comparing to an agent baseline.
4. **Special tokens (`:279-282` vs `:242-259`)**: the fallback masks all `tokenizer.all_special_ids`.
   The top-k path only special-cases EOS. Other special tokens (`<pad>`, `<bos>`, ...) are decoded
   to text and could be accepted by the parser inside string literals or comments. *Unverified.*
5. **Final-state check**: Algorithm 1 returns `s` at EOS. The implementation returns on
   fence, `max_tokens`, timeout, or exception, with the partial program (`:379-386`). This is
   the paper's "non-termination" source of remaining errors (§6, Fig. 9). Report per-instance
   `eos` flag and `crashed` when analysing results.

### Probable bugs / hazards

1. **EOS accepted after a rejected candidate is not treated as termination** (`:242-246` and
   `:326-331`). *Unverified, by inspection.*
   - Line 252 assigns `next_states` for every non-EOS candidate, including rejected ones, where it
     becomes `[]`. Line 258 only copies it into `states` on success.
   - When EOS is later accepted in the same loop (`found = True; break` at `:244-245`),
     the termination check at `:328` reads `any(s.accept for s in next_states)`. This reads the stale `[]`, so
     it is `False` and the function does not return.
   - The EOS token's decoded text (e.g. `<eos>` for Gemma) is then appended to the program, and generation
     continues.
   - It does not trigger if EOS is the first candidate (stale `next_states` equals current `states`).
     At step 0 it is unbound, giving `UnboundLocalError`, which `except Exception` swallows into the `crashed`
     return slot.
   - Likely rare in the paper's setup because the closing fence ends generation. It would matter more for
     our own prompts if we don't use a fence.
2. **README example crashes** (`:150`): `prompt.count(constrain_until)` with the default
   `constrain_until=None` raises `TypeError`, before the `try`. With `constrain_from=None` the call would be
   unconstrained anyway (`update_prefix_prompt` returns `constrain=False`). To use the constraint you
   must pass both `constrain_from` and `constrain_until`.
3. **Token index = token id assumption** (`:261-283`): the mask is indexed by position in
   `sorted(vocab.values())`, which equals the token id only if ids are contiguous from 0. This is fine
   for the models used, but should be checked for any new tokenizer. Affects only the fallback path.
4. **`temperature=0` with `do_sample=False`** (`:227,295`): divides logits by 0. Only the logged resample
   probabilities become NaN, since selection uses `argmax`. The experiments avoid this by using
   `do_sample=temp != 0`.
5. **Cost**: `true_next_token_mapping` decodes the entire prefix per candidate (`:69-78`). The
   Table 4 overhead (39-52%) is for this unoptimised implementation, as the paper notes.

### Implications for our experiments

- To compare against an agent fairly, run the baseline with the **same** harness settings (temperature,
  seed, `max_tokens`, 300 s timeout, fence-based stopping), and disable or account for `process_semicolon`.
- Report the paper's metrics separately for instances that ended in EOS/fence vs. timeout/`max_tokens`.
- Prefer the literal Algorithm 1 mode (`try_top_k` very large), as in the paper.
- Constrained decoding needs logits. A frontier agent behind a black-box API cannot be constrained,
  so the comparison is likely open-weight model + constraint vs. the same model + checker loop.

### Next steps for Task 1

- [ ] Stub-model test: pass a fake `model`/`tokenizer` to `sample_constrained` to confirm bug 1
      (EOS accepted at rank ≥ 1 after a rejected token) and the special-token deviation. Needs torch CPU
      plus the repo's deps; nothing downloaded from Hugging Face.
- [ ] Check that `pytest test` passes in this container (parser only, no GPU).
- [ ] Skim `typesafe_llm/trie.py` for `antimonotonic_filter` correctness (only matters if
      `try_top_k` is small).

## Discussion: how the reference implementation runs inference

Established from reading `sampling.py` (not executed).

- **Local, not API.** Hugging Face `transformers`: `AutoModelForCausalLM.from_pretrained(...).to(device)`
  (`sampling.py:185`). One forward pass per generated token (`:210`); the next-token logits come from
  `logits[:, -1, :]` (`:213`). The accept/reject loop, softmax, `multinomial`/`topk` run in Python.
- **Needs full logits.** Black-box APIs return sampled tokens only, so the constrained arm
  needs an open-weight model that we host (also stated in paper §6).
- **KV cache** via `DynamicCache`, except `gemma-2-*`, `octocoder`, `opt-*`, where it is disabled
  (`:144`) and the full sequence is re-fed every step. This inflates the Gemma overhead in Table 4.
- **Devices:** `device` arg accepts `cuda`/`mps`/`cpu`. The paper's runs assume NVIDIA GPUs
  (80 GB, CUDA 12.4+, flash-attn). The parser and type search are pure-Python and run on the CPU.
- **CPU/GPU traffic per token.** Logits stay on the GPU. Only token ids/scalars cross (`.item()`
  syncs), but every candidate check adds a sync, a full-prefix text decode
  (`true_next_token_mapping`) and a Python parser call. This is far heavier than usual decoding,
  where one small sync per token is normal.
- **Production comparison.** Serving engines such as vLLM (Kwon et al., *Efficient Memory Management
  for Large Language Model Serving with PagedAttention*, 2023) batch sequences and overlap CPU work with GPU compute.
  Grammar-constrained decoding in Outlines (Willard & Louf, *Efficient Guided Generation for Large
  Language Models*, 2023) and XGrammar (Dong et al., *XGrammar: Flexible and Efficient Structured
  Generation Engine for Large Language Models*, 2024) precomputes per-state token masks. Type
  constraints depend on program context and cannot be precomputed that way.
- **Consequence for the comparison.** Wall-clock overstates the constraint's cost (paper: median
  +39-52%, Table 4, unoptimized Python). Prefer accuracy vs. tokens / LLM calls, and report parser time
  separately to project a faster implementation.

### Where this leaves the research question

Paper has no agentic type-checker baseline. Per-token constraining: no extra LLM calls and a
well-typedness guarantee on termination. Agent loop: full-language coverage, can escape
non-terminating generations, works with closed models. Likely complementary (hybrid arm).

## Discussion: does "one check 99.4% of the time" support checking only at the end?

Not directly. The statistic is per-token; end-checking depends on the per-sequence failure rate.

- **Statistic.** Fig. 8 (Gemma 2 2B, HumanEval synthesis): first sampled token accepted at 99.4% of
  steps (I read "cases" as token positions; the paper doesn't define it). For ~100 tokens (my
  assumption), 0.994^100 ~ 0.55; for ~200 tokens ~ 0.30.
- **Rejections overcount real errors.** Vanilla compile failures on HumanEval synthesis (Table 2, 159
  problems x 4 seeds = 636): Gemma 2B 103 (~16%), Gemma 9B 45 (~7%), DS Coder 33B 26 (~4%),
  Gemma 27B 15 (~2%). Gemma 2B's ~45% implied by the per-token rate is far above its 16% actual rate.
  Reasons: the paper's checker is stricter than `tsc` (e.g. enforced annotations, §4), and the statistic is
  measured on constrained trajectories.
- **Failures are probably correlated** (recurring typing patterns, non-terminating generations, §6 / Fig. 9),
  so independent resampling may help less than the independence model suggests.
- **For end-checking:** vanilla failures are sparse for strong models. Expected LLM cost is roughly
  tokens/P(success): ~1.2x at 84%, ~1.8x at 55%. Constraining costs no extra LLM tokens but ~1.4-1.5x
  wall-clock in this prototype (Table 4). Likely crossover depending on model strength. Repair is
  hard for small models: Gemma 2B fixes 33.5% / 25.8% of its failures on HumanEval / MBPP (§5.2).
- **Distribution argument.** Rejecting complete samples draws from p(program | well-typed).
  Per-token masking renormalizes locally and can distort the sequence distribution (cf. Park et al.,
  *Grammar-Aligned Decoding*, NeurIPS 2024; not checked here). The two may differ in functional
  correctness, not only compile rate. Paper's pass@1 gain on synthesis is modest (+3.5%).

## Discussion: cost of CE_L and richer type systems (e.g. refinement types with SMT)

Rough model (my own, illustrative). N tokens, t_LLM per-token inference, t_CE per completion-engine
call, r extra calls per token from rejections, p = P(unconstrained sample passes):

- Constrained: ~ N*t_LLM + N*(1+r)*t_CE
- End-check: ~ (1/p) * (N*t_LLM + t_check)
- Constraining wins roughly when t_CE*(1+r) < (1/p - 1)*t_LLM (ignoring one-off t_check). The affordable
  per-token cost scales with how often unconstrained generation fails.

Refinement types make CE_L harder, not just slower:
- Prefix property needs "can this prefix be completed to a *verifiable* program", an existential question
  over open holes, close to refinement-type synthesis (cf. Polikarpova, Kuraj, Solar-Lezama,
  *Program Synthesis from Polymorphic Refinement Types*, PLDI 2016). Can be expensive or undecidable.
- Must approximate: over-approximating loses the guarantee that termination yields a valid program;
  under-approximating rejects valid tokens and can dead-end generation. The paper's engine is already
  sound but incomplete (TypeScript subset, §4, §5.1).
- Mitigations: tiered checks (syntax, simple types, SMT); incremental solving (push/pop);
  **coarser granularity** (check refinements at statement/expression boundaries), a continuum between
  per-token and end-of-sequence checking. Probably the most interesting design point.
- Benefit side also grows: p can approach 0 for strong specs, making end-check resampling exponentially
  expensive, and an agent gets SMT counterexamples as feedback. So the trade-off is not monotone in CE_L cost.

### Candidate Task 2 (superseded: now step 0 of `PLAN.md`)
- Compute vanilla compile@k (k <= 4) from the paper's raw HumanEval results (4 seeds per problem). Check
  whether results are in the repo or only on Zenodo (paper's artifact).
- Compare compile rate and pass@1 among compiling samples: end-rejection vs per-token constraining vs agent
  with compiler feedback, at matched token / LLM-call budgets.

## Aside: related paper to read

- *The Alignment Problem in Constrained Code Generation* (2026), https://arxiv.org/pdf/2606.21619
  (authors and full details not recorded; **not read yet**, only seen in search snippets).
  Re-runs constrained vs. unconstrained decoding on the same TypeScript HumanEval and MBPP data, measuring
  the share of outputs that pass the TypeScript compiler, with 10 seeds per model and decoding strategy on
  HumanEval. Possibly relevant to the distribution-distortion question (per-token masking vs. conditioning
  on the whole program). Not an agent-with-compiler comparison.
- **TODO (later):** read it, and look at how they implement a "complete" constrainer (as opposed to the
  sound-but-incomplete TypeScript subset in the reference implementation).

## Decision: Run A (re-running the artifact) postponed

The VMs (`svivum-1..10`) have no GPUs (8 cores / 32 GB RAM). Constrained decoding needs full next-token logits:
commercial APIs don't return them, hosted open-weight APIs are inconsistent about `top_logprobs` / `logit_bias`, and
CPU inference is too slow (this code also disables the KV cache for Gemma 2). For now A's numbers come from the
shipped constrained results (`experiments/main/results_paper/*_c.jsonl`). Options to revisit: a rented 80 GB GPU, a
CPU-only small model, or a provider with verified `top_logprobs` / `logit_bias`.

## Findings: why constrained decoding still fails `tsc` (shipped results, read-only analysis)

Among constrained runs that ended normally (`eos` true, no crash), 2.2% (synth), 2.5% (translate) and 9.4% (repair)
still fail `tsc`. Among runs that did not end normally, 83% (synth), 98% (translate) and 87% (repair) fail.

1. **The type model is not `tsc --strict`.** The artifact compiles with `tsc --lib es2024 --target es2024 --strict`; the
   engine covers a TypeScript subset. Errors seen in terminated runs: TS2454 (used before assigned), TS7005/TS7034
   (implicit `any`), TS2367 (literal types with no overlap), TS2352 (`as` conversion), TS2769 (no overload matches).
   The automaton is sound with respect to its own rules; `tsc` checks more.
2. **The harness stops without the automaton accepting.** `update_prefix_prompt` (`sampling.py:57`) ends constraining
   when the substring "```" appears anywhere, including inside a regex or string literal (a valid prefix), and returns
   `eos=True` (`sampling.py:339-341`). `extract_code` then truncates the program. Example: CodeLlama, seed 1,
   HumanEval_81 (`…[/INST].  ```` inside a regex literal). On HumanEval (step 0), 26 terminated constrained runs end in
   "SyntaxError: Abort compilation" (10 synth, 8 translate, 8 repair); 24 of them end with "```" and 9 have unclosed
   braces (heuristic). (An earlier "51 synth" figure here wrongly included MBPP.)
3. **Non-termination.** Generation hits `max_tokens` (1000) or the 300 s timeout (`crashed == ''`, probably the timeout).
   Mechanism behind Fig. 9: the model writes an invalid member access (`l[i].sort` on a `number`), the mask leaves
   `.toString`, and the expression is now a `string` where a `number` is required (`r.push(…)` with `r: number[]`).
   Closing `)` is invalid there, while `string => string` suffixes (`.slice`, `.split('').reverse().join('')`, `+ …`)
   stay valid indefinitely; the way back to `number` (e.g. `.length`) is a specific, unlikely path. The paper's own
   type-search graph (Fig. 3) has such a cycle (`string` self-loop via `+`). The `resamples` log shows forced tokens
   with p ~ 1e-5 to 1e-6 just before the degeneration, after which the model repeats itself (cf. Holtzman et al.,
   *The Curious Case of Neural Text Degeneration*, ICLR 2020). A `T => T` cycle is necessary for non-termination but
   not sufficient: it also needs the model to prefer the cycle over the exits.

## Step 0 results (shipped data, HumanEval only, 2026-12-15)

Full tables: `analysis/results/step0_report.md` (regenerate with `python3 analysis/compile_at_k.py report`).

- **Table 2 reproduces exactly** (all 6 models × synth/translate/repair, Vanilla and Types columns).
- **The §5.1 emulation hides a regression for strong models.** The Types column keeps the unconstrained sample when it
  compiles. Raw constrained compile@1 (constrained sample alone) is *below* unconstrained for Qwen2.5-32B synth
  (94.5 vs 97.3) and translate (94.5 vs 96.2), and DeepSeek-Coder-33B translate (94.8 vs 97.2). For Gemma 2B it is
  far above. So constraining alone is not a free win once the model rarely makes type errors.
- **compile@4** (seeds 0-3), unconstrained vs. constrained: Gemma 2B synth 98.1 vs 99.4, translate 90.6 vs 96.2;
  Qwen2.5-32B synth 99.4 vs 98.7, translate 99.4 vs 97.5. For the weak model constraining still helps at k = 4; for
  the strong model plain resampling is *better* at every k (non-termination costs more than the type errors it
  removes). Repair has seed 0 only (@1 only).
- **Outcome classes of constrained runs** (synth, 3816 runs): 92.5% terminate and compile, 0.6% terminate with a `tsc`
  type error, 0.3% terminate with a syntax error (fence stop), 1.8% hit max_tokens, 4.8% hit the 300 s timeout,
  0.1% crash. Repair is worse: 3.0% type error, 5.7% max_tokens, 13.9% timeout. **Non-termination dominates the
  remaining failures, not type errors.**
- **Two non-termination shapes.** Timeouts are "runaway" (long degenerate text, Fig. 9). "Stuck" max_tokens runs have
  very short text but ~950 resamples and end mid-identifier (`result.push(fal`, `if (isNa`); almost all Qwen
  (11 synth, 3 translate, 12 repair; plus 2 DeepSeek-Coder). Hypothesis (unverified): Qwen tokens that decode to
  empty strings or dead-end prefixes let the decoder spin without progress.
- **`tsc` codes**, constrained terminated failures: TS2352 46, TS2454 17, TS2769 15, TS2322 12, TS2367 12, TS2845 7.
  Unconstrained failures: TS2322 229, TS7053 207, syntax 147, TS2304 137. Constraining removes the common errors;
  what is left is outside the type model.
- **Rust pre-check parity:** with `tsc` 5.7.2 alone and no `@types/node`, 922/922 shipped "SyntaxError" programs are
  rejected, 200/200 sampled compiling programs accepted, 200/200 sampled `tsc`-error programs rejected. Dropping the
  pre-check for B and C does not change verdicts.

## Step 2 notes: run C (OpenCode), 2026-12-15

- **Model**: OpenCode 1.19.6 with no model configured uses `opencode/big-pickle` (Zen's own free model, released
  2025-10); that is "the default free model" the plan asks for. Zen lists ~60 other free models (Dec 2026).
- **Free tier**: from this cloud container the very first call returned "Free usage limit reached" (shared egress IP,
  probably). OpenCode then retries silently and hangs, so the runner watches its log and aborts with a retry exit
  code; quota errors also trip a per-VM circuit breaker (`STOP`), leaving jobs pending. Whether the VMs' own IPs get
  enough free quota for 2,440 sessions is unknown: the pilot decides. Fallbacks need the user: an OpenCode Go
  subscription, or another provider through OpenCode (e.g. OpenRouter with a key), which changes the model.
  **Decision (user, 2026-12-15): try the free tier first** (`opencode/big-pickle`, pilot then full). If the circuit
  breaker trips, stop and ask; the fallback is decided then, not in advance.
- **Setup per session**: workspace = `solution.ts` only (synth: problem comment + signature; translate: signature,
  Python source in the prompt; repair: the dataset's failing program, error in the prompt with paths renamed to
  `solution.ts`). `tcheck` = the grading check (program + hidden harness, `tsc --strict`). Denied: webfetch,
  websearch, task (subagents), question, skill, files outside the workspace; LSP and formatters off. Max 30 steps,
  600 s. Graded on the final `solution.ts` as is (no `cutoff`).
- **Cost of A vs. sampling** (shipped `time_taken`, HumanEval, all families, K = 4): constrained decoding takes 24-68 s
  per draw vs. 6.5-26 s unconstrained, i.e. 3.4x (Qwen2.5-32B) to 10x (Gemma 2B) the wall-clock; 17-46 GPU-h per
  model for a full run. Relevant for the trade-off: B's extra calls must be weighed against this, not against zero.

## Implementing B and A: findings (2026-12-15)

- **OpenRouter does not serve Qwen2.5-32B-Instruct** (only the 32B Coder and 72B variants). Of the paper's six models
  only Gemma 2 27B is there, from one provider (NextBit) at int4. So "B on OpenRouter with Qwen2.5-32B" is not possible;
  B is endpoint-agnostic (OpenAI-compatible completions) and the choice is pending: Gemma 2 27B int4 on OpenRouter
  (validation gate decides) or Qwen2.5-32B bf16 via vLLM on the GPU machine needed for A anyway.
- **B design detail**: retries pass only the latest (program, error), formatted exactly like the artifact's repair
  prompt; so every B round >= 1 is an artifact repair task on B's own previous output.
- **Artifact discrepancies** found while re-implementing (none change the conclusions, all recorded for A/B):
  1. The released code appends the Qwen-only system line as "block.\n\nDo not include test cases in the code." but
     every shipped Qwen generation has "block.\nDo not include test cases in the code.\n": the shipped Qwen results
     came from a slightly different version. B follows the shipped prompts (byte-identical); A re-runs the released code.
  2. At the pinned commit neither inference script accepts `--try_top_k`, which both drivers pass; `fire` then exits 2
     after each run and the drivers' crash-retry loop would never finish. Both scripts hard-code try_top_k = 1e13.
     `a/run_a.sh` omits the flag.
  3. With a task filter (`--task_id`), finished instances are not skipped, so re-runs append duplicates; this likely
     explains the shipped Qwen translate seed-0 file with 226 rows for 159 problems.
  4. Unpinned dependencies have drifted: a fresh install pulls pyarrow 26 (needs numpy 2) next to numpy 1.26, and
     `datasets` fails to import. `a/constraints.txt` pins pyarrow 18.1.0.
- **CPU smoke test of A** (Qwen2.5-0.5B-Instruct, problem 0): constrained synth ran to max_tokens emitting "000…"
  (95 s), the degenerate non-termination pattern from step 0, on a tiny model.

## Synthesis: the paper's trade-offs (from our discussion)

**Strengths**
- Sound per-prefix guarantee with respect to its type model: on termination the program is well-typed in that model.
- More than halves compile errors across 2B-34B models (Table 2: -75.3% HumanEval, -52.1% MBPP for synth/translate).
- No extra LLM calls; cheap in the common case (99.4% of steps need one check, Fig. 8).
- Helps small models most, where self-repair is weak (Gemma 2 2B repairs 33.5% of HumanEval failures unaided).
- Composes with a repair loop (the paper's repair task gains 37% relative pass@1).

**Weaknesses**
- Needs full next-token logits: no closed APIs, no frontier models.
- Covers a TypeScript subset; its type model differs from `tsc --strict` (full coverage is emulated in reporting, §5.1).
- The guarantee holds only on termination, and the constraint itself can cause non-termination (above).
- Local renormalization can distort the sequence distribution (cf. Park et al., *Grammar-Aligned Decoding*, NeurIPS
  2024; not checked here); compile success need not mean useful code.
- Modest functional gains (pass@1 +3.5% synth, +5.0% translate, relative).
- Prototype overhead: +39-52% median wall-clock, Python parser, full-prefix decode per candidate, Gemma 2 without KV cache.
- Harness quirks: semicolon injection after 5 newlines, "```" substring stop, suspected EOS-after-rejection bug.
- Engineering cost per language (a completion engine per type system).

**Evaluation gaps**
- No agent or `tsc`-loop baseline; models up to 34B only; compile errors already rare for strong models.

**Trade-off model**
- Constraining pays off when per-token check cost x (1 + r) < (1/p - 1) x per-token LLM cost (p = unconstrained
  success rate, r = extra checks per token from rejections).
- Richer type systems (e.g. refinement types with SMT) raise both the check cost and the benefit; checking at coarser
  granularity (statement boundaries) is a middle ground.

## Open questions

Resolved (see `PLAN.md`): metric is compile@K with K = 4; budget is reported as LLM calls (median and p95), not matched;
no GPUs, so A uses shipped results and B uses Qwen2.5-32B-Instruct via OpenRouter; HumanEval only; tests not run.

Still open:
- Hybrid arm: constraint inside an outer repair loop (needs logits, so after A can run).
- Intermediate granularity (check at statement boundaries) as an extra arm?
- OpenRouter: Qwen2.5-32B-Instruct on the completions endpoint, provider pinning, budget cap.
- OpenCode free-tier rate limits and data terms.

## vLLM server and C backends, 2026-12-15

- **Decision (user):** drop OpenRouter. One vLLM server (`serve/serve_vllm.sh`, Qwen2.5-32B-Instruct bf16) serves B,
  and C when `TCVA_OC_BACKEND=vllm`. C defaults to OpenCode Go with `deepseek-v4.1-flash` (confirmed by the user, 2026-12-15). This
  supersedes "free tier first" for C.
- **A cannot use the server.** Algorithm 1 masks the next-token distribution inside the artifact's own decoding loop
  (a prefix-automaton check per candidate token), which needs logits in-process; an OpenAI-style server returns
  sampled text (at best top-k logprobs). A and the server run on the same GPUs, one after the other.
- **Sampling parity:** vLLM applies the model's `generation_config.json` by default; Qwen2.5's sets top_p 0.8,
  top_k 20, repetition penalty 1.05. The artifact samples from the plain softmax at T = 1. So the server runs with
  `--generation-config vllm` and B sends temperature 1, top_p 1, top_k −1, repetition penalty 1 explicitly. Without
  this, B's round 0 would not match the shipped unconstrained results (the validation gate).
- **OpenCode Go:** providers come from the models.dev catalog at run time; `opencode-go` is listed only when
  `OPENCODE_API_KEY` is set (an earlier note here, that OpenCode lacks it, was wrong). The runner still declares the provider in `opencode.json` to pin the URL in the run's config.
  A bad key returns "Invalid credential"; the runner treats it like a quota error (circuit breaker, no retries).

## OpenCode 2.x, 2026-12-15

- **Version (user):** we had pinned `opencode-ai` 1.19.6, the latest of the 1.x package; 2.x ships as a different npm
  package, `@opencode/cli` (2.0.0 on 2026-09-11, 2.5.1 on 2026-12-09). Now pinned to 2.5.1.
- **What changed for the runner** (all checked with 2.5.1 in the image):
  - no `--dir`: run in the workspace; `--standalone` gives each session a private server instead of the shared
    background service; `--log-level` is lowercase;
  - tools: `bash` is now `shell` (with a `background` option), `write`/`edit`/`read` take `path` (was `filePath`),
    and there is a new `execute` tool: JavaScript with `fetch`, i.e. web access that the `webfetch` deny does not
    cover. Its default rule is `* allow`, so the runner now denies `*` first and allows only read/edit/glob/grep/
    list/shell. With that, 2.5.1 still offers `opencode_worktree_remove` (git worktrees; harmless here, the workspace
    is no git repository; denying it by name had no effect);
  - config: `permission` and `provider` are deprecated in favour of `permissions` (ordered rule list) and
    `providers`, but still translated (`opencode debug agents` shows bash -> shell, steps 30 honoured);
  - `--format json` events are unchanged (`step_start`, `tool_use`, `step_finish` with tokens, `text`).
- **Tests on 2.5.1:** stub pipeline (synth and repair: write, `tcheck`, write; tokens and steps parsed), vllm backend
  against the stub (model and key sent), Go with a bad key ("Invalid credential", exit 75, `STOP` written).
