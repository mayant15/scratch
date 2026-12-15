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

### Candidate Task 2 (not started)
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

## Open questions

- Compute budget for the comparison: tokens, wall-clock, or LLM calls? (Is wall-clock a metric we care about at all, given the unoptimized implementation?)
- Available compute: local GPU, cluster or cloud? Decides whether 27B-34B models are feasible or we stay at 2B-9B.
- Which open-weight models? (Constraint needs logits; the agent could use the same model.)
- Hybrid arm: constraint inside an outer repair loop?
- Compare on compile rate, or pass@1 among compiling samples? Pure resampling or an agent that sees compiler errors?
- Intermediate granularity (check at statement boundaries) as an extra arm?
