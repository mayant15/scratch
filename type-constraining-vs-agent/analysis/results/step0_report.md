# Step 0: compile@k and failure analysis from shipped results (HumanEval)

Source: `/home/user/eth-sri/type-constrained-code-generation/experiments/main/results_paper` (artifact commit 3486122b3e98). A program compiles iff its shipped `compiler_output` is empty.

## 1. Reproduction of Table 2 (HumanEval)

Vanilla = number of unconstrained samples with compiler errors (summed over seeds). Types (emulated, as in §5.1) = samples where the unconstrained sample fails *and* the constrained resample fails. Raw c = constrained samples that fail, without the emulation.

| Model | Task | Samples | Vanilla (paper) | Vanilla (ours) | Types (paper) | Types emulated (ours) | Raw c errors |
|---|---|---|---|---|---|---|---|
| Gemma 2 2B | synth | 636 | 103 | 103 | 44 | 44 | 75 |
| Gemma 2 2B | translate | 636 | 177 | 177 | 80 | 80 | 102 |
| Gemma 2 2B | repair-all | 292 | 194 | 194 | 103 | 103 | 109 |
| Gemma 2 9B | synth | 636 | 45 | 45 | 13 | 13 | 34 |
| Gemma 2 9B | translate | 636 | 75 | 75 | 16 | 16 | 37 |
| Gemma 2 9B | repair-all | 292 | 113 | 113 | 52 | 52 | 67 |
| Gemma 2 27B | synth | 636 | 15 | 15 | 2 | 2 | 16 |
| Gemma 2 27B | translate | 636 | 20 | 20 | 3 | 3 | 20 |
| Gemma 2 27B | repair-all | 292 | 45 | 45 | 22 | 22 | 48 |
| DS Coder 33B | synth | 636 | 26 | 26 | 5 | 5 | 31 |
| DS Coder 33B | translate | 636 | 18 | 18 | 7 | 7 | 33 |
| DS Coder 33B | repair-all | 292 | 36 | 36 | 15 | 15 | 42 |
| CodeLlama 34B | synth | 636 | 86 | 86 | 28 | 28 | 47 |
| CodeLlama 34B | translate | 636 | 158 | 158 | 59 | 59 | 79 |
| CodeLlama 34B | repair-all | 292 | 153 | 153 | 48 | 48 | 65 |
| Qwen2.5 32B | synth | 636 | 17 | 17 | 2 | 2 | 35 |
| Qwen2.5 32B | translate | 636 | 24 | 24 | 5 | 5 | 35 |
| Qwen2.5 32B | repair-all | 292 | 36 | 36 | 13 | 13 | 33 |

Rows not matching the paper: 0.

## 2. compile@k (mean over problems; unbiased estimator, n = draws available per problem)

Reported only where every problem has at least k draws (synth/translate: 4 seeds; repair: 1 run per instance).

| Model | Task | Arm | @1 | @2 | @3 | @4 |
|---|---|---|---|---|---|---|
| Gemma 2 2B | synth | unconstrained | 83.8 | 94.1 | 97.2 | 98.1 |
| Gemma 2 2B | synth | constrained | 88.2 | 96.6 | 98.6 | 99.4 |
| Gemma 2 2B | translate | unconstrained | 72.2 | 83.5 | 88.2 | 90.6 |
| Gemma 2 2B | translate | constrained | 84.0 | 92.1 | 95.0 | 96.2 |
| Gemma 2 2B | repair-all | unconstrained | 33.6 | – | – | – |
| Gemma 2 2B | repair-all | constrained | 62.7 | – | – | – |
| Gemma 2 9B | synth | unconstrained | 92.9 | 96.1 | 97.5 | 98.1 |
| Gemma 2 9B | synth | constrained | 94.7 | 97.9 | 98.9 | 99.4 |
| Gemma 2 9B | translate | unconstrained | 88.2 | 91.6 | 92.9 | 93.7 |
| Gemma 2 9B | translate | constrained | 94.2 | 96.6 | 97.5 | 98.1 |
| Gemma 2 9B | repair-all | unconstrained | 61.3 | – | – | – |
| Gemma 2 9B | repair-all | constrained | 77.1 | – | – | – |
| Gemma 2 27B | synth | unconstrained | 97.6 | 99.3 | 99.4 | 99.4 |
| Gemma 2 27B | synth | constrained | 97.5 | 99.3 | 99.7 | 100.0 |
| Gemma 2 27B | translate | unconstrained | 96.9 | 98.5 | 99.1 | 99.4 |
| Gemma 2 27B | translate | constrained | 96.9 | 98.7 | 99.2 | 99.4 |
| Gemma 2 27B | repair-all | unconstrained | 84.6 | – | – | – |
| Gemma 2 27B | repair-all | constrained | 83.6 | – | – | – |
| DS Coder 33B | synth | unconstrained | 95.9 | 99.0 | 99.2 | 99.4 |
| DS Coder 33B | synth | constrained | 95.1 | 99.3 | 99.7 | 100.0 |
| DS Coder 33B | translate | unconstrained | 97.2 | 99.5 | 100.0 | 100.0 |
| DS Coder 33B | translate | constrained | 94.8 | 98.3 | 99.2 | 99.4 |
| DS Coder 33B | repair-all | unconstrained | 87.7 | – | – | – |
| DS Coder 33B | repair-all | constrained | 85.6 | – | – | – |
| CodeLlama 34B | synth | unconstrained | 86.5 | 95.9 | 98.0 | 98.1 |
| CodeLlama 34B | synth | constrained | 92.6 | 98.6 | 99.7 | 100.0 |
| CodeLlama 34B | translate | unconstrained | 75.2 | 86.5 | 91.5 | 94.3 |
| CodeLlama 34B | translate | constrained | 87.6 | 95.4 | 97.8 | 98.7 |
| CodeLlama 34B | repair-all | unconstrained | 47.6 | – | – | – |
| CodeLlama 34B | repair-all | constrained | 77.7 | – | – | – |
| Qwen2.5 32B | synth | unconstrained | 97.3 | 98.8 | 99.2 | 99.4 |
| Qwen2.5 32B | synth | constrained | 94.5 | 97.2 | 98.3 | 98.7 |
| Qwen2.5 32B | translate | unconstrained | 96.2 | 98.6 | 99.2 | 99.4 |
| Qwen2.5 32B | translate | constrained | 94.5 | 96.3 | 97.2 | 97.5 |
| Qwen2.5 32B | repair-all | unconstrained | 87.7 | – | – | – |
| Qwen2.5 32B | repair-all | constrained | 88.7 | – | – | – |

## 3. Outcome classes of constrained runs (all models, all seeds)

| Task | Runs | terminated, compiles | terminated, tsc type error | terminated, syntax error (fence-stop suspect) | max_tokens | timeout (crashed == '') | crash | non-terminated that compile |
|---|---|---|---|---|---|---|---|---|
| synth | 3816 | 3531 (92.5%) | 21 (0.6%) | 10 (0.3%) | 70 (1.8%) | 182 (4.8%) | 2 (0.1%) | 47 |
| translate | 3816 | 3508 (91.9%) | 59 (1.5%) | 8 (0.2%) | 69 (1.8%) | 169 (4.4%) | 3 (0.1%) | 2 |
| repair-all | 1752 | 1347 (76.9%) | 52 (3.0%) | 8 (0.5%) | 100 (5.7%) | 244 (13.9%) | 1 (0.1%) | 41 |

Non-terminated runs split by kind (stuck = < 400 generated chars but > 500 resampled steps; runaway = the rest):

| Task | Model | max_tokens stuck | max_tokens runaway | timeout stuck | timeout runaway |
|---|---|---|---|---|---|
| synth | Gemma 2 2B | 0 | 14 | 0 | 57 |
| synth | Gemma 2 9B | 0 | 3 | 0 | 27 |
| synth | Gemma 2 27B | 0 | 1 | 0 | 19 |
| synth | DS Coder 33B | 1 | 10 | 0 | 42 |
| synth | CodeLlama 34B | 0 | 14 | 0 | 32 |
| synth | Qwen2.5 32B | 11 | 16 | 0 | 5 |
| translate | Gemma 2 2B | 0 | 7 | 0 | 70 |
| translate | Gemma 2 9B | 0 | 8 | 0 | 18 |
| translate | Gemma 2 27B | 0 | 0 | 0 | 18 |
| translate | DS Coder 33B | 0 | 8 | 0 | 18 |
| translate | CodeLlama 34B | 0 | 27 | 0 | 35 |
| translate | Qwen2.5 32B | 3 | 16 | 0 | 10 |
| repair-all | Gemma 2 2B | 0 | 18 | 0 | 80 |
| repair-all | Gemma 2 9B | 0 | 9 | 0 | 50 |
| repair-all | Gemma 2 27B | 0 | 0 | 0 | 47 |
| repair-all | DS Coder 33B | 1 | 12 | 0 | 27 |
| repair-all | CodeLlama 34B | 0 | 26 | 0 | 31 |
| repair-all | Qwen2.5 32B | 12 | 22 | 0 | 9 |

Syntax-error cases among terminated constrained runs (evidence for the "```" substring stop, `sampling.py:57`): total: 26, unclosed braces in compiled program: 9, generation ends in ``` (fence): 24. Brace counting ignores strings/regex, so it is a heuristic.

## 4. `tsc` error codes (number of failing programs containing each code; top 12)

**Constrained, terminated, type error**: TS2352 46, TS2454 17, TS2769 15, TS2322 12, TS2367 12, TS2845 7, TS2339 6, TS7034 5, TS7005 5, TS2304 5, TS17006 4, TS1117 3

**Unconstrained, all failures**: TS2322 229, TS7053 207, (syntax pre-check) 147, TS2304 137, TS2339 123, TS2345 113, TS2588 77, TS2584 74, TS7006 73, TS2532 70, TS2365 52, TS2362 51
