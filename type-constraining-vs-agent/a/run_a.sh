#!/usr/bin/env bash
# Inside the A image: run the artifact's own inference scripts for one model with the flags of its drivers
# (run_experiments_syn_tran.py:188-190, run_experiments_repair.py:168-170), HumanEval only, except --try_top_k:
# at this commit neither inference script accepts it (fire exits 2 after the run; both hard-code try_top_k = 1e13).
# Output files are named like results_paper/, so `analysis/compile_at_k.py report --results DIR` reads them.
# Resumable: the artifact skips instances already in its output file.
# Environment:
#   MODEL        HF model id (required), e.g. Qwen/Qwen2.5-32B-Instruct
#   FAMILIES     default synth,translate,repair
#   SEEDS        default 0,1,2,3 (K = 4; the paper ran repair with seed 0 only)
#   CONSTRAINED  default True,False (True = A; False = the unconstrained baseline, re-run on the same hardware)
#   DEVICE       default cuda (cpu only for tests with tiny models)
#   TASK_IDS     optional, e.g. "0,1" to run only those HumanEval problems (tests and pilots). The artifact does
#                not skip finished instances when a task filter is set, so re-running with TASK_IDS appends duplicate
#                rows (the analysis keeps the last row per instance). Full runs (no TASK_IDS) resume correctly.
#   OUT          default /work/out
set -euo pipefail
: "${MODEL:?set MODEL}" "${FAMILIES:=synth,translate,repair}" "${SEEDS:=0,1,2,3}" "${CONSTRAINED:=True,False}"
: "${DEVICE:=cuda}" "${TASK_IDS:=}" "${OUT:=/work/out}"
cd "$ARTIFACT_DIR/experiments/main"
mkdir -p "$OUT"
tag="${MODEL//\//_}"
task_args=()
[[ -n "$TASK_IDS" ]] && task_args=(--task_id "[$TASK_IDS]")
{ echo "start $(date -u +%FT%TZ) model=$MODEL families=$FAMILIES seeds=$SEEDS constrained=$CONSTRAINED device=$DEVICE"
  python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())'
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true; } | tee -a "$OUT/run_a.log"

IFS=, read -ra fams <<<"$FAMILIES"; IFS=, read -ra seeds <<<"$SEEDS"; IFS=, read -ra cons <<<"$CONSTRAINED"
for c in "${cons[@]}"; do
  suffix=$([[ "$c" == True ]] && echo c || echo nc)
  for s in "${seeds[@]}"; do
    for fam in "${fams[@]}"; do
      common=(--max-tokens 1000 --timeout 300 --model_name "$MODEL" --seed "$s" --temp 1 --subset humaneval
              --constrained "$c" --device "$DEVICE")
      case "$fam" in
        synth)
          out="$OUT/humaneval_${tag}_s=${s}_t=1_synth_${suffix}.jsonl"
          cmd=(python3 inference_multiple.py "${common[@]}" --output_file "$out") ;;
        translate)
          out="$OUT/humaneval_${tag}_s=${s}_t=1_translate_${suffix}.jsonl"
          cmd=(python3 inference_multiple.py "${common[@]}" --output_file "$out"
               --input_file ../translation/humaneval-x/dataset.json --translate True --translation_source_lang Python) ;;
        repair)
          out="$OUT/humaneval_${tag}_s=${s}_t=1_repair-all_${suffix}.jsonl"
          cmd=(python3 inference_multiple_repair.py "${common[@]}" --output_file "$out"
               --input_file repair_datasets/humaneval_repair_dataset.jsonl) ;;
        *) echo "unknown family $fam" >&2; exit 2 ;;
      esac
      echo "$(date -u +%T) $fam seed=$s constrained=$c -> $(basename "$out")" | tee -a "$OUT/run_a.log"
      "${cmd[@]}" "${task_args[@]}" 2>>"$OUT/run_a.stderr.log"
    done
  done
done
echo "done $(date -u +%FT%TZ)" | tee -a "$OUT/run_a.log"
