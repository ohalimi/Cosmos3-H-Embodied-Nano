#!/bin/bash
# Score completed simulator rollouts with the validated, FFMPEG-enabled VJEPA venv.
#SBATCH --job-name=edge-mono-vjepa
#SBATCH --account=healthcareeng_holoscan
#SBATCH --partition=batch_block1,batch_block3,batch_block4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/edge_suturebot_policy_eval/score-%j.log
set -euo pipefail
TASK_REPO=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/nigeln/37_cosmos3
TASK_ROOT=${TASK_ROOT:-$TASK_REPO/outputs/edge_suturebot_policy_eval}
RUN_ROOT=${RUN_ROOT:-$TASK_ROOT/evaluations/iter_000028748}
VJEPA_REPO=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/nigeln/16_vjepa2
VJEPA_VENV=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/justchen/16_vjepa2_venv_pinned
TASK_IMAGE=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/nigeln/images/cosmos-predict2-container.sqsh
EVAL_PARAMS=$(cat "$RUN_ROOT/eval_params.path")
export TASK_REPO TASK_ROOT RUN_ROOT VJEPA_REPO VJEPA_VENV EVAL_PARAMS
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_THREADING_LAYER=GNU
export PYTHONDONTWRITEBYTECODE=1
srun --container-image="$TASK_IMAGE" --container-mounts=/lustre:/lustre --container-workdir="$VJEPA_REPO" /bin/bash -c '
set -euo pipefail
export LD_LIBRARY_PATH= PYTHONPATH="$VJEPA_REPO" CUDA_VISIBLE_DEVICES=0
source "$VJEPA_VENV/bin/activate"
python - <<"PY"
import cv2, json, os
from pathlib import Path
data=json.loads(Path(os.environ["EVAL_PARAMS"]).read_text())
entries=data["evaluation_combinations"]
assert entries and all(e["status"] == "completed" for e in entries), "Incomplete rollouts"
for entry in entries:
    cap=cv2.VideoCapture(entry["output_path"])
    assert cap.isOpened(), entry["output_path"]
    assert abs(cap.get(cv2.CAP_PROP_FPS)-10) < 0.01, "Video FPS must be decoded correctly"
    cap.release()
print(f"Validated {len(entries)} completed 10-FPS videos", flush=True)
PY
python -m cosmos_auto_eval.inference.comprehensive_evaluation "$RUN_ROOT/policy_eval_execute" \
 --checkpoint "$VJEPA_REPO/bohb_results_3/bohb_20250928_230758/experiments/bohb3_i44_lr5em04_w5_bs16_fp3_ap2/best_avg_f1_83.3_epoch_65.pt" \
 --encoder_checkpoint "$VJEPA_REPO/checkpoints/vith.pt" \
 --output_dir "$RUN_ROOT/vjepa" --subtask all --num_classes 11 --model_variant vith --resolution 256
python -m cosmos_auto_eval.result_calculation.analyze_eval_results "$RUN_ROOT/vjepa"
python "$TASK_REPO/scripts/summarize_edge_suturebot_eval.py" "$RUN_ROOT"
'
