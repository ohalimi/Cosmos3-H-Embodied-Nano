#!/bin/bash
# Serve a copied Edge checkpoint using its captured training source and config.
#SBATCH --job-name=edge-suturebot-policy
#SBATCH --account=healthcareeng_holoscan
#SBATCH --partition=batch_block1,batch_block3,batch_block4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/edge_suturebot_policy_eval/server-%j.log
set -euo pipefail
TASK_REPO=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/nigeln/37_cosmos3
TASK_ROOT=${TASK_ROOT:-$TASK_REPO/outputs/edge_suturebot_policy_eval}
TASK_CODE=${TASK_CODE:-$TASK_ROOT/source/edge_code_updated}
TASK_VENV=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/justchen/cosmos3-internal/.venv
TASK_IMAGE=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/justchen/enroot/cuda-base.sqsh
ITERATION=${ITERATION:-28748}
printf -v ITER_DIR 'iter_%09d' "$ITERATION"
if [[ "${REQUIRE_VERIFIED_BACKUP:-0}" == 1 ]]; then
  test -f "$TASK_ROOT/checkpoints/$ITER_DIR/local_verification.json"
fi
PORT=$((18000 + SLURM_JOB_ID % 20000))
SERVE_ROOT=$TASK_ROOT/servers/$ITER_DIR
if [[ -n "${POLICY_REPLICA:-}" ]]; then SERVE_ROOT=$SERVE_ROOT/$POLICY_REPLICA; fi
export MASTER_PORT=$((PORT + 20000))
mkdir -p "$SERVE_ROOT"
printf '%s:%s\n' "$(hostname)" "$PORT" > "$SERVE_ROOT/server.addr"
export TASK_REPO TASK_ROOT TASK_VENV ITER_DIR PORT SERVE_ROOT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 COSMOS_TRAINING=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export HF_HOME=$TASK_ROOT/assets/huggingface HF_HUB_CACHE=$TASK_ROOT/assets/huggingface/hub
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
srun --container-image="$TASK_IMAGE" --container-mounts="/lustre:/lustre,/home/nigeln:/home/nigeln,$TASK_CODE:/workspace" --container-workdir=/workspace \
  /bin/bash -c '
set -euo pipefail
apt-get update -qq
apt-get install -y --no-install-recommends ffmpeg >/dev/null
export LD_LIBRARY_PATH= PYTHONPATH=/workspace:$TASK_REPO/scripts
unset TRANSFORMERS_CACHE
export TRITON_CACHE_DIR=/tmp/edge-policy-triton-$SLURM_JOB_ID
export TORCHINDUCTOR_CACHE_DIR=/tmp/edge-policy-inductor-$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
exec "$TASK_VENV/bin/python" -u "$TASK_REPO/scripts/serve_edge_suturebot_policy.py" \
  --checkpoint-path "$TASK_ROOT/checkpoints/$ITER_DIR" \
  --config-file "$TASK_ROOT/source/serving_config.yaml" \
  --output-dir "$SERVE_ROOT/runtime" \
  --action-stats-path "$TASK_ROOT/source/suturebot_anchored_meanstd_c12.json" \
  --action-normalization meanstd --raw-action-dim 20 --max-action-dim 64 \
  --action-chunk-size 12 --fps 10 --guidance 6.0 --num-steps 35 --seed 0 \
  --no-use-ema-weights --port "$PORT" \
  --dump-dir "$SERVE_ROOT/requests" --dump-every 100 --http-400-on-error
'
