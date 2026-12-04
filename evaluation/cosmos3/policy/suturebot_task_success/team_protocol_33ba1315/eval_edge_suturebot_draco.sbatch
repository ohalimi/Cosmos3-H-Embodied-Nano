#!/bin/bash
# Run the preserved cosmos-surg-dvrk prepare/execute workflow with Edge mono.
# Override --ntasks and --gres together to choose the number of world-model workers.
#SBATCH --job-name=edge-mono-cosmos2
#SBATCH --account=healthcareeng_holoscan
#SBATCH --partition=batch_block1,batch_block3,batch_block4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/edge_suturebot_policy_eval/eval-%j.log
set -euo pipefail
TASK_REPO=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/nigeln/37_cosmos3
TASK_ROOT=${TASK_ROOT:-$TASK_REPO/outputs/edge_suturebot_policy_eval}
EVAL_CODE=$TASK_ROOT/source/cosmos_surg_dvrk
TASK_IMAGE=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/nigeln/images/cosmos-predict2-container.sqsh
WORLD_CKPT=/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/nigeln/14_cosmos_predict2/checkpoints/cosmos2_posttraining/jhu_dvrk/exp_605_action_ft_ac_predict2_video2world_2b_jhu_training/checkpoints/model/iter_000020000.pt
ITERATION=${ITERATION:-28748}
EDGE_SMOKE=${EDGE_SMOKE:-0}
printf -v ITER_DIR 'iter_%09d' "$ITERATION"
RUN_ROOT=$TASK_ROOT/evaluations/$ITER_DIR
SEEDS=3
unset COSMOS_MAX_EPISODES_PER_TASK COSMOS_EVAL_MAX_CHUNKS
if [[ "$EDGE_SMOKE" == 1 ]]; then
  RUN_ROOT=$TASK_ROOT/smoke/$ITER_DIR
  SEEDS=1
  export COSMOS_MAX_EPISODES_PER_TASK=1 COSMOS_EVAL_MAX_CHUNKS=1
fi
mkdir -p "$RUN_ROOT"
ADDR_DIR=$TASK_ROOT/servers/$ITER_DIR
if [[ -n "${POLICY_REPLICA:-}" ]]; then ADDR_DIR=$ADDR_DIR/$POLICY_REPLICA; fi
ADDR_FILE=$ADDR_DIR/server.addr
IFS=: read -r POLICY_HOST COSMOS3_PORT < "$ADDR_FILE"
export TASK_ROOT RUN_ROOT WORLD_CKPT POLICY_HOST COSMOS3_PORT SEEDS
export COSMOS_TASK_PROMPT_STYLE=exp232 COSMOS3_DOMAIN_NAME=suturebot
export COSMOS3_IMAGE_SIZE=540 COSMOS3_LETTERBOX_HW='' COSMOS3_APPLY_R0=0
export COSMOS3_POLICY_DOWNSAMPLE_FACTOR=3 COSMOS3_SPLIT_CHUNK=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
MOUNTS="/lustre:/lustre,/home/nigeln:/home/nigeln,$EVAL_CODE:/workspace"

if [[ -z "${EDGE_EVAL_PARAMS:-}" ]]; then
srun --ntasks=1 --gres=gpu:1 --container-image="$TASK_IMAGE" --container-mounts="$MOUNTS" --container-workdir=/workspace \
  /bin/bash -c '
set -euo pipefail
for _ in 1 2 3 4; do conda deactivate >/dev/null 2>&1 || true; done
export LD_LIBRARY_PATH= PYTHONPATH=/workspace
command -v python
python --version
flock "/tmp/edge-eval-deps-${SLURM_JOB_ID}.lock" python -m pip install -q websockets simplejpeg msgpack pyzmq imageio mediapy
python policy_eval/cosmos_policy_eval_loop_prepare.py \
 --model_size 2B --dit_paths "$WORLD_CKPT" \
 --dvrk_policy_evals_path /workspace/policy_eval/first_frames_cosmos3 \
 --dataset_statistics_path "$TASK_ROOT/source/world_model_action_stats.json" \
 --num_conditional_frames 1 --chunk_size 12 --seed 1000 --guidance 0 \
 --save_path "$RUN_ROOT/policy_eval_prepare" --downsample_factor 3 --world_horizon 12 \
 --policy_model cosmos3 --max_eval_steps 750 --num_seeds "$SEEDS" --comment edge_mono
'
EVAL_PARAMS=$(ls -t "$RUN_ROOT"/policy_eval_prepare/evaluation_params/evaluation_params_*.json | head -1)
printf '%s\n' "$EVAL_PARAMS" > "$RUN_ROOT/eval_params.path"
else
  EVAL_PARAMS=$EDGE_EVAL_PARAMS
  test -f "$EVAL_PARAMS"
fi
export EVAL_PARAMS
srun --ntasks="$SLURM_NTASKS" --gpus-per-task=1 --gpu-bind=single:1 \
  --container-image="$TASK_IMAGE" --container-mounts="$MOUNTS" --container-workdir=/workspace \
  /bin/bash -c '
set -euo pipefail
for _ in 1 2 3 4; do conda deactivate >/dev/null 2>&1 || true; done
export LD_LIBRARY_PATH= PYTHONPATH=/workspace
command -v python
python --version
flock "/tmp/edge-eval-deps-${SLURM_JOB_ID}.lock" python -m pip install -q websockets simplejpeg msgpack pyzmq imageio mediapy
python policy_eval/cosmos_policy_eval_loop_execute.py \
 --eval_params "$EVAL_PARAMS" --num_gpus 1 --policy_server_host "$POLICY_HOST" \
 > "$RUN_ROOT/worker-${SLURM_PROCID}-${SLURM_JOB_ID}.log" 2>&1
'
