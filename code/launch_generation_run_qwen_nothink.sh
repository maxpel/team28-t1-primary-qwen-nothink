#!/bin/bash
#SBATCH --job-name=target_gen_qwen_nothink
#SBATCH --output=logs/gen_qwen_nothink_%j.log
#SBATCH --error=logs/gen_qwen_nothink_%j.err
#SBATCH --account=bsc100
#SBATCH --qos=acc_bsccssh
#SBATCH --partition=acc_bsccssh
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:4
#SBATCH --mail-type=all
#SBATCH --mail-user=max.pellert@bsc.es

# ── Config -- edit these per run ────────────────────────────────────────────
MODEL_PATH="/gpfs/projects/bsc100/models/Qwen/Qwen3.6-27B"
MODEL_CONFIG="qwen36_27b_nothink"   # must match a key in pilot_pipeline.py's MODEL_CONFIGS
TENSOR_PARALLEL=4            # single node, 4 GPUs -- dense model, no MoE multi-node complexity
MAX_MODEL_LEN=6144
VLLM_PORT=8000

SOURCE="target"
N_PER_CONDITION=550   # matched to the Llama run for a fair head-to-head comparison
N_CONTROL=1100
N_REPEATS=10
CONCURRENCY=256       # Conflicting evidence on 128 vs 256 for Qwen -- a small-scale early test
                       # showed 256 regressing (Deferred reqs climbing, throughput dropping); a later
                       # large-scale test at 256 showed throughput CLIMBING past 128's confirmed peak
                       # (2640->2911->3144 tok/s over 3 log lines, still rising when checked). 128 kept
                       # here as the safer, fully-confirmed default -- worth trying 256 if you want to
                       # chase the possible extra throughput, but don't assume it without watching the
                       # vllm log's own Deferred/Waiting fields the same way as before.
PIPELINE_DIR="$HOME/megastudy_llms"

module load cuda/13.2 gcc/15.2.0_nvptx-tools

mkdir -p logs
cd "$PIPELINE_DIR" || { echo "PIPELINE_DIR not found: $PIPELINE_DIR"; exit 1; }

eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/bsc100/max/megastudy_vllm_env

echo "================================================"
echo "Job:          $SLURM_JOB_ID"
echo "Model:        $MODEL_PATH"
echo "Model config: $MODEL_CONFIG"
echo "Source:       $SOURCE"
echo "CC/CXX:       $CC"
echo "nvcc:         $(which nvcc), $(nvcc --version | grep release)"
echo "================================================"

# ── 1. Launch vllm in the background ────────────────────────────────────────
# --reasoning-parser qwen3: Qwen3.6 has thinking mode ON by default
# (<think> blocks). CONFIRMED via curl test this correctly strips
# reasoning out of `content` -- parse_response() needs no changes.
vllm serve "$MODEL_PATH" \
    --tensor-parallel-size $TENSOR_PARALLEL \
    --port $VLLM_PORT \
    --max-model-len $MAX_MODEL_LEN \
    --reasoning-parser qwen3 \
    --enable-prefix-caching --mamba-cache-mode align \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    > logs/vllm_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
echo "vllm launched, PID=$VLLM_PID, log: logs/vllm_${SLURM_JOB_ID}.log"

cleanup() {
    echo "Cleaning up: killing vllm (PID $VLLM_PID)"
    kill $VLLM_PID 2>/dev/null
    wait $VLLM_PID 2>/dev/null
}
trap cleanup EXIT

# ── 2. Wait for vllm to actually be ready ───────────────────────────────────
# Qwen3.6's first-ever launch took ~5-6 EXTRA minutes for torch.compile
# (316s measured, one-time JIT compile of the Gated DeltaNet kernels) on
# top of normal model loading -- don't be alarmed if this takes noticeably
# longer than the Llama launcher did.
echo "Waiting for vllm to come up on port $VLLM_PORT..."
MAX_WAIT=1800
WAITED=0
until curl -s -f "http://localhost:${VLLM_PORT}/v1/models" > /dev/null 2>&1; do
    if [ $WAITED -ge $MAX_WAIT ]; then
        echo "ERROR: vllm did not come up within ${MAX_WAIT}s -- check logs/vllm_${SLURM_JOB_ID}.log"
        echo "If the log shows an ICC/nvcc/libstdc++ error, the module/env-var setup above didn't"
        echo "take effect -- verify with 'which gcc', 'nvcc --version', and the CXXABI check from chat"
        echo "before re-submitting, don't just resubmit blind."
        exit 1
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "ERROR: vllm process died during startup -- check logs/vllm_${SLURM_JOB_ID}.log"
        exit 1
    fi
    sleep 10
    WAITED=$((WAITED + 10))
    echo "  ...still waiting (${WAITED}s elapsed)"
done
echo "vllm is up after ${WAITED}s."

# ── 3. Run the actual generation pipeline ───────────────────────────────────
python3 pilot_pipeline.py \
    --source $SOURCE \
    --n_per_condition $N_PER_CONDITION \
    --n_control $N_CONTROL \
    --n_repeats $N_REPEATS \
    --model_config $MODEL_CONFIG \
    --concurrency $CONCURRENCY

echo "Done."
