#!/bin/bash
set -e

# ============================================================
# Training launch script for SO-100 Track robot (7D actions)
# ============================================================

DATA_DIR="${DATA_DIR:-/data/rlvr_data/so100_track}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/rlvr_runs/so100_exp}"
MODEL_PATH="${MODEL_PATH:-pretrained_models/checkpoint-tokenizer100000}"
NUM_GPUS="${NUM_GPUS:-1}"

# SO-100 specific (7D action space)
ACTION_DIM=7
MAX_PROMPT_LENGTH=1309   # 4*(320+7)+1
MAX_RESPONSE_LENGTH=610  # 7*(80+7)+1

echo "============================================================"
echo "SO-100 RLVR-World Training"
echo "============================================================"
echo "  DATA_DIR:             ${DATA_DIR}"
echo "  OUTPUT_DIR:           ${OUTPUT_DIR}"
echo "  MODEL_PATH:           ${MODEL_PATH}"
echo "  NUM_GPUS:             ${NUM_GPUS}"
echo "  ACTION_DIM:           ${ACTION_DIM}"
echo "  MAX_PROMPT_LENGTH:    ${MAX_PROMPT_LENGTH}"
echo "  MAX_RESPONSE_LENGTH:  ${MAX_RESPONSE_LENGTH}"
echo "============================================================"

mkdir -p "${OUTPUT_DIR}"

# Find train/val files (last 10 episodes for validation)
TRAIN_FILES=$(find "${DATA_DIR}" -name "episode_*.npz" | sort | head -n -10 | tr '\n' ',')
VAL_FILES=$(find "${DATA_DIR}" -name "episode_*.npz" | sort | tail -n 10 | tr '\n' ',')

echo "Training files: $(echo ${TRAIN_FILES} | tr ',' '\n' | wc -l) episodes"
echo "Validation files: $(echo ${VAL_FILES} | tr ',' '\n' | wc -l) episodes"

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --mixed_precision bf16 \
    vid_wm/ivideogpt/train_vgpt.py \
    --dataset_path "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --pretrained_model_name_or_path "${MODEL_PATH}" \
    --action_dim "${ACTION_DIM}" \
    --action_ranges_path "configs/vgpt/so100_action_ranges.pth" \
    --segment_length 5 \
    --per_device_train_batch_size 4 \
    --learning_rate 5e-5 \
    --max_train_steps 1000000 \
    --checkpointing_steps 10000 \
    --validation_steps 5000 \
    --gradient_checkpointing \
    --exp_name "so100_7d"
