#!/bin/bash

# Configuration
# Choose one of the datasets: 
# "low_app_split", "low_device_split", "low_random_split", "low_task_split" 
# "high_app_split", "high_device_split", "high_random_split", "high_task_split"
DATASET="high_random_split"

# Model configuration
MODEL="gpt-4o-mini"
# API_KEY="sk-..."  # It is recommended to set this via environment variable or fill it here
# BASE_URL="https://api.openai.com/v1" # Optional: Custom API base URL

# Output directory
EXP_NAME="OdysseyAgent_API_${MODEL}_${DATASET}"
OUTPUT_DIR="output/${EXP_NAME}"
mkdir -p "$OUTPUT_DIR"

echo "Evaluating Model: $MODEL"
echo "Dataset: $DATASET"
echo "Output Directory: $OUTPUT_DIR"

# Check if API_KEY is set (Optional check, as python script will also check api_resources.py)
if [ -z "$API_KEY" ]; then
    echo "Warning: API_KEY is not set in environment. Will attempt to use api_resources.py"
fi

# Run evaluation
# Note: torchrun is not needed for API calls as they are usually IO-bound and sequential/concurrent, not distributed model inference.
# Using python directly.

CMD="python eval_mm/evaluate_GUIOdyssey_api.py \
    --model \"$MODEL\" \
    --dataset \"$DATASET\" \
    --output-path \"$OUTPUT_DIR\" \
    --his_len 4 \
    --limit 10"

if [ -n "$API_KEY" ]; then
    CMD="$CMD --api-key \"$API_KEY\""
fi

if [ -n "$BASE_URL" ]; then
    CMD="$CMD --base-url \"$BASE_URL\""
fi

echo "Running command: $CMD"
eval $CMD
